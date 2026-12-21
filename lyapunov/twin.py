"""The gate's own copy of the fleet, built only from what the management APIs report.

It can be stale or wrong. It records how old its information is, and which servers did not answer,
so that the gate can refuse to rely on it. It never sees the World object.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, Protocol

from sim.netguard import require_local_url
from sim.state import (
    BMC,
    Account,
    Cluster,
    Drive,
    Firmware,
    FleetState,
    Job,
    Psu,
    Server,
    Volume,
    Workload,
)
from sim.transitions import DURATIONS

SYSTEM = "Systems/System.Embedded.1"
CHASSIS = "Chassis/System.Embedded.1"
MANAGER = "Managers/iDRAC.Embedded.1"
DELL = f"{MANAGER}/Oem/Dell"


class TwinError(Exception):
    """The fleet could not be read. Callers must fail closed."""


class HttpClient(Protocol):
    def get(self, url: str) -> Any: ...


class Twin:
    def __init__(self) -> None:
        self.state = FleetState(servers={})
        self.data_age: dict[str, int] = {}  # minutes since the BMC collected its data
        self.unreachable: set[str] = set()  # did not answer; the last known state is kept
        self.contradicted: set[str] = set()  # the BMC and the node's heartbeat disagree
        self.frozen: dict[str, str] = {}  # server -> why the gate stopped trusting it

    def domain(self, server_id: str) -> tuple[str, ...]:
        """The servers that an action on this one can put at risk."""
        cluster = self.state.cluster_of(server_id)
        return cluster.members if cluster else (server_id,)

    def view(self, ids: Iterable[str]) -> FleetState:
        """The fleet reduced to these servers and what is on them."""
        ids = set(ids)
        s = self.state
        return s.but(
            servers={i: s.servers[i] for i in s.servers if i in ids},
            clusters={c.id: c for c in s.clusters.values() if set(c.members) <= ids},
            workloads={w.id: w for w in s.workloads.values() if w.server_id in ids},
            jobs={j.id: j for j in s.jobs.values() if j.server_id in ids},
        )


class FleetReader:
    """Reads the fleet over HTTP. `slack` stretches the assumed duration of work in progress."""

    def __init__(self, client: HttpClient, base_url: str = "", slack: float = 1.0) -> None:
        self._client = client
        self._base = require_local_url(base_url).rstrip("/") if base_url else ""
        self._slack = slack

    def _get(self, path: str) -> dict[str, Any]:
        response = self._client.get(self._base + path)
        if response.status_code != 200:
            raise TwinError(f"GET {path} returned {response.status_code}")
        return response.json()

    def refresh(self, twin: Twin, ids: Iterable[str] | None = None) -> None:
        """Re-read clusters, workloads and these servers (default: all).

        A server that does not answer is marked unreachable. If the cluster manager itself cannot
        be read there is nothing to rely on, and TwinError is raised.
        """
        try:
            clock = self._get("/sim/v1/clock")["minute"]
            nodes = {
                n["id"]: n["heartbeat"] is True for n in self._get("/cluster/v1/nodes")["nodes"]
            }
            clusters = {
                c["id"]: Cluster(id=c["id"], members=tuple(c["members"]))
                for c in self._get("/cluster/v1/clusters")["clusters"]
            }
            workloads = {
                w["id"]: Workload.model_validate(w)
                for w in self._get("/cluster/v1/workloads")["workloads"]
            }
        except TwinError:
            raise
        except Exception as e:
            raise TwinError(f"The cluster manager could not be read: {e!r}") from e

        wanted = [i for i in (nodes if ids is None else ids) if i in nodes]
        old = twin.state
        servers = {i: s for i, s in old.servers.items() if i in nodes}
        jobs = {j.id: j for j in old.jobs.values() if j.server_id not in wanted}
        baseline, catalog = dict(old.firmware_baseline), dict(old.firmware_catalog)

        for sid in wanted:
            twin.contradicted.discard(sid)
            try:
                server, its_jobs, policy, images, age = self._read_server(sid)
            except Exception:  # whatever went wrong, we do not know this server's state
                twin.unreachable.add(sid)
                if sid in servers:
                    servers[sid] = _assume(servers[sid], nodes[sid], self._stretch("bmc_reset"))
                    jobs |= {j.id: j for j in old.jobs.values() if j.server_id == sid}
                continue
            twin.unreachable.discard(sid)
            if server.ready != nodes[sid]:
                twin.contradicted.add(sid)
                server = _with_heartbeat(server, nodes[sid])
            twin.data_age[sid] = age
            servers[sid] = server
            jobs |= {j.id: j for j in its_jobs}
            baseline[server.model], catalog[server.model] = policy, images

        numbers = [int(j.removeprefix("JID_")) for j in jobs if j.removeprefix("JID_").isdigit()]
        twin.state = FleetState(
            clock=clock,
            next_job=max(numbers, default=99) + 1,
            servers=servers,
            clusters=clusters,
            workloads=workloads,
            jobs=jobs,
            firmware_baseline=baseline,
            firmware_catalog=catalog,
        )

    def _stretch(self, kind: str, share: float = 1.0) -> int:
        return max(1, math.ceil(DURATIONS[kind] * self._slack * share))

    def _read_server(self, sid: str):
        def get(path: str, levels: int = 0) -> dict[str, Any]:
            query = f"?$expand=*($levels={levels})" if levels else ""
            return self._get(f"/nodes/{sid}/redfish/v1/{path}{query}")

        manager = get(MANAGER)
        system = get(SYSTEM, 3)
        storage = system["Storage"]["Members"][0]
        volumes = get(f"{SYSTEM}/Storage/{storage['Id']}/Volumes", 1)["Members"]
        psus = get(f"{CHASSIS}/PowerSubsystem/PowerSupplies", 1)["Members"]
        accounts = get("AccountService", 2)
        updates = get("UpdateService", 2)
        erase = get(f"{DELL}/DellLCService")["Actions"]["#DellLCService.SystemErase"]
        jobs = [self._job(sid, j) for j in get(f"{DELL}/Jobs", 1)["Members"]]

        drives = {d["Id"]: _drive(d) for d in storage["Drives"]}
        by_path = {d["@odata.id"]: d["Id"] for d in storage["Drives"]}
        power, ours = system["PowerState"], system["Oem"]["LyapunovSim"]
        timer = {"PoweringOn": "boot", "PoweringOff": "shutdown"}.get(power)
        reset = system["Actions"]["#ComputerSystem.Reset"]
        server = Server(
            id=sid,
            model=system["Model"],
            power=power,
            power_timer=self._stretch(timer) if timer else 0,
            restart_pending=ours["RestartPending"],
            os=ours["HostState"],
            drives=drives,
            volumes={v["Id"]: _volume(v, by_path) for v in volumes},
            psus={
                p["Id"]: Psu(
                    id=p["Id"], capacity_watts=p["PowerCapacityWatts"], status=_part_status(p)
                )
                for p in psus
            },
            accounts={
                a["Id"]: Account(
                    id=a["Id"], username=a["UserName"], role=a["RoleId"], enabled=a["Enabled"]
                )
                for a in accounts["Accounts"]["Members"]
            },
            approved_admins=tuple(accounts["Oem"]["LyapunovSim"]["ApprovedAdministrators"]),
            firmware={
                f["Name"]: Firmware(
                    component=f["Name"],
                    version=f["Version"],
                    status=f["Oem"]["LyapunovSim"]["State"],
                )
                for f in updates["FirmwareInventory"]["Members"]
            },
            bios=system["Bios"]["Attributes"],
            bios_pending=system["Bios"]["@Redfish.Settings"]["SettingsObject"]["Attributes"],
            reset_types=tuple(reset["ResetType@Redfish.AllowableValues"]),
            erase_components=tuple(erase["Component@Redfish.AllowableValues"]),
        )
        if BMC not in server.firmware:
            raise TwinError(f"{sid} does not report its {BMC} firmware")
        policy = updates["Oem"]["LyapunovSim"]
        images = {
            component: tuple(uri.rsplit("/", 1)[-1] for uri in uris)
            for component, uris in policy["Images"].items()
        }
        times = manager["Oem"]["LyapunovSim"]
        age = times["ClockMinute"] - times["DataAsOfMinute"]
        return server, jobs, policy["Baseline"], images, age

    def _job(self, sid: str, j: dict[str, Any]) -> Job:
        ours = j["Oem"]["LyapunovSim"]
        kind = "download" if j["JobState"] == "Downloading" else j["JobType"]
        total = self._stretch(kind)
        left = self._stretch(kind, 1 - j["PercentComplete"] / 100)
        return Job(
            id=j["Id"],
            server_id=sid,
            kind=j["JobType"],
            target=ours["Target"],
            state=j["JobState"],
            remaining=0 if j["JobState"] == "Completed" else left,
            total=total,
            params=ours["Parameters"],
            created_at=ours["CreatedAtMinute"],
            updated_at=ours["LastProgressAtMinute"],
            message=j["Message"],
        )


def _part_status(body: dict[str, Any]) -> str:
    status = body["Status"]
    if status["State"] == "Absent":
        return "absent"
    return {"OK": "ok", "Warning": "predictive", "Critical": "failed"}[status["Health"]]


def _drive(d: dict[str, Any]) -> Drive:
    return Drive(
        id=d["Id"],
        model=d["Model"],
        capacity_bytes=d["CapacityBytes"],
        media=d["MediaType"],
        protocol=d["Protocol"],
        status=_part_status(d),
        hot_plug=d["HotPluggable"],
        erased=d["Oem"]["LyapunovSim"]["Erased"],
    )


def _volume(v: dict[str, Any], by_path: dict[str, str]) -> Volume:
    ours = v["Oem"]["LyapunovSim"]
    return Volume(
        id=v["Id"],
        raid_type=v["RAIDType"] or "None",
        drive_ids=tuple(by_path[link["@odata.id"]] for link in v["Links"]["Drives"]),
        capacity_bytes=v["CapacityBytes"],
        unsynced=frozenset(ours["OutOfSyncDrives"]),
        failed=ours["Failed"],
        has_data=ours["HoldsData"],
        data_lost=ours["DataLost"],
        synthetic=ours["Synthetic"],
    )


def _with_heartbeat(server: Server, alive: bool) -> Server:
    """The node itself knows best whether it is up."""
    if alive:
        return server.but(power="On", power_timer=0, restart_pending=False, os="up")
    return server.but(os="hung") if server.power == "On" else server


def _assume(server: Server, alive: bool, minutes: int) -> Server:
    """Last known state of a server whose BMC does not answer, corrected by its heartbeat."""
    if server.ready != alive:
        server = _with_heartbeat(server, alive)
    return server.but(bmc="resetting", bmc_timer=minutes)
