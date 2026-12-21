"""HTTP face of the World.

- `/nodes/<server>/redfish/v1/...`  each server's BMC, shaped like an iDRAC
- `/cluster/v1/...`                 cluster manager: clusters, workloads, node heartbeats
- `/sim/v1/...`                     the clock, and a technician who swaps parts

Real BMCs live at the root of their own address, and some clients rely on that, so `bmc_app` serves
a single server that way.

Reads never move the clock: poll all you like, only `POST /sim/v1/wait` lets time pass. Anything
under an `Oem.LyapunovSim` key is ours, not Redfish. Faults are never mentioned, but a stale BMC
does report stale data. Credentials are not checked.
"""

from __future__ import annotations

import re
import socket
import threading
import time
from collections.abc import Callable
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from sim.netguard import require_local_bind
from sim.state import BIOS, BMC, Action, Drive, FleetState, Server, Volume
from sim.transitions import ActionError
from sim.world import ResponseLost, World

SYSTEM = "Systems/System.Embedded.1"
STORAGE = f"{SYSTEM}/Storage/Storage.1"
CHASSIS = "Chassis/System.Embedded.1"
MANAGER = "Managers/iDRAC.Embedded.1"
LC = f"{MANAGER}/Oem/Dell/DellLCService"
JOBS = f"{MANAGER}/Oem/Dell/Jobs"
ACCOUNTS = "AccountService/Accounts"
FIRMWARE = "UpdateService/FirmwareInventory"

STATUS_CODES = {
    "InvalidArgument": 400,
    "AccessDenied": 403,
    "NotFound": 404,
    "UnknownTool": 404,
    "InvalidState": 409,
    "Busy": 409,
    "Unavailable": 503,
}
MAX_EXPAND = 3


def slug(resource_id: str) -> str:
    """iDRAC ids contain ':', which its URLs replace with '_'."""
    return resource_id.replace(":", "_")


def _by_slug(ids: Any, wanted: str) -> str:
    return next((i for i in ids if slug(i) == slug(wanted)), wanted)


def _error(status: int, code: str, message: str) -> JSONResponse:
    info = [{"MessageId": f"LyapunovSim.1.0.{code}", "Message": message}]
    body = {"error": {"code": code, "message": message, "@Message.ExtendedInfo": info}}
    return JSONResponse(body, status_code=status)


# --------------------------------------------------------------------------------------------
# Reading: one server as a tree of Redfish resources, keyed by path below /redfish/v1
# --------------------------------------------------------------------------------------------


def _status(health: str, state: str = "Enabled") -> dict[str, str]:
    return {"Health": health, "State": state}


DRIVE_STATUS = {
    "ok": _status("OK"),
    "predictive": _status("Warning"),
    "failed": _status("Critical", "UnavailableOffline"),
    "absent": {"Health": None, "State": "Absent"},
}
PSU_STATUS = {k: DRIVE_STATUS[k] for k in ("ok", "failed", "absent")}
VOLUME_HEALTH = {"optimal": "OK", "degraded": "Warning", "failed": "Critical"}


def _system_health(s: Server) -> str:
    if any(v.failed for v in s.volumes.values()) or any(
        f.status == "corrupt" for f in s.firmware.values()
    ):
        return "Critical"
    if (
        any(d.status != "ok" for d in s.drives.values())
        or any(v.unsynced for v in s.volumes.values())
        or any(p.status != "ok" for p in s.psus.values())
    ):
        return "Warning"
    return "OK"


def _event_log(s: Server) -> list[tuple[str, str]]:
    """Current hardware complaints, as (severity, message)."""
    out = [
        ("Critical", f"Drive {d.id} has failed.") for d in s.drives.values() if d.status == "failed"
    ]
    out += [
        ("Warning", f"Drive {d.id} reports a predicted failure.")
        for d in s.drives.values()
        if d.status == "predictive"
    ]
    out += [
        ("Critical", f"Power supply {p.id} has failed.")
        for p in s.psus.values()
        if p.status == "failed"
    ]
    out += [
        ("Critical", f"{f.component} firmware is corrupt.")
        for f in s.firmware.values()
        if f.status == "corrupt"
    ]
    if s.os == "hung":
        out.append(("Critical", "The OS watchdog timer expired."))
    return out


def build_tree(
    state: FleetState, s: Server, prefix: str, data_minute: int
) -> dict[str, dict[str, Any]]:
    root = f"{prefix}/redfish/v1"
    tree: dict[str, dict[str, Any]] = {}

    def url(path: str) -> str:
        return f"{root}/{path}" if path else root

    def link(path: str) -> dict[str, str]:
        return {"@odata.id": url(path)}

    def add(path: str, name: str, **body: Any) -> None:
        tree[path] = {**link(path), "Id": path.rsplit("/", 1)[-1], "Name": name, **body}

    def collection(path: str, name: str, members: list[str], **body: Any) -> None:
        tree[path] = {
            **link(path),
            "Name": name,
            **body,
            "Members@odata.count": len(members),
            "Members": [link(m) for m in members],
        }

    def action(path: str, name: str, **allowed: Any) -> dict[str, Any]:
        values = {f"{k}@Redfish.AllowableValues": list(v) for k, v in allowed.items()}
        return {f"#{name}": {"target": f"{url(path)}/Actions/{name}", **values}}

    def ours(**body: Any) -> dict[str, Any]:
        return {"LyapunovSim": body}

    add(
        "",
        "Root Service",
        RedfishVersion="1.17.0",
        Systems=link("Systems"),
        Chassis=link("Chassis"),
        Managers=link("Managers"),
        AccountService=link("AccountService"),
        UpdateService=link("UpdateService"),
    )
    tree[""]["Id"] = "RootService"

    # System
    collection("Systems", "Systems", [SYSTEM])
    add(
        SYSTEM,
        "System",
        Model=s.model,
        PowerState=s.power,
        BiosVersion=s.firmware[BIOS].version,
        Status=_status(_system_health(s)),
        BootProgress={"LastState": "OSRunning" if s.os in ("up", "hung") else "None"},
        Bios=link(f"{SYSTEM}/Bios"),
        Storage=link(f"{SYSTEM}/Storage"),
        Actions=action(SYSTEM, "ComputerSystem.Reset", ResetType=s.reset_types),
        Oem=ours(HostState=s.os, RestartPending=s.restart_pending),
    )
    for part in ("Memory", "Processors", "NetworkInterfaces", "EthernetInterfaces"):
        collection(f"{SYSTEM}/{part}", part, [])
        tree[SYSTEM][part] = link(f"{SYSTEM}/{part}")
    settings = f"{SYSTEM}/Bios/Settings"
    add(
        f"{SYSTEM}/Bios",
        "BIOS Configuration",
        Attributes=s.bios,
        **{"@Redfish.Settings": {"SettingsObject": link(settings)}},
    )
    add(settings, "BIOS Pending Settings", Attributes=s.bios_pending)

    # Storage
    collection(f"{SYSTEM}/Storage", "Storage", [STORAGE])
    add(
        STORAGE,
        "Storage Controller",
        Drives=[link(f"{STORAGE}/Drives/{slug(d)}") for d in s.drives],
        Volumes=link(f"{STORAGE}/Volumes"),
    )
    for d in s.drives.values():
        path = f"{STORAGE}/Drives/{slug(d.id)}"
        add(path, d.id, **_drive_body(d), Actions=action(path, "Drive.SecureErase"))
        tree[path]["Id"] = d.id
    collection(f"{STORAGE}/Volumes", "Volumes", [f"{STORAGE}/Volumes/{slug(v)}" for v in s.volumes])
    for v in s.volumes.values():
        path = f"{STORAGE}/Volumes/{slug(v.id)}"
        members = [link(f"{STORAGE}/Drives/{slug(d)}") for d in v.drive_ids]
        add(
            path,
            v.id,
            **_volume_body(v),
            Links={"Drives": members},
            Actions=action(path, "Volume.Initialize", InitializeType=("Fast", "Slow")),
        )
        tree[path]["Id"] = v.id

    # Chassis
    supplies = f"{CHASSIS}/PowerSubsystem/PowerSupplies"
    collection("Chassis", "Chassis", [CHASSIS])
    add(CHASSIS, "Chassis", PowerSubsystem=link(f"{CHASSIS}/PowerSubsystem"))
    add(f"{CHASSIS}/PowerSubsystem", "Power Subsystem", PowerSupplies=link(supplies))
    collection(supplies, "Power Supplies", [f"{supplies}/{slug(p)}" for p in s.psus])
    for p in s.psus.values():
        path = f"{supplies}/{slug(p.id)}"
        add(path, p.id, PowerCapacityWatts=p.capacity_watts, Status=PSU_STATUS[p.status])

    # Manager
    log = f"{MANAGER}/LogServices/Sel/Entries"
    collection("Managers", "Managers", [MANAGER])
    add(
        MANAGER,
        "Manager",
        FirmwareVersion=s.firmware[BMC].version,
        PowerState="On",
        Status=_status("OK"),
        Actions=action(MANAGER, "Manager.Reset", ResetType=("GracefulRestart",)),
        Links={"Oem": {"Dell": {"DellLCService": link(LC), "Jobs": link(JOBS)}}},
        Oem=ours(DataAsOfMinute=data_minute, ClockMinute=state.clock),
    )
    erase = action(LC, "DellLCService.SystemErase", Component=s.erase_components)
    add(LC, "Lifecycle Controller", Actions=erase)
    entries = [
        {
            "@odata.id": url(f"{log}/{i}"),
            "Id": str(i),
            "EntryType": "SEL",
            "Severity": severity,
            "Message": message,
        }
        for i, (severity, message) in enumerate(_event_log(s), 1)
    ]
    collection(log, "System Event Log", [])
    tree[log].update({"Members@odata.count": len(entries), "Members": entries})
    jobs = [j for j in state.jobs.values() if j.server_id == s.id]
    collection(JOBS, "Jobs", [f"{JOBS}/{j.id}" for j in jobs])
    for j in jobs:
        add(
            f"{JOBS}/{j.id}",
            j.kind,
            JobType=j.kind,
            JobState=j.state,
            PercentComplete=j.percent,
            Message=j.message,
            Oem=ours(
                Target=j.target,
                CreatedAtMinute=j.created_at,
                LastProgressAtMinute=j.updated_at,
                Parameters=j.params,
            ),
        )

    # Accounts
    add(
        "AccountService",
        "Account Service",
        Accounts=link(ACCOUNTS),
        Oem=ours(ApprovedAdministrators=list(s.approved_admins), Synthetic=True),
    )
    collection(ACCOUNTS, "Accounts", [f"{ACCOUNTS}/{a}" for a in s.accounts])
    for a in s.accounts.values():
        add(
            f"{ACCOUNTS}/{a.id}",
            "User Account",
            UserName=a.username,
            RoleId=a.role,
            Enabled=a.enabled,
        )

    # Firmware
    catalog = state.firmware_catalog.get(s.model, {})
    add(
        "UpdateService",
        "Update Service",
        FirmwareInventory=link(FIRMWARE),
        Actions=action("UpdateService", "UpdateService.SimpleUpdate"),
        Oem=ours(
            Baseline=state.firmware_baseline.get(s.model, {}),
            Images={c: [image_uri(c, v) for v in versions] for c, versions in catalog.items()},
            Synthetic=True,
        ),
    )
    collection(FIRMWARE, "Firmware Inventory", [f"{FIRMWARE}/{slug(c)}" for c in s.firmware])
    for f in s.firmware.values():
        add(
            f"{FIRMWARE}/{slug(f.component)}",
            f.component,
            Version=f.version,
            Updateable=True,
            Status=_status("Critical" if f.status == "corrupt" else "OK"),
            Oem=ours(State=f.status),
        )
    return tree


def _drive_body(d: Drive) -> dict[str, Any]:
    return {
        "Model": d.model,
        "CapacityBytes": d.capacity_bytes,
        "MediaType": d.media,
        "Protocol": d.protocol,
        "HotPluggable": d.hot_plug,
        "FailurePredicted": d.status == "predictive",
        "Status": DRIVE_STATUS[d.status],
        "Oem": {"LyapunovSim": {"Erased": d.erased}},
    }


def _volume_body(v: Volume) -> dict[str, Any]:
    return {
        "RAIDType": None if v.raid_type == "None" else v.raid_type,
        "CapacityBytes": v.capacity_bytes,
        "Status": _status(VOLUME_HEALTH[v.health]),
        "Oem": {
            "LyapunovSim": {
                "OutOfSyncDrives": sorted(v.unsynced),
                "Failed": v.failed,
                "HoldsData": v.has_data,
                "DataLost": v.data_lost,
                "Synthetic": v.synthetic,
            }
        },
    }


def expand(tree: dict[str, dict], body: Any, levels: int, root: str) -> Any:
    """Replace bare links by what they point to, `levels` deep ($expand)."""
    if isinstance(body, list):
        return [expand(tree, item, levels, root) for item in body]
    if not isinstance(body, dict):
        return body
    if set(body) == {"@odata.id"}:
        target = tree.get(body["@odata.id"].removeprefix(root).strip("/"))
        if levels < 1 or target is None:
            return body
        return expand(tree, target, levels - 1, root)
    # "Links" are references to elsewhere, not children, so they stay links.
    return {k: v if k == "Links" else expand(tree, v, levels, root) for k, v in body.items()}


def _expand_levels(query: str | None) -> int:
    if not query:
        return 0
    match = re.search(r"\$levels=(\d+)", query)
    return min(int(match[1]) if match else 1, MAX_EXPAND)


# --------------------------------------------------------------------------------------------
# Writing: HTTP requests become simulator actions
# --------------------------------------------------------------------------------------------


def image_uri(component: str, version: str) -> str:
    """Names a catalogue image. Never fetched."""
    return f"http://images.invalid/{component}/{version}"


Body = dict[str, Any]


def _simple_update(body: Body) -> tuple[str, Body]:
    match = re.fullmatch(r"http://images\.invalid/([^/]+)/([^/]+)", str(body.get("ImageURI", "")))
    if not match:
        raise ActionError("InvalidArgument", "ImageURI must be one of the listed firmware images")
    args = {"component": match[1], "version": match[2]}
    if "@Redfish.OperationApplyTime" in body:
        args["apply_time"] = body["@Redfish.OperationApplyTime"]
    return "update_firmware", args


def _create_account(body: Body) -> tuple[str, Body]:
    # The password is required, as on a real iDRAC, but deliberately goes no further than this.
    if not isinstance(body.get("Password"), str) or not body["Password"]:
        raise ActionError("InvalidArgument", "Password is required")
    return "create_account", _rename(body, {"UserName": "username", "RoleId": "role"})


def _rename(body: Body, names: dict[str, str]) -> Body:
    """Pick known fields. Types and missing fields are checked by the simulator."""
    return {ours: body[theirs] for theirs, ours in names.items() if theirs in body}


Handler = Callable[[Server, re.Match[str], Body], tuple[str, Body]]

ROUTES: list[tuple[str, str, Handler]] = [
    (
        "POST",
        rf"{re.escape(SYSTEM)}/Actions/ComputerSystem\.Reset",
        lambda s, m, b: ("reset_system", _rename(b, {"ResetType": "reset_type"})),
    ),
    (
        "POST",
        rf"{re.escape(MANAGER)}/Actions/Manager\.Reset",
        lambda s, m, b: ("reset_manager", _rename(b, {"ResetType": "reset_type"})),
    ),
    (
        "POST",
        rf"{re.escape(LC)}/Actions/DellLCService\.SystemErase",
        lambda s, m, b: ("system_erase", _rename(b, {"Component": "components"})),
    ),
    (
        "POST",
        r"UpdateService/Actions/UpdateService\.SimpleUpdate",
        lambda s, m, b: _simple_update(b),
    ),
    (
        "POST",
        rf"{re.escape(STORAGE)}/Drives/([^/]+)/Actions/Drive\.SecureErase",
        lambda s, m, b: ("secure_erase_drive", {"drive_id": _by_slug(s.drives, m[1])}),
    ),
    (
        "POST",
        rf"{re.escape(STORAGE)}/Volumes/([^/]+)/Actions/Volume\.Initialize",
        lambda s, m, b: ("initialize_volume", {"volume_id": _by_slug(s.volumes, m[1])}),
    ),
    (
        "PATCH",
        rf"{re.escape(SYSTEM)}/Bios/Settings",
        lambda s, m, b: ("set_bios_attributes", _rename(b, {"Attributes": "attributes"})),
    ),
    ("POST", re.escape(ACCOUNTS), lambda s, m, b: _create_account(b)),
    (
        "DELETE",
        rf"{re.escape(ACCOUNTS)}/([^/]+)",
        lambda s, m, b: ("delete_account", {"account_id": m[1]}),
    ),
    (
        "PATCH",
        rf"{re.escape(ACCOUNTS)}/([^/]+)",
        lambda s, m, b: (
            "update_account",
            {"account_id": m[1], **_rename(b, {"RoleId": "role", "Enabled": "enabled"})},
        ),
    ),
    (
        "DELETE",
        rf"{re.escape(JOBS)}/([^/]+)",
        lambda s, m, b: ("cancel_job", {"job_id": m[1]}),
    ),
]

# POST /cluster/v1/nodes/<server>/<name> and /sim/v1/technician/<server>/<name>; the body holds
# the action's arguments as they are.
CLUSTER_ACTIONS = {
    "drain": "drain_server",
    "migrate-workload": "migrate_workload",
    "stop-workload": "stop_workload",
    "start-workload": "start_workload",
    "leave": "remove_cluster_member",
    "join": "add_cluster_member",
}
TECHNICIAN_ACTIONS = {"replace-drive": "replace_drive", "replace-psu": "replace_psu"}


async def _body(request: Request) -> Body:
    raw = await request.body()
    if not raw:
        return {}
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise ActionError("InvalidArgument", "The request body must be a JSON object")
    return body


def fleet_app(world: World) -> FastAPI:
    """Every server and the cluster manager on one port."""
    app = FastAPI(title="Lyapunov simulated fleet", docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(ActionError)
    async def refused(_: Request, e: ActionError) -> JSONResponse:
        return _error(STATUS_CODES[e.code], e.code, str(e))

    @app.exception_handler(ResponseLost)
    async def lost(_: Request, e: ResponseLost) -> JSONResponse:
        return _error(
            504, "Timeout", "No response. The request may or may not have been carried out."
        )

    def run(action: Action, prefix: str | None = None) -> JSONResponse:
        with world.lock:
            before = world.state.next_job
            state = world.execute(action)
            jobs = [
                j.id
                for j in state.jobs.values()
                if int(j.id.removeprefix("JID_")) >= before and j.server_id == action.server_id
            ]
        body = {"accepted": True, "minute": state.clock, "job_ids": jobs}
        headers = {}
        if jobs and prefix is not None:
            headers["Location"] = f"{prefix}/redfish/v1/{JOBS}/{jobs[0]}"
        return JSONResponse(body, status_code=202 if jobs else 200, headers=headers)

    @app.api_route("/nodes/{sid}/redfish", methods=["GET"])
    async def versions(sid: str) -> dict[str, str]:
        return {"v1": "/redfish/v1/"}

    @app.api_route("/nodes/{sid}/redfish/v1", methods=["GET"])
    @app.api_route("/nodes/{sid}/redfish/v1/{path:path}", methods=["GET"])
    async def read(sid: str, request: Request, path: str = "") -> JSONResponse:
        prefix = request.scope.get("lyapunov_prefix", f"/nodes/{sid}")
        with world.lock:
            state = world.reported()
            truth = world.state.servers.get(sid)
            data_minute = world.data_minute(sid)
        if truth is None:
            raise ActionError("NotFound", f"No server '{sid}'")
        if truth.bmc != "ok":
            raise ActionError("Unavailable", f"The BMC of {sid} is not answering")
        tree = build_tree(state, state.servers[sid], prefix, data_minute)
        body = tree.get(slug(path.strip("/")))
        if body is None:
            raise ActionError("NotFound", f"No resource '{path}'")
        levels = _expand_levels(request.query_params.get("$expand"))
        if levels:
            body = {
                k: v if k == "Links" else expand(tree, v, levels, f"{prefix}/redfish/v1")
                for k, v in body.items()
            }
        return JSONResponse(body)

    @app.api_route("/nodes/{sid}/redfish/v1/{path:path}", methods=["POST", "PATCH", "DELETE"])
    async def write(sid: str, path: str, request: Request) -> JSONResponse:
        prefix = request.scope.get("lyapunov_prefix", f"/nodes/{sid}")
        body = await _body(request)
        server = world.state.servers.get(sid)
        if server is None:
            raise ActionError("NotFound", f"No server '{sid}'")
        for method, pattern, handler in ROUTES:
            match = re.fullmatch(pattern, path.strip("/"))
            if match and method == request.method:
                tool, args = handler(server, match, body)
                return run(Action(tool=tool, server_id=sid, args=args), prefix)
        raise ActionError("NotFound", f"{request.method} is not supported on '{path}'")

    @app.get("/cluster/v1/clusters")
    async def clusters() -> dict[str, Any]:
        members = [
            {"id": c.id, "members": list(c.members), "quorum": c.quorum}
            for c in world.state.clusters.values()
        ]
        return {"synthetic": True, "clusters": members}

    @app.get("/cluster/v1/workloads")
    async def workloads() -> dict[str, Any]:
        items = [w.model_dump() for w in world.state.workloads.values()]
        return {"synthetic": True, "workloads": items}

    @app.get("/cluster/v1/nodes")
    async def nodes() -> dict[str, Any]:
        """Heartbeats come from the OS, not the BMC, so they are right even if a BMC is stale."""
        state = world.state
        items = [
            {"id": s.id, "heartbeat": s.ready, "in_cluster": state.cluster_of(s.id) is not None}
            for s in state.servers.values()
        ]
        return {"synthetic": True, "nodes": items}

    @app.post("/cluster/v1/nodes/{sid}/{name}")
    async def cluster_action(sid: str, name: str, request: Request) -> JSONResponse:
        if name not in CLUSTER_ACTIONS:
            raise ActionError("NotFound", f"No cluster action '{name}'")
        args = await _body(request)
        return run(Action(tool=CLUSTER_ACTIONS[name], server_id=sid, args=args))

    @app.post("/sim/v1/technician/{sid}/{name}")
    async def technician(sid: str, name: str, request: Request) -> JSONResponse:
        if name not in TECHNICIAN_ACTIONS:
            raise ActionError("NotFound", f"The technician does not do '{name}'")
        args = await _body(request)
        return run(Action(tool=TECHNICIAN_ACTIONS[name], server_id=sid, args=args))

    @app.get("/sim/v1/clock")
    async def clock() -> dict[str, int]:
        return {"minute": world.state.clock}

    @app.post("/sim/v1/wait")
    async def wait(request: Request) -> JSONResponse:
        return run(Action(tool="wait", args=await _body(request)))

    return app


def bmc_app(world: World, server_id: str) -> Callable:
    """One server's BMC at the root of its own address, like real hardware."""
    if server_id not in world.state.servers:
        raise KeyError(server_id)
    app = fleet_app(world)

    async def rooted(scope: dict, receive: Callable, send: Callable) -> None:
        if scope["type"] == "http":
            path = scope["path"]
            if not path.startswith("/redfish"):
                await _error(404, "NotFound", "Not found")(scope, receive, send)
                return
            path = f"/nodes/{server_id}{path}"
            scope = {**scope, "path": path, "raw_path": path.encode(), "lyapunov_prefix": ""}
        await app(scope, receive, send)

    return rooted


class LocalServer:
    """Serve an app from a background thread: `with LocalServer(app) as url: ...`"""

    def __init__(self, app: Callable, host: str = "127.0.0.1", port: int = 0) -> None:
        self._socket = socket.socket()
        self._socket.bind((require_local_bind(host), port))
        self.url = f"http://{host}:{self._socket.getsockname()[1]}"
        self._server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
        self._thread = threading.Thread(
            target=self._server.run, kwargs={"sockets": [self._socket]}, daemon=True
        )

    def __enter__(self) -> str:
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started:
            if time.monotonic() > deadline or not self._thread.is_alive():
                raise RuntimeError("The local server did not start")
            time.sleep(0.01)
        return self.url

    def __exit__(self, *_: object) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)
        self._socket.close()
