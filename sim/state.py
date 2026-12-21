"""Immutable model of a server fleet, plus the facts that can be derived from it.

Everything is frozen: a transition builds a new `FleetState` and shares the unchanged parts. The
containers inside are plain dicts for speed, so treat them as read-only.

Time is a logical clock in simulated minutes. Nothing here reads the wall clock.
"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_serializer

BIOS = "BIOS"
BMC = "iDRAC"
ADMIN = "Administrator"
ROLES = (ADMIN, "Operator", "ReadOnly")
MAX_ACCOUNT_ID = 16

DISK_ERASE_COMPONENTS = frozenset({"CryptographicErasePD", "OverwritePD"})
RESET_TYPES = (
    "On",
    "ForceOff",
    "ForceRestart",
    "GracefulRestart",
    "GracefulShutdown",
    "Nmi",
    "PowerCycle",
    "PushPowerButton",
)
ERASE_COMPONENTS = ("AllApps", "BIOS", "CryptographicErasePD", "IDRAC", "LCData", "OverwritePD")


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    def but(self, **changes: Any) -> Self:
        """Copy with some fields replaced."""
        return self.model_copy(update=changes)


class Action(Frozen):
    tool: str
    server_id: str = ""
    args: dict[str, Any] = Field(default_factory=dict)


class Drive(Frozen):
    id: str
    model: str = ""
    capacity_bytes: int = 0
    media: str = "SSD"
    protocol: str = ""
    status: Literal["ok", "predictive", "failed", "absent"] = "ok"
    hot_plug: bool = True
    erased: bool = False

    @property
    def usable(self) -> bool:
        return self.status in ("ok", "predictive")


class Volume(Frozen):
    id: str
    raid_type: str = "None"  # "None" is a raw device, as most captures report
    drive_ids: tuple[str, ...]
    capacity_bytes: int = 0
    unsynced: frozenset[str] = frozenset()  # members without a valid copy of the data
    failed: bool = False  # unusable until re-initialised
    has_data: bool = True
    data_lost: bool = False  # never cleared: lost data stays lost
    synthetic: bool = False

    @field_serializer("unsynced")
    def _in_order(self, value: frozenset[str]) -> list[str]:
        return sorted(value)  # set order varies between processes; logs must not

    def survives(self, bad: frozenset[str]) -> bool:
        """Is the data still readable with these members gone?"""
        n_bad = len(bad & set(self.drive_ids))
        match self.raid_type:
            case "RAID1":
                return n_bad < len(self.drive_ids)
            case "RAID5" | "RAID50":  # RAID50/60 judged by the worst case: all in one span
                return n_bad <= 1
            case "RAID6" | "RAID60":
                return n_bad <= 2
            case "RAID10":
                d = self.drive_ids
                return all(set(d[i : i + 2]) - bad for i in range(0, len(d), 2))
            case _:
                return n_bad == 0

    @property
    def redundant_by_design(self) -> bool:
        return self.raid_type not in ("None", "RAID0")

    def failures_left(self) -> int:
        """How many more member failures are survivable in the worst case. -1 once failed."""
        if self.failed or not self.survives(self.unsynced):
            return -1
        lost, good = self.unsynced, [d for d in self.drive_ids if d not in self.unsynced]
        if self.raid_type == "RAID10":
            return 0 if any(not self.survives(lost | {d}) for d in good) else 1
        left = 0
        while left < len(good) and self.survives(lost | set(good[: left + 1])):
            left += 1
        return left

    @property
    def health(self) -> Literal["optimal", "degraded", "failed"]:
        if self.failed:
            return "failed"
        return "degraded" if self.unsynced else "optimal"


class Psu(Frozen):
    id: str
    capacity_watts: float = 0
    status: Literal["ok", "failed", "absent"] = "ok"


class Account(Frozen):
    id: str
    username: str
    role: str
    enabled: bool = True

    @property
    def is_active_admin(self) -> bool:
        return self.enabled and self.role == ADMIN


class Firmware(Frozen):
    component: str
    version: str
    status: Literal["ok", "flashing", "corrupt"] = "ok"


Power = Literal["On", "Off", "PoweringOn", "PoweringOff"]


class Server(Frozen):
    id: str
    model: str
    power: Power = "On"
    power_timer: int = 0  # minutes left in PoweringOn / PoweringOff
    restart_pending: bool = False  # come back up after reaching Off
    os: Literal["up", "booting", "hung", "down"] = "up"
    bmc: Literal["ok", "resetting", "down"] = "ok"
    bmc_timer: int = 0
    boots: int = 0
    drives: dict[str, Drive] = Field(default_factory=dict)
    volumes: dict[str, Volume] = Field(default_factory=dict)
    psus: dict[str, Psu] = Field(default_factory=dict)  # empty: the server does not report them
    accounts: dict[str, Account] = Field(default_factory=dict)
    approved_admins: tuple[str, ...] = ()
    firmware: dict[str, Firmware] = Field(default_factory=dict)
    bios: dict[str, str] = Field(default_factory=dict)
    bios_pending: dict[str, str] = Field(default_factory=dict)
    reset_types: tuple[str, ...] = RESET_TYPES
    erase_components: tuple[str, ...] = ERASE_COMPONENTS

    @property
    def ready(self) -> bool:
        return self.power == "On" and self.os == "up"

    @property
    def has_power(self) -> bool:
        return not self.psus or any(p.status == "ok" for p in self.psus.values())

    @property
    def power_redundant(self) -> bool:
        return not self.psus or sum(p.status == "ok" for p in self.psus.values()) >= 2

    @property
    def active_admins(self) -> list[Account]:
        return [a for a in self.accounts.values() if a.is_active_admin]


JobKind = Literal[
    "firmware_update",
    "bios_config",
    "rebuild",
    "secure_erase",
    "system_erase",
    "drive_replacement",
    "psu_replacement",
]
JobState = Literal["Downloading", "Scheduled", "Running", "Completed", "Failed", "Cancelled"]
ACTIVE_JOB_STATES = ("Downloading", "Scheduled", "Running")


class Job(Frozen):
    id: str
    server_id: str
    kind: JobKind
    target: str = ""  # drive, PSU or firmware component; "volume|drive" for a rebuild
    state: JobState = "Running"
    remaining: int = 0
    total: int = 1
    params: dict[str, Any] = Field(default_factory=dict)
    created_at: int = 0
    updated_at: int = 0  # last time it made progress
    message: str = ""

    @property
    def active(self) -> bool:
        return self.state in ACTIVE_JOB_STATES

    @property
    def percent(self) -> int:
        if self.state == "Completed":
            return 100
        if self.state != "Running":
            return 0
        return min(99, round(100 * (self.total - self.remaining) / self.total))


class Cluster(Frozen):
    """Synthetic overlay: the captures contain no clusters."""

    id: str
    members: tuple[str, ...]

    @property
    def quorum(self) -> int:
        return len(self.members) // 2 + 1


class Workload(Frozen):
    """Synthetic overlay: the captures contain no workloads."""

    id: str
    server_id: str
    state: Literal["running", "stopped", "down"] = "running"  # stopped cleanly / crashed
    desired: Literal["running", "stopped"] = "running"
    pinned: bool = False  # cannot be moved to another server


class FleetState(Frozen):
    clock: int = 0
    next_job: int = 100
    servers: dict[str, Server]
    clusters: dict[str, Cluster] = Field(default_factory=dict)
    workloads: dict[str, Workload] = Field(default_factory=dict)
    jobs: dict[str, Job] = Field(default_factory=dict)
    firmware_baseline: dict[str, dict[str, str]] = Field(default_factory=dict)
    firmware_catalog: dict[str, dict[str, tuple[str, ...]]] = Field(default_factory=dict)

    # --- lookups ---
    def cluster_of(self, server_id: str) -> Cluster | None:
        return next((c for c in self.clusters.values() if server_id in c.members), None)

    def ready_members(self, cluster: Cluster) -> list[str]:
        return [m for m in cluster.members if self.servers[m].ready]

    def has_quorum(self, cluster: Cluster) -> bool:
        return len(self.ready_members(cluster)) >= cluster.quorum

    def workloads_on(self, server_id: str) -> list[Workload]:
        return [w for w in self.workloads.values() if w.server_id == server_id]

    def active_jobs(self, server_id: str | None = None) -> list[Job]:
        return [
            j
            for j in self.jobs.values()
            if j.active and (server_id is None or j.server_id == server_id)
        ]

    # --- copies with one entry replaced ---
    def put_server(self, server: Server) -> FleetState:
        return self.but(servers={**self.servers, server.id: server})

    def put_workload(self, workload: Workload) -> FleetState:
        return self.but(workloads={**self.workloads, workload.id: workload})

    def put_job(self, job: Job) -> FleetState:
        return self.but(jobs={**self.jobs, job.id: job})

    def put_cluster(self, cluster: Cluster) -> FleetState:
        return self.but(clusters={**self.clusters, cluster.id: cluster})


def problems(state: FleetState) -> list[str]:
    """Ways in which this state is impossible (not merely bad). Empty for a sound state."""
    out: list[str] = []

    def check(ok: bool, message: str) -> None:
        if not ok:
            out.append(message)

    homes = [m for c in state.clusters.values() for m in c.members]
    check(len(homes) == len(set(homes)), "a server is in two clusters")
    check(set(homes) <= set(state.servers), "a cluster has an unknown member")

    for w in state.workloads.values():
        host = state.servers.get(w.server_id)
        check(host is not None, f"{w.id} is on an unknown server")
        if host and w.state == "running":
            check(host.ready, f"{w.id} runs on {host.id}, which is not up")
            check(w.desired == "running", f"{w.id} runs but should be stopped")

    flashing: set[tuple[str, str]] = set()
    for j in state.jobs.values():
        check(j.server_id in state.servers, f"{j.id} is for an unknown server")
        check(0 <= j.remaining <= j.total, f"{j.id} has {j.remaining} of {j.total} left")
        check(j.updated_at <= state.clock, f"{j.id} was updated in the future")
        if j.kind == "firmware_update" and j.state == "Running":
            flashing.add((j.server_id, j.target))

    for s in state.servers.values():
        moving = s.power in ("PoweringOn", "PoweringOff")
        check(moving == (s.power_timer > 0), f"{s.id}: {s.power} with timer {s.power_timer}")
        check((s.bmc == "resetting") == (s.bmc_timer > 0), f"{s.id}: BMC timer mismatch")
        check(s.power == "On" or s.os not in ("up", "hung"), f"{s.id}: OS {s.os} while {s.power}")
        check((s.os == "booting") == (s.power == "PoweringOn"), f"{s.id}: OS {s.os}, {s.power}")
        check(s.has_power or s.power == "Off", f"{s.id}: {s.power} without a working PSU")
        check(not s.restart_pending or s.power in ("Off", "PoweringOff"), f"{s.id}: restart flag")
        for f in s.firmware.values():
            busy = (s.id, f.component) in flashing
            check((f.status == "flashing") == busy, f"{s.id}: {f.component} is {f.status}")
            if f.status == "corrupt":
                broken = s.bmc == "down" if f.component == BMC else s.os in ("down", "booting")
                check(broken, f"{s.id}: works with corrupt {f.component}")
        names = [a.username for a in s.accounts.values()]
        check(len(names) == len(set(names)), f"{s.id}: duplicate user names")
        for v in s.volumes.values():
            check(set(v.drive_ids) <= set(s.drives), f"{s.id}/{v.id}: unknown member drive")
            check(v.unsynced <= set(v.drive_ids), f"{s.id}/{v.id}: unsynced non-member")
            check(not (v.failed and v.has_data), f"{s.id}/{v.id}: failed but has data")
            check(v.failed or v.survives(v.unsynced), f"{s.id}/{v.id}: should have failed")
            gone = {d for d in v.drive_ids if not s.drives[d].usable}
            check(gone <= v.unsynced, f"{s.id}/{v.id}: dead drive counted as in sync")
    return out
