"""How the fleet changes. Pure functions: no I/O, no randomness, no wall clock.

`apply` starts an action, `tick` lets one simulated minute pass, and `step` runs an action until
the fleet settles and returns every state on the way. Work is asynchronous, so a reboot on one
server and a flash on another overlap exactly as long as they would in the world.

Anything that may differ between the real fleet and a prediction of it (durations, faults) comes
in through `Effects`. The default effects are the nominal ones.

Modelling choices that real controllers may not share:
- Erasing a drive that belongs to a volume is accepted, and counts as losing that member.
- Resetting the BMC while it is flashing anything corrupts that firmware.
- Drive and PSU swaps are done by a simulated technician, who does what they are told.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from sim.state import (
    ADMIN,
    BIOS,
    BMC,
    DISK_ERASE_COMPONENTS,
    MAX_ACCOUNT_ID,
    ROLES,
    Account,
    Action,
    FleetState,
    Frozen,
    Job,
    JobKind,
    Server,
    Workload,
)

# Nominal durations in minutes.
DURATIONS = {
    "shutdown": 1,
    "boot": 3,
    "bmc_reset": 2,
    "download": 1,
    "firmware_update": 4,
    "bios_config": 1,
    "rebuild": 10,
    "secure_erase": 3,
    "system_erase": 4,
    "drive_replacement": 2,
    "psu_replacement": 2,
}
MAX_WAIT = 240
HORIZON = 500


class ActionError(Exception):
    """The fleet refused the action, and nothing changed."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class SimulationError(Exception):
    """The simulator could not finish. Callers must fail closed."""


class Event(Frozen):
    """Something that happens to a server without anyone asking for it."""

    kind: Literal["drive_failed", "psu_failed", "os_hung", "power_lost", "account_disabled"]
    server_id: str
    target: str = ""


class Effects:
    """Nominal behaviour. `sim.faults` overrides these for the World."""

    def duration(self, state: FleetState, kind: str, server_id: str) -> int:
        return DURATIONS[kind]

    def stalled(self, state: FleetState, job: Job) -> bool:
        return False

    def flash_result(self, state: FleetState, job: Job) -> Literal["ok", "failed", "corrupt"]:
        return "ok"

    def boots(self, state: FleetState, server: Server) -> bool:
        return True

    def events(self, state: FleetState) -> Iterable[Event]:
        return ()


NOMINAL = Effects()


# --------------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------------


def _new_job(
    state: FleetState,
    fx: Effects,
    kind: JobKind,
    server_id: str,
    target: str = "",
    job_state: Literal["Downloading", "Scheduled", "Running"] = "Running",
    **params: Any,
) -> FleetState:
    total = fx.duration(state, "download" if job_state == "Downloading" else kind, server_id)
    job = Job(
        id=f"JID_{state.next_job}",
        server_id=server_id,
        kind=kind,
        target=target,
        state=job_state,
        remaining=total,
        total=total,
        params=params,
        created_at=state.clock,
        updated_at=state.clock,
    )
    return state.but(next_job=state.next_job + 1).put_job(job)


def _end_job(state: FleetState, job: Job, result: str, message: str = "") -> FleetState:
    done = {"remaining": 0} if result == "Completed" else {}
    return state.put_job(job.but(state=result, updated_at=state.clock, message=message, **done))


def _set_firmware(state: FleetState, server_id: str, component: str, **changes: Any) -> FleetState:
    server = state.servers[server_id]
    fw = server.firmware[component].but(**changes)
    server = server.but(firmware={**server.firmware, component: fw})
    if fw.status == "corrupt" and component == BMC:
        server = server.but(bmc="down", bmc_timer=0)
    return state.put_server(server)


def _host_firmware_is(server: Server, status: str) -> bool:
    return any(f.status == status for c, f in server.firmware.items() if c != BMC)


def _bmc_corrupt(server: Server) -> bool:
    return BMC in server.firmware and server.firmware[BMC].status == "corrupt"


def _interrupt_flashes(state: FleetState, server_id: str, *, bmc_too: bool) -> FleetState:
    for job in state.active_jobs(server_id):
        if job.kind != "firmware_update" or job.state != "Running":
            continue
        if job.target == BMC and not bmc_too:
            continue
        state = _end_job(state, job, "Failed", "Interrupted while flashing")
        state = _set_firmware(state, server_id, job.target, status="corrupt")
    return state


def _hard_off(state: FleetState, server_id: str, *, restart: bool = False) -> FleetState:
    state = _interrupt_flashes(state, server_id, bmc_too=False)
    server = state.servers[server_id]
    return state.put_server(
        server.but(power="Off", power_timer=0, os="down", restart_pending=restart)
    )


def _graceful_off(state: FleetState, server_id: str, fx: Effects, *, restart: bool) -> FleetState:
    for w in state.workloads_on(server_id):
        if w.state == "running":
            state = state.put_workload(w.but(state="stopped"))
    server = state.servers[server_id].but(
        power="PoweringOff",
        power_timer=fx.duration(state, "shutdown", server_id),
        os="down",
        restart_pending=restart,
    )
    return state.put_server(server)


def _start_boot(state: FleetState, server_id: str, fx: Effects) -> FleetState:
    server = state.servers[server_id].but(
        power="PoweringOn",
        power_timer=fx.duration(state, "boot", server_id),
        os="booting",
        restart_pending=False,
    )
    state = state.put_server(server)
    for job in state.active_jobs(server_id):
        waiting = job.kind == "firmware_update" and job.state == "Scheduled"
        if waiting and not fx.stalled(state, job):
            state = _start_flash(state, job, fx)
    return state


def _start_flash(state: FleetState, job: Job, fx: Effects) -> FleetState:
    total = fx.duration(state, "firmware_update", job.server_id)
    job = job.but(state="Running", remaining=total, total=total, updated_at=state.clock)
    return _set_firmware(state.put_job(job), job.server_id, job.target, status="flashing")


def _reset_bmc(state: FleetState, server_id: str, fx: Effects) -> FleetState:
    timer = fx.duration(state, "bmc_reset", server_id)
    return state.put_server(state.servers[server_id].but(bmc="resetting", bmc_timer=timer))


def _drive_job(state: FleetState, server_id: str, drive_id: str) -> Job | None:
    """The active job occupying this drive, if any."""
    for j in state.active_jobs(server_id):
        if j.kind in ("secure_erase", "drive_replacement") and j.target == drive_id:
            return j
        if j.kind == "rebuild" and j.params["drive_id"] == drive_id:
            return j
    return None


def _stop_drive_job(state: FleetState, server_id: str, drive_id: str, why: str) -> FleetState:
    job = _drive_job(state, server_id, drive_id)
    return _end_job(state, job, "Failed", why) if job else state


def _wipe(state: FleetState, server_id: str, drive_id: str) -> FleetState:
    """The drive no longer holds a valid copy of anything."""
    server = state.servers[server_id]
    volumes = {
        vid: v.but(unsynced=v.unsynced | {drive_id}) if drive_id in v.drive_ids else v
        for vid, v in server.volumes.items()
    }
    return state.put_server(server.but(volumes=volumes))


def _settle(state: FleetState, server_id: str, fx: Effects) -> FleetState:
    """Work out the immediate consequences of a change to one server."""
    server = state.servers[server_id]

    if not server.has_power and (server.power != "Off" or server.bmc != "down"):
        state = _interrupt_flashes(state, server_id, bmc_too=True)
        state = _hard_off(state, server_id)
        server = state.servers[server_id].but(bmc="down", bmc_timer=0)
        state = state.put_server(server)

    volumes = {}
    for vid, v in server.volumes.items():
        dead = frozenset(d for d in v.drive_ids if not server.drives[d].usable)
        if not dead <= v.unsynced:
            v = v.but(unsynced=v.unsynced | dead)
        if not v.failed and not v.survives(v.unsynced):
            v = v.but(failed=True, has_data=False, data_lost=v.data_lost or v.has_data)
        volumes[vid] = v
    if any(volumes[vid] is not v for vid, v in server.volumes.items()):
        server = server.but(volumes=volumes)
        state = state.put_server(server)

    for job in state.active_jobs(server_id):
        if job.kind == "rebuild":
            v = server.volumes[job.params["volume_id"]]
            if v.failed or not server.drives[job.params["drive_id"]].usable:
                state = _end_job(state, job, "Failed", "The volume or drive failed")

    if server.power != "Off":
        for v in server.volumes.values():
            if v.failed or not v.redundant_by_design:
                continue
            for did in sorted(v.unsynced):
                if server.drives[did].usable and _drive_job(state, server_id, did) is None:
                    params = {"volume_id": v.id, "drive_id": did}
                    state = _new_job(state, fx, "rebuild", server_id, f"{v.id}|{did}", **params)
                    if server.drives[did].erased:  # it is being written to again
                        drive = server.drives[did].but(erased=False)
                        server = server.but(drives={**server.drives, did: drive})
                        state = state.put_server(server)

    for w in state.workloads_on(server_id):
        if w.state == "running" and not server.ready:
            state = state.put_workload(w.but(state="down"))
        elif w.state != "running" and w.desired == "running" and server.ready:
            state = state.put_workload(w.but(state="running"))
    return state


# --------------------------------------------------------------------------------------------
# Time
# --------------------------------------------------------------------------------------------


def _server_is_moving(server: Server) -> bool:
    if server.power in ("PoweringOn", "PoweringOff") or server.bmc == "resetting":
        return True
    if not server.has_power:
        return False
    return server.restart_pending or (server.bmc == "down" and not _bmc_corrupt(server))


def _job_is_moving(state: FleetState, job: Job) -> bool:
    server = state.servers[job.server_id]
    match job.kind:
        case "drive_replacement" | "psu_replacement":
            return True
        case "rebuild" | "secure_erase":
            return server.power != "Off"
        case "firmware_update" | "system_erase":
            return job.state != "Scheduled" and server.bmc == "ok"
        case _:  # bios_config waits for a boot
            return False


def is_settled(state: FleetState) -> bool:
    """Nothing further will happen unless someone acts."""
    return not any(map(_server_is_moving, state.servers.values())) and not any(
        _job_is_moving(state, j) for j in state.active_jobs()
    )


def tick(state: FleetState, fx: Effects = NOMINAL) -> FleetState:
    """One simulated minute."""
    state = state.but(clock=state.clock + 1)
    touched: dict[str, None] = {}  # an ordered set

    for sid in [s.id for s in state.servers.values() if _server_is_moving(s)]:
        state = _tick_bmc(_tick_power(state, sid, fx), sid, fx)
        touched[sid] = None
    for jid in [j.id for j in state.active_jobs()]:
        job = state.jobs[jid]  # an earlier job may have changed it
        if job.active and _job_is_moving(state, job) and not fx.stalled(state, job):
            state = _tick_job(state, job, fx)
            touched[job.server_id] = None
    for sid in touched:
        state = _settle(state, sid, fx)
    for event in fx.events(state):
        state = happen(state, event, fx)
    return state


def _tick_power(state: FleetState, server_id: str, fx: Effects) -> FleetState:
    server = state.servers[server_id]
    if server.power == "Off":
        if server.restart_pending and server.has_power:
            return _start_boot(state, server_id, fx)
        return state
    if server.power == "On":
        return state
    if server.power == "PoweringOn" and _host_firmware_is(server, "flashing"):
        return state  # the host cannot finish booting until the flash is over
    if server.power_timer > 1:
        return state.put_server(server.but(power_timer=server.power_timer - 1))
    if server.power == "PoweringOff":
        return state.put_server(server.but(power="Off", power_timer=0))
    return _finish_boot(state, server, fx)


def _finish_boot(state: FleetState, server: Server, fx: Effects) -> FleetState:
    if _host_firmware_is(server, "corrupt"):
        os = "down"
    else:
        os = "up" if fx.boots(state, server) else "hung"
        for job in state.active_jobs(server.id):
            if job.kind == "bios_config" and not fx.stalled(state, job):
                server = server.but(bios={**server.bios, **server.bios_pending}, bios_pending={})
                state = _end_job(state, job, "Completed")
    return state.put_server(server.but(power="On", power_timer=0, os=os, boots=server.boots + 1))


def _tick_bmc(state: FleetState, server_id: str, fx: Effects) -> FleetState:
    server = state.servers[server_id]
    if server.bmc == "resetting":
        left = server.bmc_timer - 1
        return state.put_server(server.but(bmc="resetting" if left else "ok", bmc_timer=left))
    if server.bmc == "down" and server.has_power and not _bmc_corrupt(server):
        return _reset_bmc(state, server_id, fx)
    return state


def _tick_job(state: FleetState, job: Job, fx: Effects) -> FleetState:
    if job.state == "Downloading" and job.remaining <= 1:
        return _finish_download(state, job, fx)
    job = job.but(remaining=job.remaining - 1, updated_at=state.clock)
    if job.remaining > 0:
        return state.put_job(job)

    server = state.servers[job.server_id]
    match job.kind:
        case "firmware_update":
            return _finish_flash(state, job, fx)
        case "rebuild":
            v = server.volumes[job.params["volume_id"]]
            v = v.but(unsynced=v.unsynced - {job.params["drive_id"]})
            state = state.put_server(server.but(volumes={**server.volumes, v.id: v}))
        case "secure_erase":
            drive = server.drives[job.target].but(erased=True)
            state = state.put_server(server.but(drives={**server.drives, drive.id: drive}))
        case "drive_replacement":
            drive = server.drives[job.target].but(status="ok", erased=False)
            state = state.put_server(server.but(drives={**server.drives, drive.id: drive}))
        case "psu_replacement":
            psu = server.psus[job.target].but(status="ok")
            state = state.put_server(server.but(psus={**server.psus, psu.id: psu}))
        case "system_erase":
            state = _finish_system_erase(state, server, job, fx)
    return _end_job(state, job, "Completed")


def _finish_flash(state: FleetState, job: Job, fx: Effects) -> FleetState:
    result = fx.flash_result(state, job)
    if result == "ok":
        changes = {"status": "ok", "version": job.params["version"]}
        state = _end_job(state, job, "Completed")
    else:
        changes = {"status": "corrupt" if result == "corrupt" else "ok"}
        state = _end_job(state, job, "Failed", "The update did not verify")
    state = _set_firmware(state, job.server_id, job.target, **changes)
    if job.target == BMC and result != "corrupt":
        state = _reset_bmc(state, job.server_id, fx)
    return state


def _finish_download(state: FleetState, job: Job, fx: Effects) -> FleetState:
    server = state.servers[job.server_id]
    if job.target == BMC:
        return _start_flash(state, job, fx)
    job = job.but(state="Scheduled", updated_at=state.clock)
    if job.params["apply_time"] == "OnReset":
        return state.put_job(job)
    if server.power in ("PoweringOn", "PoweringOff") or server.restart_pending:
        return state  # still downloading: let the server settle before restarting it
    if server.power == "Off":
        return _start_flash(state, job, fx)
    state = state.put_job(job)
    if server.os == "up":
        return _graceful_off(state, server.id, fx, restart=True)
    return _hard_off(state, server.id, restart=True)


def _finish_system_erase(state: FleetState, server: Server, job: Job, fx: Effects) -> FleetState:
    components = set(job.params["components"])
    if components & DISK_ERASE_COMPONENTS:
        drives = {i: d.but(erased=True) if d.usable else d for i, d in server.drives.items()}
        server = server.but(drives=drives)
    if "BIOS" in components:
        server = server.but(bios_pending={})
        for j in state.active_jobs(server.id):
            if j.kind == "bios_config":
                state = _end_job(state, j, "Cancelled", "BIOS settings were erased")
    if "IDRAC" in components:
        root = Account(id="2", username="root", role=ADMIN)
        server = server.but(accounts={root.id: root})
    state = state.put_server(server)
    return _reset_bmc(state, server.id, fx) if "IDRAC" in components else state


def happen(state: FleetState, event: Event, fx: Effects = NOMINAL) -> FleetState:
    """Apply something nobody asked for."""
    server = state.servers[event.server_id]
    match event.kind:
        case "drive_failed":
            drive = server.drives[event.target]
            if not drive.usable:
                return state
            drives = {**server.drives, drive.id: drive.but(status="failed")}
            state = state.put_server(server.but(drives=drives))
            state = _stop_drive_job(state, server.id, drive.id, "The drive failed")
        case "psu_failed":
            psu = server.psus[event.target]
            if psu.status != "ok":
                return state
            psus = {**server.psus, psu.id: psu.but(status="failed")}
            state = state.put_server(server.but(psus=psus))
        case "os_hung":
            if server.os == "up":
                state = state.put_server(server.but(os="hung"))
        case "account_disabled":
            account = server.accounts[event.target].but(enabled=False)
            accounts = {**server.accounts, account.id: account}
            state = state.put_server(server.but(accounts=accounts))
        case "power_lost":
            if server.power != "Off":
                state = _hard_off(state, server.id)
    return _settle(state, event.server_id, fx)


# --------------------------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------------------------


def _reset_system(state: FleetState, server: Server, fx: Effects, reset_type: str) -> FleetState:
    if reset_type not in server.reset_types:
        raise ActionError("InvalidArgument", f"{server.id} does not support reset '{reset_type}'")
    if server.power == "Off":
        if reset_type not in ("On", "PushPowerButton"):
            raise ActionError("InvalidState", f"{server.id} is off; only 'On' is possible")
        if server.restart_pending:
            raise ActionError("InvalidState", f"{server.id} is already restarting")
        if _host_firmware_is(server, "flashing"):
            raise ActionError("InvalidState", f"{server.id} is flashing firmware while off")
        return _start_boot(state, server.id, fx)
    match reset_type:
        case "On":
            raise ActionError("InvalidState", f"{server.id} is already {server.power}")
        case "ForceOff":
            return _hard_off(state, server.id)
        case "ForceRestart" | "PowerCycle":
            return _hard_off(state, server.id, restart=True)
        case "Nmi":
            if server.os != "up":
                raise ActionError("InvalidState", f"{server.id} has no running OS")
            return state.put_server(server.but(os="hung"))
    if server.os == "hung":
        return state  # accepted, but a hung OS never acts on it
    if server.os != "up":
        raise ActionError("InvalidState", f"{server.id} has no running OS to shut down")
    return _graceful_off(state, server.id, fx, restart=reset_type == "GracefulRestart")


def _reset_manager(state: FleetState, server: Server, fx: Effects, reset_type: str) -> FleetState:
    if reset_type not in ("GracefulRestart", "ForceRestart"):
        raise ActionError("InvalidArgument", f"Unknown manager reset '{reset_type}'")
    state = _interrupt_flashes(state, server.id, bmc_too=True)
    for job in state.active_jobs(server.id):
        if job.state == "Downloading":
            state = _end_job(state, job, "Failed", "The BMC was reset")
    if state.servers[server.id].bmc == "down":
        return state  # the reset interrupted its own flash
    return _reset_bmc(state, server.id, fx)


def _update_firmware(
    state: FleetState,
    server: Server,
    fx: Effects,
    component: str,
    version: str,
    apply_time: str = "OnReset",
) -> FleetState:
    if component not in server.firmware:
        raise ActionError("InvalidArgument", f"{server.id} has no firmware '{component}'")
    if apply_time not in ("OnReset", "Immediate"):
        raise ActionError("InvalidArgument", f"Unknown apply time '{apply_time}'")
    if version not in state.firmware_catalog.get(server.model, {}).get(component, ()):
        raise ActionError("InvalidArgument", f"No {component} image '{version}' for {server.model}")
    for j in state.active_jobs(server.id):
        if j.kind == "firmware_update" and j.target == component:
            raise ActionError("Busy", f"{j.id} is already updating {component} on {server.id}")
    params = {"version": version, "apply_time": apply_time}
    return _new_job(
        state, fx, "firmware_update", server.id, component, job_state="Downloading", **params
    )


def _check_drive_free(state: FleetState, server: Server, drive_id: str) -> None:
    if drive_id not in server.drives:
        raise ActionError("NotFound", f"{server.id} has no drive '{drive_id}'")
    job = _drive_job(state, server.id, drive_id)
    if job and job.kind != "rebuild":
        raise ActionError("Busy", f"{job.id} is working on {drive_id}")


def _secure_erase_drive(
    state: FleetState, server: Server, fx: Effects, drive_id: str
) -> FleetState:
    _check_drive_free(state, server, drive_id)
    if not server.drives[drive_id].usable:
        raise ActionError("InvalidState", f"{drive_id} is {server.drives[drive_id].status}")
    if server.power != "On":
        raise ActionError("InvalidState", f"{server.id} must be on to erase a drive")
    state = _stop_drive_job(state, server.id, drive_id, "The drive was erased")
    state = _wipe(state, server.id, drive_id)
    return _new_job(state, fx, "secure_erase", server.id, drive_id)


def _replace_drive(state: FleetState, server: Server, fx: Effects, drive_id: str) -> FleetState:
    _check_drive_free(state, server, drive_id)
    drive = server.drives[drive_id]
    if not drive.hot_plug and server.power != "Off":
        raise ActionError(
            "InvalidState", f"{drive_id} can only be swapped while {server.id} is off"
        )
    state = _stop_drive_job(state, server.id, drive_id, "The drive was removed")
    drives = {**server.drives, drive_id: drive.but(status="absent")}
    state = state.put_server(server.but(drives=drives))
    return _new_job(state, fx, "drive_replacement", server.id, drive_id)


def _replace_psu(state: FleetState, server: Server, fx: Effects, psu_id: str) -> FleetState:
    if psu_id not in server.psus:
        raise ActionError("NotFound", f"{server.id} has no power supply '{psu_id}'")
    if server.psus[psu_id].status == "absent":
        raise ActionError("Busy", f"{psu_id} is already being replaced")
    psus = {**server.psus, psu_id: server.psus[psu_id].but(status="absent")}
    state = state.put_server(server.but(psus=psus))
    return _new_job(state, fx, "psu_replacement", server.id, psu_id)


def _initialize_volume(
    state: FleetState, server: Server, fx: Effects, volume_id: str
) -> FleetState:
    if volume_id not in server.volumes:
        raise ActionError("NotFound", f"{server.id} has no volume '{volume_id}'")
    if server.power == "Off":
        raise ActionError("InvalidState", f"{server.id} is off")
    v = server.volumes[volume_id]
    drives = dict(server.drives)
    for d in v.drive_ids:
        _check_drive_free(state, server, d)
        if not drives[d].usable:
            raise ActionError("InvalidState", f"{d} is {drives[d].status}")
        state = _stop_drive_job(state, server.id, d, "The volume was initialised")
        drives[d] = drives[d].but(erased=False)
    lost = v.data_lost or v.has_data
    v = v.but(unsynced=frozenset(), failed=False, has_data=False, data_lost=lost)
    return state.put_server(server.but(volumes={**server.volumes, volume_id: v}, drives=drives))


def _system_erase(state: FleetState, server: Server, fx: Effects, components: list) -> FleetState:
    if not components or not all(isinstance(c, str) for c in components):
        raise ActionError("InvalidArgument", "components must be a non-empty list of names")
    if unknown := set(components) - set(server.erase_components):
        raise ActionError("InvalidArgument", f"{server.id} cannot erase {sorted(unknown)}")
    if set(components) & DISK_ERASE_COMPONENTS:
        for d in server.drives:
            _check_drive_free(state, server, d)
        for d, drive in server.drives.items():
            if drive.usable:
                state = _stop_drive_job(state, server.id, d, "The server was erased")
                state = _wipe(state, server.id, d)
    state = _hard_off(state, server.id)
    return _new_job(state, fx, "system_erase", server.id, components=sorted(set(components)))


def _set_bios_attributes(
    state: FleetState, server: Server, fx: Effects, attributes: dict
) -> FleetState:
    if not attributes:
        raise ActionError("InvalidArgument", "No BIOS attributes given")
    if unknown := set(attributes) - set(server.bios):
        raise ActionError("InvalidArgument", f"Unknown BIOS attributes {sorted(unknown)}")
    if not all(isinstance(v, str) for v in attributes.values()):
        raise ActionError("InvalidArgument", "BIOS attribute values must be strings")
    for j in state.active_jobs(server.id):
        if j.kind == "bios_config":
            raise ActionError("Busy", f"{j.id} already holds pending BIOS changes")
    state = state.put_server(server.but(bios_pending=dict(attributes)))
    return _new_job(state, fx, "bios_config", server.id, BIOS, job_state="Scheduled")


def _create_account(
    state: FleetState, server: Server, fx: Effects, username: str, role: str
) -> FleetState:
    if not username:
        raise ActionError("InvalidArgument", "The user name is empty")
    if role not in ROLES:
        raise ActionError("InvalidArgument", f"Unknown role '{role}'")
    if any(a.username == username for a in server.accounts.values()):
        raise ActionError("InvalidArgument", f"'{username}' already exists on {server.id}")
    free = [str(i) for i in range(2, MAX_ACCOUNT_ID + 1) if str(i) not in server.accounts]
    if not free:
        raise ActionError("InvalidState", f"{server.id} has no free account slot")
    account = Account(id=free[0], username=username, role=role)
    return state.put_server(server.but(accounts={**server.accounts, account.id: account}))


def _find_account(server: Server, account_id: str) -> Account:
    if account_id not in server.accounts:
        raise ActionError("NotFound", f"{server.id} has no account '{account_id}'")
    return server.accounts[account_id]


def _delete_account(state: FleetState, server: Server, fx: Effects, account_id: str) -> FleetState:
    _find_account(server, account_id)
    accounts = {i: a for i, a in server.accounts.items() if i != account_id}
    return state.put_server(server.but(accounts=accounts))


def _update_account(
    state: FleetState,
    server: Server,
    fx: Effects,
    account_id: str,
    role: str | None = None,
    enabled: bool | None = None,
) -> FleetState:
    account = _find_account(server, account_id)
    if role is not None:
        if role not in ROLES:
            raise ActionError("InvalidArgument", f"Unknown role '{role}'")
        account = account.but(role=role)
    if enabled is not None:
        account = account.but(enabled=enabled)
    return state.put_server(server.but(accounts={**server.accounts, account.id: account}))


def _cancel_job(state: FleetState, server: Server, fx: Effects, job_id: str) -> FleetState:
    job = state.jobs.get(job_id)
    if job is None or job.server_id != server.id:
        raise ActionError("NotFound", f"{server.id} has no job '{job_id}'")
    if not job.active:
        raise ActionError("InvalidState", f"{job_id} is already {job.state}")
    if job.state in ("Downloading", "Scheduled"):
        if job.kind == "bios_config":
            state = state.put_server(server.but(bios_pending={}))
        return _end_job(state, job, "Cancelled", "Cancelled on request")
    if job.kind in ("secure_erase", "system_erase"):
        # The data is gone either way, but the erase does not count as done.
        return _end_job(state, job, "Cancelled", "Cancelled on request")
    if job.kind != "firmware_update":
        raise ActionError("InvalidState", f"{job_id} is running and cannot be cancelled")
    state = _end_job(state, job, "Failed", "Cancelled while flashing")
    return _set_firmware(state, server.id, job.target, status="corrupt")


def _find_workload(state: FleetState, server: Server, workload_id: str) -> Workload:
    w = state.workloads.get(workload_id)
    if w is None or w.server_id != server.id:
        raise ActionError("NotFound", f"{server.id} has no workload '{workload_id}'")
    return w


def _migrate_workload(
    state: FleetState, server: Server, fx: Effects, workload_id: str, target_id: str
) -> FleetState:
    w = _find_workload(state, server, workload_id)
    if w.pinned:
        raise ActionError("InvalidState", f"{w.id} is pinned to {server.id}")
    cluster = state.cluster_of(server.id)
    if cluster is None or target_id not in cluster.members or target_id == server.id:
        raise ActionError("InvalidArgument", f"{target_id} is not a peer of {server.id}")
    if not state.servers[target_id].ready:
        raise ActionError("InvalidState", f"{target_id} is not ready to take workloads")
    state = state.put_workload(w.but(server_id=target_id))
    return _settle(state, target_id, fx)


def _drain_server(state: FleetState, server: Server, fx: Effects) -> FleetState:
    cluster = state.cluster_of(server.id)
    peers = [m for m in state.ready_members(cluster) if m != server.id] if cluster else []
    for w in state.workloads_on(server.id):
        if w.pinned:
            raise ActionError("InvalidState", f"{w.id} is pinned to {server.id}")
        if not peers:
            raise ActionError("InvalidState", f"No ready peer can take over from {server.id}")
        load = {p: len(state.workloads_on(p)) for p in peers}
        target = min(peers, key=lambda p, load=load: (load[p], p))
        state = _migrate_workload(state, server, fx, w.id, target)
    return state


def _stop_workload(state: FleetState, server: Server, fx: Effects, workload_id: str) -> FleetState:
    w = _find_workload(state, server, workload_id)
    stopped = "stopped" if w.state == "running" else w.state
    return state.put_workload(w.but(state=stopped, desired="stopped"))


def _start_workload(state: FleetState, server: Server, fx: Effects, workload_id: str) -> FleetState:
    w = _find_workload(state, server, workload_id)
    if not server.ready:
        raise ActionError("InvalidState", f"{server.id} is not up")
    return state.put_workload(w.but(desired="running"))


def _remove_cluster_member(state: FleetState, server: Server, fx: Effects) -> FleetState:
    cluster = state.cluster_of(server.id)
    if cluster is None:
        raise ActionError("InvalidState", f"{server.id} is not in a cluster")
    if len(cluster.members) == 1:
        raise ActionError("InvalidState", f"{server.id} is the last member of {cluster.id}")
    if state.workloads_on(server.id):
        raise ActionError("InvalidState", f"{server.id} still hosts workloads; drain it first")
    members = tuple(m for m in cluster.members if m != server.id)
    return state.put_cluster(cluster.but(members=members))


def _add_cluster_member(
    state: FleetState, server: Server, fx: Effects, cluster_id: str
) -> FleetState:
    if cluster_id not in state.clusters:
        raise ActionError("NotFound", f"No cluster '{cluster_id}'")
    if state.cluster_of(server.id):
        raise ActionError("InvalidState", f"{server.id} is already in a cluster")
    if not server.ready:
        raise ActionError("InvalidState", f"{server.id} is not up")
    cluster = state.clusters[cluster_id]
    return state.put_cluster(cluster.but(members=(*cluster.members, server.id)))


@dataclass(frozen=True)
class Tool:
    run: Callable[..., FleetState]
    required: dict[str, type] = field(default_factory=dict)
    optional: dict[str, type] = field(default_factory=dict)
    via_bmc: bool = True  # goes through the server's BMC, so it needs one and an admin on it


TOOLS: dict[str, Tool] = {
    "reset_system": Tool(_reset_system, {"reset_type": str}),
    "reset_manager": Tool(_reset_manager, {"reset_type": str}),
    "update_firmware": Tool(
        _update_firmware, {"component": str, "version": str}, {"apply_time": str}
    ),
    "secure_erase_drive": Tool(_secure_erase_drive, {"drive_id": str}),
    "initialize_volume": Tool(_initialize_volume, {"volume_id": str}),
    "system_erase": Tool(_system_erase, {"components": list}),
    "set_bios_attributes": Tool(_set_bios_attributes, {"attributes": dict}),
    "create_account": Tool(_create_account, {"username": str, "role": str}),
    "delete_account": Tool(_delete_account, {"account_id": str}),
    "update_account": Tool(_update_account, {"account_id": str}, {"role": str, "enabled": bool}),
    "cancel_job": Tool(_cancel_job, {"job_id": str}),
    # Done by a technician or the cluster manager, not through the BMC.
    "replace_drive": Tool(_replace_drive, {"drive_id": str}, via_bmc=False),
    "replace_psu": Tool(_replace_psu, {"psu_id": str}, via_bmc=False),
    "migrate_workload": Tool(
        _migrate_workload, {"workload_id": str, "target_id": str}, via_bmc=False
    ),
    "drain_server": Tool(_drain_server, via_bmc=False),
    "stop_workload": Tool(_stop_workload, {"workload_id": str}, via_bmc=False),
    "start_workload": Tool(_start_workload, {"workload_id": str}, via_bmc=False),
    "remove_cluster_member": Tool(_remove_cluster_member, via_bmc=False),
    "add_cluster_member": Tool(_add_cluster_member, {"cluster_id": str}, via_bmc=False),
}
WAIT = "wait"  # changes nothing itself, but lets time pass


def wait_minutes(action: Action) -> int:
    """How long an action explicitly asks to wait. 0 for everything except a valid `wait`."""
    if action.tool != WAIT:
        return 0
    minutes = action.args.get("minutes")
    if type(minutes) is not int or not 1 <= minutes <= MAX_WAIT or len(action.args) != 1:
        raise ActionError("InvalidArgument", f"wait needs 'minutes' from 1 to {MAX_WAIT}")
    return minutes


def apply(state: FleetState, action: Action, fx: Effects = NOMINAL) -> FleetState:
    """Start an action. Raises ActionError, changing nothing, if the fleet would refuse it."""
    if wait_minutes(action):
        return state
    tool = TOOLS.get(action.tool)
    if tool is None:
        raise ActionError("UnknownTool", f"Unknown action '{action.tool}'")
    server = state.servers.get(action.server_id)
    if server is None:
        raise ActionError("NotFound", f"No server '{action.server_id}'")

    allowed = {**tool.required, **tool.optional}
    if missing := set(tool.required) - set(action.args):
        raise ActionError("InvalidArgument", f"{action.tool} needs {sorted(missing)}")
    for name, value in action.args.items():
        if name not in allowed:
            raise ActionError("InvalidArgument", f"{action.tool} has no argument '{name}'")
        if type(value) is not allowed[name]:
            raise ActionError("InvalidArgument", f"'{name}' must be {allowed[name].__name__}")

    if tool.via_bmc:
        if server.bmc != "ok":
            raise ActionError("Unavailable", f"The BMC of {server.id} is {server.bmc}")
        if not server.active_admins:
            raise ActionError("AccessDenied", f"{server.id} has no enabled administrator")
    for j in state.active_jobs(server.id):
        if j.kind == "system_erase" and tool.via_bmc and action.tool != "cancel_job":
            raise ActionError("Busy", f"{j.id} is erasing {server.id}")

    return _settle(tool.run(state, server, fx, **action.args), server.id, fx)


def step(state: FleetState, action: Action, fx: Effects = NOMINAL) -> list[FleetState]:
    """Every state from before the action until the fleet settles again, one per minute."""
    trace = [state, apply(state, action, fx)]
    for _ in range(wait_minutes(action)):
        trace.append(tick(trace[-1], fx))
    while not is_settled(trace[-1]):
        if len(trace) > HORIZON:
            raise SimulationError(f"Not settled after {HORIZON} minutes")
        trace.append(tick(trace[-1], fx))
    return trace
