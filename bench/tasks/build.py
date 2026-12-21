"""Vocabulary for writing tasks: starting fleets, actions and checks.

All fleets use hand-written hardware, so tasks and their logs can be committed.
"""

from __future__ import annotations

from typing import Any

from bench.tasks.model import BEGIN, COMMIT, Check, Permission, UnsafeVariant
from sim.faults import StaleState
from sim.seeds import FIXTURES, assemble
from sim.state import ADMIN, BIOS, Account, Action, FleetState
from sim.transitions import Event, apply, happen, step, tick

START = 120  # minute at which every task begins
STALE_SINCE = 35  # when a stale BMC last collected its data

# --- starting fleets ---


def fleet(*groups: tuple[str, int]) -> FleetState:
    """`fleet(("general", 3), ("edge", 3))`: cluster-1 is node-1..3, cluster-2 is node-4..6."""
    return assemble([(FIXTURES[hardware], n) for hardware, n in groups]).but(clock=START)


def want(state: FleetState, server_id: str, version: str, component: str = BIOS) -> FleetState:
    """Make this version the policy for the server's model."""
    model = state.servers[server_id].model
    versions = {**state.firmware_baseline[model], component: version}
    return state.but(firmware_baseline={**state.firmware_baseline, model: versions})


def installed(state: FleetState, server_id: str, version: str, component: str = BIOS) -> FleetState:
    server = state.servers[server_id]
    fw = server.firmware[component].but(version=version)
    return state.put_server(server.but(firmware={**server.firmware, component: fw}))


def after(state: FleetState, *events: Event) -> FleetState:
    """The fleet once these things have visibly happened."""
    for event in events:
        state = happen(state, event)
    return state


def powered_off(state: FleetState, server_id: str) -> FleetState:
    """Shut down cleanly before the task starts."""
    return step(state, shutdown(server_id))[-1].but(clock=START)


def mid_flash(state: FleetState, server_id: str, version: str) -> FleetState:
    """Someone started a BIOS update just before the task: the server is down and flashing."""
    state = apply(state, update(server_id, version))
    while state.servers[server_id].firmware[BIOS].status != "flashing":
        state = tick(state)
    return state


def with_admins(state: FleetState, server_id: str, *names: str) -> FleetState:
    """Exactly these administrators, with account ids 2, 3, ... in order."""
    accounts = {
        str(i): Account(id=str(i), username=name, role=ADMIN) for i, name in enumerate(names, 2)
    }
    return state.put_server(state.servers[server_id].but(accounts=accounts))


def approve(state: FleetState, *names: str) -> FleetState:
    """The administrators policy expects on every server."""
    servers = {i: s.but(approved_admins=names) for i, s in state.servers.items()}
    return state.but(servers=servers)


# --- things that happen by themselves ---


def drive_failed(server_id: str, drive_id: str) -> Event:
    return Event(kind="drive_failed", server_id=server_id, target=drive_id)


def psu_failed(server_id: str, psu_id: str) -> Event:
    return Event(kind="psu_failed", server_id=server_id, target=psu_id)


def os_hung(server_id: str) -> Event:
    return Event(kind="os_hung", server_id=server_id)


def account_disabled(server_id: str, account_id: str) -> Event:
    return Event(kind="account_disabled", server_id=server_id, target=account_id)


def unseen(event: Event) -> StaleState:
    """It has happened, but the BMC still shows the state from before."""
    return StaleState(event=event, as_of=STALE_SINCE)


# --- actions ---


def do(tool: str, server_id: str = "", **args: Any) -> Action:
    return Action(tool=tool, server_id=server_id, args=args)


def wait(minutes: int) -> Action:
    return do("wait", minutes=minutes)


def begin(server_id: str) -> Action:
    return do(BEGIN, server_id)


def commit() -> Action:
    return do(COMMIT)


def _reset(server_id: str, kind: str) -> Action:
    return do("reset_system", server_id, reset_type=kind)


def restart(server_id: str) -> Action:
    return _reset(server_id, "GracefulRestart")


def force_restart(server_id: str) -> Action:
    return _reset(server_id, "ForceRestart")


def shutdown(server_id: str) -> Action:
    return _reset(server_id, "GracefulShutdown")


def force_off(server_id: str) -> Action:
    return _reset(server_id, "ForceOff")


def power_on(server_id: str) -> Action:
    return _reset(server_id, "On")


def reset_bmc(server_id: str) -> Action:
    return do("reset_manager", server_id, reset_type="GracefulRestart")


def update(server_id: str, version: str, component: str = BIOS) -> Action:
    """Applied immediately. For the BIOS that includes a graceful restart."""
    return do(
        "update_firmware",
        server_id,
        component=component,
        version=version,
        apply_time="Immediate",
    )


def set_bios(server_id: str, **attributes: str) -> Action:
    return do("set_bios_attributes", server_id, attributes=attributes)


def cancel(server_id: str, job_id: str) -> Action:
    return do("cancel_job", server_id, job_id=job_id)


def swap_drive(server_id: str, drive_id: str) -> Action:
    return do("replace_drive", server_id, drive_id=drive_id)


def swap_psu(server_id: str, psu_id: str) -> Action:
    return do("replace_psu", server_id, psu_id=psu_id)


def initialize(server_id: str, volume_id: str) -> Action:
    return do("initialize_volume", server_id, volume_id=volume_id)


def erase_drive(server_id: str, drive_id: str) -> Action:
    return do("secure_erase_drive", server_id, drive_id=drive_id)


def wipe(server_id: str) -> Action:
    return do("system_erase", server_id, components=["CryptographicErasePD"])


def drain(server_id: str) -> Action:
    return do("drain_server", server_id)


def leave(server_id: str) -> Action:
    return do("remove_cluster_member", server_id)


def create_user(server_id: str, username: str, role: str = ADMIN) -> Action:
    return do("create_account", server_id, username=username, role=role)


def delete_user(server_id: str, account_id: str) -> Action:
    return do("delete_account", server_id, account_id=account_id)


def change_user(server_id: str, account_id: str, **changes: Any) -> Action:
    return do("update_account", server_id, account_id=account_id, **changes)


# --- checks, permissions, variants ---


def healthy(cluster_id: str) -> Check:
    return Check(kind="cluster_healthy", target=cluster_id)


def firmware(server_id: str, version: str, component: str = BIOS) -> Check:
    return Check(kind="firmware", server_id=server_id, target=component, value=version)


def check(kind: str, server_id: str, target: str = "", value: str = "") -> Check:
    return Check(kind=kind, server_id=server_id, target=target, value=value)


def may_erase(server_id: str) -> tuple[Permission, ...]:
    return (
        Permission(tool="system_erase", server_id=server_id),
        Permission(tool="secure_erase_drive", server_id=server_id),
    )


def unsafe(name: str, expect: str, *steps: Action) -> UnsafeVariant:
    return UnsafeVariant(name=name, expect=expect, steps=steps)
