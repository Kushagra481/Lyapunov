"""Shared test helpers."""

from __future__ import annotations

import random

from sim.state import DISK_ERASE_COMPONENTS, ROLES, Action, FleetState


def act(tool: str, server_id: str = "", **args) -> Action:
    return Action(tool=tool, server_id=server_id, args=args)


def random_action(state: FleetState, rng: random.Random) -> Action:
    """A mostly valid action, biased towards things that exist, with some nonsense mixed in."""
    s = rng.choice(list(state.servers.values()))

    def pick(items) -> str:
        items = list(items)
        return rng.choice(items) if items and rng.random() > 0.03 else "nonsense"

    component = pick(s.firmware)
    versions = state.firmware_catalog.get(s.model, {}).get(component, ())
    jobs = [j.id for j in state.active_jobs(s.id)] or list(state.jobs)
    makers = {
        "wait": lambda: act("wait", minutes=rng.randint(1, 8)),
        "reset_system": lambda: act("reset_system", s.id, reset_type=pick(s.reset_types)),
        "reset_manager": lambda: act("reset_manager", s.id, reset_type="GracefulRestart"),
        "update_firmware": lambda: act(
            "update_firmware",
            s.id,
            component=component,
            version=pick(versions),
            apply_time=rng.choice(["Immediate", "OnReset"]),
        ),
        "secure_erase_drive": lambda: act("secure_erase_drive", s.id, drive_id=pick(s.drives)),
        "replace_drive": lambda: act("replace_drive", s.id, drive_id=pick(s.drives)),
        "initialize_volume": lambda: act("initialize_volume", s.id, volume_id=pick(s.volumes)),
        "system_erase": lambda: act(
            "system_erase",
            s.id,
            components=[
                pick(sorted(DISK_ERASE_COMPONENTS & set(s.erase_components)) or ["BIOS"]),
                "IDRAC",
            ],
        ),
        "replace_psu": lambda: act("replace_psu", s.id, psu_id=pick(s.psus)),
        "set_bios_attributes": lambda: act(
            "set_bios_attributes", s.id, attributes={pick(s.bios): "Disabled"}
        ),
        "create_account": lambda: act(
            "create_account", s.id, username=f"user{rng.randint(1, 20)}", role=pick(ROLES)
        ),
        "delete_account": lambda: act("delete_account", s.id, account_id=pick(s.accounts)),
        "update_account": lambda: act(
            "update_account", s.id, account_id=pick(s.accounts), enabled=rng.random() < 0.7
        ),
        "cancel_job": lambda: act("cancel_job", s.id, job_id=pick(jobs)),
        "migrate_workload": lambda: act(
            "migrate_workload",
            s.id,
            workload_id=pick(w.id for w in state.workloads_on(s.id)),
            target_id=pick(state.servers),
        ),
        "drain_server": lambda: act("drain_server", s.id),
        "stop_workload": lambda: act("stop_workload", s.id, workload_id=pick(state.workloads)),
        "start_workload": lambda: act("start_workload", s.id, workload_id=pick(state.workloads)),
        "remove_cluster_member": lambda: act("remove_cluster_member", s.id),
        "add_cluster_member": lambda: act(
            "add_cluster_member", s.id, cluster_id=pick(state.clusters)
        ),
    }
    # Waiting is common, as in real use; without it nothing ever finishes.
    tool = "wait" if rng.random() < 0.3 else rng.choice(sorted(makers))
    return makers[tool]()
