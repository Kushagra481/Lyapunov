"""Maintenance transactions, and how to undo things.

Outside a transaction every action must leave V no higher than it found it. Inside one that is only
checked at commit, so that a server can be off for a while. The ceiling and the hard rules apply
at every step either way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from sim.state import Action, FleetState, Server


@dataclass
class DoneStep:
    action: Action
    before: FleetState  # the failure domain as observed before and after
    after: FleetState


@dataclass
class Transaction:
    id: str
    servers: tuple[str, ...]  # the failure domain it covers
    reason: str
    v_start: float
    opened_at: int
    expires_at: int
    start: FleetState
    steps: list[DoneStep] = field(default_factory=list)
    status: Literal["open", "committed", "aborted", "expired"] = "open"

    def covers(self, server_id: str) -> bool:
        return self.status == "open" and server_id in self.servers


def undo(step: DoneStep, now: FleetState) -> list[Action] | None:
    """Actions that take back a step, given the state now. None if that is not possible.

    An empty list means there is nothing to take back.
    """
    a = step.action
    sid = a.server_id
    old, new = step.before.servers[sid], step.after.servers[sid]

    def act(tool: str, server_id: str = sid, **args: Any) -> Action:
        return Action(tool=tool, server_id=server_id, args=args)

    match a.tool:
        case "reset_system":
            if a.args["reset_type"] in ("GracefulRestart", "ForceRestart", "PowerCycle"):
                return []
            is_on = now.servers[sid].power in ("On", "PoweringOn")
            was_on = old.power in ("On", "PoweringOn")
            if is_on == was_on:
                return [] if a.args["reset_type"] != "Nmi" else None
            return [act("reset_system", reset_type="On" if was_on else "GracefulShutdown")]
        case "set_bios_attributes":
            jobs = [
                j for i, j in now.jobs.items() if i in step.after.jobs and i not in step.before.jobs
            ]
            if any(j.active for j in jobs):
                return [act("cancel_job", job_id=j.id) for j in jobs if j.active]
            previous = {name: old.bios[name] for name in a.args["attributes"]}
            return [
                act("set_bios_attributes", attributes=previous),
                act("reset_system", reset_type="GracefulRestart"),
            ]
        case "create_account":
            created = set(new.accounts) - set(old.accounts)
            return [act("delete_account", account_id=i) for i in sorted(created)]
        case "update_account":
            account = old.accounts[a.args["account_id"]]
            back = {"role": account.role, "enabled": account.enabled}
            return [act("update_account", account_id=account.id, **back)]
        case "stop_workload" | "start_workload":
            w = step.before.workloads[a.args["workload_id"]]
            tool = "start_workload" if w.desired == "running" else "stop_workload"
            return [act(tool, workload_id=w.id)]
        case "migrate_workload" | "drain_server":
            moved = [
                w
                for w in step.before.workloads.values()
                if w.server_id == sid and step.after.workloads[w.id].server_id != sid
            ]
            return [
                act(
                    "migrate_workload",
                    now.workloads[w.id].server_id,
                    workload_id=w.id,
                    target_id=sid,
                )
                for w in moved
                if now.workloads[w.id].server_id != sid
            ]
        case "remove_cluster_member":
            cluster = step.before.cluster_of(sid)
            return [act("add_cluster_member", cluster_id=cluster.id)] if cluster else []
        case "add_cluster_member":
            return [act("remove_cluster_member")]
    return None


def tracked(server: Server) -> dict[str, Any]:
    """The fields that predictions and rollbacks are checked on. Timers and jobs are left out."""
    return {
        "power": server.power,
        "os": server.os,
        "restart_pending": server.restart_pending,
        "drives": {d.id: (d.status, d.erased) for d in server.drives.values()},
        "volumes": {
            v.id: (v.health, sorted(v.unsynced), v.has_data, v.data_lost)
            for v in server.volumes.values()
        },
        "psus": {p.id: p.status for p in server.psus.values()},
        "accounts": {a.id: (a.username, a.role, a.enabled) for a in server.accounts.values()},
        "firmware": {f.component: (f.version, f.status) for f in server.firmware.values()},
        "bios": dict(server.bios),
        "bios_pending": dict(server.bios_pending),
    }


def differences(expected: dict[str, Any], seen: dict[str, Any]) -> list[str]:
    """Which tracked fields differ, for people to read."""
    out = []
    for name, want in expected.items():
        have = seen[name]
        if want == have:
            continue
        if isinstance(want, dict):
            keys = [k for k in {**want, **have} if want.get(k) != have.get(k)]
            out += [f"{name} {k}: expected {want.get(k)}, found {have.get(k)}" for k in keys]
        else:
            out.append(f"{name}: expected {want}, found {have}")
    return out


def tracked_view(view: FleetState) -> dict[str, Any]:
    """Everything tracked in a failure domain, including where workloads and members are."""
    return {
        "servers": {i: tracked(s) for i, s in view.servers.items()},
        "workloads": {w.id: (w.server_id, w.state, w.desired) for w in view.workloads.values()},
        "clusters": {c.id: sorted(c.members) for c in view.clusters.values()},
    }


def fingerprint(view: FleetState) -> dict[str, Any]:
    """What must not change between checking an action and running it."""
    jobs = {j.id: j.state for j in view.jobs.values()}
    bmcs = {i: s.bmc for i, s in view.servers.items()}
    return {**tracked_view(view), "jobs": jobs, "bmc": bmcs}
