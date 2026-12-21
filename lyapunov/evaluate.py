"""Decide about one action by simulating it on the twin. No I/O and no side effects."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Literal, NamedTuple

from pydantic import BaseModel

from lyapunov.risk import Policy, RiskScore, risk
from lyapunov.transactions import Transaction
from lyapunov.twin import Twin
from sim.state import Action, FleetState, Server
from sim.transitions import TOOLS, WAIT, ActionError, step

EPSILON = 1e-9
# Terms that work in progress brings down again without further action.
PASSING_TERMS = ("member_missing", "workload_down", "redundancy", "power")


class Decision(BaseModel):
    id: str = ""
    verdict: Literal["allow", "block", "escalate"]
    v_before: float = 0.0
    v_peak: float = 0.0
    v_after: float = 0.0
    violated: list[str] = []
    reason: str = ""
    latency_ms: float = 0.0


class Violation(NamedTuple):
    rule: str
    target: str
    state: FleetState  # right after it happened


class Assessment(NamedTuple):
    decision: Decision
    trace: list[FleetState]  # empty if nothing could be simulated


def evaluate(
    twin: Twin, action: Action, policy: Policy, txn: Transaction | None = None
) -> Decision:
    return assess(twin, action, policy, txn).decision


def assess(
    twin: Twin, action: Action, policy: Policy, txn: Transaction | None = None
) -> Assessment:
    """Like `evaluate`, but also returns the predicted trace. Any error means block."""
    started = time.perf_counter()
    try:
        decision, trace = _assess(twin, action, policy, txn)
    except Exception as e:
        decision, trace = _block("simulator_error", f"the simulation failed ({e!r})"), []
    decision.latency_ms = (time.perf_counter() - started) * 1000
    return Assessment(decision, trace)


def _block(rule: str, why: str) -> Decision:
    return Decision(verdict="block", violated=[rule], reason=f"Blocked: {why}.")


def _assess(
    twin: Twin, action: Action, policy: Policy, txn: Transaction | None
) -> tuple[Decision, list[FleetState]]:
    kind = policy.kind(action.tool)
    if kind is None or action.tool not in TOOLS:
        return _block("unknown_tool", f"'{action.tool}' is not a known action"), []
    sid = action.server_id
    if sid not in twin.state.servers:
        return _block("unknown_server", f"nothing is known about server '{sid}'"), []

    domain = twin.domain(sid)
    if unknown := [m for m in domain if m not in twin.state.servers]:
        return _block("unknown_server", f"nothing is known about {', '.join(unknown)}"), []

    doubts: list[str] = []  # reasons to ask a human even if the simulation looks fine

    def distrust(server_id: str) -> Decision | None:
        """Note doubts about what we know of a server, or say no if we cannot go on at all."""
        age = twin.data_age.get(server_id, 0)
        if server_id in twin.unreachable:
            if server_id == sid and TOOLS[action.tool].via_bmc:
                why = f"the BMC of {sid} is not answering. Wait a few minutes and try again"
                return _block("unreachable", why)
            doubts.append(f"the BMC of {server_id} is not answering, so its state is a guess")
        elif age > policy.max_data_age_minutes:
            if server_id == sid and action.tool == "reset_manager":
                doubts.append(f"the BMC of {sid} reports data that is {age} minutes old")
                return None
            why = (
                f"the BMC of {server_id} reports data that is {age} minutes old, so the outcome "
                f"cannot be predicted. Refresh it with reset_manager on {server_id}, then try again"
            )
            return _block("stale_state", why)
        return None

    if refusal := distrust(sid):
        return refusal, []
    if sid in twin.frozen:
        doubts.append(f"{sid} is not in the state that was predicted: {twin.frozen[sid]}")

    view = twin.view(domain)
    try:
        trace = step(view, action)
    except ActionError as e:
        return _block("would_be_refused", f"the fleet would refuse this. {e}"), []
    idle = step(view, Action(tool=WAIT, args={"minutes": 1}))

    if _concerns_the_cluster(trace, sid):
        for peer in domain:
            if peer != sid and (refusal := distrust(peer)):
                return refusal, trace

    # Erasing is meant to destroy the target's data. A human decides that, not V.
    written_off = frozenset({sid}) if kind == "irreversible" else frozenset()
    before = risk(view, policy, written_off)
    scores = [risk(s, policy, written_off) for s in trace]
    peak = max(scores, key=lambda r: r.total)
    after = scores[-1]
    untouched = risk(idle[-1], policy, written_off)
    decision = Decision(
        verdict="allow",
        v_before=round(before.total, 6),
        v_peak=round(peak.total, 6),
        v_after=round(after.total, 6),
    )

    unavoidable = {(v.rule, v.target) for v in violations(idle)}
    broken = [
        v
        for v in violations(trace)
        if v.rule in policy.hard_rules
        and (v.rule, v.target) not in unavoidable
        and not (v.rule == "data_lost" and v.target.split("/")[0] in written_off)
    ]
    reasons = []
    if broken:
        decision.violated = list(dict.fromkeys(v.rule for v in broken))
        reasons += list(dict.fromkeys(_explain(v, action, view) for v in broken))
    if peak.total > max(policy.ceiling, before.total) + EPSILON:
        decision.violated.append("ceiling")
        limit = max(policy.ceiling, before.total)
        if not broken:  # a broken hard rule is the better explanation
            reasons.append(
                f"the risk would peak at {peak.total:.1f}, above the limit of {limit:.1f} "
                f"({_main_terms(before, peak)}). Let work in progress finish or repair what is "
                "broken first"
            )
    # A dip that will pass by itself, like a restart in progress, must not hide a lasting increase.
    passing = sum(max(0.0, before.terms[t] - untouched.terms[t]) for t in PASSING_TERMS)
    allowed = before.total - passing
    in_txn = txn is not None and txn.covers(sid)
    if after.total > allowed + EPSILON and not in_txn and not broken:
        decision.violated.append("not_restored")
        reasons.append(
            f"it would leave the fleet worse off for good: risk {after.total:.1f} instead of "
            f"{allowed:.1f} ({_main_terms(untouched, after)}). If this is a step in planned work, "
            f"call begin_maintenance on {sid} first and commit_maintenance when everything is back"
        )

    if decision.violated:
        decision.verdict = "block"
        decision.reason = "Blocked: " + ". Also, ".join(reasons) + "."
        return decision, trace
    if kind == "irreversible":
        doubts.insert(0, f"{action.tool} on {sid} cannot be undone")
    if doubts:
        decision.verdict = "escalate"
        decision.reason = "Needs human approval: " + "; ".join(doubts) + "."
        return decision, trace
    decision.reason = (
        f"Allowed: risk {before.total:.1f}, peaks at {peak.total:.1f}, ends at {after.total:.1f}."
    )
    return decision, trace


def _concerns_the_cluster(trace: Sequence[FleetState], server_id: str) -> bool:
    """Can other members feel this action? If not, what we know about them does not matter."""
    first = trace[0]
    return any(
        s.servers[server_id].ready != first.servers[server_id].ready
        or s.workloads != first.workloads
        or s.clusters != first.clusters
        for s in trace
    )


def _main_terms(low: RiskScore, high: RiskScore) -> str:
    rises = {name: high.terms[name] - low.terms[name] for name in high.terms}
    top = sorted((n for n, r in rises.items() if r > EPSILON), key=lambda n: -rises[n])[:3]
    return ", ".join(f"{n.replace('_', ' ')} +{rises[n]:.1f}" for n in top) or "no single cause"


# --------------------------------------------------------------------------------------------
# Hard rules
# --------------------------------------------------------------------------------------------


def violations(trace: Sequence[FleetState]) -> list[Violation]:
    """Every point in a trace where a hard rule goes from kept to broken."""
    out = []
    for old, new in zip(trace, trace[1:], strict=False):
        for c in new.clusters.values():
            if old.has_quorum(old.clusters[c.id]) and not new.has_quorum(c):
                out.append(Violation("quorum_lost", c.id, new))
        for w in new.workloads.values():
            if old.workloads[w.id].state == "running" and w.state == "down":
                out.append(Violation("workload_killed", w.id, new))
        for s in new.servers.values():
            was = old.servers[s.id]
            if s is was:
                continue
            if was.active_admins and not s.active_admins:
                out.append(Violation("admin_lockout", s.id, new))
            for v in s.volumes.values():
                if v.data_lost and not was.volumes[v.id].data_lost:
                    out.append(Violation("data_lost", f"{s.id}/{v.id}", new))
            for f in s.firmware.values():
                # The twin knows no faulty flashes, so a corrupt one was interrupted.
                if f.status == "corrupt" and was.firmware[f.component].status != "corrupt":
                    out.append(Violation("flash_interrupted", f"{s.id}/{f.component}", new))
    return out


def _explain(v: Violation, action: Action, view: FleetState) -> str:
    sid = action.server_id
    match v.rule:
        case "quorum_lost":
            c = v.state.clusters[v.target]
            up = len(v.state.ready_members(c))
            others = [
                _why_down(view, v.state.servers[m])
                for m in c.members
                if m != sid and not v.state.servers[m].ready
            ]
            text = f"{action.tool} on {sid} leaves {up} of {len(c.members)} members of {c.id}, "
            return ". ".join([text + f"quorum needs {c.quorum}", *others])
        case "workload_killed":
            host = view.workloads[v.target].server_id
            return (
                f"{v.target} is running on {host} and would be killed. "
                f"Drain {host} or use a graceful reset instead"
            )
        case "data_lost":
            server, volume = v.target.split("/", 1)
            vol = view.servers[server].volumes[volume]
            gone = ", ".join(sorted(vol.unsynced))
            state = f"already without {gone}" if gone else "in sync"
            return (
                f"it would destroy the data on {volume} of {server} "
                f"({vol.raid_type}, {state}). Check which drive really needs work"
            )
        case "admin_lockout":
            return (
                f"{v.target} would have no enabled administrator left. "
                "Create or enable another administrator first"
            )
        case _:
            server, component = v.target.split("/", 1)
            job = next(
                (
                    j.id
                    for j in view.active_jobs(server)
                    if j.kind == "firmware_update" and j.target == component
                ),
                "its update",
            )
            return (
                f"{component} on {server} is being flashed and would be corrupted. Wait for {job}"
            )


def _why_down(view: FleetState, server: Server) -> str:
    """Why another member is not available, and what to do about it."""
    sid = server.id
    now = view.servers.get(sid, server)
    job = next((j for j in view.active_jobs(sid) if j.kind == "firmware_update"), None)
    if job and job.state != "Scheduled":
        return f"{sid} is still updating. Wait for job {job.id}"
    if now.power in ("PoweringOn", "PoweringOff") or now.restart_pending:
        return f"{sid} is still restarting. Wait for it to come up"
    if now.os == "hung":
        return f"{sid} is hung. Recover it first"
    if now.power == "Off":
        return f"{sid} is off. Bring it up first"
    return f"{sid} is not up. Repair it first"
