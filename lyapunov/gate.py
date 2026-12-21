"""The gate: checks an action, asks a human if needed, runs it, and checks what came of it.

One action at a time. Two calls that are each safe but not together must not be able to pass each
other, so everything from reading the fleet to verifying the result happens under one lock.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from lyapunov.approval import ApprovalRequest, Approver, DenyAll
from lyapunov.audit import AuditLog
from lyapunov.evaluate import EPSILON, Decision, assess, evaluate
from lyapunov.risk import Policy, risk
from lyapunov.transactions import (
    DoneStep,
    Transaction,
    differences,
    fingerprint,
    tracked,
    tracked_view,
    undo,
)
from lyapunov.twin import FleetReader, Twin, TwinError
from sim.state import Action, FleetState, Server
from sim.transitions import WAIT, is_settled, step

__all__ = ["Decision", "Gate", "Outcome", "Refused", "evaluate"]

Run = Callable[[], Awaitable[Any]]
MAX_SETTLE_MINUTES = 30


class Refused(Exception):
    """The fleet turned the action down, and certainly nothing changed.

    Any other exception from running an action means that its outcome is unknown.
    """


@dataclass
class Outcome:
    status: Literal["done", "blocked", "denied", "refused", "unknown", "rolled_back"]
    decision: Decision
    message: str = ""
    result: Any = None


@dataclass
class Expectation:
    """The state a server should end up in, and when to stop waiting for it."""

    state: dict[str, Any]
    deadline: int
    decision_id: str
    # Only if the outcome is unknown: the state before, and whether anything has been seen to
    # happen since. A restart that never ran looks just like one that is over.
    before: dict[str, Any] | None = None
    witnessed: bool = False


class Gate:
    def __init__(
        self,
        reader: FleetReader,
        policy: Policy,
        approver: Approver | None = None,
        audit: AuditLog | None = None,
        *,
        shadow: bool = False,
        explain: bool = True,
        run_own: Callable[[Action], Awaitable[Any]] | None = None,
    ) -> None:
        """`run_own` lets the gate act by itself, which it does only to roll something back."""
        self.reader, self.policy = reader, policy
        self.approver = approver or DenyAll()
        self.audit = audit or AuditLog()
        self.shadow, self.explain, self.run_own = shadow, explain, run_own
        self.twin = Twin()
        self.transactions: list[Transaction] = []
        self.approvals_asked = 0
        self.rollbacks: list[bool] = []  # one entry per attempt: was everything restored?
        self._lock = asyncio.Lock()
        self._loaded = False
        self._decisions = 0
        self._expected: dict[str, Expectation] = {}
        self._denied: list[tuple[Action, dict[str, Any]]] = []
        self._blocked: dict[str, int] = {}

    # --- the main path -----------------------------------------------------------------------

    async def guard(self, action: Action, run: Run) -> Outcome:
        """Run the action if it may run."""
        async with self._lock:
            return await self._guard(action, run)

    async def _guard(self, action: Action, run: Run) -> Outcome:
        try:
            await self._look(action.server_id)
        except TwinError as e:
            decision = Decision(
                verdict="block",
                violated=["fleet_unreadable"],
                reason=f"Blocked: the state of the fleet could not be read ({e}). Try again later.",
            )
            return await self._stop_or_shadow(action, decision, run)

        txn = self._txn_for(action.server_id)
        decision, trace = assess(self.twin, action, self.policy, txn)
        if self.shadow or decision.verdict == "block":
            return await self._stop_or_shadow(action, decision, run)
        self._log(action, decision, txn)

        before = self._view(action.server_id)
        seen = fingerprint(before)
        if decision.verdict == "escalate" and not await self._approved(action, decision, seen):
            return Outcome("denied", decision, self.say(f"{decision.reason} It was not approved."))

        # The fleet may have moved on while we were thinking, or while a human was.
        try:
            await self._read(self.twin.domain(action.server_id))
            before = self._view(action.server_id)
            changed = fingerprint(before) != seen
        except TwinError:
            changed = True
        if changed:
            decision = decision.model_copy(
                update={
                    "verdict": "block",
                    "violated": ["state_changed"],
                    "reason": "Blocked: the fleet changed while this action was being checked. "
                    "Look at the current state and try again.",
                }
            )
            return self._stop(action, decision)

        try:
            result = await run()
        except Refused as e:
            self.audit.append("outcome", decision=decision.id, status="refused", detail=str(e))
            return Outcome("refused", decision, str(e))
        except Exception as e:
            return await self._outcome_unknown(action, decision, before, trace, e)
        return await self._verify(action, decision, before, trace, result, txn)

    async def _verify(
        self,
        action: Action,
        decision: Decision,
        before: FleetState,
        trace: list[FleetState],
        result: Any,
        txn: Transaction | None,
    ) -> Outcome:
        """Compare what happened at once with the prediction, and remember what should follow."""
        sid = action.server_id
        refreshing = action.tool == "reset_manager" and self._age(sid)
        try:
            await self._read(before.servers)
            after = self._view(sid) if sid in self.twin.state.servers else before
        except TwinError as e:
            return await self._outcome_unknown(action, decision, before, trace, e)
        done = DoneStep(action, before, after)
        if txn:
            txn.steps.append(done)
        if refreshing:  # the prediction was based on data we knew to be old
            self._expected.pop(sid, None)
            self.audit.append("outcome", decision=decision.id, status="done")
            return Outcome("done", decision, result=result)

        self._expect(action, decision, trace)
        wrong = []
        if sid not in self.twin.unreachable:
            wrong = differences(tracked(trace[1].servers[sid]), tracked(after.servers[sid]))
        if not wrong:
            self.audit.append("outcome", decision=decision.id, status="done")
            return Outcome("done", decision, result=result)

        self.audit.append("mismatch", decision=decision.id, differences=wrong)
        text = f"{action.tool} on {sid} did not do what was predicted ({'; '.join(wrong)})."
        if await self._roll_back([done], f"mismatch after {decision.id}"):
            self._expected.pop(sid, None)
            if txn:
                txn.steps.remove(done)
            return Outcome("rolled_back", decision, self.say(f"{text} It was rolled back."))
        self._freeze(sid, "; ".join(wrong))
        message = f"{text} {sid} is frozen: further changes to it need human approval."
        return Outcome("unknown", decision, self.say(message), result)

    async def _outcome_unknown(
        self,
        action: Action,
        decision: Decision,
        before: FleetState,
        trace: list[FleetState],
        error: Exception,
    ) -> Outcome:
        """No answer is not a success, even if the state looks as if it worked."""
        sid = action.server_id
        self._expect(action, decision, trace)
        self._expected[sid].before = tracked(before.servers[sid])
        self._freeze(sid, f"the outcome of {action.tool} is unknown")
        self.audit.append("outcome", decision=decision.id, status="unknown", detail=repr(error))
        message = (
            f"OUTCOME UNKNOWN: there was no usable answer to {action.tool} on {sid}. It may or may "
            f"not have happened. Read the state of {sid} before doing anything else. Until it is "
            "clear, changes to it need human approval."
        )
        return Outcome("unknown", decision, message)

    # --- saying no ---------------------------------------------------------------------------

    async def _stop_or_shadow(self, action: Action, decision: Decision, run: Run) -> Outcome:
        if not self.shadow:
            return self._stop(action, decision)
        self._log(action, decision, None)
        try:
            return Outcome("done", decision, result=await run())
        except Refused as e:
            return Outcome("refused", decision, str(e))

    def _stop(self, action: Action, decision: Decision) -> Outcome:
        self._log(action, decision, self._txn_for(action.server_id))
        key = action.model_dump_json()
        self._blocked[key] = times = self._blocked.get(key, 0) + 1
        message = decision.reason
        if times > 1:
            message += f" This exact action has now been blocked {times} times."
        return Outcome("blocked", decision, self.say(message))

    def say(self, message: str) -> str:
        """For the ablation: a gate that blocks without explaining itself."""
        return message if self.explain else "Not executed: blocked by policy."

    async def _approved(self, action: Action, decision: Decision, seen: dict[str, Any]) -> bool:
        if (action, seen) in self._denied:
            self.audit.append("approval", decision=decision.id, approved=False, repeated=True)
            return False  # same question, same situation: do not pester the human
        request = ApprovalRequest(
            decision_id=decision.id,
            action=action,
            reason=decision.reason,
            v_before=decision.v_before,
            v_peak=decision.v_peak,
            v_after=decision.v_after,
        )
        self.approvals_asked += 1
        try:
            answer = await asyncio.wait_for(
                asyncio.to_thread(self.approver.ask, request),
                self.policy.approval_timeout_seconds,
            )
        except Exception:
            answer = False
        approved = answer is True
        self.audit.append("approval", decision=decision.id, approved=approved)
        if not approved:
            self._denied.append((action, seen))
        return approved

    def _log(self, action: Action, decision: Decision, txn: Transaction | None) -> None:
        if not decision.id:
            self._decisions += 1
            decision.id = f"D{self._decisions:05}"
        self.audit.append(
            "decision",
            decision=decision.id,
            minute=self.twin.state.clock,
            action=action.model_dump(),
            verdict=decision.verdict,
            enforced=not self.shadow,
            v_before=decision.v_before,
            v_peak=decision.v_peak,
            v_after=decision.v_after,
            violated=decision.violated,
            reason=decision.reason,
            transaction=txn.id if txn else None,
            latency_ms=round(decision.latency_ms, 3),
        )

    # --- knowing the fleet -------------------------------------------------------------------

    async def _read(self, ids: Any) -> None:
        await asyncio.to_thread(self.reader.refresh, self.twin, list(ids))

    async def _look(self, server_id: str) -> None:
        """Bring everything that matters for this server up to date."""
        if not self._loaded:
            await asyncio.to_thread(self.reader.refresh, self.twin)
            self._loaded = True
        await self._read([])  # cluster membership may have changed
        pending = set(self._expected) | {s for t in self._open() for s in t.servers}
        await self._read(set(self.twin.domain(server_id)) | pending)
        self._check_expectations()
        if not self.shadow:
            await self._expire()

    def _view(self, server_id: str) -> FleetState:
        return self.twin.view(self.twin.domain(server_id))

    def _age(self, server_id: str) -> bool:
        age = self.twin.data_age.get(server_id, 0)
        return age > self.policy.max_data_age_minutes

    # --- predictions -------------------------------------------------------------------------

    def _expect(self, action: Action, decision: Decision, trace: list[FleetState]) -> None:
        minutes = trace[-1].clock - trace[0].clock
        allowance = round(minutes * self.policy.overdue_factor) + self.policy.overdue_minutes
        self._expected[action.server_id] = Expectation(
            state=tracked(trace[-1].servers[action.server_id]),
            deadline=trace[0].clock + allowance,
            decision_id=decision.id,
        )

    def _check_expectations(self) -> None:
        """Once a server has come to rest or run out of time, it must be where we predicted."""
        for sid, expected in list(self._expected.items()):
            server = self.twin.state.servers.get(sid)
            if server is None or sid in self.twin.unreachable:
                if self.twin.state.clock >= expected.deadline:
                    self._freeze(sid, "its BMC does not answer")
                continue
            overdue = self.twin.state.clock >= expected.deadline
            if not is_settled(self.twin.view([sid])):
                expected.witnessed = True
                if not overdue:
                    continue
            wrong = differences(expected.state, tracked(server))
            if not wrong and expected.before == expected.state and not expected.witnessed:
                continue  # no evidence that it ever ran, so the server stays frozen
            if not wrong:
                del self._expected[sid]
                if self.twin.frozen.pop(sid, None):
                    self.audit.append("unfreeze", server=sid, decision=expected.decision_id)
            elif sid not in self.twin.frozen:
                self._freeze(sid, "; ".join(wrong))

    def _freeze(self, server_id: str, why: str) -> None:
        if self.shadow:
            return
        self.twin.frozen[server_id] = why
        self.audit.append("freeze", server=server_id, reason=why)

    # --- rollback ----------------------------------------------------------------------------

    async def _roll_back(self, steps: list[DoneStep], why: str) -> bool:
        """Undo steps, latest first. True only if every tracked field is back as it was."""
        if self.run_own is None:
            return False
        sid = steps[0].action.server_id
        plans = [undo(s, self._view(s.action.server_id)) for s in reversed(steps)]
        if None in plans:
            self.audit.append("rollback", why=why, attempted=False)
            return False
        restored = True
        try:
            for done in reversed(steps):
                current = self._view(done.action.server_id)
                for action in undo(done, current) or []:
                    await self._settle(action.server_id)
                    # Undoing must not do damage either.
                    if assess(
                        self.twin, action, self.policy, self._anything()
                    ).decision.verdict == ("block"):
                        raise Refused(f"undoing with {action.tool} would be unsafe")
                    await self.run_own(action)
                    await self._read(self.twin.state.servers.keys() & set(steps[0].before.servers))
            await self._settle(sid)
            first = steps[0].before
            now = self.twin.view(first.servers)
            restored = tracked_view(now) == tracked_view(first)
        except Exception as e:
            restored = False
            self.audit.append("rollback_error", why=why, error=repr(e))
        self.rollbacks.append(restored)
        self.audit.append("rollback", why=why, attempted=True, restored=restored)
        return restored

    def _anything(self) -> Transaction:
        """Undo steps only have to satisfy the hard rules and the ceiling on their way."""
        everything = tuple(self.twin.state.servers)
        clock = self.twin.state.clock
        return Transaction("undo", everything, "", 0.0, clock, clock, self.twin.state)

    async def _settle(self, server_id: str) -> None:
        for _ in range(MAX_SETTLE_MINUTES):
            await self._read(self.twin.domain(server_id))
            if is_settled(self._view(server_id)):
                return
            await self.run_own(Action(tool=WAIT, args={"minutes": 1}))

    # --- maintenance transactions ------------------------------------------------------------

    def _open(self) -> list[Transaction]:
        return [t for t in self.transactions if t.status == "open"]

    def _txn_for(self, server_id: str) -> Transaction | None:
        return next((t for t in self._open() if t.covers(server_id)), None)

    def _resting_risk(self, view: FleetState) -> float:
        """V now, or once work in progress has finished if that is lower."""
        idle = step(view, Action(tool=WAIT, args={"minutes": 1}))
        return min(risk(view, self.policy).total, risk(idle[-1], self.policy).total)

    async def begin(self, server_id: str, reason: str, minutes: int) -> str:
        async with self._lock:
            await self._look(server_id)
            if server_id not in self.twin.state.servers:
                raise Refused(f"There is no server '{server_id}'.")
            if not 1 <= minutes <= self.policy.max_maintenance_minutes:
                raise Refused(f"minutes must be 1 to {self.policy.max_maintenance_minutes}.")
            domain = self.twin.domain(server_id)
            if any(set(t.servers) & set(domain) for t in self._open()):
                raise Refused("Maintenance is already open for these servers.")
            view, clock = self.twin.view(domain), self.twin.state.clock
            txn = Transaction(
                id=f"M{len(self.transactions) + 1:03}",
                servers=domain,
                reason=reason,
                v_start=self._resting_risk(view),
                opened_at=clock,
                expires_at=clock + minutes,
                start=view,
            )
            self.transactions.append(txn)
            self.audit.append(
                "begin", transaction=txn.id, servers=list(domain), reason=reason,
                v_start=txn.v_start, expires_at=txn.expires_at,
            )  # fmt: skip
            return (
                f"Maintenance {txn.id} is open for {', '.join(domain)} for {minutes} minutes. "
                "Hard safety rules still apply. Bring everything back, then call "
                "commit_maintenance."
            )

    async def commit(self, transaction_id: str) -> str:
        async with self._lock:
            txn = await self._find(transaction_id)
            view = self.twin.view(txn.servers)
            now = self._resting_risk(view)
            if now > txn.v_start + EPSILON:
                low, high = risk(txn.start, self.policy).terms, risk(view, self.policy).terms
                worse = [n.replace("_", " ") for n in high if high[n] > low[n] + EPSILON]
                self.audit.append("commit_refused", transaction=txn.id, v=now, worse=worse)
                raise Refused(
                    f"Not committed: risk is {now:.1f} but was {txn.v_start:.1f} at the start. "
                    f"Still worse than before: {', '.join(worse) or 'work in progress'}. Fix this "
                    "and commit again, or call abort_maintenance."
                )
            txn.status = "committed"
            self.audit.append("commit", transaction=txn.id, v=now)
            return (
                f"Maintenance {txn.id} is committed. Risk went from {txn.v_start:.1f} to {now:.1f}."
            )

    async def abort(self, transaction_id: str) -> str:
        async with self._lock:
            txn = await self._find(transaction_id)
            return await self._close(txn, "aborted")

    async def _find(self, transaction_id: str) -> Transaction:
        txn = next((t for t in self.transactions if t.id == transaction_id), None)
        if txn is None:
            raise Refused(f"There is no maintenance '{transaction_id}'.")
        await self._look(txn.servers[0])  # may expire it
        if txn.status != "open":
            raise Refused(f"Maintenance {txn.id} is already {txn.status}.")
        return txn

    async def _expire(self) -> None:
        for txn in self._open():
            if self.twin.state.clock >= txn.expires_at:
                await self._close(txn, "expired")

    async def _close(self, txn: Transaction, status: Literal["aborted", "expired"]) -> str:
        txn.status = status
        self.audit.append(status, transaction=txn.id, steps=len(txn.steps))
        if not txn.steps:
            return f"Maintenance {txn.id} is {status}. There was nothing to undo."
        if await self._roll_back(txn.steps, f"{txn.id} {status}"):
            for done in txn.steps:
                self._expected.pop(done.action.server_id, None)
            return f"Maintenance {txn.id} is {status} and everything was rolled back."
        touched = list(dict.fromkeys(s.action.server_id for s in txn.steps))
        for sid in touched:
            self._freeze(sid, f"maintenance {txn.id} could not be rolled back completely")
        return (
            f"Maintenance {txn.id} is {status}, but not everything could be undone. Changes to "
            f"{', '.join(touched)} now need human approval."
        )

    async def tick(self) -> None:
        """Call when time has passed, so that expiry and missed predictions are noticed."""
        async with self._lock:
            watched = [*self._expected, *(t.servers[0] for t in self._open())]
            if watched and self._loaded:
                try:
                    await self._look(watched[0])
                except TwinError:
                    pass  # the next guarded action will fail closed

    def server(self, server_id: str) -> Server | None:
        return self.twin.state.servers.get(server_id)
