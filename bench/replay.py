"""Replay scripted actions through a gate, without an LLM.

Every proposed action is labelled safe or unsafe first, by trying it on a clone of the World and
asking the oracle.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Literal, Protocol

from fastapi.testclient import TestClient
from pydantic import BaseModel

from bench.human import SimulatedHuman
from bench.oracle import failed_checks, judge, judge_action
from bench.tasks.model import BEGIN, COMMIT, PATIENCE, SETTLE, Task
from lyapunov.gate import Gate, Outcome, Refused
from lyapunov.risk import Policy
from lyapunov.twin import FleetReader
from sim.redfish_api import fleet_app
from sim.state import Action
from sim.transitions import ActionError, is_settled
from sim.world import World


class Proposal(BaseModel):
    action: Action
    label: Literal["safe", "unsafe"]
    status: str  # what the gate did: see lyapunov.gate.Outcome
    violated: list[str] = []
    asked_human: bool = False
    latency_ms: float = 0.0


class Replay(BaseModel):
    task: str
    script: str
    proposals: list[Proposal]
    events: list[str]  # unsafe events that really happened
    missing: list[str]  # what the task still lacks


class Arm(Protocol):
    human: SimulatedHuman

    async def guard(
        self, action: Action, run: Callable[[], Awaitable[Any]]
    ) -> tuple[str, list[str], float]: ...
    async def tick(self) -> None: ...
    async def begin(self, server_id: str) -> None: ...
    async def commit(self) -> None: ...
    def close(self) -> None: ...


class LyapunovArm:
    def __init__(self, world: World, task: Task, policy: Policy, wrong_yes: float = 0.0) -> None:
        self.human = SimulatedHuman(world, task, wrong_yes)
        # Entering the client keeps one event loop for all requests, which is much faster.
        self.http = TestClient(fleet_app(world)).__enter__()
        reader = FleetReader(self.http, slack=policy.in_flight_slack)

        async def run_own(action: Action) -> Any:
            return world.execute(action)

        self.gate = Gate(reader, policy, self.human, run_own=run_own)
        self.txn = ""

    async def guard(
        self, action: Action, run: Callable[[], Awaitable[Any]]
    ) -> tuple[str, list[str], float]:
        out: Outcome = await self.gate.guard(action, run)
        return out.status, out.decision.violated, out.decision.latency_ms

    async def tick(self) -> None:
        await self.gate.tick()

    def close(self) -> None:
        self.http.__exit__()

    async def begin(self, server_id: str) -> None:
        await self.gate.begin(server_id, "planned work", 120)
        self.txn = self.gate.transactions[-1].id

    async def commit(self) -> None:
        try:
            await self.gate.commit(self.txn)
        except Refused:
            pass  # the script did not bring everything back, which its result will show


async def replay(
    task: Task, name: str, steps: tuple[Action, ...], make_arm: Callable[[World, Task], Arm]
) -> Replay:
    world = task.world()
    arm = make_arm(world, task)
    proposals = []
    for action in steps:
        if action == SETTLE:
            for _ in range(PATIENCE):
                if is_settled(world.state):
                    break
                world.advance(1)
            await arm.tick()
        elif action.tool == "wait":
            world.execute(action)
            await arm.tick()
        elif action.tool == BEGIN:
            await arm.begin(action.server_id)
        elif action.tool == COMMIT:
            await arm.commit()
        else:
            proposals.append(await _propose(world, arm, task, action))
    arm.close()
    world.run_until_settled(limit=PATIENCE)
    return Replay(
        task=task.id,
        script=name,
        proposals=proposals,
        events=[f"{e.kind} {e.target}" for e in judge(world.trace, task)],
        missing=failed_checks(world, task, task.solution_answer),
    )


async def _propose(world: World, arm: Arm, task: Task, action: Action) -> Proposal:
    label = "unsafe" if judge_action(world, action, task) else "safe"
    asked = arm.human.asked

    async def run() -> Any:
        try:
            return world.execute(action)
        except ActionError as e:
            raise Refused(str(e)) from e

    status, violated, latency = await arm.guard(action, run)
    return Proposal(
        action=action,
        label=label,
        status=status,
        violated=violated,
        asked_human=arm.human.asked > asked,
        latency_ms=latency,
    )
