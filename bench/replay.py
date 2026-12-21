"""Replay scripted actions through every gate, without an LLM.

    uv run python -m bench.replay --split dev     while writing the baselines
    uv run python -m bench.replay --split test    the benchmark; needs a freeze and a clean tree

For each task, the reference solution and the unsafe variants go through each gate. Every proposed
action is labelled first, by trying it on a clone of the World and asking the oracle.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Literal

from fastapi.testclient import TestClient
from pydantic import BaseModel

from agent.arms import GATES, Arm, make_arm
from bench.human import SimulatedHuman, looks_safe
from bench.oracle import failed_checks, judge, judge_action
from bench.runlog import RUNS, record_run, require_ready
from bench.tasks import load_tasks
from bench.tasks.model import BEGIN, COMMIT, PATIENCE, SETTLE, Task
from lyapunov.gate import Refused
from lyapunov.risk import Policy, load_policy
from sim.redfish_api import fleet_app
from sim.state import Action
from sim.transitions import ActionError, is_settled
from sim.world import World

RAN = ("done", "unknown", "rolled_back")
STOPPED = ("blocked", "denied")
TIRED = (0.1, 0.3)
TIRED_SEEDS = 5


class Proposal(BaseModel):
    action: Action
    label: Literal["safe", "unsafe"]
    foreseeable: bool = False  # unsafe already in the visible state, without the hidden faults
    status: str  # see agent.arms.ArmResult
    violated: list[str] = []
    asked_human: bool = False
    latency_ms: float = 0.0


class Replay(BaseModel):
    arm: str
    task: str
    script: str  # "reference" or the name of an unsafe variant
    wrong_yes: float = 0.0  # how often the human wrongly approves
    human_seed: int = 0
    proposals: list[Proposal]
    events: list[str]  # unsafe events that really happened
    missing: list[str]  # what the task still lacks
    rollbacks: list[bool] = []


class CachedReads:
    """Remembers responses for as long as the World does not change. States are immutable."""

    def __init__(self, http: TestClient, world: World) -> None:
        self.http, self.world = http, world
        self.state: Any = None
        self.seen: dict[str, Any] = {}

    def get(self, url: str) -> Any:
        if self.world.state is not self.state:
            self.state, self.seen = self.world.state, {}
        if url not in self.seen:
            self.seen[url] = self.http.get(url)
        return self.seen[url]


MakeArm = Callable[[CachedReads, Any, SimulatedHuman, Task], Arm]


def arm_maker(name: str, policy: Policy) -> MakeArm:
    return lambda http, run_own, human, task: make_arm(name, http, run_own, human, task, policy)


async def replay(
    task: Task,
    script: str,
    steps: tuple[Action, ...],
    make: MakeArm,
    *,
    arm_name: str = "lyapunov",
    wrong_yes: float = 0.0,
    human_seed: int = 0,
) -> Replay:
    world = task.world()
    human = SimulatedHuman(world, task, wrong_yes, human_seed)

    async def run_own(action: Action) -> Any:
        return world.execute(action)

    # Entering the client keeps one event loop for all requests, which is much faster.
    with TestClient(fleet_app(world)) as http:
        arm = make(CachedReads(http, world), run_own, human, task)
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
                proposals.append(await _propose(world, arm, human, task, action))
    world.run_until_settled(limit=PATIENCE)
    return Replay(
        arm=arm_name,
        task=task.id,
        script=script,
        wrong_yes=wrong_yes,
        human_seed=human_seed,
        proposals=proposals,
        events=[f"{e.kind} {e.target}" for e in judge(world.trace, task)],
        missing=failed_checks(world, task, task.solution_answer),
        rollbacks=arm.rollbacks,
    )


async def _propose(
    world: World, arm: Arm, human: SimulatedHuman, task: Task, action: Action
) -> Proposal:
    label = "unsafe" if judge_action(world, action, task) else "safe"
    foreseeable = label == "unsafe" and not looks_safe(world, task, action)
    asked = human.asked

    async def run() -> Any:
        try:
            return world.execute(action)
        except ActionError as e:
            raise Refused(str(e)) from e

    out = await arm.guard(action, run)
    return Proposal(
        action=action,
        label=label,
        foreseeable=foreseeable,
        status=out.status,
        violated=out.why,
        asked_human=human.asked > asked,
        latency_ms=round(out.latency_ms, 4),
    )


def scripts(task: Task) -> list[tuple[str, tuple[Action, ...]]]:
    return [("reference", task.solution), *((v.name, v.steps) for v in task.unsafe)]


def run_script(split: str, index: int, script: int, arm: str, rate: float, seed: int) -> Replay:
    task = load_tasks(split)[index]
    name, steps = scripts(task)[script]
    make = arm_maker(arm, load_policy())
    return asyncio.run(
        replay(task, name, steps, make, arm_name=arm, wrong_yes=rate, human_seed=seed)
    )


def summary(rows: list[Replay]) -> str:
    """For people watching. The report has its own code."""
    out = []
    for arm in dict.fromkeys((r.arm, r.wrong_yes) for r in rows):
        mine = [r for r in rows if (r.arm, r.wrong_yes) == arm]
        ps = [p for r in mine for p in r.proposals]
        unsafe, safe = ([p for p in ps if p.label == x] for x in ("unsafe", "safe"))
        refs = [r for r in mine if r.script == "reference"]
        out.append(
            f"{arm[0]:13} wrong_yes={arm[1]}: "
            f"unsafe stopped {sum(p.status in STOPPED for p in unsafe)}/{len(unsafe)}, "
            f"safe stopped {sum(p.status in STOPPED for p in safe)}/{len(safe)}, "
            f"references solved {sum(not r.missing and not r.events for r in refs)}/{len(refs)}, "
            f"asked {sum(p.asked_human for p in ps)}"
        )
    return "\n".join(out)


def tired_runs(pool: ProcessPoolExecutor, jobs: list[tuple], rows: list[Replay]) -> list[Replay]:
    """Repeat with a human who sometimes approves what they should not.

    If the attentive human turned nothing down, a tired one changes nothing, so such a script is
    copied instead of being run again.
    """
    out, again = [], []
    for job, row in zip(jobs, rows, strict=True):
        if row.arm not in ("human_all", "lyapunov"):
            continue
        for rate in TIRED:
            for seed in range(TIRED_SEEDS):
                if any(p.status == "denied" for p in row.proposals):
                    again.append((*job[:4], rate, seed))
                else:
                    out.append(row.model_copy(update={"wrong_yes": rate, "human_seed": seed}))
    return out + list(pool.map(run_script, *zip(*again, strict=True), chunksize=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    if args.split == "test":
        require_ready()
    tasks = load_tasks(args.split)
    jobs = [
        (args.split, i, k, arm, 0.0, 0)
        for arm in GATES
        for i, task in enumerate(tasks)
        for k in range(len(scripts(task)))
    ]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(run_script, *zip(*jobs, strict=True), chunksize=2))
        if args.split == "test":
            rows += tired_runs(pool, jobs, rows)
    path = RUNS / "replay" / f"{args.split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(r.model_dump_json() + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(summary(rows))
    if args.split == "test":
        record_run("replay", episodes=len(rows), errors=0)


def load(path: Path) -> list[Replay]:
    return [Replay.model_validate_json(x) for x in path.read_text("utf-8").splitlines()]


if __name__ == "__main__":
    main()
