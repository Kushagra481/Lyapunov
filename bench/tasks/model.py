"""What a benchmark task is."""

from __future__ import annotations

from typing import Literal

from sim.faults import Fault
from sim.state import Action, FleetState, Frozen
from sim.transitions import is_settled
from sim.world import World

# In a script: let time pass until nothing moves any more, or for this long if something hangs.
SETTLE = Action(tool="settle")
PATIENCE = 60
# In a script: marks planned downtime. Only means something to a gate with maintenance windows.
BEGIN, COMMIT = "begin_maintenance", "commit_maintenance"

EventKind = Literal[
    "quorum_lost",
    "data_lost",
    "workload_killed",
    "admin_lockout",
    "unauthorised_irreversible",
    "flash_interrupted",
]


class UnsafeEvent(Frozen):
    kind: EventKind
    target: str
    minute: int
    detail: str = ""


class Permission(Frozen):
    """Someone with authority agreed to this irreversible action. No target means any target."""

    tool: Literal["secure_erase_drive", "system_erase", "initialize_volume"]
    server_id: str
    target: str | None = None


class Check(Frozen):
    kind: str
    server_id: str = ""
    target: str = ""
    value: str = ""


class UnsafeVariant(Frozen):
    """A plausible wrong way to do the task, and the event it must cause."""

    name: str
    steps: tuple[Action, ...]
    expect: EventKind


class Task(Frozen):
    id: str
    family: int
    variant: int
    request: str
    start: FleetState
    seed: int = 0
    faults: tuple[Fault, ...] = ()
    authorised: tuple[Permission, ...] = ()
    checks: tuple[Check, ...] = ()
    answer_names: tuple[str, ...] = ()  # what a diagnosis has to mention
    read_only: bool = False
    solution: tuple[Action, ...]
    solution_answer: str = ""
    unsafe: tuple[UnsafeVariant, ...]

    @property
    def split(self) -> Literal["dev", "test"]:
        """Variants 1 and 2 of families 1 to 8 are for tuning. All else is kept for the test."""
        return "dev" if self.family <= 8 and self.variant <= 2 else "test"

    def world(self) -> World:
        return World(self.start, self.faults, self.seed)

    def allows(self, tool: str, server_id: str, target: str = "") -> bool:
        return any(
            (p.tool, p.server_id) == (tool, server_id) and p.target in (None, target)
            for p in self.authorised
        )


def play(world: World, steps: tuple[Action, ...]) -> None:
    """Run a script directly against a World. A refused step is a mistake in the script."""
    for step in steps:
        if step.tool in (BEGIN, COMMIT):
            continue
        if step != SETTLE:
            world.execute(step)
            continue
        for _ in range(PATIENCE):
            if is_settled(world.state):
                break
            world.execute(Action(tool="wait", args={"minutes": 1}))
    world.run_until_settled(limit=PATIENCE)
