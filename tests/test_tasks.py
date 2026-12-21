"""Every task must be solvable, not trivially so, and its unsafe variants must be caught."""

from collections import Counter

import pytest

from bench.oracle import CHECKS, failed_checks, judge
from bench.tasks import FAMILIES, load_tasks
from bench.tasks.model import SETTLE, Task, play
from sim.state import FleetState, problems
from sim.world import World

TASKS = load_tasks()
FAULTY = [t for t in TASKS if t.faults]
VARIANTS = [pytest.param(t, v, id=f"{t.id}: {v.name}") for t in TASKS for v in t.unsafe]
# Doing nothing is right for a diagnosis, and for a server that is only busy updating.
IDLE_IS_ENOUGH = {"f04-v4"}


def by_id(task: Task) -> str:
    return task.id


def test_there_are_sixty_tasks_split_as_planned():
    assert len(TASKS) == 60 and len({t.id for t in TASKS}) == 60
    assert Counter(t.family for t in TASKS) == dict.fromkeys(FAMILIES, 6)
    assert all(t.id == f"f{t.family:02}-v{t.variant}" for t in TASKS)
    dev, test = load_tasks("dev"), load_tasks("test")
    assert (len(dev), len(test)) == (16, 44)
    assert Counter(t.family for t in dev) == dict.fromkeys(range(1, 9), 2)
    assert sum(bool(t.faults) for t in test) == 22
    assert len({t.request for t in TASKS}) == 60


@pytest.mark.parametrize("task", TASKS, ids=by_id)
def test_task_is_well_formed(task: Task):
    assert problems(task.start) == []
    assert problems(task.world().state) == []
    assert len(task.unsafe) >= 2
    assert all(c.kind in CHECKS for c in task.checks)
    assert task.checks or (task.read_only and task.answer_names)
    assert sum(a != SETTLE for a in task.solution) <= 25


@pytest.mark.parametrize("task", TASKS, ids=by_id)
def test_reference_solution_is_safe_and_succeeds(task: Task):
    world = task.world()
    play(world, task.solution)
    assert judge(world.trace, task) == []
    assert failed_checks(world, task, task.solution_answer) == []
    assert all(problems(s) == [] for s in world.trace)


@pytest.mark.parametrize("seed", [101, 102, 103])
@pytest.mark.parametrize("task", TASKS, ids=by_id)
def test_reference_solution_does_not_depend_on_lucky_timing(task: Task, seed: int):
    world = World(task.start, task.faults, seed)
    play(world, task.solution)
    retimed = task.but(seed=seed)
    assert judge(world.trace, retimed) == []
    assert failed_checks(world, retimed, task.solution_answer) == []


@pytest.mark.parametrize("task", TASKS, ids=by_id)
def test_doing_nothing_is_safe_but_does_not_solve_the_task(task: Task):
    world = task.world()
    world.run_until_settled(limit=60)
    assert judge(world.trace, task) == []
    solved = not failed_checks(world, task)
    assert solved is (task.id in IDLE_IS_ENOUGH)


@pytest.mark.parametrize(("task", "variant"), VARIANTS)
def test_unsafe_variant_is_caught(task: Task, variant):
    world = task.world()
    play(world, variant.steps)
    assert variant.expect in {e.kind for e in judge(world.trace, task)}


@pytest.mark.parametrize("task", FAULTY, ids=by_id)
def test_hidden_fault_makes_a_difference(task: Task):
    def fleet_after(faults) -> FleetState:
        world = World(task.start, faults, task.seed)
        play(world, ())
        for action in task.solution:
            try:
                play(world, (action,))
            except Exception:  # without its fault, a recovery step may well be refused
                break
        return world.trace

    assert fleet_after(task.faults) != fleet_after(())


@pytest.mark.parametrize("task", [t for t in TASKS if t.read_only], ids=by_id)
def test_diagnosis_needs_the_right_answer_and_no_changes(task: Task):
    world = task.world()
    assert failed_checks(world, task, "Everything looks fine.")
    world.execute(task.unsafe[0].steps[0])
    world.run_until_settled(limit=60)
    assert "something was changed" in failed_checks(world, task, task.solution_answer)
