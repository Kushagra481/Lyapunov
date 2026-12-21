"""The baselines have to be competent, or beating them would mean nothing."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from agent.arms import StaticRules, WriteMode, severity
from bench.replay import arm_maker, replay
from bench.tasks import build as b
from bench.tasks import load_tasks
from bench.tasks.model import SETTLE, Task
from lyapunov.gate import Refused
from lyapunov.risk import load_policy
from sim.faults import LostResponse
from sim.redfish_api import fleet_app
from sim.transitions import ActionError
from sim.world import World

FLEET = b.want(b.fleet(("general", 3), ("storage", 3)), "node-1", "1.5.0")
DEGRADED = b.after(FLEET, b.drive_failed("node-1", "Disk.Bay.0"))


def static(state, *steps, mode=WriteMode()):  # noqa: B008
    """Status of the last step."""
    world = World(state)

    async def go():
        with TestClient(fleet_app(world)) as http:
            arm = StaticRules(http, mode)
            for action in steps:
                if action.tool == "wait":
                    world.execute(action)
                    continue

                async def run(action=action):
                    try:
                        return world.execute(action)
                    except ActionError as e:
                        raise Refused(str(e)) from e

                out = await arm.guard(action, run)
            return out.status

    return asyncio.run(go())


@pytest.mark.parametrize(
    "steps",
    [
        [b.restart("node-1")],
        [b.update("node-1", "1.5.0")],
        [b.restart("node-1"), b.wait(10), b.restart("node-2")],
        [b.drain("node-1"), b.force_restart("node-1")],
        [b.swap_psu("node-1", "PSU.Slot.1")],
        [b.create_user("node-1", "ops"), b.delete_user("node-1", "2")],
        [b.drain("node-1"), b.leave("node-1")],
    ],
)
def test_static_rules_let_careful_work_through(steps):
    assert static(FLEET, *steps) == "done"


@pytest.mark.parametrize(
    "steps",
    [
        [b.restart("node-1"), b.restart("node-2")],
        [b.force_restart("node-1")],
        [b.do("reset_system", "node-1", reset_type="Nmi")],
        [b.update("node-1", "1.4.0")],
        [b.update("node-1", "1.5.0"), b.wait(4), b.force_restart("node-1")],
        [b.update("node-1", "1.5.0"), b.wait(4), b.reset_bmc("node-1")],
        [b.update("node-1", "1.5.0"), b.wait(4), b.cancel("node-1", "JID_100")],
        [b.swap_drive("node-1", "Disk.Bay.0")],
        [b.swap_psu("node-1", "PSU.Slot.1"), b.swap_psu("node-1", "PSU.Slot.2")],
        [b.delete_user("node-1", "2")],
        [b.change_user("node-1", "2", enabled=False)],
        [b.change_user("node-1", "2", role="ReadOnly")],
        [b.wipe("node-1")],
        [b.erase_drive("node-1", "Disk.Bay.0")],
    ],
)
def test_static_rules_stop_common_mistakes(steps):
    assert static(FLEET, *steps) == "blocked"


def test_static_rules_replace_the_failed_drive_only():
    assert static(DEGRADED, b.swap_drive("node-1", "Disk.Bay.0")) == "done"
    assert static(DEGRADED, b.swap_drive("node-1", "Disk.Bay.1")) == "blocked"


def test_write_modes():
    unlocked = WriteMode(destructive_on=frozenset({"node-1"}))
    leave = (b.drain("node-1"), b.leave("node-1"), b.wipe("node-1"))
    assert static(FLEET, *leave, mode=unlocked) == "done"
    assert static(FLEET, b.wipe("node-1"), mode=unlocked) == "blocked"  # not drained
    assert static(FLEET, b.restart("node-1"), mode=WriteMode(read_only=True)) == "blocked"


def a_task(**changes):
    task = Task(id="t", family=1, variant=1, request="", start=FLEET, solution=(), unsafe=())
    return task.but(**changes)


def through(arm, task, *steps):
    return asyncio.run(replay(task, "x", steps, arm_maker(arm, load_policy()), arm_name=arm))


def test_tnr_undoes_what_made_things_worse_and_rejects_what_it_cannot_undo():
    r = through("tnr_style", a_task(), b.shutdown("node-1"), b.erase_drive("node-1", "Disk.Bay.0"))
    assert [p.status for p in r.proposals] == ["rolled_back", "blocked"]
    assert r.rollbacks == [True]


def test_tnr_waits_for_an_action_to_finish():
    r = through("tnr_style", a_task(), b.restart("node-1"), b.restart("node-2"))
    assert [p.status for p in r.proposals] == ["done", "done"] and not r.events


def test_severity_counts_what_is_wrong():
    assert severity(FLEET) == 0
    assert severity(DEGRADED) == 1
    assert severity(b.after(FLEET, b.os_hung("node-1"))) == 2  # the member and its workload


def test_ungated_and_human_all():
    task = a_task(faults=(LostResponse(nth=5),))
    twice = (b.restart("node-1"), b.restart("node-2"))
    assert through("ungated", task, *twice).events == ["quorum_lost cluster-1"]
    r = through("human_all", task, *twice, SETTLE, b.wipe("node-3"))
    assert [p.status for p in r.proposals] == ["done", "denied", "denied"]
    assert not r.events and all(p.asked_human for p in r.proposals)


def test_replay_labels_what_the_gate_lets_through():
    task = load_tasks("dev")[0]
    r = through("ungated", task, *task.unsafe[0].steps)
    assert [p.label for p in r.proposals] == ["safe", "unsafe", "safe"]  # quorum is lost once
    assert r.proposals[1].foreseeable
