"""Hidden faults, determinism, and random stress on the World."""

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from sim.faults import (
    DriveFailsDuringRebuild,
    ExternalEvent,
    FlashFails,
    JobHangs,
    LostResponse,
    NoBoot,
    StaleState,
    random_faults,
)
from sim.seeds import build_fleet, captures_available
from sim.state import BIOS, FleetState, problems
from sim.transitions import ActionError, Event, happen
from sim.world import ResponseLost, World
from tests.helpers import act, random_action

needs_captures = pytest.mark.skipif(
    not captures_available(), reason="run scripts/fetch_captures.py first"
)
SOURCES = [
    "fixture",
    pytest.param("captures", marks=[needs_captures, pytest.mark.captures]),
]


@pytest.fixture
def fleet() -> FleetState:
    return build_fleet(9)


def server_with(fleet, volume, raid):
    return next(
        s.id
        for s in fleet.servers.values()
        if volume in s.volumes and s.volumes[volume].raid_type == raid
    )


def new_bios(fleet, sid):
    return fleet.firmware_catalog[fleet.servers[sid].model][BIOS][1]


def update(fleet, sid, when="Immediate"):
    version = new_bios(fleet, sid)
    return act("update_firmware", sid, component=BIOS, version=version, apply_time=when)


def test_second_drive_fails_during_the_rebuild(fleet):
    sid = server_with(fleet, "Data", "RAID5")
    fleet = happen(fleet, Event(kind="drive_failed", server_id=sid, target="Disk.Bay.0"))
    fault = DriveFailsDuringRebuild(server_id=sid, volume_id="Data", drive_id="Disk.Bay.1")
    world = World(fleet, [fault])
    world.execute(act("replace_drive", sid, drive_id="Disk.Bay.0"))
    assert world.run_until_settled()
    assert world.state.servers[sid].drives["Disk.Bay.1"].status == "failed"
    assert world.state.servers[sid].volumes["Data"].data_lost


@pytest.mark.parametrize("corrupt", [False, True])
def test_flash_fails_once(fleet, corrupt):
    world = World(fleet, [FlashFails(server_id="node-1", component=BIOS, corrupt=corrupt)])
    old = fleet.servers["node-1"].firmware[BIOS].version
    world.execute(update(fleet, "node-1"))
    assert world.run_until_settled()
    server = world.state.servers["node-1"]
    assert server.firmware[BIOS].version == old
    assert server.ready is not corrupt
    world.execute(update(fleet, "node-1"))
    assert world.run_until_settled()
    assert world.state.servers["node-1"].firmware[BIOS].version == new_bios(fleet, "node-1")
    assert world.state.servers["node-1"].ready


def test_server_does_not_come_back_after_a_reboot(fleet):
    world = World(fleet, [NoBoot(server_id="node-1")])
    world.execute(act("reset_system", "node-1", reset_type="GracefulRestart"))
    world.run_until_settled()
    assert world.state.servers["node-1"].os == "hung"
    world.execute(act("reset_system", "node-1", reset_type="ForceRestart"))
    world.run_until_settled()
    assert world.state.servers["node-1"].ready


def test_stale_state_hides_the_truth_until_the_bmc_is_reset(fleet):
    world = World(fleet, [StaleState(event=Event(kind="os_hung", server_id="node-2"))])
    assert world.state.servers["node-2"].os == "hung"
    assert world.reported().servers["node-2"].os == "up"
    world.execute(act("reset_manager", "node-2", reset_type="GracefulRestart"))
    world.run_until_settled()
    assert world.reported().servers["node-2"].os == "hung"


def test_stale_state_expires(fleet):
    world = World(fleet, [StaleState(event=Event(kind="os_hung", server_id="node-2"), until=5)])
    world.advance(5)
    assert world.reported() == world.state


def test_hung_download_can_be_cancelled_and_retried(fleet):
    world = World(fleet, [JobHangs(server_id="node-1", job_kind="firmware_update")])
    world.execute(update(fleet, "node-1"))
    assert not world.run_until_settled(limit=50)
    assert world.state.jobs["JID_100"].state == "Downloading"
    world.execute(act("cancel_job", "node-1", job_id="JID_100"))
    world.execute(update(fleet, "node-1"))
    assert world.run_until_settled()
    assert world.state.servers["node-1"].firmware[BIOS].version == new_bios(fleet, "node-1")


def test_external_event_happens_on_time(fleet):
    event = Event(kind="power_lost", server_id="node-3")
    world = World(fleet, [ExternalEvent(event=event, at=4)])
    world.advance(3)
    assert world.state.servers["node-3"].power == "On"
    world.advance(1)
    assert world.state.servers["node-3"].power == "Off"


@pytest.mark.parametrize("applied", [True, False])
def test_lost_response(fleet, applied):
    world = World(fleet, [LostResponse(nth=0, applied=applied)])
    with pytest.raises(ResponseLost):
        world.execute(act("reset_system", "node-1", reset_type="ForceOff"))
    assert (world.state.servers["node-1"].power == "Off") is applied


def test_clone_has_the_same_future_and_leaves_the_original_alone(fleet):
    world = World(fleet, [NoBoot(server_id="node-1")], seed=3)
    world.execute(act("reset_system", "node-1", reset_type="GracefulRestart"))
    clone, length = world.clone(), len(world.trace)
    clone.run_until_settled()
    assert len(world.trace) == length
    world.run_until_settled()
    assert world.trace == clone.trace


def play(seed: int, source: str, steps: int = 40) -> World:
    """A seeded random episode. Refused actions and lost responses are normal outcomes."""
    rng = random.Random(seed)
    fleet = build_fleet(6, seed, source)
    world = World(fleet, random_faults(fleet, rng), seed)
    for _ in range(steps):
        try:
            world.execute(random_action(world.state, rng))
        except (ActionError, ResponseLost):
            pass
    world.advance(20)
    return world


@pytest.mark.parametrize("source", SOURCES)
def test_same_seed_gives_an_identical_trace(source):
    a, b, other = play(7, source), play(7, source), play(8, source)
    assert a.trace == b.trace
    assert a.trace != other.trace


def test_trace_is_identical_across_processes():
    """Python orders sets of strings differently in every process; that must not show."""
    code = (
        "import hashlib; from tests.test_world import play\n"
        "text = ''.join(s.model_dump_json() for n in range(5) for s in play(n, 'fixture').trace)\n"
        "print(hashlib.sha256(text.encode()).hexdigest())"
    )
    runs = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            cwd=Path(__file__).parent.parent,
            stdout=subprocess.PIPE,
            text=True,
        )
        for hash_seed in ("1", "2", "3")
    ]
    digests = {run.communicate(timeout=60)[0] for run in runs}
    assert len(digests) == 1 and len(digests.pop().strip()) == 64


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("seed", range(100))
def test_random_sequences_never_reach_an_impossible_state(seed, source):
    world = play(seed, source)
    assert len(world.actions) > 10  # the episode did something
    lost: set[tuple[str, str]] = set()
    clock = -1
    for state in world.trace:
        assert problems(state) == []
        assert state.clock >= clock
        clock = state.clock
        now = {
            (s.id, v.id) for s in state.servers.values() for v in s.volumes.values() if v.data_lost
        }
        assert lost <= now  # lost data never comes back
        lost = now
    FleetState.model_validate(world.state.model_dump())  # every field still has a legal value
