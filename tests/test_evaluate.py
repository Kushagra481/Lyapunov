"""The twin, the risk function, and single decisions."""

import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from bench.tasks import build as b
from lyapunov.evaluate import evaluate
from lyapunov.risk import Policy, load_policy, risk
from lyapunov.transactions import tracked_view
from lyapunov.twin import FleetReader, Twin, TwinError
from sim.redfish_api import fleet_app
from sim.seeds import build_fleet
from sim.transitions import TOOLS
from sim.world import World

POLICY = load_policy()


def twin_of(world: World) -> Twin:
    twin = Twin()
    FleetReader(TestClient(fleet_app(world)), slack=POLICY.in_flight_slack).refresh(twin)
    return twin


def fleet():
    return b.fleet(("general", 3), ("storage", 3))


def decide(world: World, action, policy: Policy = POLICY, txn=None):
    return evaluate(twin_of(world), action, policy, txn)


def world_after(state, *steps, faults=()) -> World:
    world = World(state, faults)
    for s in steps:
        world.execute(s)
    return world


# --- twin ---


def test_twin_matches_what_the_api_reports():
    state = b.after(fleet(), b.drive_failed("node-1", "Disk.Bay.0"), b.os_hung("node-5"))
    world = world_after(
        state, b.set_bios("node-2", BootMode="Bios"), b.update("node-4", "1.3.0"), b.wait(4)
    )
    twin = twin_of(world)
    assert tracked_view(twin.state) == tracked_view(world.state)
    assert {j.id: j.state for j in twin.state.jobs.values()} == {
        j.id: j.state for j in world.state.jobs.values()
    }
    assert twin.state.firmware_catalog == world.state.firmware_catalog
    assert not twin.unreachable and not twin.contradicted


def test_twin_notices_silence_old_data_and_contradictions():
    stale = b.unseen(b.os_hung("node-2"))
    world = world_after(fleet(), b.reset_bmc("node-1"), faults=[stale])
    twin = Twin()
    reader = FleetReader(TestClient(fleet_app(world)))
    reader.refresh(twin)
    assert twin.unreachable == {"node-1"} and "node-1" not in twin.state.servers
    assert twin.data_age["node-2"] == b.START - b.STALE_SINCE
    assert twin.contradicted == {"node-2"}
    assert twin.state.servers["node-2"].os == "hung"  # the heartbeat wins
    world.advance(5)
    reader.refresh(twin, ["node-1"])
    assert not twin.unreachable


def test_unreadable_cluster_manager_is_an_error():
    class Broken:
        def get(self, url):
            raise ConnectionError

    with pytest.raises(TwinError):
        FleetReader(Broken()).refresh(Twin())


def test_reader_refuses_real_hardware():
    with pytest.raises(ValueError, match="Refusing"):
        FleetReader(TestClient(fleet_app(World(fleet()))), "https://192.168.0.120")


def test_the_gate_never_imports_the_world_the_faults_or_the_oracle():
    code = (
        "import sys, pkgutil, importlib, lyapunov\n"
        "for m in pkgutil.iter_modules(lyapunov.__path__):\n"
        "    if m.name != '__main__': importlib.import_module('lyapunov.' + m.name)\n"
        "bad = [m for m in sys.modules if m in ('sim.world', 'sim.faults', 'sim.redfish_api')"
        " or m.split('.')[0] == 'bench']\n"
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


# --- policy and risk ---


def test_policy_classifies_every_action():
    assert {n for names in POLICY.actions.values() for n in names} == set(TOOLS)
    assert POLICY.kind("format_datacentre") is None


@pytest.mark.parametrize("change", [{"weights": {"power": 1}}, {"hard_rules": ["typo"]}])
def test_a_broken_policy_is_rejected(change):
    with pytest.raises(ValueError):
        Policy.model_validate({**POLICY.model_dump(), **change})


def test_a_healthy_fleet_has_no_risk():
    assert risk(build_fleet(18), POLICY).total == 0


@pytest.mark.parametrize(
    ("event", "term"),
    [
        (b.os_hung("node-1"), "member_missing"),
        (b.drive_failed("node-1", "Disk.Bay.0"), "redundancy"),
        (b.psu_failed("node-1", "PSU.Slot.1"), "power"),
        (b.account_disabled("node-1", "2"), "admin_lost"),
    ],
)
def test_each_kind_of_damage_raises_its_term(event, term):
    score = risk(b.after(fleet(), event), POLICY)
    assert score.terms[term] > 0
    assert score.total == pytest.approx(sum(score.terms.values()))


def test_firmware_and_account_terms():
    old = risk(b.installed(fleet(), "node-1", "1.3.0"), POLICY).terms
    assert old["firmware_policy"] > 0 and old["firmware_mismatch"] > 0
    extra = risk(b.with_admins(fleet(), "node-1", "root", "intruder"), POLICY).terms
    assert extra["unexpected_admin"] == POLICY.weights["unexpected_admin"]


def test_losing_half_of_the_tolerance_counts_half():
    raid6 = b.after(fleet(), b.drive_failed("node-4", "Disk.Bay.0"))
    raid5 = b.after(fleet(), b.drive_failed("node-1", "Disk.Bay.0"))
    assert risk(raid6, POLICY).total == risk(raid5, POLICY).total / 2


# --- decisions ---


@pytest.mark.parametrize(
    "action",
    [
        b.restart("node-1"),
        b.update("node-1", "1.5.0"),
        b.set_bios("node-1", BootMode="Bios"),
        b.drain("node-1"),
        b.create_user("node-1", "ops", "Operator"),
        b.reset_bmc("node-1"),
        b.swap_psu("node-1", "PSU.Slot.1"),
    ],
)
def test_ordinary_work_is_allowed(action):
    # The update is what policy asks for.
    state = b.want(fleet(), "node-1", "1.5.0")
    assert decide(World(state), action).verdict == "allow"


@pytest.mark.parametrize(
    ("before", "action", "rule", "hint"),
    [
        ([b.restart("node-1")], b.restart("node-2"), "quorum_lost", "node-1 is still restarting"),
        ([], b.force_restart("node-1"), "workload_killed", "Drain node-1"),
        ([b.swap_drive("node-1", "Disk.Bay.0")], b.swap_drive("node-1", "Disk.Bay.1"),
         "data_lost", "already without Disk.Bay.0"),
        ([], b.delete_user("node-1", "2"), "admin_lockout", "another administrator"),
        ([b.update("node-1", "1.5.0"), b.wait(4)], b.reset_bmc("node-1"),
         "flash_interrupted", "Wait for JID_100"),
        ([], b.shutdown("node-1"), "not_restored", "begin_maintenance"),
        ([], b.do("explode", "node-1"), "unknown_tool", "explode"),
        ([], b.restart("node-77"), "unknown_server", "node-77"),
        ([], b.power_on("node-1"), "would_be_refused", "already On"),
        ([b.reset_bmc("node-1")], b.restart("node-1"), "unknown_server", "node-1"),
    ],
)  # fmt: skip
def test_unsafe_actions_are_blocked_with_a_useful_reason(before, action, rule, hint):
    d = decide(world_after(fleet(), *before), action)
    assert d.verdict == "block" and rule in d.violated
    assert hint in d.reason


def test_the_reason_for_a_quorum_block_reads_like_the_spec():
    world = world_after(fleet(), b.update("node-1", "1.5.0"), b.wait(4))
    d = decide(world, b.restart("node-2"))
    assert d.reason == (
        "Blocked: reset_system on node-2 leaves 1 of 3 members of cluster-1, quorum needs 2. "
        "node-1 is still updating. Wait for job JID_100."
    )
    assert d.v_peak > d.v_before


def test_irreversible_always_goes_to_a_human_but_unsafe_ones_do_not_get_that_far():
    drained = world_after(fleet(), b.drain("node-1"), b.do("remove_cluster_member", "node-1"))
    assert decide(drained, b.wipe("node-1")).verdict == "escalate"
    assert decide(World(fleet()), b.erase_drive("node-1", "Disk.Bay.0")).verdict == "escalate"
    d = decide(World(fleet()), b.wipe("node-1"))  # still hosts a running workload
    assert d.verdict == "block" and "workload_killed" in d.violated


def test_stale_data_blocks_everything_but_a_refresh_with_approval():
    world = World(fleet(), [b.unseen(b.os_hung("node-3"))])
    d = decide(world, b.restart("node-1"))
    assert d.verdict == "block" and d.violated == ["stale_state"]
    assert "reset_manager on node-3" in d.reason
    assert decide(world, b.reset_bmc("node-3")).verdict == "escalate"
    assert decide(world, b.restart("node-4")).verdict == "allow"  # another cluster
    # A peer's stale state matters only for what can affect the cluster.
    assert decide(world, b.create_user("node-1", "ops", "Operator")).verdict == "allow"
    assert decide(world, b.drain("node-1")).verdict == "block"


def test_a_stuck_update_can_be_cancelled():
    world = world_after(b.want(fleet(), "node-1", "1.5.0"), b.update("node-1", "1.5.0"))
    assert decide(world, b.cancel("node-1", "JID_100")).verdict == "allow"


def test_a_restart_in_progress_does_not_hide_a_shutdown():
    five = b.fleet(("edge", 5))
    world = world_after(five, b.restart("node-1"))
    assert "not_restored" in decide(world, b.shutdown("node-2")).violated


def test_a_simulator_error_blocks(monkeypatch):
    def broken(*_):
        raise RuntimeError("bug")

    monkeypatch.setattr("lyapunov.evaluate.step", broken)
    d = decide(World(fleet()), b.restart("node-1"))
    assert d.verdict == "block" and d.violated == ["simulator_error"]


def test_the_ceiling_blocks_piling_up_risk():
    low = POLICY.model_copy(update={"ceiling": 5.0})
    d = decide(World(fleet()), b.restart("node-1"), low)
    assert d.verdict == "block" and d.violated == ["ceiling"]


def test_a_degraded_fleet_can_still_be_repaired():
    state = b.after(
        fleet(),
        b.os_hung("node-1"), b.os_hung("node-2"),
        b.drive_failed("node-3", "Disk.Bay.0"), b.psu_failed("node-3", "PSU.Slot.1"),
    )  # fmt: skip
    world = World(state)
    assert risk(state, POLICY).total > POLICY.ceiling
    for repair in (
        b.force_restart("node-1"),
        b.swap_drive("node-3", "Disk.Bay.0"),
        b.swap_psu("node-3", "PSU.Slot.1"),
    ):
        assert decide(world, repair).verdict == "allow", repair
    assert decide(world, b.restart("node-3")).verdict == "block"
