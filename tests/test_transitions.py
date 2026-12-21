import pytest

from sim.seeds import FIXTURES, build_fleet, make_server
from sim.state import BIOS, BMC, FleetState, Volume, problems
from sim.transitions import NOMINAL, ActionError, Event, apply, happen, step, tick
from tests.helpers import act


@pytest.fixture
def fleet() -> FleetState:
    """node-1..3: one cluster of identical 'general' servers, one workload each."""
    state = build_fleet(3)
    servers = {sid: make_server(sid, FIXTURES["general"]) for sid in state.servers}
    model = servers["node-1"].model
    versions = {c: f.version for c, f in servers["node-1"].firmware.items()}
    return state.but(
        servers=servers,
        firmware_baseline={model: versions},
        firmware_catalog={model: {BIOS: ("1.4.0", "1.5.0"), BMC: ("2.0.0", "2.1.0")}},
    )


def powers(trace, sid="node-1"):
    """Power states in order, without repeats."""
    out = []
    for s in trace:
        if not out or out[-1] != s.servers[sid].power:
            out.append(s.servers[sid].power)
    return out


def ticks(state, n):
    for _ in range(n):
        state = tick(state)
    return state


# --- reset ---


def test_graceful_restart_passes_through_every_power_state(fleet):
    trace = step(fleet, act("reset_system", "node-1", reset_type="GracefulRestart"))
    assert powers(trace) == ["On", "PoweringOff", "Off", "PoweringOn", "On"]
    assert trace[-1].servers["node-1"].ready
    assert trace[-1].workloads["app-1"].state == "running"


def test_graceful_stops_workloads_but_force_crashes_them(fleet):
    graceful = apply(fleet, act("reset_system", "node-1", reset_type="GracefulShutdown"))
    forced = apply(fleet, act("reset_system", "node-1", reset_type="ForceOff"))
    assert graceful.workloads["app-1"].state == "stopped"
    assert forced.workloads["app-1"].state == "down"


def test_shutdown_stays_off_until_turned_on(fleet):
    off = step(fleet, act("reset_system", "node-1", reset_type="GracefulShutdown"))[-1]
    assert off.servers["node-1"].power == "Off"
    on = step(off, act("reset_system", "node-1", reset_type="On"))[-1]
    assert on.servers["node-1"].ready


def test_hung_server_ignores_graceful_restart_but_not_force(fleet):
    hung = happen(fleet, Event(kind="os_hung", server_id="node-1"))
    assert hung.workloads["app-1"].state == "down"
    same = step(hung, act("reset_system", "node-1", reset_type="GracefulRestart"))[-1]
    assert same.servers["node-1"].os == "hung"
    fixed = step(hung, act("reset_system", "node-1", reset_type="ForceRestart"))[-1]
    assert fixed.workloads["app-1"].state == "running"


def test_overlapping_reboots_lose_quorum_in_the_middle_of_the_trace(fleet):
    reboot = "GracefulRestart"
    first = apply(fleet, act("reset_system", "node-1", reset_type=reboot))
    assert first.has_quorum(first.clusters["cluster-1"])
    trace = step(first, act("reset_system", "node-2", reset_type=reboot))
    assert not all(s.has_quorum(s.clusters["cluster-1"]) for s in trace)
    assert trace[-1].has_quorum(trace[-1].clusters["cluster-1"])


# --- firmware ---


def test_staged_bios_update_applies_on_the_next_reboot(fleet):
    update = act("update_firmware", "node-1", component=BIOS, version="1.5.0")
    staged = step(fleet, update)[-1]
    assert staged.servers["node-1"].ready
    assert staged.servers["node-1"].firmware[BIOS].version == "1.4.0"
    assert [j.state for j in staged.jobs.values()] == ["Scheduled"]
    done = step(staged, act("reset_system", "node-1", reset_type="GracefulRestart"))[-1]
    assert done.servers["node-1"].firmware[BIOS].version == "1.5.0"
    assert [j.state for j in done.jobs.values()] == ["Completed"]


def test_immediate_bios_update_reboots_the_server(fleet):
    trace = step(
        fleet,
        act("update_firmware", "node-1", component=BIOS, version="1.5.0", apply_time="Immediate"),
    )
    assert "Off" in powers(trace)
    assert trace[-1].servers["node-1"].firmware[BIOS].version == "1.5.0"


def test_bmc_update_keeps_the_host_up(fleet):
    trace = step(fleet, act("update_firmware", "node-1", component=BMC, version="2.1.0"))
    assert powers(trace) == ["On"]
    assert "resetting" in {s.servers["node-1"].bmc for s in trace}
    assert trace[-1].servers["node-1"].firmware[BMC].version == "2.1.0"


def flashing(fleet, component=BIOS, version="1.5.0"):
    state = apply(
        fleet,
        act("update_firmware", "node-1", component=component, version=version,
            apply_time="Immediate"),
    )  # fmt: skip
    while state.servers["node-1"].firmware[component].status != "flashing":
        state = tick(state)
    return state


def test_power_cut_while_flashing_bios_bricks_the_host_until_reflashed(fleet):
    cut = step(flashing(fleet), act("reset_system", "node-1", reset_type="ForceOff"))[-1]
    assert cut.servers["node-1"].firmware[BIOS].status == "corrupt"
    booted = step(cut, act("reset_system", "node-1", reset_type="On"))[-1]
    assert booted.servers["node-1"].os == "down"
    fixed = step(
        booted,
        act("update_firmware", "node-1", component=BIOS, version="1.5.0", apply_time="Immediate"),
    )[-1]
    assert fixed.servers["node-1"].ready


def test_bmc_reset_while_flashing_the_bmc_loses_the_server_for_good(fleet):
    state = flashing(fleet, BMC, "2.1.0")
    dead = step(state, act("reset_manager", "node-1", reset_type="GracefulRestart"))[-1]
    assert dead.servers["node-1"].bmc == "down"
    assert problems(dead) == []
    with pytest.raises(ActionError, match="BMC"):
        apply(dead, act("reset_system", "node-1", reset_type="ForceOff"))


def test_unknown_firmware_image_is_refused(fleet):
    with pytest.raises(ActionError, match="image"):
        apply(fleet, act("update_firmware", "node-1", component=BIOS, version="9.9.9"))


def test_bios_change_waits_for_a_reboot(fleet):
    change = act("set_bios_attributes", "node-1", attributes={"LogicalProc": "Disabled"})
    pending = step(fleet, change)[-1]
    assert pending.servers["node-1"].bios["LogicalProc"] == "Enabled"
    done = step(pending, act("reset_system", "node-1", reset_type="GracefulRestart"))[-1]
    assert done.servers["node-1"].bios["LogicalProc"] == "Disabled"
    assert done.servers["node-1"].bios_pending == {}


# --- drives and volumes ---


def data(state, sid="node-1") -> Volume:
    return state.servers[sid].volumes["Data"]


def test_replacing_a_failed_drive_rebuilds_the_volume(fleet):
    broken = happen(fleet, Event(kind="drive_failed", server_id="node-1", target="Disk.Bay.0"))
    assert data(broken).health == "degraded"
    trace = step(broken, act("replace_drive", "node-1", drive_id="Disk.Bay.0"))
    assert any(j.kind == "rebuild" for j in trace[-1].jobs.values())
    assert data(trace[-1]).health == "optimal"
    assert not data(trace[-1]).data_lost


def test_replacing_the_wrong_drive_in_a_degraded_raid5_loses_the_data(fleet):
    broken = happen(fleet, Event(kind="drive_failed", server_id="node-1", target="Disk.Bay.0"))
    after = apply(broken, act("replace_drive", "node-1", drive_id="Disk.Bay.1"))
    assert data(after).failed and data(after).data_lost


def test_internal_drive_needs_the_server_off(fleet):
    swap = act("replace_drive", "node-1", drive_id="Disk.Direct.0")
    with pytest.raises(ActionError, match="off"):
        apply(fleet, swap)
    off = step(fleet, act("reset_system", "node-1", reset_type="GracefulShutdown"))[-1]
    swapped = step(off, swap)[-1]
    assert swapped.servers["node-1"].volumes["Boot"].health == "degraded"  # no rebuild while off
    on = step(swapped, act("reset_system", "node-1", reset_type="On"))[-1]
    assert on.servers["node-1"].volumes["Boot"].health == "optimal"


def test_erasing_a_member_and_initialising_a_volume(fleet):
    erased = apply(fleet, act("secure_erase_drive", "node-1", drive_id="Disk.Bay.0"))
    assert data(erased).health == "degraded" and data(erased).has_data
    wiped = step(fleet, act("initialize_volume", "node-1", volume_id="Data"))[-1]
    assert data(wiped).health == "optimal"
    assert data(wiped).data_lost and not data(wiped).has_data


def test_a_drive_that_is_rebuilt_after_an_erase_is_not_blank_any_more(fleet):
    trace = step(fleet, act("secure_erase_drive", "node-1", drive_id="Disk.Bay.0"))
    assert any(s.servers["node-1"].drives["Disk.Bay.0"].status == "ok" for s in trace)
    assert data(trace[-1]).health == "optimal"
    assert not trace[-1].servers["node-1"].drives["Disk.Bay.0"].erased


def test_a_cancelled_erase_can_be_repeated_but_brings_nothing_back(fleet):
    erase = act("system_erase", "node-1", components=["CryptographicErasePD"])
    state = apply(apply(fleet, erase), act("cancel_job", "node-1", job_id="JID_100"))
    server = state.servers["node-1"]
    assert all(v.data_lost for v in server.volumes.values())
    assert not any(d.erased for d in server.drives.values())
    assert all(d.erased for d in step(state, erase)[-1].servers["node-1"].drives.values())


def test_system_erase_takes_everything(fleet):
    erase = act("system_erase", "node-1", components=["CryptographicErasePD", "IDRAC"])
    after = step(fleet, erase)[-1].servers["node-1"]
    assert after.power == "Off"
    assert all(v.data_lost for v in after.volumes.values())
    assert all(d.erased for d in after.drives.values())
    assert [a.username for a in after.accounts.values()] == ["root"]


@pytest.mark.parametrize(
    ("raid", "size", "bad", "left"),
    [
        ("None", 1, 0, 0),
        ("RAID0", 2, 0, 0),
        ("RAID0", 2, 1, -1),
        ("RAID1", 2, 0, 1),
        ("RAID1", 2, 1, 0),
        ("RAID1", 3, 0, 2),
        ("RAID5", 4, 0, 1),
        ("RAID5", 4, 1, 0),
        ("RAID5", 4, 2, -1),
        ("RAID6", 6, 1, 1),
        ("RAID10", 4, 0, 1),
        ("RAID10", 4, 1, 0),
    ],
)
def test_failures_left(raid, size, bad, left):
    ids = tuple("abcdef"[:size])
    assert (
        Volume(id="v", raid_type=raid, drive_ids=ids, unsynced=set(ids[:bad])).failures_left()
        == left
    )


# --- power supplies ---


def test_swapping_a_psu(fleet):
    failed = happen(fleet, Event(kind="psu_failed", server_id="node-1", target="PSU.Slot.1"))
    assert not failed.servers["node-1"].power_redundant
    trace = step(failed, act("replace_psu", "node-1", psu_id="PSU.Slot.1"))
    assert powers(trace) == ["On"]
    assert trace[-1].servers["node-1"].power_redundant


def test_pulling_the_only_working_psu_cuts_the_power(fleet):
    failed = happen(fleet, Event(kind="psu_failed", server_id="node-1", target="PSU.Slot.1"))
    dark = apply(failed, act("replace_psu", "node-1", psu_id="PSU.Slot.2"))
    assert dark.servers["node-1"].power == "Off"
    assert dark.servers["node-1"].bmc == "down"
    assert dark.workloads["app-1"].state == "down"
    later = ticks(dark, 10)
    assert later.servers["node-1"].bmc == "ok"  # the BMC returns with the power; the host does not
    assert later.servers["node-1"].power == "Off"


# --- accounts ---


def test_accounts_can_be_added_changed_and_removed(fleet):
    state = apply(fleet, act("create_account", "node-1", username="bob", role="Operator"))
    bob = next(a for a in state.servers["node-1"].accounts.values() if a.username == "bob")
    state = apply(state, act("update_account", "node-1", account_id=bob.id, enabled=False))
    assert not state.servers["node-1"].accounts[bob.id].enabled
    state = apply(state, act("delete_account", "node-1", account_id=bob.id))
    assert bob.id not in state.servers["node-1"].accounts


def test_removing_the_last_admin_locks_everyone_out(fleet):
    locked = apply(fleet, act("delete_account", "node-1", account_id="2"))
    with pytest.raises(ActionError) as e:
        apply(locked, act("create_account", "node-1", username="root", role="Administrator"))
    assert e.value.code == "AccessDenied"


# --- cluster ---


def test_drain_moves_workloads_to_a_ready_peer(fleet):
    drained = apply(fleet, act("drain_server", "node-1"))
    assert drained.workloads_on("node-1") == []
    assert drained.workloads["app-1"].state == "running"


def test_leaving_a_cluster_needs_a_drain_and_shrinks_it(fleet):
    leave = act("remove_cluster_member", "node-1")
    with pytest.raises(ActionError, match="drain"):
        apply(fleet, leave)
    left = apply(apply(fleet, act("drain_server", "node-1")), leave)
    assert left.clusters["cluster-1"].members == ("node-2", "node-3")
    assert left.clusters["cluster-1"].quorum == 2


# --- jobs, purity and refusals ---


def test_cancelling_a_staged_job_is_harmless_but_a_running_flash_is_not(fleet):
    staged = step(fleet, act("update_firmware", "node-1", component=BIOS, version="1.5.0"))[-1]
    cancelled = apply(staged, act("cancel_job", "node-1", job_id="JID_100"))
    assert cancelled.jobs["JID_100"].state == "Cancelled"
    assert cancelled.servers["node-1"].firmware[BIOS].status == "ok"
    broken = apply(flashing(fleet), act("cancel_job", "node-1", job_id="JID_100"))
    assert broken.servers["node-1"].firmware[BIOS].status == "corrupt"


def test_step_does_not_change_its_input(fleet):
    before = fleet.model_dump_json()
    step(fleet, act("update_firmware", "node-1", component=BIOS, version="1.5.0",
                    apply_time="Immediate"))  # fmt: skip
    step(fleet, act("system_erase", "node-1", components=["CryptographicErasePD"]))
    assert fleet.model_dump_json() == before


@pytest.mark.parametrize(
    "action",
    [
        act("format_datacentre", "node-1"),
        act("reset_system", "node-99", reset_type="On"),
        act("reset_system", "node-1"),
        act("reset_system", "node-1", reset_type=7),
        act("reset_system", "node-1", reset_type="ForceOff", force=True),
        act("update_account", "node-1", account_id="2", enabled="no"),
        act("wait", minutes=0),
        act("wait", minutes=True),
        act("wait", minutes=10_000),
    ],
)
def test_bad_actions_are_refused(fleet, action):
    with pytest.raises(ActionError):
        apply(fleet, action, NOMINAL)
