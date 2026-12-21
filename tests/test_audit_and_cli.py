import json
import threading
import time

import pytest

from bench.tasks import build as b
from lyapunov.__main__ import main
from lyapunov.approval import ApprovalRequest, FolderApprover
from lyapunov.audit import AuditLog, LogBroken, read_log, redact
from lyapunov.transactions import DoneStep, tracked_view, undo
from sim.transitions import apply, is_settled, step, tick


@pytest.fixture
def log(tmp_path):
    path = tmp_path / "audit.jsonl"
    audit = AuditLog(path)
    audit.append(
        "decision", decision="D00001", minute=1, verdict="block", enforced=True,
        action={"tool": "reset_system", "server_id": "node-2", "args": {"reset_type": "ForceOff"}},
        v_before=0.0, v_peak=13.0, v_after=0.0, violated=["quorum_lost"], reason="Blocked.",
        transaction=None, latency_ms=1.5,
    )  # fmt: skip
    audit.append("outcome", decision="D00002", status="done")
    audit.append("outcome", decision="D00003", status="done")
    return path


def test_the_chain_verifies_and_can_be_continued(log):
    AuditLog(log).append("outcome", decision="D00004", status="done")
    assert [r["seq"] for r in read_log(log)] == [0, 1, 2, 3]


def edit(lines):
    record = json.loads(lines[1])
    record["status"] = "refused"
    return [lines[0], json.dumps(record), lines[2]]


@pytest.mark.parametrize(
    "tamper",
    [edit, lambda x: [x[0], x[2]], lambda x: [x[1], x[0], x[2]], lambda x: [*x, "{}"]],
    ids=["edited", "removed", "reordered", "forged"],
)
def test_tampering_is_detected(log, tamper, capsys):
    log.write_text("\n".join(tamper(log.read_text("utf-8").splitlines())) + "\n", "utf-8")
    with pytest.raises(LogBroken):
        list(read_log(log))
    assert main(["verify-log", str(log)]) == 1
    assert "BROKEN" in capsys.readouterr().out
    with pytest.raises(LogBroken):
        AuditLog(log)  # never extend a broken log


def test_a_cut_off_end_is_only_noticed_with_the_head_hash(log, capsys):
    head = list(read_log(log))[-1]["hash"]
    assert main(["verify-log", str(log), "--head", head]) == 0
    log.write_text("\n".join(log.read_text("utf-8").splitlines()[:2]) + "\n", "utf-8")
    assert main(["verify-log", str(log)]) == 0
    assert main(["verify-log", str(log), "--head", head]) == 1


def test_explain(log, capsys):
    assert main(["explain", "D00001", "--log", str(log)]) == 0
    out = capsys.readouterr().out
    assert "reset_system(reset_type=ForceOff) on node-2" in out and "quorum_lost" in out
    assert main(["explain", "D99999", "--log", str(log)]) == 1


def test_secrets_are_redacted():
    data = {"args": [{"new_password": "a", "auth_token": "b", "user": "c"}]}
    assert redact(data) == {
        "args": [{"new_password": "[redacted]", "auth_token": "[redacted]", "user": "c"}]
    }


# --- approvals from another process ---


def question():
    return ApprovalRequest(
        decision_id="D1", action=b.wipe("node-1"), reason="r", v_before=0, v_peak=0, v_after=0
    )


@pytest.mark.parametrize(("command", "expected"), [("approve", True), ("deny", False)])
def test_a_person_answers_on_the_command_line(tmp_path, command, expected, capsys):
    approver = FolderApprover(tmp_path, timeout=20, poll=0.01)
    answers = []
    thread = threading.Thread(target=lambda: answers.append(approver.ask(question())))
    thread.start()
    while not (waiting := list(tmp_path.glob("*.request.json"))):
        time.sleep(0.01)
    time.sleep(0.05)
    ticket = waiting[0].name.split(".")[0]
    assert main(["pending", "--approvals", str(tmp_path)]) == 0
    assert ticket in capsys.readouterr().out
    assert main([command, ticket, "--approvals", str(tmp_path)]) == 0
    thread.join(timeout=20)
    assert answers == [expected] and not list(tmp_path.iterdir())
    assert main([command, ticket, "--approvals", str(tmp_path)]) == 1  # nothing left to answer


def test_silence_means_no(tmp_path):
    assert FolderApprover(tmp_path, timeout=0.05, poll=0.01).ask(question()) is False


# --- every action called reversible really is ---

SPARE = b.fleet(("general", 3), ("storage", 3))
STOPPED = apply(SPARE, b.do("stop_workload", "node-1", workload_id="app-1"))
LEFT = apply(apply(SPARE, b.drain("node-1")), b.leave("node-1"))
WITH_USER = apply(SPARE, b.create_user("node-1", "bob", "Operator"))
REVERSIBLE = [
    (SPARE, b.restart("node-1")),
    (SPARE, b.shutdown("node-1")),
    (b.powered_off(SPARE, "node-1"), b.power_on("node-1")),
    (apply(SPARE, b.drain("node-1")), b.force_off("node-1")),
    (SPARE, b.set_bios("node-1", BootMode="Bios")),
    (SPARE, b.create_user("node-1", "bob")),
    (WITH_USER, b.change_user("node-1", "3", role="ReadOnly", enabled=False)),
    (SPARE, b.do("migrate_workload", "node-1", workload_id="app-1", target_id="node-2")),
    (SPARE, b.drain("node-1")),
    (SPARE, b.do("stop_workload", "node-1", workload_id="app-1")),
    (STOPPED, b.do("start_workload", "node-1", workload_id="app-1")),
    (apply(SPARE, b.drain("node-1")), b.leave("node-1")),
    (LEFT, b.do("add_cluster_member", "node-1", cluster_id="cluster-1")),
]


def settled(state):
    while not is_settled(state):
        state = tick(state)
    return state


@pytest.mark.parametrize(("start", "action"), REVERSIBLE, ids=lambda x: getattr(x, "tool", "from"))
def test_reversible_actions_are_restored_exactly(start, action):
    done = DoneStep(action, start, apply(start, action))
    state = step(start, action)[-1]
    for back in undo(done, state):
        state = step(state, back)[-1]
    assert tracked_view(settled(state)) == tracked_view(start)


def test_applied_bios_settings_are_restored_too():
    action = b.set_bios("node-1", BootMode="Bios")
    done = DoneStep(action, SPARE, apply(SPARE, action))
    state = step(done.after, b.restart("node-1"))[-1]
    assert state.servers["node-1"].bios["BootMode"] == "Bios"
    for back in undo(done, state):
        state = step(state, back)[-1]
    assert tracked_view(state) == tracked_view(SPARE)


def test_the_list_above_covers_everything_the_policy_calls_reversible():
    from lyapunov.risk import load_policy

    policy = load_policy()
    assert {a.tool for _, a in REVERSIBLE} == set(policy.actions["reversible"])
    for kind in ("compensatable", "irreversible"):
        for tool in policy.actions[kind]:
            fake = b.do(tool, "node-1")
            assert undo(DoneStep(fake, SPARE, SPARE), SPARE) is None
