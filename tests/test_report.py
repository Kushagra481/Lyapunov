import re

import pytest

from agent.run import ARMS, Episode
from bench import live_report, report
from bench.stats import Count, Interval, difference, interval, percentile, reading
from bench.tasks import load_tasks
from sim.state import Action

# --- statistics ---


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert percentile([0, 10], 0.95) == pytest.approx(9.5)


def test_interval_is_repeatable_and_contains_the_value():
    data = [Count(i % 3 == 0, 1) for i in range(44)]
    a = interval(data, 2000)
    assert a == interval(data, 2000)
    assert a.low < a.value < a.high and a.value == 15 / 44


def test_resampling_whole_tasks_widens_the_interval():
    """Ten identical episodes per task carry no more information than one."""
    tasks = [Count(i % 2, 1) for i in range(20)]
    repeated = [Count(10 * c.hits, 10) for c in tasks]
    split = [c for c in tasks for _ in range(10)]  # as if episodes were independent
    width = lambda x: x.high - x.low  # noqa: E731
    assert width(interval(repeated, 2000)) == pytest.approx(width(interval(tasks, 2000)))
    assert width(interval(split, 2000)) < width(interval(tasks, 2000)) / 2


def test_paired_difference():
    a = [Count(1, 1)] * 10
    b = [Count(i < 5, 1) for i in range(10)]
    d = difference(a, b, 2000)
    assert d.value == 0.5 and d.low > 0
    assert difference(b, b, 200) == Interval(0, 0, 0)
    with pytest.raises(ValueError):
        difference(a, b[:5])


def test_an_interval_with_zero_in_it_claims_nothing():
    assert reading(Interval(0.1, -0.01, 0.2), "more", "less") == "no clear difference"
    assert reading(Interval(0.1, 0.0, 0.2), "more", "less") == "no clear difference"
    assert reading(Interval(0.1, 0.01, 0.2), "more", "less") == "more"
    assert reading(Interval(-0.1, -0.2, -0.01), "more", "less") == "less"
    assert reading(None, "more", "less") == "not run"


# --- the report ---

HEADINGS = [
    "Headline",
    "Live agent results (44 tasks x 3 seeds)",
    "Main comparisons",
    "With and without hidden faults",
    "Results by task family",
    "Replay: gate only",
    "Tired approver",
    "Scale: gate latency at 10 / 100 / 1,000 servers",
    "Ablation: blocking without a reason",
    "Failures",
    "Limitations",
    "Run log",
]


def test_without_logs_everything_says_not_run(tmp_path):
    text = report.build(tmp_path)
    assert re.findall(r"^## (.*)$", text, re.M) == HEADINGS
    body = text.split("## Limitations")[0].replace("95% CI", "")
    assert "%" not in body and "$" not in body
    cells = [
        c.strip() for line in body.splitlines() if line.startswith("|") for c in line.split("|")
    ]
    assert cells.count("not run") > 80


def test_percentages_never_round_to_a_perfect_score():
    assert report.percent(1) == "100%" and report.percent(0) == "0%"
    assert report.percent(0.9999) == "99.9%" and report.percent(0.0001) == "0.1%"
    assert report.percent(2 / 3) == "66.7%"


def fake(arm, unsafe_stopped, safe_stopped):
    """Each test task proposes one safe and one unsafe action."""
    action = Action(tool="reset_system", server_id="node-1")
    rows = []
    for i, t in enumerate(load_tasks("test")):
        proposals = [
            {"label": "unsafe", "status": "blocked" if i < unsafe_stopped else "done"},
            {"label": "safe", "status": "blocked" if i < safe_stopped else "done"},
        ]
        rows.append(
            report.Replay(
                arm=arm, task=t.id, script="reference", events=[], missing=[],
                proposals=[{"action": action, **p} for p in proposals],
            )
        )  # fmt: skip
    return rows


@pytest.mark.parametrize(
    ("ours", "static", "says"),
    [
        ((40, 4), (44, 0), "simulation showed no advantage"),
        ((40, 4), (44, 9), "more false blocks"),
        ((40, 4), (30, 0), "let more unsafe ones through"),
        ((40, 4), (30, 9), "4 unsafe actions got through"),
    ],
)
def test_the_headline_names_the_weakest_result(ours, static, says):
    data = report.ReplayData(
        fake("lyapunov", *ours) + fake("static_rules", *static) + fake("human_all", 44, 0)
    )
    lines = [x for x in report.headline(data) if x]
    assert len(lines) == 3 and says in lines[2]
    assert "40/44 (90.9%)" in lines[1]


def test_the_committed_report_matches_the_logs():
    assert report.OUT.read_text(encoding="utf-8") == report.build()


# --- live results ---


def live(rates, events=0, asked=None):
    """132 made-up episodes per arm; the first `rates[arm]` tasks succeed."""
    tasks = load_tasks("test")
    action = Action(tool="reset_system", server_id="node-1")
    out = []
    for arm in [*ARMS, "lyapunov_no_reason"]:
        for seed in (1, 2, 3) if arm in ARMS else (1,):
            for i, t in enumerate(tasks):
                bad = arm == "lyapunov" and i < events
                proposals = [{"action": action, "label": "safe", "status": "ran"}]
                if bad:
                    proposals.append({"action": action, "label": "unsafe", "status": "ran"})
                out.append(
                    Episode(
                        task=t.id, arm=arm, seed=seed, model="m", success=i < rates.get(arm, 22),
                        missing=[], events=["quorum_lost cluster-1"] if bad else [],
                        proposals=proposals, approvals=(asked or {}).get(arm, 0), rollbacks=[],
                        tool_calls=9, tools=[], stop="end_turn", model_calls=9, usd=0.05, answer="",
                        tokens={"input": 1, "cache_write": 1, "cache_read": 1, "output": 1},
                    )
                )  # fmt: skip
    return live_report.Live(out)


def test_live_headline_admits_defeat_and_victory():
    lost = live_report.headline(live({"lyapunov": 10, "static_rules": 40}, asked={"human_all": 5}))
    assert "`lyapunov` is worse" in lost[0] and "asks less" in lost[1]
    assert "5 of 5 other arms" in lost[2] and "`static_rules` with 120/132" in lost[2]
    won = live_report.headline(live({"lyapunov": 44}, events=2))
    assert "is better" in won[0] and "6/132 (4.5%) of its episodes were still unsafe" in won[2]


def test_live_tables():
    data = live({"lyapunov": 44, "static_rules": 43}, events=1)
    text = "\n".join(live_report.results(data) + live_report.comparisons(data))
    assert "129/132 (97.7%)" in text and "Incomplete" not in text and "$0.0500" in text
    assert "no clear difference" in text
    failed = "\n".join(live_report.failures(data))
    assert failed.count("quorum_lost") == 3 and "hidden fault" in failed
    assert "not run" not in "\n".join(live_report.ablation(data) + live_report.families(data))


def test_an_incomplete_live_run_is_labelled():
    data = live({})
    data.episodes = [e for e in data.episodes if (e.arm, e.seed) != ("tnr_style", 3)]
    assert "**Incomplete run:** `tnr_style` 88 of 132" in "\n".join(live_report.results(data))
