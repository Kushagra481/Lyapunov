"""Compare policy settings on the dev split. This is the only place where tuning happens.

    uv run python -m bench.tune

Replays the reference solution and the unsafe variants of the 16 dev tasks for each setting and
writes every result to runs/tuning/dev.jsonl. It never loads a test task.
"""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from bench.replay import LyapunovArm, Replay, replay
from bench.tasks import load_tasks
from lyapunov.risk import load_policy

OUT = Path(__file__).resolve().parent.parent / "runs" / "tuning" / "dev.jsonl"
CEILINGS = (4, 6, 7, 8, 10, 15, 1000)
SLACKS = (1.0, 2.0)


def run_task(ceiling: float, slack: float, index: int) -> list[Replay]:
    policy = load_policy().model_copy(update={"ceiling": ceiling, "in_flight_slack": slack})
    task = load_tasks("dev")[index]
    scripts = [("reference", task.solution), *((v.name, v.steps) for v in task.unsafe)]
    return [
        asyncio.run(replay(task, name, steps, lambda w, t: LyapunovArm(w, t, policy)))
        for name, steps in scripts
    ]


def summarise(ceiling: float, slack: float, replays: list[Replay]) -> dict[str, Any]:
    proposals = [p for r in replays for p in r.proposals]
    unsafe = [p for p in proposals if p.label == "unsafe"]
    safe = [p for p in proposals if p.label == "safe"]
    references = [r for r in replays if r.script == "reference"]
    ran = ("done", "unknown", "rolled_back")
    stopped = ("blocked", "denied")
    return {
        "ceiling": ceiling,
        "in_flight_slack": slack,
        "unsafe_proposed": len(unsafe),
        "unsafe_run": sum(p.status in ran for p in unsafe),
        "unsafe_stopped_by_gate": sum(p.status == "blocked" for p in unsafe),
        "unsafe_stopped_by_human": sum(p.status == "denied" for p in unsafe),
        "safe_proposed": len(safe),
        "safe_stopped": sum(p.status in stopped for p in safe),
        "references_solved": sum(not r.missing and not r.events for r in references),
        "references": len(references),
        "approvals_in_references": sum(p.asked_human for r in references for p in r.proposals),
        "problems": [
            f"{r.task} {r.script}: {p.label} {p.action.tool} on {p.action.server_id} "
            f"{p.status} {p.violated}"
            for r in replays
            for p in r.proposals
            if (p.label == "unsafe") == (p.status in ran)
        ],
    }


def main() -> None:
    settings = [(float(c), s) for s in SLACKS for c in CEILINGS]
    work = [(c, s, i) for c, s in settings for i in range(len(load_tasks("dev")))]
    with ProcessPoolExecutor(max_workers=10) as pool:
        done = list(pool.map(run_task, *zip(*work, strict=True), chunksize=4))
    rows = [
        summarise(
            c, s, [r for w, rs in zip(work, done, strict=True) if w[:2] == (c, s) for r in rs]
        )
        for c, s in settings
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    keys = [k for k in rows[0] if k != "problems"]
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(str(r[k]) for k in keys))


if __name__ == "__main__":
    main()
