"""Bookkeeping: which code produced which results, and what may run on the test split."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bench.freeze import ROOT, require_frozen

RUNS = ROOT / "runs"
LOG = RUNS / "log.jsonl"


class NotReady(Exception):
    pass


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def require_ready() -> None:
    """Results on the test split must come from frozen, committed code."""
    require_frozen()
    dirty = [x for x in git("status", "--porcelain").splitlines() if not _is_output(x[3:])]
    if dirty:
        raise NotReady("Commit first, so that the results can be reproduced:\n" + "\n".join(dirty))


def _is_output(path: str) -> bool:
    path = path.strip('"')
    return path == "BENCHMARK.md" or (path.startswith("runs/") and path != "runs/FROZEN.json")


def record_run(what: str, episodes: int, errors: int, cost_usd: float = 0.0, **extra: Any) -> None:
    entry = {
        "time": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "commit": git("rev-parse", "HEAD"),
        "frozen_at": git("log", "-1", "--format=%H", "--", "runs/FROZEN.json"),
        "what": what,
        "episodes": episodes,
        "errors": errors,
        "cost_usd": cost_usd,
        **extra,
    }
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")


def read_log(path: Path = LOG) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
