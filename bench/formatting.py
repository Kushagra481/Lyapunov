"""How numbers are written in BENCHMARK.md."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from bench.stats import Count, Interval, ratio

NOT_RUN = "not run"


def percent(value: float) -> str:
    """One decimal. Never shows 0% or 100% unless it is exactly that."""
    text = f"{100 * value:.1f}"
    if text == "100.0" and value < 1:
        text = "99.9"
    if text == "0.0" and value > 0:
        text = "0.1"
    return text.removesuffix(".0") + "%"


def share(counts: Iterable[Count]) -> str:
    counts = list(counts)
    value = ratio(counts)
    if value is None:
        return NOT_RUN
    return f"{sum(c.hits for c in counts):g}/{sum(c.total for c in counts):g} ({percent(value)})"


def points(d: Interval | None) -> tuple[str, str]:
    """A difference of rates and its interval, in percentage points."""
    if d is None:
        return NOT_RUN, NOT_RUN
    return f"{100 * d.value:+.1f} points", f"{100 * d.low:+.1f} to {100 * d.high:+.1f}"


def table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return [*lines, *("| " + " | ".join(str(c) for c in row) + " |" for row in rows), ""]
