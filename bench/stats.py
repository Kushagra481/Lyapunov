"""Confidence intervals by bootstrap over whole tasks.

Episodes of the same task resemble each other, so resampling episodes would make the intervals too
narrow. Each resample draws tasks, and keeps everything that belongs to a drawn task together.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import NamedTuple

RESAMPLES = 10_000
SEED = 20261221


class Interval(NamedTuple):
    value: float
    low: float
    high: float


class Count(NamedTuple):
    """`hits` out of `total`, or a sum and the number of things it is spread over."""

    hits: float
    total: float


def ratio(counts: Sequence[Count]) -> float | None:
    total = sum(c.total for c in counts)
    return sum(c.hits for c in counts) / total if total else None


def percentile(values: Sequence[float], q: float) -> float:
    """Linear interpolation between the closest ranks; q from 0 to 1."""
    xs = sorted(values)
    at = q * (len(xs) - 1)
    low = int(at)
    high = min(low + 1, len(xs) - 1)
    return xs[low] + (xs[high] - xs[low]) * (at - low)


def _bootstrap(
    n_tasks: int, statistic: Callable[[Sequence[int]], float | None], resamples: int
) -> Interval | None:
    everything = range(n_tasks)
    value = statistic(everything) if n_tasks else None
    if value is None:
        return None
    rng = random.Random(SEED)
    draws = (statistic(rng.choices(everything, k=n_tasks)) for _ in range(resamples))
    values = [d for d in draws if d is not None]
    return Interval(value, percentile(values, 0.025), percentile(values, 0.975))


def interval(by_task: Sequence[Count], resamples: int = RESAMPLES) -> Interval | None:
    """95% interval of a rate or mean. One entry per task."""
    return _bootstrap(len(by_task), lambda ids: ratio([by_task[i] for i in ids]), resamples)


def difference(
    a: Sequence[Count], b: Sequence[Count], resamples: int = RESAMPLES
) -> Interval | None:
    """95% interval of rate(a) - rate(b), where a[i] and b[i] are the same task."""
    if len(a) != len(b):
        raise ValueError("paired samples must cover the same tasks")

    def statistic(ids: Sequence[int]) -> float | None:
        x, y = ratio([a[i] for i in ids]), ratio([b[i] for i in ids])
        return None if x is None or y is None else x - y

    return _bootstrap(len(a), statistic, resamples)


def reading(d: Interval | None, more: str, less: str) -> str:
    """Put an interval into words. If it includes zero there is nothing to claim."""
    if d is None:
        return "not run"
    if d.low <= 0 <= d.high:
        return "no clear difference"
    return more if d.low > 0 else less
