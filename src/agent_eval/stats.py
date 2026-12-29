"""Statistics for repeated trials.

Trials of the same task are not independent, so every interval resamples whole tasks.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from math import comb

RESAMPLES = 4000


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def bootstrap_interval(task_values: Sequence[float], level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean over tasks."""
    if not task_values:
        raise ValueError("At least one task is required.")
    rng = random.Random(seed)
    size = len(task_values)
    means = sorted(mean(rng.choices(task_values, k=size)) for _ in range(RESAMPLES))
    tail = (1 - level) / 2
    return means[int(tail * RESAMPLES)], means[min(RESAMPLES - 1, int((1 - tail) * RESAMPLES))]


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test. Tasks with the same result in both runs are ignored."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)
