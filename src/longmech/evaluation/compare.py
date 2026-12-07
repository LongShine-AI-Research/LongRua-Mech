"""Paired comparison of independent evaluation runs."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from statistics import mean

from .metrics import EpisodeMetrics, deduplicate, summarize


def _percentile(ordered: list[float], fraction: float) -> float:
    index = (len(ordered) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def paired_bootstrap(
    deltas: Sequence[float], *, samples: int = 10_000, confidence: float = 0.95,
    resampling_seed: int = 0,
) -> tuple[float, float] | None:
    if samples <= 0 or not 0 < confidence < 1:
        raise ValueError("bootstrap requires positive samples and confidence in (0, 1)")
    if not deltas:
        return None
    rng = random.Random(resampling_seed)
    draws = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(samples))
    tail = (1.0 - confidence) / 2.0
    return _percentile(draws, tail), _percentile(draws, 1.0 - tail)


def compare_runs(
    left: Iterable[EpisodeMetrics], right: Iterable[EpisodeMetrics], *, samples: int = 10_000,
    confidence: float = 0.95, resampling_seed: int = 0,
) -> dict:
    """Match cases by backend, task, and scheduling coordinates; report right minus left."""
    a, b = deduplicate(left), deduplicate(right)
    if any(len({row.system for row in rows}) > 1 for rows in (a, b)):
        raise ValueError("expected one system in each run")
    a_by_case, b_by_case = ({row.case: row for row in rows} for rows in (a, b))
    matched = a_by_case.keys() & b_by_case.keys()
    deltas = []
    for key in sorted(matched, key=repr):
        x, y = a_by_case[key].environment_success, b_by_case[key].environment_success
        if x is not None and y is not None:
            deltas.append(int(y) - int(x))
    return {
        "left": summarize(a),
        "right": summarize(b),
        "left_only": len(a_by_case.keys() - matched),
        "right_only": len(b_by_case.keys() - matched),
        "pairs": len(matched),
        "known_pairs": len(deltas),
        "success_delta": mean(deltas) if deltas else None,
        "confidence": confidence,
        "success_delta_interval": paired_bootstrap(
            deltas, samples=samples, confidence=confidence, resampling_seed=resampling_seed,
        ),
    }
