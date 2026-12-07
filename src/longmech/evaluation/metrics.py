"""Evaluator-owned episode records and aggregates."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, fields
from pathlib import Path
from statistics import mean


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    system: str
    backend: str
    task: str
    seed: int | None = None
    environment_success: bool | None = None
    status: str | None = None
    env_steps: int | None = None
    turns: int | None = None
    wall_time_s: float | None = None
    layout: int | str | None = None
    repeat_index: int = 0
    attempt: int = 0
    score: float | None = None
    calls: int | None = None
    stateful_calls: int | None = None
    startup_s: float | None = None
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_output_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.environment_success is not None and type(self.environment_success) is not bool:
            raise ValueError("environment_success must be boolean or null")
        for name in ("attempt", "repeat_index"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    @property
    def case(self) -> tuple[str, str, int | None, int | str | None, int]:
        return self.backend, self.task, self.seed, self.layout, self.repeat_index


def deduplicate(records: Iterable[EpisodeMetrics]) -> list[EpisodeMetrics]:
    """Use the lowest logged attempt per system and case, independent of input order."""
    attempts = {}
    first = {}
    for record in records:
        key = record.system, record.case
        attempt = key, record.attempt
        previous = attempts.setdefault(attempt, record)
        if previous != record:
            raise ValueError(f"conflicting metrics for {attempt!r}")
        if key not in first or record.attempt < first[key].attempt:
            first[key] = record
    return [first[key] for key in sorted(first, key=repr)]


def summarize(records: Iterable[EpisodeMetrics]) -> dict:
    rows = deduplicate(records)
    known = [row.environment_success for row in rows if row.environment_success is not None]
    aggregate = {
        "episodes": len(rows),
        "known": len(known),
        "unknown": len(rows) - len(known),
        "successes": sum(known),
        "success_rate": mean(known) if known else None,
    }
    for field in ("env_steps", "turns", "wall_time_s", "score"):
        values = [value for row in rows if (value := getattr(row, field)) is not None]
        aggregate[f"mean_{field}"] = mean(values) if values else None
    return aggregate


def load_metrics_file(path: str | Path) -> list[EpisodeMetrics]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("episodes", [raw])
    if not isinstance(raw, list) or not all(isinstance(row, dict) for row in raw):
        raise ValueError("expected an episode record, a list, or an episodes object")
    names = {field.name for field in fields(EpisodeMetrics)}
    return [EpisodeMetrics(**{key: value for key, value in row.items() if key in names})
            for row in raw]
