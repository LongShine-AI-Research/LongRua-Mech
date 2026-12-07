"""Append-only per-layout attempt log.

The evaluator records only two states -- completed, and (rarely) abandoned -- so
nothing distinguishes "the camera died this time" from "this layout is broken".
Without that distinction the campaign either retries a broken layout forever or
gives up on a transient failure.  This journal keeps the missing history.

Events are JSON lines; nothing here is authoritative for scoring -- the ledger
is.  The journal only decides which layouts to quarantine and when a task has
stopped making progress.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

OK = "ok"
CAMERA = "camera_error"
OTHER = "other"
CLAIM = "claim"
# A task the campaign has stopped scheduling because the environment, not the
# layout, keeps failing.  Reset is an explicit operator action, never automatic.
TRIP = "trip"
RESET = "reset"

ZERO_YIELD_LIMIT_DEFAULT = 3

TRANSIENT = {CAMERA}
DETERMINISTIC_DEFAULT_K = 3


@dataclass(frozen=True)
class Event:
    at: float
    task: str
    layout_id: int | None
    attempt: int = 0          # assigned by record(); ad-hoc events may omit it
    outcome: str = ""
    detail: str = ""


def append(path: Path, event: Event) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")


def record(
    path: Path,
    task: str,
    layout_id: int | None,
    outcome: str,
    *,
    detail: str = "",
    at: float | None = None,
) -> Event:
    previous = attempts(path, task, layout_id)
    event = Event(
        at=time.time() if at is None else at,
        task=task,
        layout_id=layout_id,
        attempt=len(previous) + 1,
        outcome=outcome,
        detail=detail,
    )
    append(path, event)
    return event


def load(path: Path) -> list[Event]:
    path = Path(path)
    if not path.is_file():
        return []
    out: list[Event] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        try:
            out.append(
                Event(
                    at=float(data.get("at", 0)),
                    task=str(data.get("task", "")),
                    layout_id=(
                        None
                        if data.get("layout_id") is None
                        else int(data["layout_id"])
                    ),
                    attempt=int(data.get("attempt", 0)),
                    outcome=str(data.get("outcome", OTHER)),
                    detail=str(data.get("detail", "")),
                )
            )
        except (TypeError, ValueError):
            continue
    return out


def attempts(
    path: Path, task: str, layout_id: int | None
) -> list[Event]:
    return [
        event
        for event in load(path)
        if event.task == task and event.layout_id == layout_id
    ]


def quarantine(
    events: Iterable[Event],
    *,
    k: int = DETERMINISTIC_DEFAULT_K,
) -> list[tuple[str, int]]:
    """Layouts that failed ``k`` times without ever succeeding.

    Only non-transient failures are quarantined... except that a camera error
    which has already been retried ``k`` times is also treated as deterministic:
    at that point it is no longer plausible that another restart will help, and
    the operator needs to see the layout named rather than silently retried.
    """
    totals: dict[tuple[str, int], int] = {}
    wins: set[tuple[str, int]] = set()
    for event in events:
        if event.layout_id is None:
            continue
        key = (event.task, event.layout_id)
        if event.outcome == OK:
            wins.add(key)
            continue
        if event.outcome == CLAIM:
            continue
        totals[key] = totals.get(key, 0) + 1
    return sorted(
        key
        for key, count in totals.items()
        if key not in wins and count >= k
    )


def consecutive_zero_yield(events: Iterable[Event], task: str) -> int:
    """How many consecutive attempts recorded no episode at all.

    ``rc=0`` from the container is not success: on 2026-11-26 three runs exited
    cleanly having recorded nothing, because capture failed before the first
    batch and the evaluator simply ended.  Growth of the ledger is the only
    signal that means anything.
    """
    run_events = [
        event
        for event in events
        if event.task == task
        and event.layout_id is None
        and event.outcome not in (CLAIM, TRIP, RESET)
    ]
    count = 0
    for event in reversed(run_events):
        if event.outcome == OK:
            break
        count += 1
    return count


def record_trip(path: Path, task: str, reason: str, *, at: float | None = None) -> Event:
    return record(path, task, None, TRIP, detail=reason, at=at)


def record_reset(path: Path, task: str, reason: str, *, at: float | None = None) -> Event:
    return record(path, task, None, RESET, detail=reason, at=at)


def is_tripped(events: Iterable[Event], task: str) -> bool:
    """True when the last word about this task is 'trip', not a later success."""
    state = False
    for event in events:
        if event.task != task or event.outcome == CLAIM:
            continue
        if event.outcome == TRIP:
            state = True
        elif event.outcome in (OK, RESET):
            state = False
    return state


def tripped(events: Iterable[Event]) -> dict[str, str]:
    """Tripped tasks, with the reason recorded at trip time."""
    events = list(events)
    reasons: dict[str, str] = {}
    for event in events:
        if event.outcome == TRIP and event.task not in reasons:
            reasons[event.task] = event.detail
    return {
        task: reason
        for task, reason in reasons.items()
        if is_tripped(events, task)
    }


def last_progress(path: Path, task: str) -> float | None:
    """Wall-clock time of the most recent successful attempt for ``task``."""
    latest: float | None = None
    for event in load(path):
        if event.task != task or event.outcome != OK:
            continue
        if latest is None or event.at > latest:
            latest = event.at
    return latest


def last_claim(path: Path, task: str) -> float | None:
    """When a slot last actually claimed ``task`` (not "was in the plan")."""
    latest: float | None = None
    for event in load(path):
        if event.task != task or event.outcome != CLAIM:
            continue
        if latest is None or event.at > latest:
            latest = event.at
    return latest
