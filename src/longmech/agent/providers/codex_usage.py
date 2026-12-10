"""Host-side usage receipts from an isolated Codex episode, before its home is deleted."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")
RECEIPT = "codex_usage.json"
SCHEMA = "longmech-codex-usage/v1"
_LOG = logging.getLogger(__name__)


def token_totals(usage: object) -> dict[str, int] | None:
    if not isinstance(usage, dict) or any(
        type(usage.get(field)) is not int or usage[field] < 0 for field in FIELDS
    ):
        return None
    if (usage["cached_input_tokens"] > usage["input_tokens"]
            or usage["reasoning_output_tokens"] > usage["output_tokens"]):
        return None
    counts = {field: usage[field] for field in FIELDS}
    counts["visible_output_tokens"] = counts["output_tokens"] - counts["reasoning_output_tokens"]
    return counts


def _events(path: Path, *, offset: int = 0):
    with path.open("rb") as stream:
        if offset > 0:
            stream.seek(offset)
        for raw in stream:
            line = raw.decode("utf-8")
            if line.strip():
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("invalid usage log entry")
                yield item


def _completed_usage(log: Path, *, offset: int = 0) -> tuple[dict[str, int] | None, int]:
    events = list(_events(log, offset=offset))
    completed = [item for item in events if item.get("type") == "turn.completed"]
    started = sum(item.get("type") == "turn.started" for item in events)
    # Exec starts one top-level turn. Do not sum cumulative CLI snapshots in multi-turn logs.
    if started == len(completed) == 1 and not any(
        event.get("type") in {"turn.failed", "error"} for event in events
    ):
        return token_totals(completed[0].get("usage")), len(completed)
    return None, len(completed)


def capture_usage(
    directory: Path,
    home: Path,
    *,
    exited_cleanly: bool,
    events_offset: int = 0,
    accumulator: dict[str, Any] | None = None,
) -> None:
    """Keep counts and response IDs only. Interrupted sessions provide a lower bound."""
    responses: dict[str, dict[str, int]] = {}
    consistent = True
    try:
        for path in sorted((home / "sessions").rglob("rollout-*.jsonl")):
            thread_totals = dict.fromkeys(FIELDS, 0)
            thread_ids = set()
            for event in _events(path):
                if event.get("type") != "token_usage_record":
                    continue
                payload = event.get("payload")
                if not isinstance(payload, dict):
                    consistent = False
                    continue
                uid = payload.get("response_id")
                usage = token_totals(payload.get("usage"))
                if (not usage or not isinstance(uid, str) or not re.fullmatch(r"[\w-]+", uid)):
                    consistent = False
                    continue
                if responses.setdefault(uid, usage) != usage:
                    consistent = False
                if uid not in thread_ids:
                    thread_ids.add(uid)
                    for key in FIELDS:
                        thread_totals[key] += usage[key]
                recorded = token_totals(payload.get("thread_token_usage"))
                if not recorded or any(recorded[key] != thread_totals[key] for key in FIELDS):
                    consistent = False
    except (OSError, ValueError):
        # A killed process can leave a partial tail. Keep receipts already read.
        consistent = False
    observed = (
        token_totals({key: sum(usage[key] for usage in responses.values()) for key in FIELDS})
        if responses else None
    )
    completed: dict[str, int] | None = None
    completed_count = 0
    try:
        completed, completed_count = _completed_usage(
            directory / "codex_events.jsonl", offset=events_offset
        )
        if not exited_cleanly:
            completed = None
    except (OSError, ValueError):
        completed = None
    cur_totals = observed if responses else completed
    cur_complete = completed is not None and consistent and (not responses or observed == completed)

    if accumulator is None:
        final_complete = cur_complete
        final_ids = sorted(responses)
        final_source = "codex_responses" if responses else "codex_turn" if completed else None
        final_totals = cur_totals
    else:
        acc_responses: dict[str, dict[str, int]] = accumulator.setdefault("responses", {})
        for uid, usage in responses.items():
            if acc_responses.setdefault(uid, usage) != usage:
                consistent = False
        fallback_totals: list[dict[str, int]] = accumulator.setdefault("fallback_totals", [])
        if not responses and cur_totals is not None:
            fallback_totals.append(cur_totals)
        prior_ok = bool(accumulator.get("prior_ok", True))
        merged_items = [*acc_responses.values(), *fallback_totals]
        final_totals = (
            token_totals({key: sum(item[key] for item in merged_items) for key in FIELDS})
            if merged_items else None
        )
        final_complete = prior_ok and cur_complete
        accumulator["prior_ok"] = final_complete
        accumulator["attempts"] = int(accumulator.get("attempts", 0)) + 1
        final_ids = sorted(acc_responses)
        final_source = (
            "codex_responses" if acc_responses else "codex_turn" if fallback_totals else None
        )

    temporary = directory / (RECEIPT + ".tmp")
    try:
        temporary.write_text(json.dumps({
            "schema": SCHEMA, "complete": final_complete, "response_ids": final_ids,
            "source": final_source,
            "totals": final_totals,
        }) + "\n", encoding="utf-8")
        temporary.replace(directory / RECEIPT)
    except OSError:
        _LOG.warning("Could not write Codex usage receipt", exc_info=True)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            _LOG.warning("Could not remove incomplete Codex usage receipt", exc_info=True)
