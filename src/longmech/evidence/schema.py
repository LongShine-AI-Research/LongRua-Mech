# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Calibrated predicates over measured channels, producing JSON-friendly verdicts."""

from __future__ import annotations

import math
import operator
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .types import KLEENE_ORDER, Gate

# The servo requests two half-steps totalling the nominal 3 mm verification lift.
GRASP_LIFT_M = 0.003
GRASP_LIFT_BAR_MM = GRASP_LIFT_M * 1000.0
GRASP_LIFT_BAR_ENV = "LONGMECH_CALIB_LIFT_BAR_MM"


def grasp_lift_bar_mm() -> float:
    """Read the runner's calibration pin, with the frozen bar as the default."""

    raw = os.environ.get(GRASP_LIFT_BAR_ENV, "").strip()
    if not raw:
        return GRASP_LIFT_BAR_MM
    bar = float(raw)
    if not math.isfinite(bar) or not 0 <= bar <= GRASP_LIFT_BAR_MM:
        raise ValueError(f"{GRASP_LIFT_BAR_ENV} must be in [0, {GRASP_LIFT_BAR_MM}]")
    return bar


#: The three verdict statuses in strong Kleene order (false < provisional < true).
STATUSES = KLEENE_ORDER

#: How a channel is spelled in a rendered predicate (the channel names themselves stay bare).
_DISPLAY = {
    "opening": "opening",
    "lift": "lift_mm",
    "depth": "depth_mm",
    "lateral": "lateral_mm",
    "axis": "axis_deg",
    "turned": "turned_deg",
    "contact": "contact",
    "pull": "pull",
    "support": "support",
    "upright": "upright",
    "footprint": "footprint",
    "cavity": "cavity",
    "engagement": "engagement",
}

_OPS = {
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
}


@dataclass(frozen=True)
class Channel:
    """One evidence channel: whether it was measurable, and the value when it was."""

    available: bool
    value: float | bool | None = None
    note: str = ""


def observed(value: float | bool, note: str = "") -> Channel:
    """A channel this host measured."""

    return Channel(True, value, note)


def missing(note: str = "") -> Channel:
    """A channel this host could not measure for the selected schema."""

    return Channel(False, None, note)


@dataclass(frozen=True)
class Term:
    """One conjunct of a predicate: a channel, a comparison and a threshold key."""

    channel: str
    op: str
    threshold: str | None = None
    #: When set, the right-hand side is ``thresholds[threshold] - thresholds[tolerance]``.
    tolerance: str | None = None
    #: The boolean the channel has to have for an ``op="is"`` term.
    expected: bool = True


@dataclass(frozen=True)
class Schema:
    """One evidence contract: its terms, its default thresholds and the mode it serves."""

    name: str
    mode: str
    terms: tuple[Term, ...]
    defaults: Mapping[str, float]

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(term.channel for term in self.terms))


_INSERT_TERMS = (
    Term("depth", ">=", "depth_bar_mm"),
    Term("lateral", "<=", "lateral_tol_mm"),
    Term("axis", "<=", "axis_tol_deg"),
)

_INSERT_DEFAULTS = {
    # Overridden by every caller that knows the contract; zero is the neutral fallback.
    "depth_bar_mm": 0.0,
    "lateral_tol_mm": 3.0,
    "axis_tol_deg": 2.0,
}

#: Every schema, keyed by the name a caller passes as ``schema`` / ``verdict_schema``.
SCHEMAS: dict[str, Schema] = {
    "grasp": Schema(
        name="grasp",
        mode="grasp",
        terms=(
            Term("opening", ">=", "opening_min"),
            Term("opening", "<", "opening_max"),
            Term("lift", ">=", "lift_min_mm"),
        ),
        defaults={"opening_min": 0.01, "opening_max": 0.9, "lift_min_mm": GRASP_LIFT_BAR_MM},
    ),
    "insert-loose": Schema(
        name="insert-loose",
        mode="insert",
        terms=_INSERT_TERMS,
        defaults=dict(_INSERT_DEFAULTS),
    ),
    "insert-tight": Schema(
        name="insert-tight",
        mode="insert",
        terms=(
            *_INSERT_TERMS,
            Term("contact", "is"),
            Term("pull", "is"),
        ),
        defaults=dict(_INSERT_DEFAULTS),
    ),
    "place": Schema(
        name="place",
        mode="place",
        terms=(
            Term("support", "is"),
            Term("upright", "is"),
            Term("footprint", "is"),
        ),
        defaults={},
    ),
    "place-container": Schema(
        name="place-container",
        mode="place",
        terms=(
            Term("footprint", "is"),
            Term("cavity", "is"),
        ),
        defaults={},
    ),
    "place-hanging": Schema(
        name="place-hanging",
        mode="place",
        terms=(
            Term("engagement", "is"),
            Term("contact", "is"),
        ),
        defaults={},
    ),
    "place-seated": Schema(
        name="place-seated",
        mode="place",
        terms=(
            Term("depth", ">=", "depth_bar_mm"),
            Term("contact", "is"),
        ),
        defaults={"depth_bar_mm": 0.0},
    ),
    "turn": Schema(
        name="turn",
        mode="turn",
        terms=(Term("turned", ">=", "requested_deg", tolerance="turn_tol_deg"),),
        defaults={"requested_deg": 0.0, "turn_tol_deg": 3.0},
    ),
    "press": Schema(
        name="press",
        mode="press",
        terms=(Term("depth", ">=", "depth_bar_mm"), Term("contact", "is")),
        defaults={"depth_bar_mm": 0.0},
    ),
}

#: The schema a mode uses when the caller says ``auto``.  Insert is loose unless tight is
#: requested: a loose fit cannot supply the contact/pull signal.
MODE_DEFAULTS = {
    "grasp": "grasp",
    "insert": "insert-loose",
    "place": "place",
    "press": "press",
    "turn": "turn",
}

#: Shorthand a caller may pass instead of a schema name.
ALIASES = {
    "loose": "insert-loose",
    "tight": "insert-tight",
    "planar": "place",
    "container": "place-container",
    "hanging": "place-hanging",
    "seated_insertion": "place-seated",
}


def resolve_schema(mode: str, requested: str | None = "auto") -> str:
    """The schema name for ``mode``, validating that ``requested`` applies to it.

    ``"auto"`` (the default) is the mode's default schema: insert is ``insert-loose`` unless
    the caller asks for ``"tight"``/``"insert-tight"``.  A schema that belongs to another mode
    is refused instead of being silently reinterpreted.
    """

    if mode not in MODE_DEFAULTS:
        raise ValueError(f"no verdict schema for mode {mode!r}")
    if requested is None:
        requested = "auto"
    if not isinstance(requested, str):
        raise ValueError(f"schema must be a string, got {type(requested).__name__}")
    key = requested.strip().lower()
    if key in ("", "auto"):
        return MODE_DEFAULTS[mode]
    key = ALIASES.get(key, key)
    schema = SCHEMAS.get(key)
    if schema is None:
        raise ValueError(f"schema must be one of {(*SCHEMAS,)} or 'auto', got {requested!r}")
    if schema.mode != mode:
        raise ValueError(f"schema {key!r} is for mode {schema.mode!r}, not {mode!r}")
    return key


def _as_channel(raw: Any) -> Channel:
    if isinstance(raw, Channel):
        return raw
    if raw is None:
        return missing("not reported")
    if isinstance(raw, bool):
        return observed(raw)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"channel values must be numbers or booleans, got {raw!r}") from exc
    if not math.isfinite(value):
        return missing("not finite")
    return observed(value)


def _fmt(value: float) -> str:
    return f"{float(value):.6g}"


def _rhs(term: Term, thresholds: Mapping[str, float]) -> float:
    if term.threshold is None:
        raise ValueError(f"term {term.channel!r} needs a threshold key")
    value = float(thresholds[term.threshold])
    if term.tolerance is not None:
        value -= float(thresholds[term.tolerance])
    return value


def render_predicate(schema: Schema | str, thresholds: Mapping[str, Any] | None = None) -> str:
    """The schema's predicate with its thresholds substituted, e.g. ``insert-tight: ...``."""

    schema = SCHEMAS[schema] if isinstance(schema, str) else schema
    merged = {**schema.defaults, **dict(thresholds or {})}
    parts: list[str] = []
    for term in schema.terms:
        display = _DISPLAY.get(term.channel, term.channel)
        if term.op == "is":
            expected = "true" if term.expected else "false"
            parts.append(f"{display} is {expected}")
            continue
        if term.tolerance is not None:
            left = _fmt(merged[term.threshold])
            right = _fmt(merged[term.tolerance])
            parts.append(f"{display} {term.op} {left} - {right}")
        else:
            parts.append(f"{display} {term.op} {_fmt(_rhs(term, merged))}")
    return f"{schema.name}: " + " and ".join(parts)


def evaluate(
    schema: Schema | str,
    channels: Mapping[str, Channel | float | bool | None],
    *,
    thresholds: Mapping[str, Any] | None = None,
    context: str = "",
) -> dict[str, Any]:
    """Judge one schema against the channels a host could measure.

    Combines term gates under strong Kleene conjunction (``false < provisional < true``):
    any observed contradiction immediately returns ``"false"`` (a missing channel never
    masks an observed violation, though absent channels remain listed in
    ``evidence_gap``).  ``"provisional"`` is returned only when no contradiction is
    observed yet at least one required channel is absent, ``None``, or unavailable.
    ``"true"`` requires every channel to be available and hold.
    """

    if isinstance(schema, str):
        if schema not in SCHEMAS:
            raise ValueError(f"unknown verdict schema {schema!r}")
        schema = SCHEMAS[schema]
    merged = {**schema.defaults, **dict(thresholds or {})}
    gates: list[Gate] = []
    for term in schema.terms:
        channel = _as_channel(channels.get(term.channel))
        if not channel.available or channel.value is None:
            gates.append(Gate(None, evidence_gap=(term.channel,)))
        elif term.op == "is":
            # Preserve explicit booleans and the conventional numeric 0/1 encoding.
            if channel.value not in (True, False):
                gates.append(Gate(None, evidence_gap=(term.channel,)))
            else:
                value = bool(channel.value)
                reason = "" if value is term.expected else f"{term.channel} is {str(value).lower()}"
                gates.append(Gate(value is term.expected, reason))
        else:
            value = float(channel.value)
            if isinstance(channel.value, bool) or not math.isfinite(value):
                gates.append(Gate(None, evidence_gap=(term.channel,)))
                continue
            rhs = _rhs(term, merged)
            passed = _OPS[term.op](value, rhs)
            display = _DISPLAY.get(term.channel, term.channel)
            reason = "" if passed else f"{display} {_fmt(value)} {term.op} {_fmt(rhs)} is false"
            gates.append(Gate(passed, reason))

    gate = Gate.all(*gates)
    if gate.passed is False:
        reason = "evidence contradicts: " + gate.reason
        if gate.evidence_gap:
            reason += "; missing evidence: " + ", ".join(gate.evidence_gap)
    elif gate.passed is None:
        reason = "missing evidence: " + ", ".join(gate.evidence_gap)
    else:
        reason = "all required evidence holds: " + ", ".join(schema.channels)
    if context:
        reason += f" (serve: {context})"
    return {
        "status": gate.status,
        "predicate": render_predicate(schema, merged),
        "channels": list(schema.channels),
        "evidence_gap": list(gate.evidence_gap),
        "reason": reason,
    }


__all__ = [
    "ALIASES",
    "Channel",
    "GRASP_LIFT_BAR_ENV",
    "GRASP_LIFT_BAR_MM",
    "GRASP_LIFT_M",
    "MODE_DEFAULTS",
    "SCHEMAS",
    "STATUSES",
    "Schema",
    "Term",
    "evaluate",
    "grasp_lift_bar_mm",
    "missing",
    "observed",
    "render_predicate",
    "resolve_schema",
]
