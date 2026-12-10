# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Run one contact contract against any backend and record its evidence.

This is the entry point every benchmark host calls.  It knows the contract, the result
schema and the log format, and nothing about a simulator.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from .backend import ContactBackend, _read_pose
from .servo import ContactServo, auto_serve_params, validate_serve


def empty_result(params: Mapping[str, Any] | None, error: str) -> dict[str, Any]:
    """The result of a refused contract: argument errors are not measured outcomes."""

    return {"error": error, "mode": (params or {}).get("mode"), "ok": False}


def write_log(
    params: Mapping[str, Any] | None,
    result: dict[str, Any],
    contact: list[dict[str, Any]],
    step0: int | None,
    *,
    episode_id: str | None = None,
) -> None:
    """Append one JSONL record when ``LONGMECH_SERVE_LOG`` or a result dir is set.

    Prefer ``LONGMECH_EPISODE_DIR`` (per-episode isolation) when available, otherwise fall
    back to ``LONGMECH_RESULT_DIR/serve.jsonl`` and stamp ``episode_id`` on each record.
    """

    path = os.environ.get("LONGMECH_SERVE_LOG")
    if not path:
        ep_dir = os.environ.get("LONGMECH_EPISODE_DIR")
        if ep_dir:
            path = os.path.join(ep_dir, "serve.jsonl")
        else:
            result_dir = os.environ.get("LONGMECH_RESULT_DIR")
            if result_dir:
                path = os.path.join(result_dir, "serve.jsonl")
    if not path:
        return
    record = {
        "ts": time.time(),
        "episode_id": episode_id or os.environ.get("LONGMECH_EPISODE_ID"),
        "step0": step0,
        "mode": (params or {}).get("mode"),
        "param_sources": (params or {}).get("_param_sources"),
        "params": {
            key: (value.tolist() if isinstance(value, np.ndarray) else value)
            for key, value in (params or {}).items()
            if key != "mode" and not key.startswith("_")
        },
        "result": {
            key: (value.tolist() if isinstance(value, np.ndarray) else value)
            for key, value in result.items()
        },
        "contact": contact,
    }
    for name in ("release_guard", "guard_decisions"):
        if name in result:
            record[name] = result[name]
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=float) + "\n")
    except (OSError, TypeError, ValueError, OverflowError):  # logs must not fail the motion
        pass


def step_of(backend: ContactBackend) -> int | None:
    """The episode step the contract started at, when the backend can say (log only)."""

    try:
        getter = getattr(backend, "step_index", None)
        return int(getter()) if callable(getter) else None
    except Exception:  # The step cursor is optional telemetry.
        return None


EPISODE_HOME_RESERVE = 25
MIN_CONTRACT_STEPS = 4


def run_contract(
    backend: ContactBackend,
    params: Mapping[str, Any],
    *,
    step0: int | None = None,
    log: bool = True,
) -> dict[str, Any]:
    """Validate and execute a guarded contract, logging coarse inputs and measured results.

    Refinement is a backend capability. When used, its evidence appears in the
    result while the logged parameters retain the caller's coarse target.
    """

    # The validator defines the only tool arguments. A policy passed in params is refused.
    raw = params if isinstance(params, Mapping) else None
    ep_id = getattr(backend, "episode_id", None)
    if callable(ep_id):
        ep_id = ep_id()
    try:
        if raw is None:
            raise TypeError("contact arguments must be a mapping")
        options = dict(raw)
        if backend.arm:
            options.setdefault("arm", backend.arm)
        validated = validate_serve(**options)
    except (TypeError, ValueError, OverflowError) as exc:
        result = empty_result(raw, str(exc))
        if log:
            write_log(raw, result, [], step0, episode_id=ep_id)
        return result

    if log and step0 is None:
        step0 = step_of(backend)
    try:
        tcp = _read_pose(backend)[:3, 3]
    except Exception as exc:  # Missing initial pose is a typed refusal.
        result = empty_result(validated, f"no usable arm pose: {type(exc).__name__}: {exc}")
        result.update(reason="unreachable", residual_source="none")
        if log:
            write_log(validated, result, [], step0, episode_id=ep_id)
        return result

    params = auto_serve_params(validated, tcp)
    rem_ep: int | None = None
    rem_getter = getattr(backend, "remaining_episode_steps", None)
    if callable(rem_getter):
        try:
            rem_val = rem_getter()
            if isinstance(rem_val, int) and not isinstance(rem_val, bool):
                rem_ep = rem_val
        except Exception:
            rem_ep = None
    if isinstance(rem_ep, int) and rem_ep > 0:
        if rem_ep < 160 and (params.get("_param_sources") or {}).get("steps") == "auto":
            params["max_steps"] = min(
                params["max_steps"],
                max(MIN_CONTRACT_STEPS, (rem_ep - EPISODE_HOME_RESERVE) // 2),
            )
        allowed = max(MIN_CONTRACT_STEPS, rem_ep - EPISODE_HOME_RESERVE)
        params["max_steps"] = min(params["max_steps"], allowed)
    try:
        run = ContactServo(backend, params)
    except (TypeError, ValueError) as exc:  # Invalid host policy or calibration.
        result = empty_result(params, str(exc))
        if log:
            write_log(params, result, [], step0, episode_id=ep_id)
        return result
    try:
        result = run.run()
    except Exception as exc:  # Preserve partial evidence even if the backend is unreadable.
        if type(exc).__name__ == "EpisodeFinished":
            run.episode_over = True
            result = run._result(
                ok=False,
                reason="episode_over",
                depth=None,
                resistance=0.0,
                truncated=True,
                suggest="the device episode ended",
                episode_over=True,
            )
        else:
            result = run._result(
                ok=False,
                reason="stalled",
                depth=None,
                resistance=0.0,
                truncated=True,
                suggest=(
                    f"the servo loop stopped: {type(exc).__name__}: {exc}; re-measure and retry"
                ),
                episode_over=run.episode_over,
            )
    if log:
        write_log(params, result, run.events, step0, episode_id=ep_id)
    telemetry = result.get("refinement_telemetry")
    if isinstance(telemetry, Mapping) and "axial_shadow" in telemetry:
        cleaned = {k: v for k, v in telemetry.items() if k != "axial_shadow"}
        result = {**result, "refinement_telemetry": cleaned}
    return result


__all__ = ["empty_result", "run_contract", "step_of", "write_log"]
