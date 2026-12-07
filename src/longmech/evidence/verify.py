"""Judge motion and placement, and account for the observable episode budget."""

from __future__ import annotations

import math
from collections.abc import MutableMapping, Sequence
from typing import Any

from .read import as_detection, as_move_result, read_field
from .schema import evaluate, grasp_lift_bar_mm, missing, observed, render_predicate, resolve_schema
from .types import Budget, Sighting, Verdict, _action_count, _finite

__all__ = [
    "budget_left",
    "did_move",
    "evaluate",
    "grasp_lift_bar_mm",
    "missing",
    "observed",
    "render_predicate",
    "resolve_schema",
    "spent",
    "verify_grasp",
    "verify_move",
    "verify_placement",
]

POSITION_TOL_M = 0.01
ANGLE_TOL_DEG = 5.0
BENIGN_NOTE_MARKERS = ("interchangeable", "half a turn")


def did_move(result: Any) -> bool:
    """Distinguish a refused motion from one that moved but missed."""

    steps = int(read_field(result, "steps_used") or 0)
    if steps <= 0 or read_field(result, "ik_error") is not None:
        return False
    if read_field(result, "path") is not None:
        return True
    start = read_field(result, "start_xyz")
    final = read_field(result, "final_xyz")
    return start is not None and final is not None and math.dist(start, final) > 1e-6


def verify_move(
    result: Any,
    tol_m: float = POSITION_TOL_M,
    tol_deg: float = ANGLE_TOL_DEG,
) -> Verdict:
    """Check arrival independently of the device's episode-end flag."""

    move = as_move_result(result)
    reasons = []
    if move.blocked:
        reasons.append("blocked")
    if move.ik_error:
        reasons.append(f"ik_error:{move.ik_error}")
    if not move.reached:
        reasons.append("not_reached")
    dist, angle = move.dist_to_target_m, move.orientation_error_deg
    if not math.isfinite(dist) or dist > tol_m:
        reasons.append(f"dist={dist:.4f}>{tol_m}")
    if not math.isfinite(angle) or angle > tol_deg:
        reasons.append(f"angle={angle:.1f}>{tol_deg}")
    if move.note and not any(marker in str(move.note).lower() for marker in BENIGN_NOTE_MARKERS):
        reasons.append(f"near_miss_note:{move.note}")
    return Verdict(
        reached=not reasons,
        truncated=move.truncated,
        reason=";".join(reasons),
        evidence={
            "dist_to_target_m": dist,
            "orientation_error_deg": angle,
            "blocked": move.blocked,
            "ik_error": move.ik_error,
            "note": move.note,
            "episode_over": move.truncated,
            "did_move": did_move(result),
        },
    )


def verify_grasp(
    robo: Any,
    expect_width_m: float,
    tolerance_m: float = 0.01,
    arm: str = "right",
    was_width_m: float | None = None,
    grip_result: Any = None,
) -> Verdict:
    """Check retention and whether the measured aperture matches the sighting."""

    fallback = grip_result is None
    state = getattr(robo, "state", None)
    source = state() if fallback and callable(state) else grip_result
    if source is None:
        raise ValueError("verify_grasp needs a grip result or a readable robo")
    if fallback:
        source = read_field(source, f"{arm}_gripper", source)
    holding = read_field(source, "holding")
    width = read_field(source, "width_m")
    reasons = []
    if holding is None:
        reasons.append("no_grip_result" if fallback else "host_reported_no_holding")
    elif not holding:
        reasons.append("not_holding")
    if not _finite(width):
        reasons.append("no_width")
    else:
        width = float(width)
        if not _finite(expect_width_m) or abs(width - float(expect_width_m)) > tolerance_m:
            reasons.append(f"width={width:.4f} vs expected {expect_width_m} (tol {tolerance_m})")
        if was_width_m is not None and abs(width - float(was_width_m)) < 1e-6:
            reasons.append("width_unchanged_after_close")
    return Verdict(
        held=not reasons,
        reason=";".join(reasons),
        evidence={
            "holding": holding,
            "width_m": width,
            "opening": read_field(source, "opening"),
            "release_state": read_field(source, "release_state"),
        },
    )


def verify_placement(
    det: Sighting,
    target_xy: Sequence[float],
    tol_m: float = POSITION_TOL_M,
    target_axis_deg: float | None = None,
    tol_deg: float = ANGLE_TOL_DEG,
) -> Verdict:
    """Check the reported position and any requested bearing on a fresh sighting."""

    det = as_detection(det)
    if not det.complete(("center_xyz",)) or det.uncertain or det.quality.get("agree") is False:
        return Verdict(reason="no_fresh_detection")
    dist = math.hypot(
        det.center_xyz[0] - float(target_xy[0]), det.center_xyz[1] - float(target_xy[1])
    )
    reasons = []
    if not math.isfinite(dist) or dist > tol_m:
        reasons.append(f"xy_dist={dist:.4f}>{tol_m}")
    axis_err = None
    if target_axis_deg is not None:
        if not det.complete(("long_axis_deg",)) or not _finite(target_axis_deg):
            reasons.append("no_placement_axis")
        else:
            axis_err = abs((float(det.long_axis_deg) - target_axis_deg + 180) % 360 - 180)
            if axis_err > tol_deg:
                reasons.append(f"axis_err={axis_err:.1f}>{tol_deg}")
    return Verdict(
        placed=not reasons,
        reason=";".join(reasons),
        evidence={"xy_dist": dist, "axis_err": axis_err},
    )


def budget_left(robo: Any, step_limit: int | None = None, grip_result: Any = None) -> int | None:
    """Count remaining native actions if both a limit and a counter were reported."""

    limit = step_limit
    if limit is None:
        for name in ("step_limit", "max_actions", "limit"):
            limit = read_field(grip_result, name)
            if limit is not None:
                break
    if limit is None:
        return None
    state = getattr(robo, "state", None)
    observed_state = state() if callable(state) else None
    for source in (observed_state, robo, grip_result):
        for name in ("step", "updates", "steps"):
            used = read_field(source, name)
            if callable(used):
                used = used()
            if used is not None:
                return max(0, int(limit) - max(0, int(used)))
    return None


def spent(state: Budget | MutableMapping[str, int], steps: int) -> int:
    """Record used actions in the episode's local counter."""

    if isinstance(state, Budget):
        return state.spend(steps)
    used = _action_count(state.get("used", 0)) + _action_count(steps)
    state["used"] = used
    return used
