# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The constants and the pure geometry of the contact contract.

Nothing in this module imports a simulator, a benchmark or a host.  Every number is a
property of the *machinery* the contract is built out of, not of a task:

* the per-action travel bounds come from this controller's step sizes;
* the contact floor comes from the IK solver's own convergence tolerance;
* the action reserves are sums of the primitive action counts (gripper loop, lift,
  withdraw, pull), never a measured task length.

The same module is used by every benchmark adapter, so a change here changes every
benchmark at once - which is the point.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ...evidence import GRASP_LIFT_M

#: The five motion contracts ``serve`` implements.
MODES = ("insert", "grasp", "place", "press", "turn")
#: Lateral search patterns.  ``auto`` and ``spiral`` are the same Archimedean spiral (``auto``
#: keeps room for a future sigma-gated choice); ``line`` scans one transverse axis.
SEARCHES = ("auto", "none", "spiral", "line")
#: How the contact phase is verified after the motion.
VERIFIES = ("pull", "lift", "settle", "none")

#: A push is this long when the arm is outside the probe zone (metres per native action).
ADVANCE_STEP_M = 0.0025
#: The push slows to this inside the probe zone, and never goes below it after contact.
PROBE_STEP_M = 0.0005
#: Consecutive actions above ``touch`` that make a contact.
CONTACT_STEPS = 2
#: The servo is calibrated to the IK solver's own convergence tolerance, not to a task.
SERVO_POS_TOL_M = 0.0002
#: Contact threshold floor when the free-space baseline is tiny: three IK tolerances.
TOUCH_FLOOR_M = 3.0 * SERVO_POS_TOL_M
#: Maximum travel for one contract (arm-workspace bound, not a task depth).
MAX_SERVO_TRAVEL_M = 0.08
#: The pull probe retracts this far (metres) and is measured over this many actions.
PULL_BACK_M = 0.002
PULL_ACTIONS = 4
#: ``seated`` needs the pull resistance to be at least this multiple of ``touch``.
PULL_FRACTION = 1.5
#: A depth counts as reached within this slack of the requested one (metres).
DEPTH_SLACK_M = 0.002
#: The axial loop stops within this of its target (metres).  The IK solver treats a pose
#: error under 0.05 mm as converged and returns the seed unchanged, so a smaller slack would
#: spin on an uncommandable last micrometre until the budget ran out.
ARRIVE_SLACK_M = 1e-4
#: An axial residual above this multiple of ``touch`` is a stall, not a contact.
STALL_FACTOR = 3.0
#: A deeper-than-measured free push this far (metres) without contact means the measured
#: point was empty: search laterally.
SEARCH_TRIGGER_M = 0.004
#: Search geometry: at most this many lateral points, each pressing this far (metres).
SEARCH_MAX_POINTS = 49
SEARCH_PRESS_M = 0.001
#: Steps of the lateral search are at least this long (metres): four IK tolerances.
SEARCH_MIN_STEP_M = 0.0008
#: Lateral search radius upper bound (metres), capping budget under large measurement sigma.
SEARCH_MAX_RADIUS_M = 0.015
#: The search is capped by the remaining budget: at most this many actions per point.
SEARCH_ACTIONS_PER_POINT = 2
#: Minimum finger separation for the servo's mechanical hold check.
HOLD_WIDTH_MIN_M = 0.003
#: Place: withdraw this far after opening.
PLACE_LIFT_M = 0.01
#: The gripper loop: stop when the opening moves less than this between actions, and never
#: spend more than this many actions on it.
GRIP_STILL = 0.004
GRIP_MAX_ACTIONS = 10
#: Action reserves derived from the primitives, not tuned per task:
#: grasp = close loop + two lift actions + two safety.
GRASP_RESERVE = GRIP_MAX_ACTIONS + 2 + 2
#: place = open loop + four withdraw actions + two safety.
PLACE_RESERVE = GRIP_MAX_ACTIONS + 4 + 2
#: insert = pull-verification actions + two safety.
INSERT_RESERVE = PULL_ACTIONS + 2
#: Turn: at most this many degrees per action, back off this much on a stall.
TURN_STEP_DEG = 5.0
TURN_BACKOFF_DEG = 2.0
#: Turn: a residual above this multiple of ``touch`` is a stall.
TURN_CAP_FACTOR = 3.0
#: Turn: the measured angle has to be within this of ``turn_deg``.
TURN_TOL_DEG = 3.0
#: The free-space approach is capped at ``max(3, max_steps // 3)`` actions so a distant
#: target cannot spend the whole contract on transport.
MAX_APPROACH_SHARE = 3


def unit(value: Any, name: str = "axis") -> np.ndarray:
    """A finite, non-zero 3-vector as a unit vector."""

    try:
        vec = np.asarray([float(v) for v in value], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be three numbers") from exc
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} must be three finite numbers")
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        raise ValueError(f"{name} must not be the zero vector")
    return vec / norm


def basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors spanning the plane perpendicular to ``axis`` (right-handed)."""

    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(axis @ helper)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    u = np.cross(helper, axis)
    u = u / float(np.linalg.norm(u))
    return u, np.cross(axis, u)


def touch_threshold(baseline_m: float) -> float:
    """The contact threshold for one episode: ``max(3 * baseline, 3 * IK tolerance)``."""

    baseline = max(0.0, float(baseline_m))
    return max(3.0 * baseline, TOUCH_FLOOR_M)


def search_radius(tol_m: float, sigma_m: float) -> float:
    """The lateral search radius: ``min(max(2 sigma, tol), 15 mm)``.

    Two sigma covers the measurement uncertainty, ``tol`` keeps tight measurements from
    under-covering the clearance, and 15 mm bounds the per-contract search budget.
    """

    return min(max(2.0 * float(sigma_m), float(tol_m)), SEARCH_MAX_RADIUS_M)


def search_step(sigma_m: float, tol_m: float | None = None) -> float:
    """Lateral search pitch bounded by both clearance ``tol_m`` and ``sigma_m``."""

    sigma = max(0.0, float(sigma_m))
    if tol_m is None:
        return max(SEARCH_MIN_STEP_M, sigma / 3.0)
    tol = max(SEARCH_MIN_STEP_M, float(tol_m))
    return min(max(SEARCH_MIN_STEP_M, 0.75 * tol), max(SEARCH_MIN_STEP_M, 0.5 * sigma))


def spiral_offsets(
    radius_m: float, step_m: float, max_points: int = SEARCH_MAX_POINTS
) -> list[tuple[float, float]]:
    """Archimedean-spiral offsets from the centre out to ``radius_m``, spaced ~``step_m``.

    The spiral is ``r(theta) = a * theta`` with ``a = step / (2 pi)``; its arc length from the
    centre to ``theta`` is ``a / 2 * (theta * sqrt(1 + theta^2) + asinh(theta))``.  Each point
    is the ``theta`` whose arc length is the next multiple of ``step_m`` (solved by bisection),
    so consecutive points are about one step apart and the covered radius after ``N`` points is
    ``0.56 * step * sqrt(N)``.  The centre is the first point.  Pure and deterministic.
    """

    radius = max(0.0, float(radius_m))
    step = max(1e-6, float(step_m))
    limit = max(1, int(max_points))
    a = step / (2.0 * math.pi)

    def arc(theta: float) -> float:
        return 0.5 * a * (theta * math.sqrt(1.0 + theta * theta) + math.asinh(theta))

    def theta_at(arc_length: float) -> float:
        lo, hi = 0.0, 1.0
        while arc(hi) < arc_length:
            hi *= 2.0
            if hi > 1e6:  # astronomically far outside any search: keep the maths finite
                return hi
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if arc(mid) < arc_length:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    points: list[tuple[float, float]] = [(0.0, 0.0)]
    for index in range(1, limit):
        theta = theta_at(index * step)
        r = a * theta
        if r > radius + 1e-12:
            break
        # Archimedean angle: unwrap by the number of turns the radius implies
        angle = theta
        points.append((r * math.cos(angle), r * math.sin(angle)))
    return points


def line_offsets(
    radius_m: float, step_m: float, max_points: int = SEARCH_MAX_POINTS
) -> list[tuple[float, float]]:
    """A one-dimensional scan along the transverse ``u`` axis: 0, +s, -s, +2s, -2s, ...

    ``line`` is the pattern for a slot whose long axis is known (the transverse basis is
    deterministic): scanning it first is cheaper than a spiral.  Pure and deterministic.
    """

    radius = max(0.0, float(radius_m))
    step = max(1e-6, float(step_m))
    limit = max(1, int(max_points))
    points: list[tuple[float, float]] = [(0.0, 0.0)]
    for index in range(1, limit):
        offset = step * ((index + 1) // 2) * (1.0 if index % 2 else -1.0)
        if abs(offset) > radius + 1e-12:
            break
        points.append((offset, 0.0))
    return points


def seated_evidence(
    depth_ok: bool, contact_seen: bool, resistance_m: float, touch_m: float, verify: str
) -> bool:
    """``depth and contact and (pull)``: the complete insert evidence (never task success)."""

    if not (depth_ok and contact_seen):
        return False
    if verify != "pull":
        return True
    return float(resistance_m) >= PULL_FRACTION * float(touch_m)


def angle_about_axis(r0: np.ndarray, r1: np.ndarray, axis: np.ndarray) -> float:
    """Signed rotation (degrees) about the world ``axis`` that takes ``r0`` to ``r1``."""

    rel = np.asarray(r0, dtype=np.float64).T @ np.asarray(r1, dtype=np.float64)
    cos = max(-1.0, min(1.0, (float(np.trace(rel)) - 1.0) / 2.0))
    angle = math.acos(cos)
    if angle < 1e-9:
        return 0.0
    w = np.array(
        [
            rel[2, 1] - rel[1, 2],
            rel[0, 2] - rel[2, 0],
            rel[1, 0] - rel[0, 1],
        ]
    )
    local_axis = np.asarray(r0, dtype=np.float64).T @ np.asarray(axis, dtype=np.float64)
    if float(np.linalg.norm(w)) < 1e-9 and cos < 0.0:
        return math.degrees(angle)  # Both directions end at the same pose after a half turn.
    sign = 1.0 if float(w @ local_axis) >= 0.0 else -1.0
    return math.degrees(angle) * sign


def rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """The rotation matrix of ``angle_rad`` about the unit ``axis``."""

    x, y, z = (float(v) for v in axis)
    c, s, t = math.cos(angle_rad), math.sin(angle_rad), 1.0 - math.cos(angle_rad)
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
    )


def p95(values: list[float]) -> float:
    """The 95th percentile of ``values`` (0.0 for an empty list)."""

    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), 95))


__all__ = [
    "ADVANCE_STEP_M",
    "ARRIVE_SLACK_M",
    "CONTACT_STEPS",
    "DEPTH_SLACK_M",
    "GRASP_LIFT_M",
    "GRASP_RESERVE",
    "GRIP_MAX_ACTIONS",
    "GRIP_STILL",
    "HOLD_WIDTH_MIN_M",
    "INSERT_RESERVE",
    "MAX_APPROACH_SHARE",
    "MAX_SERVO_TRAVEL_M",
    "MODES",
    "PLACE_LIFT_M",
    "PLACE_RESERVE",
    "PROBE_STEP_M",
    "PULL_ACTIONS",
    "PULL_BACK_M",
    "PULL_FRACTION",
    "SEARCHES",
    "SEARCH_ACTIONS_PER_POINT",
    "SEARCH_MAX_POINTS",
    "SEARCH_MAX_RADIUS_M",
    "SEARCH_MIN_STEP_M",
    "SEARCH_PRESS_M",
    "SEARCH_TRIGGER_M",
    "SERVO_POS_TOL_M",
    "STALL_FACTOR",
    "TOUCH_FLOOR_M",
    "TURN_BACKOFF_DEG",
    "TURN_CAP_FACTOR",
    "TURN_STEP_DEG",
    "TURN_TOL_DEG",
    "VERIFIES",
    "angle_about_axis",
    "basis",
    "line_offsets",
    "p95",
    "rodrigues",
    "search_radius",
    "search_step",
    "seated_evidence",
    "spiral_offsets",
    "touch_threshold",
    "unit",
]
