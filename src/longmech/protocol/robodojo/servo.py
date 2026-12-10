# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboDojo ``ContactBackend`` adapter for the unified contact servo behind ``robo.serve``.

All contact-loop control logic and first-principles physical constants live in
:mod:`longmech.mechanisms.contact`. This module supplies the RoboDojo joint-space
:class:`RoboDojoContactBackend` (computing Cartesian contact residuals via the arm
Jacobian ``e_xyz = J(q_meas)[:3] @ (q_cmd - q_meas)``) and re-exports the unified
constants and geometry helpers so existing imports remain stable.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...mechanisms.contact import (
    ContactBackend,
    Residual,
    empty_result,
    run_contract,
)
from ...mechanisms.contact import (
    validate_serve as _validate_contract,
)
from ...mechanisms.contact.geometry import (
    ADVANCE_STEP_M,
    ARRIVE_SLACK_M,
    CONTACT_STEPS,
    DEPTH_SLACK_M,
    GRASP_LIFT_M,
    GRASP_RESERVE,
    GRIP_MAX_ACTIONS,
    GRIP_STILL,
    HOLD_WIDTH_MIN_M,
    INSERT_RESERVE,
    MAX_APPROACH_SHARE,
    MAX_SERVO_TRAVEL_M,
    MODES,
    PLACE_LIFT_M,
    PLACE_RESERVE,
    PROBE_STEP_M,
    PULL_ACTIONS,
    PULL_BACK_M,
    PULL_FRACTION,
    SEARCH_ACTIONS_PER_POINT,
    SEARCH_MAX_POINTS,
    SEARCH_MAX_RADIUS_M,
    SEARCH_MIN_STEP_M,
    SEARCH_PRESS_M,
    SEARCH_TRIGGER_M,
    SEARCHES,
    SERVO_POS_TOL_M,
    STALL_FACTOR,
    TOUCH_FLOOR_M,
    TURN_BACKOFF_DEG,
    TURN_CAP_FACTOR,
    TURN_STEP_DEG,
    TURN_TOL_DEG,
    VERIFIES,
    angle_about_axis,
    line_offsets,
    rodrigues,
    search_radius,
    search_step,
    seated_evidence,
    spiral_offsets,
    touch_threshold,
)
from . import kinematics as kin


def validate_serve(
    *,
    mode: Any,
    target_xyz: Any,
    axis: Any = (0.0, 0.0, -1.0),
    depth_m: Any = None,
    tol_m: Any = None,
    sigma_m: Any = 0.0,
    arm: Any = "right",
    search: Any = "auto",
    verify: Any = "pull",
    max_steps: Any = None,
    turn_deg: Any = 0.0,
    verdict_schema: str | None = "auto",
    schema: str | None = None,
) -> dict[str, Any]:
    """Validate one RoboDojo contact contract using the unified contract validator."""

    if not isinstance(arm, str) or arm not in kin.ARMS:
        raise ValueError(f"arm must be one of {kin.ARMS}, got {arm!r}")
    return _validate_contract(
        mode=mode,
        target_xyz=target_xyz,
        axis=axis,
        depth_m=depth_m,
        tol_m=tol_m,
        sigma_m=sigma_m,
        arm=arm,
        search=search,
        verify=verify,
        max_steps=max_steps,
        turn_deg=turn_deg,
        verdict_schema=verdict_schema,
        schema=schema,
    )


class RoboDojoContactBackend(ContactBackend):
    """Joint-space ``ContactBackend`` over the RoboDojo native observation/action port."""

    supports_turn: bool = True
    residual_source: str = "joint_jacobian"

    def __init__(
        self,
        rt: Any,
        primitives: Any,
        start_joints: Any,
        arm: str,
        state: dict[str, Any],
    ) -> None:
        self.rt = rt
        self.primitives = primitives
        self.arm = arm
        self.episode_id = getattr(primitives, "episode_id", None)
        self._state: dict[str, Any] = state
        self._status: dict[str, Any] = {}
        self._last_cmd: np.ndarray | None = None
        self._seeds = {name: list(q) for name, q in dict(start_joints or {}).items()}
        self._seeds.setdefault(self.arm, self._q())
        self.last_plan_error: str | None = None

        guard = getattr(primitives.env, "placement_guard", None)
        if guard is not None:
            from ...runtime.guards import PlacementGuard

            if isinstance(guard, PlacementGuard):
                self.placement_guard = guard
            else:
                self._custom_placement_guard = guard
        evidence = getattr(primitives.env, "guard_evidence", None)
        if callable(evidence):
            self.guard_evidence = evidence
        refine = getattr(primitives, "refine_target", None)
        if callable(refine):
            self.refine_target = refine

    def _q(self) -> list[float]:
        return [float(v) for v in self.rt._joints(self._state, self.arm)]

    def tcp_pose(self) -> np.ndarray:
        pose = kin.fk(self.arm, self._q())
        out = np.eye(4)
        out[:3, :3] = pose[:3, :3]
        out[:3, 3] = kin.tcp(pose)
        return out

    def residual(self) -> Residual | None:
        if self._last_cmd is None:
            return Residual(0.0, 0.0, 0.0, np.zeros(3))
        q_meas = np.asarray(self._q(), dtype=np.float64)
        e_joint = self._last_cmd - q_meas
        jac, _end = kin.jacobian(self.arm, q_meas, offset=kin.TCP_OFFSET)
        e_xyz = np.asarray(jac[:3], dtype=np.float64) @ e_joint
        return Residual.from_vector(e_xyz, np.array([0.0, 0.0, 1.0]))

    def solve_pose(self, pose: np.ndarray) -> np.ndarray | None:
        res = kin.solve(self.arm, pose, self._q(), offset=kin.TCP_OFFSET, pos_tol=SERVO_POS_TOL_M)
        if not res.ok:
            self.last_plan_error = (
                f"IK missed the pose by {res.pos_err_m * 1000:.1f} mm / {res.rot_err_deg:.1f} deg"
            )
            return None
        return np.asarray(res.q, dtype=np.float64)

    def plan(self, pose: np.ndarray) -> list[np.ndarray] | None:
        ways, _taken, why, _note = self.rt._plan(
            self.arm, self._q(), pose, "auto", self._seeds
        )
        if why is not None or not ways:
            self.last_plan_error = why or "no reachable line to the standoff point"
            return None
        return [np.asarray(way, dtype=np.float64) for way in ways]

    def act(self, command: Any, grip: float | None = None) -> None:
        joints = np.asarray(command, dtype=np.float64)
        self._state, self._status = self.rt._act(
            self.primitives, self._state, {self.arm: joints.tolist()}, {self.arm: grip}
        )
        self._last_cmd = joints

    def hold(self, grip: float) -> str | None:
        self.act(self._q(), grip)
        return None

    def opening(self) -> float:
        return float(self.rt._opening(self._state, self.arm))

    def width_m(self) -> float:
        return float(self.rt.GRIP_ZERO_M + self.rt.GRIP_SPAN_M * self.opening())

    def ended(self) -> bool:
        if self._status and (self.rt._spent(self._status) or self._status.get("over")):
            return True
        over = getattr(self.primitives.env, "episode_over", None)
        return bool(over()) if callable(over) else False

    def cancel(self) -> None:
        cancel = getattr(self.primitives, "_check_cancelled", None)
        if callable(cancel):
            cancel()

    @property
    def port_guards_opening(self) -> bool:
        return getattr(self.primitives.env, "placement_guard", None) is not None

    def last_release_decision(self) -> dict[str, Any] | None:
        decisions = getattr(self.primitives.env, "last_release", None)
        if isinstance(decisions, dict):
            return decisions.get(self.arm)
        return None

    def step_index(self) -> int | None:
        if "step" in self._status:
            return int(self._status["step"])
        get_status = getattr(self.primitives.env, "get_status", None)
        if callable(get_status):
            status = get_status()
            if isinstance(status, dict) and "step" in status:
                return int(status["step"])
        return None

    def remaining_episode_steps(self) -> int | None:
        get_status = getattr(self.primitives.env, "get_status", None)
        env_status = get_status() if callable(get_status) else {}
        cur = self._status if isinstance(self._status, dict) else {}
        base = env_status if isinstance(env_status, dict) else {}
        step = cur.get("step", base.get("step"))
        limit = cur.get("step_limit", base.get("step_limit"))
        if (
            isinstance(step, int)
            and not isinstance(step, bool)
            and isinstance(limit, int)
            and not isinstance(limit, bool)
            and limit > 0
        ):
            return max(0, limit - step)
        return None


def serve(
    primitives: Any,
    start_joints: Any,
    *,
    mode: Any,
    target_xyz: Any,
    axis: Any = (0.0, 0.0, -1.0),
    depth_m: Any = None,
    tol_m: Any = None,
    sigma_m: Any = 0.0,
    arm: Any = "right",
    search: Any = "auto",
    verify: Any = "pull",
    max_steps: Any = None,
    turn_deg: Any = 0.0,
    verdict_schema: str | None = "auto",
    schema: str | None = None,
) -> dict[str, Any]:
    """Run one unified contact contract over the RoboDojo joint-action backend."""

    try:
        params = validate_serve(
            mode=mode,
            target_xyz=target_xyz,
            axis=axis,
            depth_m=depth_m,
            tol_m=tol_m,
            sigma_m=sigma_m,
            arm=arm,
            search=search,
            verify=verify,
            max_steps=max_steps,
            turn_deg=turn_deg,
            verdict_schema=verdict_schema,
            schema=schema,
        )
    except ValueError as exc:
        return empty_result(None, str(exc))

    from . import tools as rt

    try:
        state = rt._obs(primitives)["state"]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        return empty_result(params, f"no usable observation: {exc}")

    backend = RoboDojoContactBackend(rt, primitives, start_joints, params["arm"], state)
    return run_contract(backend, params, log=True)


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
    "RoboDojoContactBackend",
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
    "line_offsets",
    "rodrigues",
    "search_radius",
    "search_step",
    "seated_evidence",
    "serve",
    "spiral_offsets",
    "touch_threshold",
    "validate_serve",
]
