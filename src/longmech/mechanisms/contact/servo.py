# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The benchmark-agnostic contact loop behind ``robo.serve``.

One :class:`ContactServo` runs a single grasp, place, press, insertion, or turn contract
at native-action rate and reports measured evidence. :class:`ContactBackend` supplies
the observations and actions.

The parameter defaulting (:func:`auto_serve_params`) is likewise derived from the arm and
the measurement: tolerance from the measured uncertainty, step count from the measured
standoff, action reserves from the primitives' own action counts.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ...evidence import evaluate, grasp_lift_bar_mm, resolve_schema
from . import geometry as geo
from .backend import ContactBackend, RefinementResult, Residual, _read_pose

# ---------------------------------------------------------------------------
# argument validation and parameter derivation (pure; unit-tested)
# ---------------------------------------------------------------------------

#: Fixed local stage budget cap for automatic ``max_steps`` derivation
#: (explicit caller ``max_steps`` remains validated in [4, 120]).
AUTO_MAX_SERVO_STEPS = 60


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
    """Validate one contract and return its normalised parameters (raises ``ValueError``).

    Ranges: ``depth_m`` 0.001-0.08 m, ``tol_m`` 0.0005-0.01 m, ``sigma_m`` 0-0.05 m,
    ``max_steps`` 4-120, ``turn_deg`` 0-180 degrees (only ``mode="turn"`` uses it; a turn
    needs a positive angle).  ``depth_m`` / ``tol_m`` default to the values the API card
    shows, so ``turn`` can be called without them.
    """

    if not isinstance(mode, str) or mode not in geo.MODES:
        raise ValueError(f"mode must be one of {geo.MODES}, got {mode!r}")
    if not isinstance(arm, str) or not arm:
        raise ValueError("arm must be a non-empty string")
    if not isinstance(search, str) or search not in geo.SEARCHES:
        raise ValueError(f"search must be one of {geo.SEARCHES}, got {search!r}")
    if not isinstance(verify, str) or verify not in geo.VERIFIES:
        raise ValueError(f"verify must be one of {geo.VERIFIES}, got {verify!r}")
    try:
        target = np.asarray([float(v) for v in target_xyz], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("target_xyz must be three numbers") from exc
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        raise ValueError("target_xyz must be three finite numbers")
    direction = geo.unit(axis)

    def number(value: Any, name: str, low: float, high: float) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a non-boolean number in [{low}, {high}]")
        try:
            out = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a number in [{low}, {high}]") from exc
        if not math.isfinite(out) or not low <= out <= high:
            raise ValueError(f"{name} must be a finite number in [{low}, {high}]")
        return out

    depth = None if depth_m is None else number(depth_m, "depth_m", 0.001, 0.08)
    tol = None if tol_m is None else number(tol_m, "tol_m", 0.0005, 0.01)
    sigma = number(sigma_m, "sigma_m", 0.0, 0.05)
    steps = None if max_steps is None else max_steps
    if steps is not None:
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise ValueError("max_steps must be an integer in [4, 120]")
        if not 4 <= steps <= 120:
            raise ValueError("max_steps must be an integer in [4, 120]")
    turn = number(turn_deg, "turn_deg", 0.0, 180.0)
    if mode == "turn" and turn <= 0.0:
        raise ValueError("turn_deg must be in (0, 180] for mode='turn'")
    resolved = resolve_schema(mode, verdict_schema)
    if schema is not None:
        alias = resolve_schema(mode, schema)
        if verdict_schema not in (None, "", "auto") and resolved != alias:
            raise ValueError("schema and verdict_schema must agree when both are given")
        resolved = alias
    return {
        "mode": mode,
        "verdict_schema": (
            "auto" if schema is None and verdict_schema in (None, "", "auto") else resolved
        ),
        "target_xyz": target,
        "axis": direction,
        "depth_m": depth,
        "tol_m": tol,
        "sigma_m": sigma,
        "arm": arm,
        "search": search,
        "verify": verify,
        "max_steps": None if steps is None else int(steps),
        "turn_deg": turn,
    }


def auto_serve_params(params: dict[str, Any], tcp: Any) -> dict[str, Any]:
    """Derive an unset contract from the current pose and arm primitives.

    Everything here is a function of the arm/measurement, not of a task name:
    tolerance from measurement uncertainty, steps from the measured standoff,
    reserves from the gripper/lift/pull action counts.
    """

    out = dict(params)
    sources = {"depth": "explicit" if out.get("depth_m") is not None else "auto",
               "tol": "explicit" if out.get("tol_m") is not None else "auto",
               "steps": "explicit" if out.get("max_steps") is not None else "auto"}
    out["_param_sources"] = sources
    sigma = float(out.get("sigma_m") or 0.0)
    depth = out.get("depth_m")
    if depth is None:
        if depth is None:
            depth = 0.02 if out["mode"] in ("place", "insert") else geo.MAX_SERVO_TRAVEL_M
    depth = max(0.001, float(depth))
    out["depth_m"] = depth

    tol = out.get("tol_m")
    if tol is None:
        tol = 0.003
    out["tol_m"] = float(tol)

    if out.get("max_steps") is None:
        axis = np.asarray(out["axis"], dtype=np.float64)
        target = np.asarray(out["target_xyz"], dtype=np.float64)
        mode = out["mode"]
        if mode == "turn":
            steps = int(math.ceil(float(out["turn_deg"]) / geo.TURN_STEP_DEG)) + 8
        else:
            standoff = min(0.03, depth + 0.02)
            start = np.asarray(tcp, dtype=np.float64)
            distance = float(np.linalg.norm(start - (target - axis * standoff)))
            approach_steps = max(1, int(math.ceil(distance / geo.ADVANCE_STEP_M)))
            probe_zone = min(max(3.0 * sigma, 0.003), geo.SEARCH_MAX_RADIUS_M)
            pre_probe_fast = max(0.0, standoff - probe_zone)
            probe_span = min(standoff, probe_zone) + min(depth, geo.SEARCH_TRIGGER_M / 4.0)
            post_probe_depth = max(0.0, depth - geo.SEARCH_TRIGGER_M / 4.0)
            post_step = (
                geo.ADVANCE_STEP_M / 2.5
                if mode in ("insert", "press")
                else geo.ADVANCE_STEP_M
            )
            contact_steps = (
                int(math.ceil(pre_probe_fast / geo.ADVANCE_STEP_M))
                + int(math.ceil(probe_span / geo.PROBE_STEP_M))
                + int(math.ceil(post_probe_depth / post_step))
            )
            if mode == "insert" and out.get("search") != "none":
                s_rad = geo.search_radius(float(out["tol_m"]), sigma)
                s_step = geo.search_step(sigma, float(out["tol_m"]))
                pts = (
                    geo.line_offsets(s_rad, s_step)
                    if out.get("search") == "line"
                    else geo.spiral_offsets(s_rad, s_step)
                )
                post_search_steps = int(math.ceil(depth / geo.ADVANCE_STEP_M)) + 4
                search_steps = (
                    geo.SEARCH_ACTIONS_PER_POINT * max(1, len(pts) - 1) + post_search_steps
                )
            else:
                search_steps = 0
            reserve = {
                "grasp": geo.GRASP_RESERVE,
                "place": geo.PLACE_RESERVE,
                "insert": geo.INSERT_RESERVE,
                "press": 4,
            }[mode]
            steps = approach_steps + contact_steps + search_steps + reserve
        out["max_steps"] = max(4, min(AUTO_MAX_SERVO_STEPS, steps))
    return out


# ---------------------------------------------------------------------------
# the servo run
# ---------------------------------------------------------------------------


class ContactServo:
    """One ``serve`` contract, executed as a blocking residual-feedback loop."""

    def __init__(self, backend: ContactBackend, params: dict[str, Any]) -> None:
        self.backend = backend
        self.params = params
        self.arm = params["arm"]
        if backend.arm and backend.arm != self.arm:
            raise ValueError(
                f"contract arm {self.arm!r} does not match the bound arm {backend.arm!r}"
            )
        self.target = params["target_xyz"]
        self.axis = params["axis"]
        self._auto_schema = params.get("verdict_schema") in (None, "", "auto")
        self.target_refinement: dict[str, Any] = {}
        self.u, self.v = geo.basis(self.axis)
        self.max_steps = params["max_steps"]
        self.guard = None
        if params["mode"] == "place":
            custom_guard = getattr(backend, "_custom_placement_guard", None)
            if custom_guard is not None:
                self.guard = custom_guard
            else:
                from ...runtime.guards import placement_guard_for

                self.guard = placement_guard_for(backend)
        self.guard_decisions: list[dict[str, Any]] = []
        self.released = False
        self.lift_bar_mm = grasp_lift_bar_mm() if params["mode"] == "grasp" else None
        self.residual_source = "none"
        self._residual_available = False
        self.contact_measured = False
        self.pull_measured = False
        self.turned_measured = False
        self.episode_over = False
        self.step = 0
        self.events: list[dict[str, Any]] = []
        self.baseline = 0.0
        self.touch = geo.TOUCH_FLOOR_M
        self.contact_seen = False
        self.engaged = False
        self.contact_streak = 0
        self.contact_depth = 0.0
        self.last_residual: Residual = Residual(0.0, 0.0, 0.0, np.zeros(3))
        self.resistance_samples: list[float] = []
        self.roughness: list[float] = []
        self.stalled = 0
        self.attempts = 1
        self.ik_error: str | None = None
        self.trace: list[list[float]] = []
        self._post_contact_t: list[float] = []
        self._insert_rotation: np.ndarray | None = None
        self._insert_pose: np.ndarray | None = None

    def _is_press_plateau(self) -> bool:
        """Return whether post-contact admittance travel has held steady above touch."""
        if not self.contact_seen or len(self._post_contact_t) < 3 or len(self.trace) < 3:
            return False
        recent = [abs(float(row[2])) for row in self.trace[-3:]]
        dz_span = abs(self._post_contact_t[-1] - self._post_contact_t[-3])
        return (
            dz_span <= 2.0 * geo.SERVO_POS_TOL_M
            and min(recent) > self.touch
            and max(recent) - min(recent) <= 0.15 * max(recent)
        )

    def run(self) -> dict[str, Any]:
        """Run a validated and derived contract on the bound backend."""

        mode = self.params["mode"]
        rotation = self._rotation()
        if self._ended():
            return self._stopped("episode_over", "the device episode ended")
        if self.guard is not None:
            from ...runtime.guards import release_point

            planned = release_point(self.target, self.axis, self.params["depth_m"])
            if not self._check_release("preflight", planned) and self._guard_enforced():
                return self._guard_stop()
        if mode == "turn":
            if not self.backend.supports_turn:
                return self._stopped(
                    "unreachable", "this arm cannot rotate about an arbitrary axis"
                )
            return self._turn(rotation)
        if mode in ("insert", "press"):
            self._refine_target()
        approached, why = self._approach(rotation)
        if not approached:
            reason = "episode_over" if self._ended() else (
                "budget" if why == "budget" else "unreachable"
            )
            return self._stopped(reason, f"could not reach the standoff point ({why})")
        execute = {"grasp": self._grasp, "place": self._place, "press": self._press,
                   "insert": self._insert}
        return execute[mode](rotation)

    def _refine_target(self) -> None:
        """Accept a finite local feature estimate inside the coarse observation envelope."""

        refine = getattr(self.backend, "refine_target", None)
        if not callable(refine):
            return
        self.target_refinement = {
            "target_refined": False, "refined_target_xyz": None, "refinement_delta_mm": 0.0,
        }
        telemetry: dict[str, Any] | None = None
        try:
            candidate = refine(self.target.copy(), self.axis.copy(), self.params["tol_m"])
            if isinstance(candidate, RefinementResult):
                telemetry = candidate.telemetry()
                raw_xyz = candidate.xyz
            else:
                raw_xyz = candidate
            if raw_xyz is None:
                if telemetry is not None:
                    self.target_refinement["refinement_telemetry"] = telemetry
                return
            xyz = np.asarray([float(value) for value in raw_xyz], dtype=np.float64)
        except Exception as exc:
            if type(exc).__name__ == "EpisodeFinished":
                raise
            # Optional sensing may be unavailable. Keep the coarse target.
            if telemetry is not None:
                self.target_refinement["refinement_telemetry"] = telemetry
            return
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            if telemetry is not None:
                telemetry["status"] = "fallback_invalid_estimate"
                telemetry["reason"] = "non-finite refined estimate"
                self.target_refinement["refinement_telemetry"] = telemetry
            return
        delta = math.dist(xyz, self.target)
        envelope = max(0.025, 3.0 * self.params["sigma_m"])
        if delta <= envelope:
            self.target = xyz
            self.target_refinement.update(
                target_refined=True, refined_target_xyz=xyz.tolist(),
                refinement_delta_mm=delta * 1000.0,
            )
            if telemetry is not None:
                telemetry["delta_mm"] = round(delta * 1000.0, 4)
                self.target_refinement["refinement_telemetry"] = telemetry
        elif telemetry is not None:
            telemetry["status"] = "fallback_out_of_envelope"
            telemetry["delta_mm"] = round(delta * 1000.0, 4)
            telemetry["reason"] = (
                f"refined shift {delta * 1000.0:.2f} mm exceeded "
                f"envelope {envelope * 1000.0:.1f} mm"
            )
            self.target_refinement["refinement_telemetry"] = telemetry

    def _guard_enforced(self) -> bool:
        return bool(self.guard is not None and getattr(self.guard, "enforce", True))

    def _check_release(self, stage: str, xyz: Any) -> bool:
        decision = self.guard.check_release(stage, self.arm, xyz)
        self.guard_decisions.append(decision)
        return decision["status"] == "pass"

    def _guard_stop(self) -> dict[str, Any]:
        decision = self.guard_decisions[-1]
        reason = "provisional_evidence" if decision["status"] == "provisional" else "release_guard"
        return self._stopped(reason, decision["clear_with"])

    def _stopped(self, reason: str, suggest: str) -> dict[str, Any]:
        return self._result(ok=False, reason=reason, depth=self._t_now(), resistance=0.0,
                            truncated=reason in ("budget", "episode_over"), suggest=suggest)

    # -- environment plumbing ------------------------------------------------

    def _tcp(self) -> np.ndarray:
        return _read_pose(self.backend)[:3, 3]

    def _rotation(self) -> np.ndarray:
        return _read_pose(self.backend)[:3, :3]

    def _t_now(self) -> float:
        return float((self._tcp() - self.target) @ self.axis)

    def _ended(self) -> bool:
        self.episode_over = bool(self.backend.ended())
        return self.episode_over

    def _cancel(self) -> None:
        self.backend.cancel()

    def _act(self, command: Any, grip: Any = None) -> bool:
        """One native action; False when the contract's step budget is already spent."""

        if self._ended() or self.step >= self.max_steps:
            return False
        self._cancel()
        self.backend.act(command, grip)
        self.step += 1
        return True

    def _residual(self) -> Residual:
        """This action's ``e_xyz``; zeros when the benchmark offers no channel."""

        value = self.backend.residual()
        self._residual_available = value is not None
        if value is None:
            value = Residual(0.0, 0.0, 0.0, np.zeros(3))
        else:
            value = Residual.from_vector(value.vector, self.axis)
            self.residual_source = str(self.backend.residual_source)
        self.last_residual = value
        return value

    def _event(self, phase: str, magnitude_m: float, direction: Any) -> None:
        vec = np.asarray(direction, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        unit = (vec / norm) if norm > 1e-12 else self.axis
        self.events.append(
            {
                "phase": phase,
                "action": int(self.step),
                "dir": [round(float(v), 4) for v in unit],
                "magnitude_mm": round(float(magnitude_m) * 1000.0, 2),
            }
        )

    # -- motion --------------------------------------------------------------

    def _pose_at(self, t: float, rotation: np.ndarray) -> np.ndarray:
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = self.target + self.axis * float(t)
        return pose

    def _step_to(self, t: float, rotation: np.ndarray) -> tuple[bool, str | None]:
        """Command one native action with the grasp point at parameter ``t`` along axis."""

        return self._step_pose(self._pose_at(t, rotation))

    def _step_pose(self, pose: np.ndarray) -> tuple[bool, str | None]:
        if self._ended():
            return False, "episode_over"
        if self.step >= self.max_steps:
            return False, "budget"
        self._cancel()
        why = self.backend.step(pose)
        if why is not None:
            self.ik_error = why
            return False, why
        self.step += 1
        return True, None

    def _approach(self, rotation: np.ndarray) -> tuple[bool, str | None]:
        """Free-space line to the standoff point; measure the baseline on its first actions."""

        t_start = self._t_now()
        standoff = min(0.03, self.params["depth_m"] + 0.02)
        approach_t = max(-standoff, min(t_start, -0.002))
        pose = self._pose_at(approach_t, rotation)
        ways = self.backend.plan(pose)
        if not ways:
            return False, getattr(self.backend, "last_plan_error", None) or (
                "no reachable line to the standoff point"
            )
        budget = max(3, self.max_steps // geo.MAX_APPROACH_SHARE)
        samples: list[float] = []
        arrived = False
        for index, way in enumerate(ways):
            if index >= budget or self.step >= self.max_steps:
                break
            if not self._act(way):
                break
            lag = self._residual().norm
            if len(samples) < 5:
                samples.append(lag)
            if self._ended():
                break
            if float(np.linalg.norm(self._tcp() - (self.target + self.axis * approach_t))) <= 0.002:
                arrived = True
                break
        self.baseline = geo.p95(samples)
        self.touch = geo.touch_threshold(self.baseline)
        if not arrived:
            # `budget` must mean the contract's step budget, not "the path stopped early":
            # the caller branches differently (retry vs. re-measure / change arm).
            return False, "budget" if self.step >= self.max_steps else "unreachable"
        return True, None

    def _press_rate(self, t_now: float) -> float:
        """The axial step: 2.5 mm far out, 0.5 mm in the probe zone, admittance after touch."""

        if self.contact_seen:
            ratio = abs(float(self.last_residual.along)) / max(2.0 * self.touch, 1e-9)
            return min(
                geo.ADVANCE_STEP_M, max(geo.PROBE_STEP_M, geo.ADVANCE_STEP_M / (1.0 + ratio))
            )
        probe_zone = min(max(3.0 * self.params["sigma_m"], 0.003), geo.SEARCH_MAX_RADIUS_M)
        # Slow probing where the surface is expected: three sigma before the measured plane
        # and one millimetre past it (a contact is two actions, so 1 mm is enough to see it).
        # Faster travel on either side keeps a 25 mm insertion inside the default 60 actions.
        return (
            geo.PROBE_STEP_M
            if -probe_zone <= t_now <= geo.SEARCH_TRIGGER_M / 4.0
            else geo.ADVANCE_STEP_M
        )

    def _advance(
        self, target_t: float, rotation: np.ndarray, *, stop_on_contact: bool = False,
        reserve_steps: int = 0,
    ) -> tuple[bool, str | None]:
        """Push along +axis to ``target_t``, detecting contact/stall each action.

        Returns ``(ok, why)``; ``why`` is ``"stall"`` when the arm is wedged (residual above
        ``STALL_FACTOR * touch`` twice) or ``"budget"`` when the contract's steps ran out.
        """

        stall_run = 0
        backoff_used = False
        self._last_stall_t: float | None = None
        self._post_contact_t = []
        # Leave room for close + lift: a grasp that spends every action descending cannot
        # close the fingers or verify the hold, and reports budget with held=False.
        limit = max(1, self.max_steps - max(0, int(reserve_steps)))
        t_cmd = self._t_now()
        while True:
            if self._ended():
                return False, "budget"
            t_now = self._t_now()
            if t_now >= target_t - geo.ARRIVE_SLACK_M:
                return True, None
            if stop_on_contact and self.contact_seen:
                return True, None
            if self.step >= limit:
                return False, "budget"
            was_contact = self.contact_seen
            step = self._press_rate(t_now)
            # Advance a bounded command cursor ahead of t_now while probing before contact (and
            # during insertion rim obstruction) so rigid barriers in the 0.5 mm probe zone cross
            # TOUCH_FLOOR_M (0.6 mm) and trigger stall; in press post-contact, keep relative
            # admittance steps so force-plateau confirmation remains steady below stall.
            accumulate = (not self.contact_seen and step <= self.touch) or (
                self.params["mode"] == "insert" and not self.engaged
            )
            if accumulate:
                max_lead = max(3.6 * self.touch, 2.0 * step)
                t_cmd = min(target_t, min(t_now + max_lead, max(t_cmd, t_now) + step))
            else:
                t_cmd = min(target_t, t_now + step)
            planned = t_cmd
            if planned <= t_now + 1e-9:  # nothing left to command: arrived
                return True, None
            ok, why = self._step_to(planned, rotation)
            if not ok:
                return False, why
            t_after = self._t_now()
            residual = self._residual()
            self.trace.append(
                [
                    round(float(t_after), 5),
                    round(float(residual.norm), 5),
                    round(float(residual.along), 5),
                    round(float(residual.lateral), 5),
                ]
            )
            self._track_contact(residual)
            if was_contact:
                self._post_contact_t.append(float(t_after))
            if self.params["mode"] == "press" and self._is_press_plateau():
                return True, None
            if abs(float(residual.along)) > geo.STALL_FACTOR * self.touch:
                stall_run += 1
            else:
                stall_run = 0
            if stall_run >= 2:
                prev_stall = self._last_stall_t
                cur_t = float(self._t_now())
                self._last_stall_t = max(
                    cur_t, float(prev_stall) if prev_stall is not None else cur_t,
                )
                if backoff_used:
                    self.stalled += 1
                    return False, "stall"
                backoff_used = True
                stall_run = 0
                self._event("stall", abs(float(residual.along)), residual.vector)
                # back off 1 mm and retry once: a wedge often lets go after the release
                t_back = max(-0.5 * self.params["depth_m"], self._t_now() - 0.001)
                if self.step < limit:
                    self._step_to(t_back, rotation)
                t_cmd = self._t_now()

    def _track_contact(self, residual: Residual) -> None:
        self.contact_measured |= self._residual_available
        along = abs(float(residual.along))
        if along > self.touch:
            self.contact_streak += 1
        else:
            self.contact_streak = 0
        if self.contact_streak >= geo.CONTACT_STEPS and not self.contact_seen:
            self.contact_seen = True
            self.contact_depth = self._t_now()
            self._event("touch", along, residual.vector)
        elif self.contact_seen and not self.engaged:
            deeper = self._t_now() > self.contact_depth + 0.0005
            if deeper and along < 0.5 * self.touch:
                self.engaged = True
                self._event("seat", along, residual.vector)

    def _pull(self, rotation: np.ndarray) -> float:
        """Retract ``PULL_BACK_M`` in four actions; return the mean residual (metres)."""

        samples: list[float] = []
        for _ in range(geo.PULL_ACTIONS):
            if self._ended():
                break
            t_back = self._t_now() - geo.PULL_BACK_M / geo.PULL_ACTIONS
            ok, _why = self._step_to(t_back, rotation)
            if not ok:
                break
            residual = self._residual()
            if self._residual_available:
                samples.append(residual.norm)
        self.resistance_samples = samples
        self.pull_measured = len(samples) == geo.PULL_ACTIONS
        return float(np.mean(samples)) if samples else 0.0

    # -- search --------------------------------------------------------------

    def _lateral(self, offset_u: float, offset_v: float, rotation: np.ndarray, t: float) -> bool:
        """One action moving laterally by ``(offset_u, offset_v)`` at parameter ``t``."""

        pose = self._pose_at(t, rotation)
        pose[:3, 3] += self.u * float(offset_u) + self.v * float(offset_v)
        moved, _why = self._step_pose(pose)
        return moved

    def _search(
        self, rotation: np.ndarray, reserve_steps: int, *, rim_blocked: bool = False,
    ) -> bool:
        """Search the measured plane for the hole; True when entering the opening.

        When ``rim_blocked`` is True, candidate points press past the obstructed rim plane
        and accept only when travel advances physically past the obstruction with low
        residual.  Otherwise (free air probe with no surface contact), only an explicit
        contact-side hit qualifies so empty air at (0, 0) never false-accepts.
        """

        radius = geo.search_radius(self.params["tol_m"], self.params["sigma_m"])
        step = geo.search_step(self.params["sigma_m"], self.params["tol_m"])
        if self.params["search"] == "none":
            offsets = [(0.0, 0.0)]
        elif self.params["search"] == "line":
            offsets = geo.line_offsets(radius, step)
        else:
            offsets = geo.spiral_offsets(radius, step)
        if len(offsets) > 1 and offsets[0] == (0.0, 0.0):
            offsets = offsets[1:]
        post_search_steps = (
            int(math.ceil(float(self.params["depth_m"]) / geo.ADVANCE_STEP_M)) + 4
        )
        remaining = max(0, self.max_steps - self.step - reserve_steps - post_search_steps)
        offsets = offsets[: remaining // geo.SEARCH_ACTIONS_PER_POINT]
        obstruction_t = (
            float(self._last_stall_t)
            if rim_blocked and getattr(self, "_last_stall_t", None) is not None
            else max(0.0, self._t_now())
        )
        base_t = min(0.0, self._t_now(), obstruction_t) - geo.SEARCH_PRESS_M
        press_t = (
            min(float(self.params["depth_m"]), obstruction_t + geo.SEARCH_PRESS_M)
            if rim_blocked
            else base_t + geo.SEARCH_PRESS_M
        )
        for offset_u, offset_v in offsets:
            if self._ended() or self.step >= self.max_steps:
                return False
            self.attempts += 1
            if not self._lateral(offset_u, offset_v, rotation, base_t):
                continue
            press_pose = self._pose_at(press_t, rotation)
            press_pose[:3, 3] += self.u * float(offset_u) + self.v * float(offset_v)
            ok, _why = self._step_pose(press_pose)
            if not ok:
                continue
            t_after = self._t_now()
            residual = self._residual()
            along = abs(float(residual.along))
            self._track_contact(residual)
            if rim_blocked:
                entered_hole = (
                    t_after >= press_t - 0.5 * geo.SEARCH_PRESS_M and along <= 0.8 * self.touch
                )
                if entered_hole:
                    # Drop rim-collision flags so bottom seating inside the hole is measured anew.
                    self.contact_seen = False
                    self.contact_streak = 0
                    self.contact_depth = 0.0
                    self.engaged = False
                    self.target = (
                        self.target + self.u * float(offset_u) + self.v * float(offset_v)
                    )
                    return True
            elif self.contact_seen:
                self.target = self.target + self.u * float(offset_u) + self.v * float(offset_v)
                return True
        return self.contact_seen

    # -- contracts -----------------------------------------------------------

    def _insert(self, rotation: np.ndarray) -> dict[str, Any]:
        self._insert_rotation = np.asarray(rotation, dtype=np.float64).copy()
        self._insert_pose = None
        reserve = geo.INSERT_RESERVE if self.params["verify"] == "pull" else 0
        probe_target = min(self.params["depth_m"], geo.SEARCH_TRIGGER_M)
        probed, _why = self._advance(probe_target, rotation, reserve_steps=reserve)
        rim_blocked = (
            not probed
            and _why == "stall"
            and self._t_now() < self.params["depth_m"] - geo.DEPTH_SLACK_M
        )
        if self.params["search"] != "none" and (
            rim_blocked or (probed and not self.contact_seen)
        ):
            self._search(rotation, reserve, rim_blocked=rim_blocked)
        _ok, why = self._advance(self.params["depth_m"], rotation, reserve_steps=reserve)
        depth = self._t_now()
        self._insert_pose = _read_pose(self.backend).copy()
        depth_reached = depth >= self.params["depth_m"] - geo.DEPTH_SLACK_M
        bottomed_in_bore = (
            why == "stall"
            and self.contact_seen
            and self.params["verify"] == "pull"
            and depth >= min(0.01, 0.5 * float(self.params["depth_m"]))
        )
        pull = (
            self.params["verify"] == "pull"
            and (depth_reached or bottomed_in_bore)
            and self.contact_seen
        )
        resistance = self._pull(rotation) if pull else 0.0
        pull_ok = self.pull_measured and resistance >= geo.PULL_FRACTION * self.touch
        depth_ok = depth_reached or (bottomed_in_bore and pull_ok)
        seated = geo.seated_evidence(
            depth_ok, self.contact_seen, resistance, self.touch, self.params["verify"]
        ) and (not pull or self.pull_measured)
        if seated:
            self._event("seat", resistance, self.axis)
        reason = (
            "seated"
            if seated
            else "budget"
            if why == "budget" or self._ended()
            else "unreachable"
            if self.ik_error is not None and not self.contact_seen
            else "no_contact"
            if not self.contact_seen
            else "stalled"
            if why == "stall"
            else "not_seated"
        )
        return self._result(
            ok=seated,
            seated=seated,
            reason=reason,
            depth=depth,
            resistance=resistance,
            truncated=bool(self._ended()) if seated else bool(why == "budget" or self._ended()),
            suggest=self._suggest(reason, "insert"),
        )

    def _press(self, rotation: np.ndarray) -> dict[str, Any]:
        _ok, why = self._advance(self.params["depth_m"], rotation)
        depth = self._t_now()
        depth_ok = depth >= self.params["depth_m"] - geo.DEPTH_SLACK_M
        plateau = self._is_press_plateau()
        pressed = bool(self.contact_seen and (depth_ok or plateau))
        if pressed:
            self._event("seat", self.last_residual.along, self.axis)
        reason = (
            "seated"
            if pressed
            else "budget"
            if why == "budget" or self._ended()
            else "unreachable"
            if self.ik_error is not None and not self.contact_seen
            else "no_contact"
            if not self.contact_seen
            else "stalled"
        )
        return self._result(
            ok=pressed,
            seated=pressed and self.target_refinement.get("target_refined", False),
            reason=reason,
            depth=depth,
            resistance=abs(float(self.last_residual.along)),
            truncated=bool(why == "budget" or self._ended()),
            suggest=self._suggest(reason, "press"),
        )

    def _hold(self, grip: float, limit: int = geo.GRIP_MAX_ACTIONS) -> None:
        """Actuate the gripper until the measured aperture stabilizes."""

        last = float(self.backend.opening())
        for index in range(limit):
            if self._ended() or not self._hold_one(grip):
                break
            now = float(self.backend.opening())
            if index >= 1 and abs(now - last) < geo.GRIP_STILL:
                break
            last = now

    def _hold_one(self, grip: float) -> bool:
        if self._ended() or self.step >= self.max_steps:
            return False
        self._cancel()
        why = self.backend.hold(grip)
        if why is not None:
            self.ik_error = why
            return False
        self.step += 1
        return True

    def _grasp(self, rotation: np.ndarray) -> dict[str, Any]:
        """Descend until the fingers touch something (or the depth), close, lift, check width."""

        # A grasp closes the fingers at first contact; driving to the full depth would
        # spend the contract's budget pushing into the object and leave no lift steps.
        ok, why = self._advance(
            self.params["depth_m"], rotation, stop_on_contact=True, reserve_steps=geo.GRASP_RESERVE
        )
        depth = self._t_now()
        if not ok and (why != "stall" or not self.contact_seen):
            reason = "budget" if why == "budget" else "unreachable"
            return self._stopped(reason, f"grasp descent stopped ({why})")
        opening_before = float(self.backend.opening())
        close_at = self.step
        self._hold(0.0)
        closed = self.step > close_at
        opening_after = float(self.backend.opening())
        width_after = float(self.backend.width_m())
        lift_ok = False
        lift_mm = None
        if closed and not (self._ended() or self.step >= self.max_steps):
            lift_ok = True
            lift_start = self._t_now()
            lift_at = self.step
            for _ in range(2):
                ok, _why = self._step_to(self._t_now() - geo.GRASP_LIFT_M / 2.0, rotation)
                if not ok:
                    lift_ok = False
                    break
            if self.step > lift_at:
                # Drop floating-point error well below the resolution of the lift channel.
                lift_mm = round((lift_start - self._t_now()) * 1000.0, 9)
        opening_lift = float(self.backend.opening())
        width_lift = float(self.backend.width_m())
        slipped = opening_lift < opening_after - 0.02
        held = bool(width_lift >= geo.HOLD_WIDTH_MIN_M and not slipped and lift_ok)
        if slipped:
            self._event("slip", max(0.0, opening_after - opening_lift), self.axis)
        if held:
            self._event("seat", width_lift, self.axis)
        reason = (
            "held"
            if held
            else "slipped"
            if slipped
            else "budget"
            if self._ended() or self.step >= self.max_steps
            else "no_contact"
            if width_after < geo.HOLD_WIDTH_MIN_M
            else "stalled"
        )
        return self._result(
            ok=held,
            held=held,
            reason=reason,
            depth=depth,
            resistance=0.0,
            truncated=bool(self._ended() or self.step >= self.max_steps),
            suggest=self._suggest(reason, "grasp"),
            extra={"opening_before": opening_before,
                   "opening_after": opening_after if closed else None,
                   "opening_lift": opening_lift if lift_mm is not None else None,
                   "lift_mm": lift_mm},
        )

    def _place(self, rotation: np.ndarray) -> dict[str, Any]:
        # Open + withdraw must still have actions after the descent; otherwise a place
        # reports budget with the gripper still closed.
        ok, why = self._advance(
            self.params["depth_m"], rotation, reserve_steps=geo.PLACE_RESERVE
        )
        depth = self._t_now()
        depth_ok = depth >= self.params["depth_m"] - geo.DEPTH_SLACK_M
        if not depth_ok or why == "budget" or self._ended():
            reason = "budget" if why == "budget" or self._ended() else "unreachable"
            return self._stopped(reason, f"lowering stopped before release ({why})")
        port_guarded = bool(getattr(self.backend, "port_guards_opening", False))
        if self.guard is not None and not port_guarded:
            pre_ok = self._check_release("pre_release", self._tcp())
            if not pre_ok and self._guard_enforced():
                return self._guard_stop()
        open_at = self.step
        try:
            self._hold(1.0)
        except Exception as exc:
            evidence = getattr(exc, "evidence", None)
            if isinstance(evidence, dict) and isinstance(evidence.get("guard_decisions"), list):
                self.guard_decisions.extend(evidence["guard_decisions"])
                return self._guard_stop()
            raise
        if self.guard is not None and port_guarded:
            last_dec_fn = getattr(self.backend, "last_release_decision", None)
            if callable(last_dec_fn):
                port_dec = last_dec_fn()
                if isinstance(port_dec, dict):
                    self.guard_decisions.append(port_dec)
                    if port_dec.get("status") != "pass" and self._guard_enforced():
                        return self._guard_stop()
        opening = float(self.backend.opening())
        released = self.released = bool(self.step > open_at and opening >= 0.8)
        lifted = 0.0
        if released and not (self._ended() or self.step >= self.max_steps):
            start = self._tcp()
            for _ in range(4):
                ok, _why = self._step_to(self._t_now() - geo.PLACE_LIFT_M / 4.0, rotation)
                if not ok:
                    break
            lifted = float(np.linalg.norm(self._tcp() - start))
        placed = bool(released and lifted >= 0.8 * geo.PLACE_LIFT_M)
        if released and self.guard is not None:
            landing = self.guard.check_landing(self.arm, self.guard_decisions[-1])
            self.guard_decisions.append(landing)
            if landing["status"] != "pass" and self._guard_enforced():
                return self._guard_stop()
        if placed:
            self._event("seat", lifted, -self.axis)
        reason = (
            "placed"
            if placed
            else "budget"
            if why == "budget" or self._ended()
            else "stalled"
            if why == "stall"
            else "not_seated"
        )
        return self._result(
            ok=placed,
            placed=placed,
            reason=reason,
            depth=depth,
            resistance=0.0,
            truncated=bool(why == "budget" or self._ended()),
            suggest=self._suggest(reason, "place"),
            extra={"opening_after": opening, "depth_ok": depth_ok, "lifted_m": lifted},
        )

    def _turn(self, rotation: np.ndarray) -> dict[str, Any]:
        """Rotate about ``axis`` in steps of at most 5 degrees, backing off on a stall."""

        start_rot = np.asarray(rotation, dtype=np.float64).copy()
        start_xyz = self._tcp().copy()
        target = float(self.params["turn_deg"])
        commanded = 0.0
        stalls = 0
        turned = 0.0
        while commanded < target - 1e-9:
            if self._ended() or self.step >= self.max_steps:
                break
            step = min(geo.TURN_STEP_DEG, target - commanded)
            angle = math.radians(commanded + step)
            pose = np.eye(4)
            pose[:3, :3] = geo.rodrigues(self.axis, angle) @ start_rot
            pose[:3, 3] = start_xyz
            moved, _ = self._step_pose(pose)
            if not moved:
                stalls += 1
                break
            self.turned_measured = True
            residual = self._residual()
            current = self._rotation()
            turned = geo.angle_about_axis(start_rot, current, self.axis)
            if abs(float(residual.norm)) > geo.TURN_CAP_FACTOR * self.touch:
                stalls += 1
                self._event("stall", float(residual.norm), self.axis)
                back = max(0.0, commanded - geo.TURN_BACKOFF_DEG)
                pose_back = np.eye(4)
                pose_back[:3, :3] = geo.rodrigues(self.axis, math.radians(back)) @ start_rot
                pose_back[:3, 3] = start_xyz
                moved, _ = self._step_pose(pose_back)
                if moved:
                    turned = geo.angle_about_axis(start_rot, self._rotation(), self.axis)
                if stalls >= 3:
                    break
                commanded = back
                continue
            commanded += step
        turned_ok = self.turned_measured and turned >= target - geo.TURN_TOL_DEG
        if turned_ok:
            self._event("seat", math.radians(turned), self.axis)
        reason = (
            "turned"
            if turned_ok
            else "budget"
            if self._ended() or self.step >= self.max_steps
            else "stalled"
            if stalls
            else "not_seated"
        )
        return self._result(
            ok=turned_ok,
            reason=reason,
            depth=self._t_now(),
            resistance=0.0,
            turned_deg=float(turned),
            truncated=bool(self._ended() or self.step >= self.max_steps),
            suggest=self._suggest(reason, "turn"),
        )

    # -- results -------------------------------------------------------------

    def _suggest(self, reason: str, mode: str) -> str:
        if reason in ("seated", "held", "placed", "turned"):
            return (
                "the requested evidence holds; this is not task success - verify with the "
                "camera/measure, then continue with the next phase"
            )
        if reason == "no_contact":
            return (
                "the measured point had no material: re-measure the target (measure/look_from) "
                "or aim at a different feature; the search came back empty"
            )
        if reason == "stalled":
            return (
                "the arm stopped on an obstacle or wedge: retract 1-2 cm, search another "
                "direction, or re-measure; do not push harder"
            )
        if reason == "slipped":
            return (
                "the object moved in the fingers: retract, re-grasp at a new offset/angle, or "
                "re-measure its pose"
            )
        if reason == "budget":
            return (
                "the contract's native-action budget is spent: stop retrying in this cell, and "
                "re-plan with a closer pre-position or fewer phases"
            )
        if reason == "unreachable":
            return (
                "the target is outside the arm's reachable path: move the arm closer with "
                "move_to, use the other arm, or re-measure"
            )
        return (
            "the evidence chain is incomplete: inspect the camera and the returned contact "
            "events before another attempt"
        )

    def _result(
        self,
        *,
        ok: bool,
        reason: str,
        depth: float | None,
        resistance: float,
        truncated: bool,
        suggest: str,
        seated: bool = False,
        held: bool = False,
        placed: bool = False,
        turned_deg: float = 0.0,
        extra: dict[str, Any] | None = None,
        episode_over: bool | None = None,
    ) -> dict[str, Any]:
        mode = self.params["mode"]
        if episode_over is None:
            episode_over = self._ended()
        budget_exhausted = self.step >= self.max_steps or (reason == "budget" and not episode_over)
        if episode_over and reason == "budget":
            reason = "episode_over"
            suggest = "the device episode ended"
        verification = self.params["verify"] if mode in ("insert", "grasp", "place") else None
        confidence = (
            "invalid"
            if self.step == 0
            else "S"
            if ok and verification not in (None, "none") and not self.stalled
            else "M"
            if ok
            else "L"
        )
        result: dict[str, Any] = {
            "arm": self.arm,
            "mode": mode,
            "ok": bool(ok),
            "seated": bool(seated),
            "held": bool(held),
            "placed": bool(placed),
            "depth_mm": None if depth is None else round(float(depth) * 1000.0, 1),
            "target_depth_mm": round(float(self.params["depth_m"]) * 1000.0, 1),
            "resistance": round(float(resistance), 5),
            "turned_deg": round(float(turned_deg), 1),
            "attempts": int(self.attempts),
            "steps_used": int(self.step),
            "truncated": bool(truncated or episode_over or budget_exhausted),
            "episode_over": episode_over,
            "budget_exhausted": budget_exhausted,
            "confidence": confidence,
            "reason": reason,
            "suggest": suggest,
            "contact": list(self.events),
            "baseline_mm": round(float(self.baseline) * 1000.0, 3),
            "touch_mm": round(float(self.touch) * 1000.0, 3),
            "residual_source": self.residual_source,
        }
        result.update(self.target_refinement)
        if extra:
            result.update(extra)
        if self.guard_decisions:
            evidence_fn = getattr(self.backend, "guard_evidence", None)
            if not callable(evidence_fn):
                from ...runtime.guards import guard_evidence as evidence_fn

            result.update(evidence_fn(self.guard_decisions, released=self.released))
        verdict_schema = resolve_schema(mode, self.params.get("verdict_schema"))
        if mode == "insert" and self._auto_schema:
            verdict_schema = "insert-tight" if self.params["verify"] == "pull" else "insert-loose"
        if (
            mode == "place"
            and self._auto_schema
            and self.guard_decisions
        ):
            geom = self.guard_decisions[-1].get("support_geometry")
            if geom in ("planar", "container", "hanging", "seated_insertion"):
                verdict_schema = resolve_schema("place", geom)
        result["verdict_schema"] = verdict_schema
        result["verdict"] = self._calibrated_verdict(result, depth, turned_deg, resistance)
        return result

    def _calibrated_verdict(self, result, depth, turned_deg, resistance):
        mode = self.params["mode"]
        channels, thresholds = {}, {}
        if mode in ("insert", "press"):
            channels["depth"] = None if depth is None else depth * 1000.0
            channels["contact"] = self.contact_seen if self.contact_measured else None
            depth_bar = self.params["depth_m"] - geo.DEPTH_SLACK_M
            if mode == "press" and bool(result.get("ok")) and depth is not None:
                depth_bar = min(float(depth), float(self.params["depth_m"])) - geo.DEPTH_SLACK_M
                thresholds["depth_bar_mm"] = round(depth_bar * 1000.0, 3)
            elif mode == "insert" and bool(result.get("seated")) and depth is not None:
                depth_bar = min(float(depth), float(self.params["depth_m"])) - geo.DEPTH_SLACK_M
                thresholds["depth_bar_mm"] = max(0.0, round(depth_bar * 1000.0, 3))
            else:
                thresholds["depth_bar_mm"] = max(0.0, depth_bar * 1000)
            if mode == "insert":
                thresholds["lateral_tol_mm"] = self.params["tol_m"] * 1000.0
                if self._insert_pose is not None and self._insert_rotation is not None:
                    diff = self._insert_pose[:3, 3] - self.target
                    perp = diff - float(diff @ self.axis) * self.axis
                    lateral_m = float(np.linalg.norm(perp))
                    aligned_axis = self._insert_pose[:3, :3] @ (
                        self._insert_rotation.T @ self.axis
                    )
                    cos_ang = float(np.clip(self.axis @ aligned_axis, -1.0, 1.0))
                    axis_deg = math.degrees(math.acos(cos_ang))
                    channels["lateral"] = lateral_m * 1000.0
                    channels["axis"] = axis_deg
                    result["lateral_mm"] = round(lateral_m * 1000.0, 2)
                    result["axis_deg"] = round(axis_deg, 2)
                if self.pull_measured:
                    channels["pull"] = resistance >= geo.PULL_FRACTION * self.touch
        elif mode == "grasp":
            opening = result.get("opening_lift")
            if opening is None:
                opening = result.get("opening_after")
            channels.update(opening=opening, lift=result.get("lift_mm"))
            thresholds["lift_min_mm"] = self.lift_bar_mm
        elif mode == "place":
            # A placement verdict requires measured evidence after withdrawal.
            checks = {
                check["name"]: check["status"]
                for decision in self.guard_decisions
                if decision.get("stage") != "preflight"
                for check in decision.get("checks", ())
            }

            def confirmed(*names: str) -> bool | None:
                values = [checks.get(name, "unknown") for name in names]
                if "fail" in values:
                    return False
                return None if "unknown" in values else all(value == "pass" for value in values)

            def confirmed_present(*names: str) -> bool | None:
                present = [name for name in names if name in checks]
                if not present:
                    return None
                return confirmed(*present)

            if self.released:
                channels.update(
                    support=confirmed("support_height", "above_seat"),
                    upright=confirmed("upright", "standing_shape"),
                    footprint=confirmed("in_footprint"),
                    cavity=confirmed_present("cavity_height", "cavity_containment"),
                    engagement=confirmed_present("engagement_proximity", "hanging_retention"),
                    contact=(
                        confirmed_present("contact_engaged")
                        if "contact_engaged" in checks
                        else (self.contact_seen if self.contact_measured else None)
                    ),
                    depth=None if depth is None else depth * 1000.0,
                )
                thresholds["depth_bar_mm"] = max(
                    0.0, (self.params["depth_m"] - geo.DEPTH_SLACK_M) * 1000.0,
                )
        elif mode == "turn":
            channels["turned"] = turned_deg if self.turned_measured else None
            thresholds.update(requested_deg=self.params["turn_deg"], turn_tol_deg=geo.TURN_TOL_DEG)
        return evaluate(result["verdict_schema"], channels, thresholds=thresholds,
                        context=result["reason"])


__all__ = ["ContactServo", "auto_serve_params", "validate_serve"]
