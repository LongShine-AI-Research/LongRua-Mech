# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Native operations used by the benchmark-agnostic contact servo.

The eight operations are tcp_pose, residual, solve_pose, act, opening, width_m,
ended, and cancel. A backend can return None from residual and omit the default
no-op cancel. Plan, step, and hold compose the native operations and adapters
can override them for their hardware. Each successful act, step, or hold costs
one native action.

An adapter may also define ``refine_target(target_xyz, axis, tol_m)``. This
read-only hook runs before insert or press motion and uses local observations to
return a world XYZ in metres, or ``None`` if the feature cannot be resolved.
It takes no native actions. The servo discovers it by duck typing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

#: What a native command is.  Opaque on purpose: joint angles for a joint-position robot,
#: a pose for a Cartesian one.  Only :meth:`ContactBackend.act` may interpret it.
Command = Any


@dataclass(frozen=True)
class RefinementResult:
    """Structured read-only output of a ``refine_target`` callback."""

    xyz: tuple[float, float, float] | None
    status: str
    cameras_considered: tuple[str, ...] = ()
    cameras_used: tuple[str, ...] = ()
    views_used: int = 0
    confidence: float = 0.0
    triangulation_rms_mm: float | None = None
    reproj_error_px: float | None = None
    ray_angle_deg: float | None = None
    delta_mm: float = 0.0
    reason: str = ""
    axial_shadow: dict[str, Any] | None = None

    def telemetry(self) -> dict[str, Any]:
        """Return a JSON-safe diagnostic summary of the refinement attempt."""

        out: dict[str, Any] = {
            "status": self.status,
            "cameras_considered": list(self.cameras_considered),
            "cameras_used": list(self.cameras_used),
            "views_used": int(self.views_used),
            "confidence": round(float(self.confidence), 4),
            "triangulation_rms_mm": (
                None
                if self.triangulation_rms_mm is None
                else round(float(self.triangulation_rms_mm), 4)
            ),
            "reproj_error_px": (
                None if self.reproj_error_px is None else round(float(self.reproj_error_px), 4)
            ),
            "ray_angle_deg": (
                None if self.ray_angle_deg is None else round(float(self.ray_angle_deg), 3)
            ),
            "delta_mm": round(float(self.delta_mm), 4),
            "reason": self.reason,
        }
        if self.axial_shadow is not None:
            out["axial_shadow"] = dict(self.axial_shadow)
        return out


@dataclass(frozen=True)
class Residual:
    """One action's tracking error at the grasp point, projected on the contract's axis."""

    #: Euclidean length, metres.
    norm: float
    #: Component along the contract's ``axis`` (positive = the arm is behind along motion).
    along: float
    #: Component perpendicular to the axis, metres.
    lateral: float
    #: The full vector, metres.
    vector: np.ndarray

    @classmethod
    def from_vector(cls, e_xyz: Any, axis: np.ndarray) -> Residual:
        """Project ``e_xyz`` onto ``axis`` (the contract's direction of motion)."""

        vec = np.asarray(e_xyz, dtype=np.float64)
        along = float(vec @ np.asarray(axis, dtype=np.float64))
        lateral = float(np.linalg.norm(vec - np.asarray(axis, dtype=np.float64) * along))
        return cls(norm=float(np.linalg.norm(vec)), along=along, lateral=lateral, vector=vec)


class ContactBackend(ABC):
    """One benchmark's implementation of the eight native operations."""

    #: The arm this contract drives (free-form: the adapter decides what names mean).
    arm: str = ""
    #: Whether this arm can rotate its wrist about an arbitrary axis.  ``mode="turn"`` needs
    #: it; an arm whose only motion primitive is a position move declares ``False`` and the
    #: contract refuses that mode instead of commanding a rotation it cannot make.
    supports_turn: bool = True
    #: Describes the measured residual channel. The servo reports its availability separately.
    residual_source: str = "measured"

    # -- observation --------------------------------------------------------

    @abstractmethod
    def tcp_pose(self) -> np.ndarray:
        """The grasp point's current world pose, 4x4, metres and radians."""

    @abstractmethod
    def residual(self) -> Residual | None:
        """The last action's tracking error at the grasp point, or ``None``.

        ``None`` means "this simulator does not report it"; it does not mean zero.
        Returning a zero vector every time would silently disable contact detection,
        which is why the two cases are distinct.
        """

    # -- motion -------------------------------------------------------------

    @abstractmethod
    def solve_pose(self, pose: np.ndarray) -> Command | None:
        """One native command that puts the grasp point at ``pose``, or ``None``."""

    @abstractmethod
    def act(self, command: Command, grip: float | None = None) -> None:
        """Run one native action.  ``grip`` is ``None`` (keep), ``0`` (close) or ``1`` (open)."""

    def step(self, pose: np.ndarray, grip: float | None = None) -> str | None:
        """Solve ``pose`` and run it as one action; an error string when it cannot.

        The default composition is what almost every adapter wants.  It returns
        ``"unreachable"`` when :meth:`solve_pose` refuses.
        """

        command = self.solve_pose(pose)
        if command is None:
            return "unreachable"
        self.act(command, grip)
        return None

    def hold(self, grip: float) -> str | None:
        """One native action that keeps the grasp point where it is and works the gripper.

        Overridden by a joint-position arm, which can hold the exact joint vector it has;
        the default re-solves the pose it is already at, which costs a sub-millimetre of
        jitter on a Cartesian arm and nothing at all on a servo that re-plans from the
        measurement every step.
        """

        return self.step(self.tcp_pose(), grip)

    #: Why the last :meth:`plan` call refused, for the contract's ``suggest`` text.
    last_plan_error: str | None = None

    def plan(self, pose: np.ndarray) -> list[Command] | None:
        """Native commands whose sequence reaches ``pose`` without leaving the reachable set.

        A Cartesian arm returns interpolated poses; a joint arm returns joint waypoints
        because a straight line in Cartesian space can pass through a singularity.  The
        default is a single command, which is right for an arm that servos in Cartesian
        space itself.  ``None`` means the pose (or the line to it) is not reachable.
        """

        command = self.solve_pose(pose)
        return None if command is None else [command]

    # -- gripper ------------------------------------------------------------

    @abstractmethod
    def opening(self) -> float:
        """The measured finger opening as a fraction: 0 closed, 1 fully open."""

    @abstractmethod
    def width_m(self) -> float:
        """The measured finger separation in metres (what an object's width is compared to)."""

    # -- episode ------------------------------------------------------------

    @abstractmethod
    def ended(self) -> bool:
        """Whether the episode is over: task success, step budget or cancellation."""

    def cancel(self) -> None:  # noqa: B027 - deliberately optional, not an error to omit
        """Raise if the run was cancelled, if this benchmark can check that.  Idempotent."""


def _read_pose(backend: ContactBackend) -> np.ndarray:
    pose = np.asarray(backend.tcp_pose(), dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("tcp_pose must be a finite 4x4 pose")
    return pose


class ResidualProxy(ContactBackend):
    """A backend whose only contact channel is commanded-vs-achieved displacement.

    Benchmarks whose position interface is already closed-loop (a Cartesian servo that
    re-plans from the measurement every step) expose no ``q_cmd - q_meas``.  What they do
    expose is the *outcome* of the last action, so this mixin turns one action into one
    residual sample::

        e = p_commanded - p_achieved          (grasp point, metres)

    That is the same physical quantity the joint-space channel measures - the position
    loop keeps asking for motion the arm is not making - but it is sampled once per
    *action* instead of once per control tick, so it is coarser.  The contract records it
    as ``residual_source="commanded_vs_achieved"`` so no reader mistakes it for a native
    tracking channel.
    """

    #: How this backend obtains ``e_xyz``; carried into the result for disclosure.
    residual_source: str = "commanded_vs_achieved"
    #: The last commanded target and the last achieved grasp-point position.
    _commanded: np.ndarray | None = None
    _achieved: np.ndarray | None = None

    def note_command(self, pose: np.ndarray) -> None:
        """Record the pose about to be commanded (call before the action)."""

        self._achieved = None
        self._commanded = np.asarray(pose[:3, 3], dtype=np.float64).copy()

    def note_achieved(self, pose: np.ndarray) -> None:
        """Record where the grasp point actually ended up (call after the action)."""

        self._achieved = np.asarray(pose[:3, 3], dtype=np.float64).copy()

    def proxy_vector(self) -> np.ndarray | None:
        """``commanded - achieved`` for the last action, or ``None`` when unknown."""

        if self._commanded is None or self._achieved is None:
            return None
        return self._commanded - self._achieved


__all__ = ["Command", "ContactBackend", "RefinementResult", "Residual", "ResidualProxy"]
