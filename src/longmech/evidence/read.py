"""Normalize observations without synthesizing geometry or issuing motion."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .types import MoveResult, Sighting, _finite


def read_field(payload: Any, name: str, default: Any = None) -> Any:
    """Read an observation field from either a mapping or a device result object."""

    if isinstance(payload, Mapping):
        return payload.get(name, default)
    return getattr(payload, name, default)


def as_detection(raw: Any) -> Sighting:
    """Normalize a locate response, preserving the reported quality channels."""

    if isinstance(raw, Sighting):
        return raw
    quality = read_field(raw, "quality")
    quality = dict(quality) if isinstance(quality, Mapping) else {}
    for key in (
        "score",
        "views",
        "note",
        "same_centroid_queries",
        "camera",
        "step",
        "uncertain",
        "agree",
        "sigma_m",
    ):
        value = read_field(raw, key)
        if value is not None:
            quality[key] = value
    center = read_field(raw, "center_xyz")
    try:
        xyz = tuple(map(float, center)) if center is not None else None
    except (TypeError, ValueError, OverflowError):
        xyz = None
    axis = read_field(raw, "long_axis_deg")
    if axis is None:
        axis = read_field(raw, "grasp_yaw")

    def measured(value: Any) -> float | None:
        return float(value) if _finite(value) else None

    return Sighting(
        found=bool(read_field(raw, "found", False)),
        center_xyz=xyz,
        long_axis_deg=measured(axis),
        top_z=measured(read_field(raw, "top_z")),
        width_m=measured(read_field(raw, "width_m")),
        length_m=measured(read_field(raw, "length_m")),
        quality=quality,
    )


def require(
    det: Sighting,
    need: Sequence[str] = ("center_xyz",),
    min_views: int = 0,
    allow_ambiguous: bool = False,
) -> Sighting:
    """Return a usable sighting or raise with the missing evidence."""

    if not det.found:
        raise LookupError("detection reports found=False; re-observe")
    if not det.located:
        raise LookupError("detection has found=True but no usable geometry")
    if min_views and det.views < min_views:
        raise LookupError(f"detection has {det.views} view(s), need {min_views}")
    if det.ambiguous and not allow_ambiguous:
        raise LookupError("detection is flagged ambiguous; distinguish the instance or re-observe")
    missing = [name for name in need if not det.complete((name,))]
    if missing:
        raise LookupError("detection lacks required field(s): " + ", ".join(missing))
    return det


def locate_any(
    robo: Any,
    prompts: Sequence[str],
    camera: str = "cam_head",
    min_score: float = 0.2,
    min_views: int = 0,
) -> Sighting:
    """Return the first usable description, or the last report for diagnosis."""

    if not prompts:
        raise ValueError("locate_any needs at least one prompt")
    last = Sighting(found=False)
    for prompt in prompts:
        last = as_detection(robo.locate(prompt, camera=camera, min_score=min_score))
        try:
            return require(last, min_views=min_views)
        except LookupError:
            continue
    return last


def survey(
    robo: Any,
    prompts: Sequence[str],
    cameras: Sequence[str] = ("cam_head",),
    min_score: float = 0.2,
) -> list[Sighting]:
    """Collect all found masks without conflating reports from different views."""

    found = []
    for camera in cameras:
        for prompt in prompts:
            det = as_detection(robo.locate(prompt, camera=camera, min_score=min_score))
            if det.found:
                found.append(det)
    return found


def as_move_result(raw: Any) -> MoveResult:
    """Normalize the motion fields used by the evidence checks."""

    if isinstance(raw, MoveResult):
        return raw
    return MoveResult(
        reached=bool(read_field(raw, "reached", False)),
        final_xyz=read_field(raw, "final_xyz"),
        dist_to_target_m=float(read_field(raw, "dist_to_target_m") or 0.0),
        steps_used=int(read_field(raw, "steps_used") or 0),
        blocked=bool(read_field(raw, "blocked", False)),
        truncated=bool(read_field(raw, "truncated", False)),
        ik_error=read_field(raw, "ik_error"),
        note=read_field(raw, "note"),
        path=read_field(raw, "path"),
        orientation_error_deg=float(read_field(raw, "orientation_error_deg") or 0.0),
        target_xyz=read_field(raw, "target_xyz"),
        raw=raw,
        start_xyz=read_field(raw, "start_xyz"),
    )


def fit_plane(points: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float], float]:
    """Fit ``normal ⋅ x = offset`` to a non-collinear cloud by least squares."""

    import numpy as np

    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3 or not np.isfinite(pts).all():
        raise ValueError("fit_plane needs at least 3 finite points of shape (N, 3)")
    centroid = pts.mean(axis=0)
    _, scales, axes = np.linalg.svd(pts - centroid, full_matrices=False)
    if scales[1] <= np.finfo(float).eps * max(pts.shape) * scales[0]:
        raise ValueError("degenerate point cloud: no plane normal")
    normal = axes[-1]
    return tuple(map(float, normal)), float(normal @ centroid)


def measure_extent(points_3d: Sequence[Sequence[float]], axis_deg: float) -> dict[str, float]:
    """Measure the footprint's length along the supplied bearing and width across it."""

    if len(points_3d) < 2:
        raise ValueError("measure_extent needs at least 2 points")
    theta = math.radians(float(axis_deg))
    ca, sa = math.cos(theta), math.sin(theta)
    along = [float(p[0]) * ca + float(p[1]) * sa for p in points_3d]
    across = [-float(p[0]) * sa + float(p[1]) * ca for p in points_3d]
    return {"width_m": max(across) - min(across), "length_m": max(along) - min(along)}
