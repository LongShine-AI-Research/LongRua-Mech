"""Triangulation and cross-check helpers for the ``measure`` tool.

Pure geometry: no simulator, no SAM3.  A camera is represented by its origin and
the direction of each pixel ray (``longmech.protocol.robodojo.sight.View``); the helpers here turn
two or more such rays into a 3D point, intersect one with the table plane, and
compare candidates with the multi-view visual-hull ``locate`` result.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Candidate:
    source: str
    center: np.ndarray
    valid: bool
    reason: str = ""
    residual: float | None = None
    views: int = 0
    sigma_m: float | None = None
    quality: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "center_xyz": [round(float(v), 6) for v in self.center],
            "valid": bool(self.valid),
            "reason": self.reason,
            "residual_m": None if self.residual is None else round(float(self.residual), 6),
            "views": int(self.views),
            "sigma_m": None if self.sigma_m is None else round(float(self.sigma_m), 6),
            "quality": dict(self.quality or {}),
        }


def triangulate_rays(
    origins: Sequence[np.ndarray],
    directions: Sequence[np.ndarray],
) -> tuple[np.ndarray | None, float | None, int]:
    """Closest point to >=2 rays (least squares); returns (xyz, rms_m, views)."""

    if len(origins) < 2 or len(origins) != len(directions):
        return None, None, 0
    # x = o_i + t_i d_i: each ray has its OWN t_i, so the unknowns are [x; t_0..t_{k-1}]
    # (3 + k columns).  A single shared t would force every ray to reach the point at the
    # same parameter, which is wrong for rays that intersect at different distances (it
    # biased an exact two-ray intersection by a metre).
    rows: list[np.ndarray] = []
    rhs: list[np.ndarray] = []
    for index, (o, d) in enumerate(zip(origins, directions, strict=True)):
        o = np.asarray(o, dtype=np.float64).reshape(3)
        d = np.asarray(d, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(d))
        if norm < 1e-9:
            continue
        d = d / norm
        block = np.zeros((3, 3 + len(origins)))
        block[:, :3] = np.eye(3)
        block[:, 3 + index] = -d
        rows.append(block)
        rhs.append(o)
    if len(rows) < 2:
        return None, None, len(rows)
    a = np.vstack(rows)
    b = np.concatenate(rhs)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    x = sol[:3]
    errs = []
    for o, d in zip(origins, directions, strict=True):
        d = np.asarray(d, dtype=np.float64)
        norm = float(np.linalg.norm(d))
        if norm < 1e-9:
            continue
        d = d / norm
        v = x - np.asarray(o, dtype=np.float64)
        errs.append(float(np.linalg.norm(v - d * float(v @ d))))
    rms = float(np.sqrt(np.mean(np.square(errs)))) if errs else None
    return x, rms, len(rows)


def plane_point(view: Any, row: float, col: float, z: float) -> np.ndarray | None:
    """Where one pixel's ray meets horizontal plane ``z`` (None if it misses)."""

    d = np.asarray(view.rays(np.array([row]), np.array([col]))[0], dtype=np.float64)
    if abs(float(d[2])) < 1e-9:
        return None
    t = (float(z) - float(view.pos[2])) / float(d[2])
    if t <= 0:
        return None
    return np.asarray(view.pos, dtype=np.float64) + d * t


def confidence(
    primary: Candidate | None,
    triangulated: Candidate | None,
    plane: Candidate | None,
    *,
    agree_m: float = 0.012,
    conflict_m: float = 0.025,
) -> dict[str, Any]:
    """S/M/L/invalid from agreement between independent measurements."""

    valid = [c for c in (primary, triangulated) if c is not None and c.valid]
    if not valid:
        return {"level": "invalid", "reason": "no valid measurement", "agreement_m": None}
    if len(valid) == 1:
        return {
            "level": "M",
            "reason": f"only {valid[0].source} is valid",
            "agreement_m": None,
        }
    a, b = valid[0], valid[1]
    dist = float(np.linalg.norm(np.asarray(a.center) - np.asarray(b.center)))
    z = None
    if a.sigma_m is not None and b.sigma_m is not None:
        denom = float(np.hypot(float(a.sigma_m), float(b.sigma_m)))
        if denom > 1e-9:
            z = dist / denom
    if z is not None:
        if z <= 1.5:
            level, reason = "S", f"{a.source} and {b.source} agree within uncertainty"
        elif z <= 3.0:
            level, reason = "M", f"{a.source} and {b.source} are marginal"
        else:
            level, reason = "L", f"{a.source} and {b.source} conflict beyond uncertainty"
    elif dist <= agree_m:
        level = "S"
        reason = f"{a.source} and {b.source} agree"
    elif dist <= conflict_m:
        level = "M"
        reason = f"{a.source} and {b.source} are close but not tight"
    else:
        level = "L"
        reason = f"{a.source} and {b.source} conflict"
    out = {
        "level": level,
        "reason": reason,
        "agreement_m": round(dist, 6),
        "mahalanobis_z": None if z is None else round(z, 3),
    }
    if plane is not None and plane.valid:
        out["plane_offset_m"] = round(
            float(np.linalg.norm(np.asarray(plane.center) - np.asarray(a.center))), 6
        )
    return out


def fuse(candidates: Sequence[Candidate]) -> np.ndarray | None:
    """Mean center of valid candidates that are within 12 mm of the first one."""

    valid = [c for c in candidates if c is not None and c.valid]
    if not valid:
        return None
    base = np.asarray(valid[0].center, dtype=np.float64)
    close = [c for c in valid if float(np.linalg.norm(np.asarray(c.center) - base)) <= 0.012]
    weights = []
    for c in close:
        sigma = c.sigma_m if c.sigma_m is not None else 1e-3
        weights.append(1.0 / max(float(sigma), 1e-6) ** 2)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    return np.sum(
        [w[i] * np.asarray(close[i].center, dtype=np.float64) for i in range(len(close))], axis=0
    )


__all__ = ["Candidate", "confidence", "fuse", "plane_point", "triangulate_rays"]
