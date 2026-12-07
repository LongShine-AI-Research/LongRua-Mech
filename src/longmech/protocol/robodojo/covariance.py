# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""First-order covariance of pixel back-projection (``to_world``), numpy only.

Geometry follows :class:`longmech.protocol.robodojo.sight.View`:

* ``view.pose`` is a 4x4 camera-to-world transform whose camera axes are x right, y up and
  z backwards, so the camera looks along its own ``-z``;
* ``view.pos`` is the camera origin and ``view.rot`` the camera-to-world rotation;
* ``view.rays(rows, cols)`` gives each pixel's world direction per unit of depth along the
  optical axis: the world point seen at optical depth ``d`` is ``origin + d * ray``.  The
  direction is *not* normalised (its optical-axis component is -1 in camera coordinates);
* ``view.fx`` and ``view.fy`` are the pinhole focal lengths in pixels.

Everything here is first-order (Jacobian) propagation of independent, zero-mean errors: for
``p = g(u)`` and ``u`` with covariance ``S``, the covariance of ``p`` is ``J S J^T``.  Only
the pixel term is anisotropic (``fx != fy``); depth and plane-height errors are independent
scalars.  The covariances returned are 3x3 ``numpy`` arrays in world coordinates (m^2),
symmetric and positive semidefinite by construction.  A one-pixel ray carries no range
information, so a pixel-only covariance is rank 2: its null direction is the optical axis.

The module deliberately has no simulator, SAM3, or camera-state dependency: it is a pure
function of the geometry a ``View`` already knows, so it can be used by ``back_project``,
``locate`` and ``measure`` without another sensor model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = [
    "DEFAULT_ANGULAR_SIGMA_RAD",
    "DEFAULT_DEPTH_SIGMA_M",
    "DEFAULT_PIXEL_SIGMA_PX",
    "DEFAULT_PLANE_SIGMA_M",
    "depth_point_sigma",
    "plane_point_sigma",
    "ray_sigma",
    "sigma_scalar",
    "triangulation_sigma",
]

#: Default per-axis pixel standard deviation (px): half-pixel mask-centroid noise.
DEFAULT_PIXEL_SIGMA_PX = 0.5
#: Default depth standard deviation (m): 5 mm, a typical short-range depth reading.
DEFAULT_DEPTH_SIGMA_M = 0.005
#: Default plane-height standard deviation (m): 2 mm for a fitted table plane.
DEFAULT_PLANE_SIGMA_M = 0.002
#: Default per-ray angular standard deviation (rad): 0.5 px at the head camera's
#: 288.1325 px focal length, used when a ray bundle carries no sigma of its own.
DEFAULT_ANGULAR_SIGMA_RAD = 0.5 / 288.1325


def ray_sigma(
    view: Any,
    row: float,
    col: float,
    sigma_px: float = DEFAULT_PIXEL_SIGMA_PX,
) -> np.ndarray:
    """Covariance of the world point one pixel shows at unit optical depth.

    The point is ``p = origin + 1 * d`` with ``d = view.rays(row, col)``, so the pixel-noise
    covariance is the covariance of ``d`` itself::

        C = sigma_px**2 * (d_col d_col^T + d_row d_row^T)
        d_col = R[:, 0] / fx          d_row = -R[:, 1] / fy

    where ``R = view.rot``.  Its null direction is the optical axis, because one ray cannot
    measure range; multiply the result by ``depth**2`` for the lateral part of the
    covariance at another optical depth (see :func:`depth_point_sigma`).

    Args:
        view: pinhole camera.  Any object with ``rays``, ``fx`` and ``fy`` works; ``rot``
            (or a 4x4 ``pose``) is used for the analytic Jacobian and a view exposing only
            ``rays`` is differentiated numerically.
        row: pixel row (floats are fine; the pinhole model extrapolates outside the image).
        col: pixel column.
        sigma_px: per-axis pixel standard deviation in pixels (>= 0); row and column errors
            are independent and equal.

    Returns:
        (3, 3) covariance in m^2 at unit optical depth (numerically the same as rad^2 at
        1 m).

    Raises:
        ValueError: ``sigma_px`` is negative or not finite, or the view cannot give a
            finite, non-degenerate ray.
    """

    sigma_px = _non_negative(sigma_px, "sigma_px")
    row = _finite(row, "row")
    col = _finite(col, "col")
    _, d_col, d_row = _ray_with_jacobian(view, row, col)
    cov = sigma_px * sigma_px * (np.outer(d_col, d_col) + np.outer(d_row, d_row))
    return _symmetric(cov)


def depth_point_sigma(
    view: Any,
    row: float,
    col: float,
    depth: float,
    sigma_px: float = DEFAULT_PIXEL_SIGMA_PX,
    sigma_depth: float = DEFAULT_DEPTH_SIGMA_M,
) -> np.ndarray:
    """Covariance of ``p = origin + depth * d(row, col)`` for a measured depth.

    ``depth`` is the optical-axis depth that :meth:`View.project` returns and that
    :meth:`View.rays` is parameterised by (not the Euclidean range).  With

        dp/dcol = depth * d_col,   dp/drow = depth * d_row,   dp/ddepth = d,

    the first-order covariance is::

        C = depth**2 * ray_sigma(view, row, col, sigma_px)
            + sigma_depth**2 * d d^T

    For ``sigma_px = 0`` the result is rank 1 along the ray: a perfect pixel with a noisy
    depth is uncertain in range only.  For ``sigma_depth = 0`` and ``depth == 1`` it equals
    :func:`ray_sigma`.

    Args:
        view: pinhole camera (see :func:`ray_sigma`).
        row: pixel row.
        col: pixel column.
        depth: optical-axis depth in metres (> 0; the point must be in front of the camera).
        sigma_px: per-axis pixel standard deviation in pixels (>= 0).
        sigma_depth: depth standard deviation in metres (>= 0).

    Returns:
        (3, 3) covariance in m^2.

    Raises:
        ValueError: ``depth <= 0``, a sigma is negative or not finite, or the view cannot
            give a finite, non-degenerate ray.
    """

    sigma_px = _non_negative(sigma_px, "sigma_px")
    sigma_depth = _non_negative(sigma_depth, "sigma_depth")
    depth = _positive(depth, "depth")
    row = _finite(row, "row")
    col = _finite(col, "col")
    d, d_col, d_row = _ray_with_jacobian(view, row, col)
    cov = (sigma_px * depth) ** 2 * (np.outer(d_col, d_col) + np.outer(d_row, d_row))
    cov = cov + sigma_depth * sigma_depth * np.outer(d, d)
    return _symmetric(cov)


def plane_point_sigma(
    view: Any,
    row: float,
    col: float,
    z: float,
    sigma_px: float = DEFAULT_PIXEL_SIGMA_PX,
    sigma_z: float = DEFAULT_PLANE_SIGMA_M,
) -> np.ndarray:
    """Covariance of where a pixel's ray meets the horizontal plane ``z``.

    With ``g = z - origin_z``, ``t = g / d_z`` and ``p = origin + t d``, a pixel error moves
    both ``d`` and, through ``d_z``, ``t``::

        dp/dq = (dt/dq) d + t (dd/dq),     dt/dq = -(g / d_z**2) * (dd_z/dq)

    The pixel term is therefore rank 2 *inside* the plane: the intersection's z coordinate is
    exactly ``z``, so its z row and column are zero.  The plane height is a separate scalar
    measurement, and an error ``e`` in ``z`` moves the reported intersection along the ray by
    ``(e / d_z) d`` -- because the point returned is the intersection with the *assumed*
    plane.  (If a height error should instead be modelled as a vertical shift of a surface
    point, replace this term by ``sigma_z**2 * e_z e_z^T``; that is a different estimator,
    not a different arithmetic convention.)

    Args:
        view: pinhole camera (see :func:`ray_sigma`); it must expose ``pos`` (or a 4x4
            ``pose``).
        row: pixel row.
        col: pixel column.
        z: world height of the horizontal plane in metres.
        sigma_px: per-axis pixel standard deviation in pixels (>= 0).
        sigma_z: plane-height standard deviation in metres (>= 0).

    Returns:
        (3, 3) covariance in m^2.

    Raises:
        ValueError: ``z`` or a sigma is not finite, a sigma is negative, the ray is parallel
            to the plane (``d_z ~ 0``), or the plane is behind the camera (``t <= 0``).
    """

    z = _finite(z, "z")
    sigma_px = _non_negative(sigma_px, "sigma_px")
    sigma_z = _non_negative(sigma_z, "sigma_z")
    row = _finite(row, "row")
    col = _finite(col, "col")
    d, d_col, d_row = _ray_with_jacobian(view, row, col)
    origin = _origin(view)
    d_z = float(d[2])
    # A tolerance relative to the ray's length keeps grazing rays usable but rejects the
    # exactly horizontal ones that would divide by zero.
    if abs(d_z) <= 1e-9 * float(np.linalg.norm(d)):
        raise ValueError(f"the ray at ({row}, {col}) is parallel to the plane z={z}")
    gap = z - float(origin[2])
    t = gap / d_z
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"the plane z={z} is not in front of the camera at ({row}, {col})")

    def _intersection_jacobian(direction: np.ndarray) -> np.ndarray:
        # d/dt of the intersection point for a change of ray direction.
        d_t = -(gap / (d_z * d_z)) * float(direction[2])
        return d_t * d + t * direction

    j_col = _intersection_jacobian(d_col)
    j_row = _intersection_jacobian(d_row)
    # d p / d z at a fixed pixel: the intersection slides along the ray.
    j_z = d / d_z
    cov = sigma_px * sigma_px * (np.outer(j_col, j_col) + np.outer(j_row, j_row))
    cov = cov + sigma_z * sigma_z * np.outer(j_z, j_z)
    return _symmetric(cov)


def triangulation_sigma(
    origins: Any,
    directions: Any,
    point: Any,
    rms: float | None = None,
    *,
    angular_sigma: float = DEFAULT_ANGULAR_SIGMA_RAD,
) -> np.ndarray:
    """Approximate covariance of a point triangulated from a bundle of rays.

    Each ray is the line ``origin_i + t u_i`` (``u_i`` unit length) and is taken to carry an
    independent lateral (perpendicular) measurement error of standard deviation::

        sigma_i = hypot(|point - origin_i| * angular_sigma, rms)

    so a far ray's pixel error covers more metres and ``rms`` -- the rays' geometric
    disagreement, e.g. from
    :func:`longmech.protocol.robodojo.measure.triangulate_rays` -- acts as a floor.  With
    ``P_i = I - u_i u_i^T``, the point is the weighted least-squares intersection and its
    first-order covariance is::

        M = sum_i P_i / sigma_i**2
        C = M**-1

    This assumes the lateral errors are independent and isotropic in each ray's normal plane.
    It ignores errors common to all rays (a wrong camera pose moves every ray together) and
    any error in ``point`` itself.  When ``rms`` is None the point-to-ray RMS residual is
    measured from ``point`` and used as that floor.

    Args:
        origins: (N, 3) camera origins in metres.
        directions: (N, 3) ray directions; need not be unit length, and zero-length rows are
            ignored.
        point: (3,) triangulated point, used for ray distances and residuals.
        rms: residual RMS in metres (>= 0), or None to measure it from ``point``.
        angular_sigma: per-ray angular standard deviation in radians (>= 0); keyword-only.

    Returns:
        (3, 3) covariance in m^2.

    Raises:
        ValueError: fewer than two usable rays, mismatched shapes, non-finite input, a
            negative sigma, or a bundle that does not constrain a point (parallel or
            collinear rays).
    """

    origins = _as_rows(origins, "origins")
    directions = _as_rows(directions, "directions")
    if origins.shape != directions.shape:
        raise ValueError(
            "origins and directions must have the same shape, "
            f"got {origins.shape} and {directions.shape}"
        )
    point = np.asarray(point, dtype=np.float64).reshape(-1)
    if point.shape != (3,):
        raise ValueError(f"point must be a 3-D point, got shape {np.shape(point)}")
    if not np.isfinite(point).all():
        raise ValueError("point must be finite")
    angular_sigma = _non_negative(angular_sigma, "angular_sigma")

    lengths = np.linalg.norm(directions, axis=1)
    keep = lengths > 1e-12
    if int(keep.sum()) < 2:
        raise ValueError("triangulation needs at least two non-degenerate rays")
    origins = origins[keep]
    directions = directions[keep] / lengths[keep, None]

    if rms is None:
        offsets = point - origins
        lateral = offsets - np.einsum("ij,ij->i", offsets, directions)[:, None] * directions
        rms_eff = float(np.sqrt(np.mean(np.sum(lateral * lateral, axis=1))))
    else:
        rms_eff = _non_negative(rms, "rms")

    distance = np.linalg.norm(point - origins, axis=1)
    # 1 nm floor: a caller asking for zero uncertainty gets a huge but finite covariance,
    # not a NaN from a division by zero.
    sigma = np.maximum(np.hypot(distance * angular_sigma, rms_eff), 1e-9)
    projectors = np.eye(3)[None, :, :] - directions[:, :, None] * directions[:, None, :]
    normal = _symmetric(np.einsum("i,ijk->jk", 1.0 / (sigma * sigma), projectors))
    eig = np.linalg.eigvalsh(normal)
    if eig[-1] <= 0.0 or eig[0] <= eig[-1] * 1e-12:
        raise ValueError(
            "the ray bundle does not constrain a point: directions are parallel or collinear"
        )
    return _symmetric(np.linalg.inv(normal))


def sigma_scalar(cov: Any) -> float:
    """Scalar 1-sigma summary of a 3x3 covariance: ``sqrt(trace(C))``.

    For a zero-mean 3-D error ``e``, ``E[||e||^2] = trace(C)``, so this is the RMS 3-D
    displacement in metres -- the natural scalar for "how far off is this point, all axes
    together".  It is not the worst-direction standard deviation
    (``sqrt(largest eigenvalue)``): it averages all three axes, so the range-free covariance
    of a single ray contributes its two lateral axes rather than only its worst one.

    Args:
        cov: (3, 3) covariance in m^2 (or any consistent unit).

    Returns:
        Non-negative scalar with the unit of the covariance's square root.

    Raises:
        ValueError: ``cov`` is not a finite 3x3 matrix, or it is not positive semidefinite
            beyond numerical tolerance.
    """

    cov = np.asarray(cov, dtype=np.float64)
    if cov.shape != (3, 3):
        raise ValueError(f"cov must be a 3x3 matrix, got shape {cov.shape}")
    if not np.isfinite(cov).all():
        raise ValueError("cov must be finite")
    cov = _symmetric(cov)
    eig = np.linalg.eigvalsh(cov)
    scale = max(1.0, abs(float(eig[-1])))
    if eig[0] < -1e-9 * scale:
        raise ValueError("cov is not positive semidefinite")
    trace = float(np.trace(cov))
    return math.sqrt(trace) if trace > 0.0 else 0.0


# ---------------------------------------------------------------------------
# view geometry
# ---------------------------------------------------------------------------


def _finite(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number, got {value!r}") from None
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out!r}")
    return out


def _non_negative(value: Any, name: str) -> float:
    out = _finite(value, name)
    if out < 0.0:
        raise ValueError(f"{name} must be >= 0, got {out!r}")
    return out


def _positive(value: Any, name: str) -> float:
    out = _finite(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {out!r}")
    return out


def _direction(view: Any, row: float, col: float) -> np.ndarray:
    ray = np.asarray(
        view.rays(np.array([row], dtype=np.float64), np.array([col], dtype=np.float64)),
        dtype=np.float64,
    )
    if ray.ndim == 1:
        ray = ray.reshape(1, 3)
    if ray.shape != (1, 3):
        raise ValueError(f"view.rays() must return one 3-D direction, got shape {ray.shape}")
    d = ray[0]
    if not np.isfinite(d).all():
        raise ValueError("view.rays() returned a non-finite direction")
    if float(np.linalg.norm(d)) <= 1e-12:
        raise ValueError("view.rays() returned a zero-length direction")
    return d


def _rotation(view: Any) -> np.ndarray | None:
    rot = getattr(view, "rot", None)
    if rot is None:
        pose = getattr(view, "pose", None)
        if pose is not None:
            pose = np.asarray(pose, dtype=np.float64)
            if pose.shape == (4, 4):
                rot = pose[:3, :3]
    if rot is None:
        return None
    rot = np.asarray(rot, dtype=np.float64)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        return None
    return rot


def _origin(view: Any) -> np.ndarray:
    pos = getattr(view, "pos", None)
    if pos is None:
        pose = getattr(view, "pose", None)
        if pose is not None:
            pose = np.asarray(pose, dtype=np.float64)
            if pose.shape == (4, 4):
                pos = pose[:3, 3]
    if pos is None:
        raise ValueError("view has no origin (pos or a 4x4 pose)")
    pos = np.asarray(pos, dtype=np.float64).reshape(-1)
    if pos.shape != (3,) or not np.isfinite(pos).all():
        raise ValueError("view has no finite origin (pos or a 4x4 pose)")
    return pos


def _ray_with_jacobian(
    view: Any, row: float, col: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = _direction(view, row, col)
    fx = getattr(view, "fx", None)
    fy = getattr(view, "fy", None)
    rot = _rotation(view)
    if fx is not None and fy is not None and rot is not None:
        fx = _finite(fx, "view.fx")
        fy = _finite(fy, "view.fy")
        if fx > 0.0 and fy > 0.0:
            return d, rot[:, 0] / fx, -rot[:, 1] / fy
    # A view that exposes only ``rays`` still works: a pinhole's ray direction is linear in
    # the pixel coordinate, so the central difference is exact for it.
    step = 0.5
    d_col = (_direction(view, row, col + step) - _direction(view, row, col - step)) / (2.0 * step)
    d_row = (_direction(view, row + step, col) - _direction(view, row - step, col)) / (2.0 * step)
    return d, d_col, d_row


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _symmetric(cov: np.ndarray) -> np.ndarray:
    return 0.5 * (cov + cov.T)


def _as_rows(value: Any, name: str) -> np.ndarray:
    rows = np.asarray(value, dtype=np.float64)
    if rows.ndim == 1 and rows.size == 3:
        rows = rows.reshape(1, 3)
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError(f"{name} must be an (N, 3) array, got shape {rows.shape}")
    if not np.isfinite(rows).all():
        raise ValueError(f"{name} must be finite")
    return rows
