# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Plane-warp agreement of masks in several colour cameras: an uncertainty for ``measure``.

The multi-view measurement (``measure``/``sight``) treats an object as sitting
on the table.  Only part of that assumption can be checked from masks: a mask's rays, continued
through the object to the horizontal plane ``z``, draw a *plane footprint* on the table.  For a
flat object lying on the plane the footprint is the object itself; for an upright object it is
its shadow; for an object lifted off the table it is a shadow displaced and enlarged by the
lift.  Two cameras' plane footprints therefore agree closely only when the object is flat on
the plane, and stop agreeing as the object stands taller or is lifted.  This module turns that
agreement into the overlap and the ``sigma`` of the plane candidate in ``measure``.

A view is anything shaped like :class:`longmech.protocol.robodojo.sight.View`: it carries ``pos``
(3,), ``rays(rows, cols)`` giving a world direction per unit depth along the optical axis, and
``project(xyz)`` giving ``(row, col, depth)``.  The helpers are pure geometry: no simulator,
no depth image, no SAM3, numpy only.  Masks are 2-D boolean arrays (or arrays whose non-zero
entries are the mask), one per view and in the same pixel convention as ``View.project``.

The warp itself is evaluated densely at the destination view's pixels (each pixel's ray is
intersected with the plane and reprojected into the source view) rather than by splatting the
source pixels' points: a forward point raster has holes wherever the destination is coarser
than the source, and its IoU depends on the sampling density instead of the geometry.  The
forward samples of the source mask do pick the window that dense evaluation runs over (that is
what ``max_points`` and ``step_m`` bound).  Both warp directions are evaluated and averaged, so
the score is symmetric: ``warp_iou(a, b) == warp_iou(b, a)``; the difference between the two
directions is only which view's pixel grid the mask is rasterised in.

The score is *not* a calibrated probability and *not* a plain mask-consistency score: it asks
"if each mask were the footprint of a flat object on plane ``z``, would the two footprints
explain each other's image?"  It is an image-space IoU, so perspective weights the table
regions by their image area rather than by area on the table.  A tall object scores low even
when its masks agree perfectly, because its height (not a segmentation fault) is what breaks
the plane warp; that is why the score sizes the plane candidate's uncertainty instead of
rejecting a mask.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

#: Fewest source pixels that must meet the plane (in front of the camera) for a warp to be
#: attempted at all.  Below this a mask is too small (or the plane is behind/above the rays) to
#: say anything about its footprint, and the pair contributes no overlap.
MIN_SOURCE_SAMPLES = 8

#: Extra pixels padded around the forward-warped footprint when the dense warp window is built,
#: on top of the physical margin derived from ``step_m``.  Two pixels absorb rounding.
WARP_PAD_PX = 2

#: Plane-candidate sigma (metres) at full agreement (overlap 1, at least two views, on plane).
SIGMA_ON_PLANE_M = 0.003
#: Plane-candidate sigma at no agreement (overlap 0 or no measurable overlap).
SIGMA_NO_WARP_M = 0.030
#: Floor sigma when only one view contributed: one footprint cannot be checked against another.
SIGMA_ONE_VIEW_M = 0.015
#: Hard cap so a large lift cannot produce an unbounded sigma (a metre is not a measurement).
SIGMA_CAP_M = 0.100
#: Metres of sigma added per metre the object's representative point stands above the plane.
LIFT_GAIN = 1.0

#: Plane-space step (metres) used for the forward-difference scale when padding the window.
_SCALE_DELTA_M = 1e-4

__all__ = [
    "MIN_SOURCE_SAMPLES",
    "SIGMA_CAP_M",
    "SIGMA_NO_WARP_M",
    "SIGMA_ON_PLANE_M",
    "SIGMA_ONE_VIEW_M",
    "assess_plane",
    "plane_overlap",
    "plane_sigma",
    "warp_iou",
]


def _finite(name: str, value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _positive(name: str, value: Any) -> float:
    out = _finite(name, value)
    if out <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return out


def _point_count(name: str, value: Any) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be an integer, got {value!r}") from exc
    if out != value:
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if out < 1:
        raise ValueError(f"{name} must be at least 1, got {value!r}")
    return out


def _as_mask(mask: Any) -> np.ndarray:
    """A 2-D boolean mask; non-boolean input is read as "non-zero is inside"."""

    out = np.asarray(mask)
    if out.ndim != 2:
        raise ValueError(f"a mask must be 2-D, got shape {out.shape}")
    if out.dtype != bool:
        out = out.astype(np.float64) > 0.0
    return out


def _require_view(name: str, view: Any) -> None:
    for attr in ("pos", "rays", "project"):
        if not hasattr(view, attr):
            raise TypeError(
                f"{name} must provide {attr!r} like longmech.protocol.robodojo.sight.View"
            )


def _plane_hits(
    view: Any, rows: np.ndarray, cols: np.ndarray, z: float
) -> tuple[np.ndarray, np.ndarray]:
    """Where each pixel's ray meets the horizontal plane ``z`` (N x 3), and which rays do.

    A ray counts when it points down (positive travel to the plane) and the plane is in
    front of the camera.  Rays in the plane's own direction or aimed away from it do not.
    """

    d = np.asarray(view.rays(rows, cols), dtype=np.float64)
    pos = np.asarray(view.pos, dtype=np.float64).reshape(3)
    dz = d[..., 2]
    ok = np.isfinite(d).all(axis=-1) & (dz < -1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ok, (z - pos[2]) / np.where(ok, dz, -1.0), 0.0)
    ok &= np.isfinite(t) & (t > 0.0)
    pts = pos + d * np.where(ok, t, 0.0)[..., None]
    return pts, ok


def _subsample_indices(count: int, cap: int) -> np.ndarray:
    """Evenly spaced indices over ``range(count)``, keeping the first and the last."""

    if count <= cap:
        return np.arange(count)
    return np.unique(np.rint(np.linspace(0, count - 1, cap)).astype(np.int64))


def _source_samples(view: Any, mask: np.ndarray, z: float, max_points: int) -> np.ndarray | None:
    """Plane points of up to ``max_points`` pixels of ``mask`` (None when too few remain)."""

    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    idx = _subsample_indices(rows.size, max_points)
    pts, ok = _plane_hits(view, rows[idx], cols[idx], z)
    if int(ok.sum()) < MIN_SOURCE_SAMPLES:
        return None
    return pts[ok]


def _pixel_scale(view: Any, pts: np.ndarray) -> float | None:
    """Median pixels per metre on the plane at ``pts`` (None when no point is in front)."""

    if len(pts) == 0:
        return None
    delta = _SCALE_DELTA_M
    base_r, base_c, base_d = view.project(pts)
    columns = np.array([delta, 0.0, 0.0])
    along_y = np.array([0.0, delta, 0.0])
    rx, cx, dx = view.project(pts + columns)
    ry, cy, dy = view.project(pts + along_y)
    good = (
        np.isfinite(base_r)
        & np.isfinite(base_c)
        & np.isfinite(rx)
        & np.isfinite(cx)
        & np.isfinite(ry)
        & np.isfinite(cy)
        & (base_d > 0.0)
        & (dx > 0.0)
        & (dy > 0.0)
    )
    if not good.any():
        return None
    jr_x = (rx - base_r) / delta
    jc_x = (cx - base_c) / delta
    jr_y = (ry - base_r) / delta
    jc_y = (cy - base_c) / delta
    det = np.abs(jr_x * jc_y - jc_x * jr_y)[good]
    det = det[np.isfinite(det) & (det > 0.0)]
    if det.size == 0:
        return None
    return float(np.sqrt(np.median(det)))


def _warp_window(
    samples: np.ndarray,
    view_src: Any,
    view_dst: Any,
    mask_dst: np.ndarray,
    z: float,
    step_m: float,
) -> tuple[int, int, int, int] | None:
    """Pixels of ``view_dst`` to evaluate the warp over (None when the warp is not visible).

    The forward samples of the source mask give the footprint; the window is that footprint
    in the destination image, padded by ``step_m`` (converted to pixels at the plane) and by
    one source pixel, so the dense warp is not clipped by the discrete source sampling.
    """

    rows, cols, depth = view_dst.project(samples)
    good = np.isfinite(rows) & np.isfinite(cols) & (depth > 0.0)
    if not good.any():
        return None
    dst_scale = _pixel_scale(view_dst, samples[good])
    src_scale = _pixel_scale(view_src, samples)
    margin = WARP_PAD_PX
    if dst_scale is not None and dst_scale > 0.0:
        margin = max(margin, int(math.ceil(step_m * dst_scale)))
        if src_scale is not None and src_scale > 0.0:
            # Half a source pixel, rounded up with a little slack.
            margin = max(margin, int(math.ceil(0.75 * dst_scale / src_scale)))
    height, width = mask_dst.shape
    r0 = max(0, int(math.floor(float(rows[good].min()))) - margin)
    r1 = min(height, int(math.ceil(float(rows[good].max()))) + margin + 1)
    c0 = max(0, int(math.floor(float(cols[good].min()))) - margin)
    c1 = min(width, int(math.ceil(float(cols[good].max()))) + margin + 1)
    if r1 <= r0 or c1 <= c0:
        return None
    return r0, r1, c0, c1


def _warp_direction(
    samples: np.ndarray,
    view_src: Any,
    mask_src: np.ndarray,
    view_dst: Any,
    mask_dst: np.ndarray,
    z: float,
    step_m: float,
) -> float:
    """IoU of ``mask_src`` warped through plane ``z`` into ``view_dst`` against ``mask_dst``."""

    window = _warp_window(samples, view_src, view_dst, mask_dst, z, step_m)
    if window is None:
        return 0.0
    r0, r1, c0, c1 = window
    rr, cc = np.mgrid[r0:r1, c0:c1]
    pts, ok = _plane_hits(view_dst, rr.ravel(), cc.ravel(), z)
    warped = np.zeros(rr.size, dtype=bool)
    if ok.any():
        dst_rows, dst_cols, depth = view_src.project(pts[ok])
        src_h, src_w = mask_src.shape
        hit_r = np.rint(dst_rows).astype(np.int64)
        hit_c = np.rint(dst_cols).astype(np.int64)
        inside = (
            np.isfinite(dst_rows)
            & np.isfinite(dst_cols)
            & (depth > 0.0)
            & (hit_r >= 0)
            & (hit_r < src_h)
            & (hit_c >= 0)
            & (hit_c < src_w)
        )
        values = np.zeros(int(ok.sum()), dtype=bool)
        values[inside] = mask_src[hit_r[inside], hit_c[inside]]
        warped[np.nonzero(ok)[0]] = values
    warped = warped.reshape(rr.shape)
    target = mask_dst[r0:r1, c0:c1]
    intersection = int(np.logical_and(warped, target).sum())
    union = int(warped.sum()) + int(mask_dst.sum()) - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


def _warp_pair(
    view_a: Any,
    mask_a: np.ndarray,
    samples_a: np.ndarray,
    view_b: Any,
    mask_b: np.ndarray,
    samples_b: np.ndarray,
    z: float,
    step_m: float,
) -> float:
    """Both directions of the warp, averaged so the score does not depend on the order."""

    forward = _warp_direction(samples_a, view_a, mask_a, view_b, mask_b, z, step_m)
    backward = _warp_direction(samples_b, view_b, mask_b, view_a, mask_a, z, step_m)
    return float(np.clip(0.5 * (forward + backward), 0.0, 1.0))


def warp_iou(
    view_a: Any,
    mask_a: np.ndarray,
    view_b: Any,
    mask_b: np.ndarray,
    plane_z: float,
    step_m: float = 0.01,
    max_points: int = 4000,
) -> float | None:
    """IoU of two masks read as footprints on the horizontal plane ``plane_z``.

    Each source mask's pixels are sampled and intersected with the plane; the footprint they
    cover is then warped into the other view (densely, per destination pixel) and compared
    with that view's mask.  Both directions are averaged, so the result is symmetric.

    Parameters
    ----------
    view_a, view_b:
        Pinhole cameras shaped like ``longmech.protocol.robodojo.sight.View``
        (``pos``, ``rays``, ``project``).
    mask_a, mask_b:
        2-D masks in the two views (non-zero = object).  Their shapes need not match.
    plane_z:
        World height of the plane the masks are read on (metres, e.g. ``kin.TABLE_Z``).
    step_m:
        Plane step (metres) used to size the warp window: the window is padded by this much
        on the plane (converted to pixels) so the discrete source samples cannot clip the
        true footprint.  It does not coarsen the warp itself, which is evaluated per pixel.
    max_points:
        Cap on the source mask pixels sampled for that footprint (evenly spaced when the
        mask is larger).  Fewer than :data:`MIN_SOURCE_SAMPLES` usable samples return None.

    Returns
    -------
    float | None
        The overlap in [0, 1], or None when either mask yields fewer than
        :data:`MIN_SOURCE_SAMPLES` rays that meet the plane in front of its camera (empty
        mask, mask of the ceiling, plane behind the camera).  A pair that is defined but
        has no visible overlap returns 0.0, not None.
    """

    z = _finite("plane_z", plane_z)
    step = _positive("step_m", step_m)
    cap = _point_count("max_points", max_points)
    _require_view("view_a", view_a)
    _require_view("view_b", view_b)
    ma = _as_mask(mask_a)
    mb = _as_mask(mask_b)
    samples_a = _source_samples(view_a, ma, z, cap)
    samples_b = _source_samples(view_b, mb, z, cap)
    if samples_a is None or samples_b is None:
        return None
    return _warp_pair(view_a, ma, samples_a, view_b, mb, samples_b, z, step)


def _view_mask_pairs(views: Any, masks: Any) -> list[tuple[Any, Any, np.ndarray]]:
    """Normalise ``(views, masks)`` to a list of ``(label, view, mask)`` in input order."""

    if isinstance(views, Mapping):
        if not isinstance(masks, Mapping):
            raise TypeError("masks must be a mapping when views is a mapping")
        missing = [name for name in views if name not in masks]
        if missing:
            raise ValueError(f"no mask for view(s) {missing!r}")
        return [(name, views[name], _as_mask(masks[name])) for name in views]
    if isinstance(views, Sequence) and not isinstance(views, (str, bytes)):
        if not isinstance(masks, Sequence) or isinstance(masks, (str, bytes)):
            raise TypeError("masks must be a sequence when views is a sequence")
        if len(views) != len(masks):
            raise ValueError(f"views and masks differ in length: {len(views)} != {len(masks)}")
        return [
            (index, view, _as_mask(mask))
            for index, (view, mask) in enumerate(zip(views, masks, strict=True))
        ]
    raise TypeError("views must be a mapping or a sequence of views")


def plane_overlap(
    views: Any,
    masks: Any,
    plane_z: float,
    *,
    step_m: float = 0.01,
    max_points: int = 4000,
) -> dict[str, Any]:
    """Pairwise plane-warp overlap of the masks of several views.

    ``views``/``masks`` are either mappings keyed by the same names (the ``measure`` and
    ``look_from`` convention) or two equal-length sequences.  Every pair of views is scored
    once with :func:`warp_iou`; a view supports a pair when its mask yields at least
    :data:`MIN_SOURCE_SAMPLES` plane samples and the pair is scored.  An empty mask or one
    that misses the plane simply does not support any pair.

    Returns a dict with:

    ``mean_iou`` / ``min_iou`` / ``max_iou``
        Statistics over the scored pairs (None when no pair was scored).
    ``support``
        Number of views that took part in at least one scored pair.
    ``pairs``
        Number of scored pairs; ``attempted_pairs`` counts all pairs tried.
    ``pairwise``
        One ``{"a": label, "b": label, "iou": float | None}`` per pair, in input order.
    ``n_views``, ``plane_z``, ``step_m``, ``max_points``
        How the summary was produced (for the measurement log).
    """

    z = _finite("plane_z", plane_z)
    step = _positive("step_m", step_m)
    cap = _point_count("max_points", max_points)
    entries = _view_mask_pairs(views, masks)
    prepared: list[tuple[Any, Any, np.ndarray, np.ndarray | None]] = []
    for label, view, mask in entries:
        _require_view(f"view {label!r}", view)
        prepared.append((label, view, mask, _source_samples(view, mask, z, cap)))
    pairwise: list[dict[str, Any]] = []
    scored: list[float] = []
    supporting: set[Any] = set()
    for i in range(len(prepared)):
        label_i, view_i, mask_i, samples_i = prepared[i]
        for j in range(i + 1, len(prepared)):
            label_j, view_j, mask_j, samples_j = prepared[j]
            iou = None
            if samples_i is not None and samples_j is not None:
                iou = _warp_pair(view_i, mask_i, samples_i, view_j, mask_j, samples_j, z, step)
                scored.append(iou)
                supporting.update((label_i, label_j))
            pairwise.append({"a": label_i, "b": label_j, "iou": iou})
    return {
        "mean_iou": float(np.mean(scored)) if scored else None,
        "min_iou": float(np.min(scored)) if scored else None,
        "max_iou": float(np.max(scored)) if scored else None,
        "support": len(supporting),
        "pairs": len(scored),
        "attempted_pairs": len(pairwise),
        "n_views": len(prepared),
        "plane_z": z,
        "step_m": step,
        "max_points": cap,
        "pairwise": pairwise,
    }


def _overlap_value(overlap: Any) -> float | None:
    """Accept None, a number, or a :func:`plane_overlap` dict."""

    if overlap is None:
        return None
    if isinstance(overlap, Mapping):
        for key in ("mean_iou", "overlap", "warp_overlap"):
            if key in overlap:
                return _overlap_value(overlap[key])
        raise ValueError("overlap mapping has no mean_iou/overlap/warp_overlap key")
    return _finite("overlap", overlap)


def _view_count(views: Any) -> int:
    """Accept a view count or a collection of views."""

    if isinstance(views, bool):
        raise TypeError("views must be a count or a collection of views, not a bool")
    if isinstance(views, (int, np.integer)):
        count = int(views)
        if count < 0:
            raise ValueError(f"views must be non-negative, got {views!r}")
        return count
    if isinstance(views, Mapping):
        return len(views)
    if isinstance(views, Sequence) and not isinstance(views, (str, bytes)):
        return len(views)
    raise TypeError("views must be a count or a collection of views")


def plane_sigma(
    overlap: Any,
    views: Any,
    plane_z: float,
    object_z: float | None = None,
) -> float:
    """Heuristic sigma (metres) of a table-plane measurement from its warp overlap.

    The plane candidate in ``measure`` is only as good as the masks' agreement with the
    plane.  The mapping is deliberately simple and monotonic:

    * ``base`` falls linearly from :data:`SIGMA_NO_WARP_M` (30 mm) at overlap 0 to
      :data:`SIGMA_ON_PLANE_M` (3 mm) at overlap 1; no measurable overlap (None) counts as 0.
    * ``object_z`` above ``plane_z`` adds :data:`LIFT_GAIN` metres of sigma per metre of
      lift: the warp assumes the object is on the plane, and a lifted object is not.  A
      point below the plane adds nothing.  Pass the object's representative height (centre
      or contact); a resting object's centre is above the plane by half its height, so a tall
      object is deliberately treated as less plane-consistent.
    * too few views floor the result: one view cannot check a footprint against another
      (:data:`SIGMA_ONE_VIEW_M`), none cannot check anything (:data:`SIGMA_NO_WARP_M`).
    * the result is capped at :data:`SIGMA_CAP_M`.

    ``overlap`` may be a :func:`plane_overlap` dict (its ``mean_iou`` is used) or a float;
    ``views`` may be a view count or the views themselves.  All branches are monotonic:
    more overlap and more views never raise sigma, a higher object never lowers it.
    """

    z = _finite("plane_z", plane_z)
    value = _overlap_value(overlap)
    count = _view_count(views)
    lift = 0.0
    if object_z is not None:
        lift = max(0.0, _finite("object_z", object_z) - z)
    if value is None:
        base = SIGMA_NO_WARP_M
    else:
        overlap_fraction = min(1.0, max(0.0, value))
        base = SIGMA_NO_WARP_M + (SIGMA_ON_PLANE_M - SIGMA_NO_WARP_M) * overlap_fraction
    if count == 0:
        floor = SIGMA_NO_WARP_M
    elif count == 1:
        floor = SIGMA_ONE_VIEW_M
    else:
        floor = 0.0
    return float(min(SIGMA_CAP_M, max(base + LIFT_GAIN * lift, floor)))


def assess_plane(
    views: Any,
    masks: Any,
    plane_z: float,
    object_center: Any | None = None,
    *,
    step_m: float = 0.01,
    max_points: int = 4000,
) -> dict[str, Any]:
    """Plane-warp agreement, its sigma, and the diagnostics ``measure`` records.

    ``object_center`` (x, y, z) is the measured object centre; only its height enters the
    sigma, as described in :func:`plane_sigma`.  The returned dict is ready for the plane
    ``Candidate``'s quality field:

    ``warp_overlap``
        Mean pairwise plane IoU (:func:`plane_overlap`), or None when no pair was scored.
    ``sigma_m``
        :func:`plane_sigma` of that overlap with the support count and the lift.
    ``quality``
        JSON-ready diagnostics: view/support/pair counts, min/mean IoU, plane height,
        lift, sampling parameters and the sigma source.
    """

    z = _finite("plane_z", plane_z)
    overlap = plane_overlap(views, masks, z, step_m=step_m, max_points=max_points)
    lift: float | None = None
    object_z: float | None = None
    if object_center is not None:
        center = np.asarray(object_center, dtype=np.float64).reshape(-1)
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            raise ValueError("object_center must be three finite numbers")
        object_z = float(center[2])
        lift = max(0.0, object_z - z)
    sigma = plane_sigma(overlap, overlap["support"], z, object_z=object_z)
    mean = overlap["mean_iou"]
    quality = {
        "views": overlap["n_views"],
        "support": overlap["support"],
        "pairs": overlap["pairs"],
        "mean_iou": None if mean is None else round(float(mean), 4),
        "min_iou": None if overlap["min_iou"] is None else round(float(overlap["min_iou"]), 4),
        "plane_z": round(z, 6),
        "object_lift_m": None if lift is None else round(float(lift), 6),
        "step_m": overlap["step_m"],
        "max_points": overlap["max_points"],
        "sigma_source": "plane_warp",
        "note": (
            "planar-footprint agreement of the masks; falls for tall or lifted objects "
            "and when fewer than two masks meet the plane"
        ),
    }
    return {"warp_overlap": mean, "sigma_m": sigma, "quality": quality}
