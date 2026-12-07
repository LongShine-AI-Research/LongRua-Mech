# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""How well a visual hull is pinned down: its surface cloud, its mask overlap, its sigma.

``measure`` (:mod:`.sight`) returns the world point each pixel of an object's mask
shows on the solid the measurement describes.  That cloud is a *surface*: it says nothing
directly about how far the measurement could be off.  This module turns it, together with the
same object's masks in the other cameras, into the three signals ``measure`` needs:

*   :func:`vh_cloud` — the cloud's extent and volume.  A compact, well-sampled solid fills its
    convex hull; a thin sheet or a scattered set does not, and the ratio of the voxel support
    to the hull (:func:`vh_cloud`'s ``volume_inflation``) grows.
*   :func:`project_iou` — project the cloud into a camera and compare its occupancy with that
    camera's SAM3 mask.  The camera the cloud was measured from reproduces its own mask almost
    exactly; another camera that sees the same object from elsewhere should too, unless the
    measurement is a guess.  A low overlap is direct evidence against the reading.
*   :func:`cross_view_iou` — the per-camera overlaps, their pairwise agreement, and the mean.
*   :func:`vh_sigma` — one length in metres from the number of views, the overlap, the surface
    inflation and whether the height was guessed.  It is a documented heuristic, not a
    calibrated covariance: it strictly falls with more views and with a better overlap, and
    rises with inflation and with a guessed height.

:func:`assess` runs all of it and returns one dictionary for ``measure``/``locate``.

Nothing here loads a simulator, SAM3 or an image: a *view* is anything with ``pos``,
``rays(rows, cols)`` and ``project(xyz)`` (see ``longmech.protocol.robodojo.sight.View``).
Masks are boolean arrays shaped like that camera's image (``H x W``), and every length is in
metres in the world frame the points are in.

Limits, stated once
-------------------
The convex hull of a surface cloud is an *upper* bound on the solid's own volume, and the
voxel support is a *lower* bound (it only fills cells the cloud touches); the two are compared
on the same voxel scale so the ratio is about 1 for a compact solid and rises for thin,
hollow or scattered surfaces.  It is a shape/occlusion signal, not a metric volume error.
Cross-view overlap also ignores occlusion and ordering: all points are splatted, so a hidden
back face lands on the same pixels as the front one, which is exactly what a silhouette
comparison wants.  Finally the sigma is a heuristic whose constants are chosen as
baseline visual-hull uncertainty anchors (one view ~12 mm, no view 30 mm) pending
dev-set calibration before it is treated as a covariance.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

#: Fewer points than this cannot bound a volume at all (four are a tetrahedron).
MIN_CLOUD_POINTS = 4
#: Fewer projected points than this make an IoU noise (a handful of pixels).
MIN_IOU_POINTS = 8
#: Default cell of the coarse grid both the projected points and the mask are binned to.
DEFAULT_STRIDE = 3
#: The convex hull is computed from at most this many points (see :func:`_thin_hull_points`).
DEFAULT_HULL_POINTS = 512
#: The voxel grid is this share of the cloud's longest side ...
VOXEL_EXTENT_SHARE = 0.12
#: ... but never finer or coarser than these (metres).  The lower bound keeps a small object
#: from being read as a cloud of one-pixel cells; the upper bound keeps a large one from being
#: read as a single cell.
VOXEL_MIN_M = 0.004
VOXEL_MAX_M = 0.05
#: ``vh_sigma``: metres for no views (base anchor), divided by ``1 + decay * views``.
SIGMA_BASE_M = 0.022
SIGMA_VIEW_DECAY = 0.8
#: ``vh_sigma``: a perfect overlap multiplies sigma by ``IOU_FLOOR``; every missing unit of
#: overlap adds ``IOU_GAIN``.
SIGMA_IOU_FLOOR = 0.55
SIGMA_IOU_GAIN = 1.8
#: ``vh_sigma``: each unit of ``volume_inflation`` above 1 adds this share, up to the cap.
SIGMA_INFLATION_GAIN = 0.22
SIGMA_INFLATION_CAP = 5.0
#: ``vh_sigma``: a guessed height multiplies sigma by this.
SIGMA_GUESS_FACTOR = 1.5
#: ``vh_sigma`` floors/ceilings (metres): the old no-view anchor and the tightest reading.
SIGMA_NO_VIEW_M = 0.030
SIGMA_ONE_VIEW_M = 0.010
SIGMA_MIN_M = 0.002
SIGMA_MAX_M = 0.060


# ---------------------------------------------------------------------------
# points and hulls
# ---------------------------------------------------------------------------


def _as_points(points: Any) -> np.ndarray:
    """The cloud as an (N, 3) float array, non-finite rows dropped (they bound nothing)."""

    arr = np.asarray(points, dtype=np.float64)
    if arr.size == 0:
        return arr.reshape(0, 3)
    if arr.ndim == 1:
        if arr.size % 3:
            raise ValueError("points must be an (N, 3) array")
        arr = arr.reshape(-1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("points must be an (N, 3) array")
    return arr[np.all(np.isfinite(arr), axis=1)]


def _convex_hull_2d(xy: np.ndarray) -> np.ndarray:
    """Vertices of the 2D convex hull (monotone chain), CCW, no repeated end point."""

    unique = np.unique(np.asarray(xy, dtype=np.float64), axis=0)
    if len(unique) < 3:
        return np.zeros((0, 2))
    order = np.lexsort((unique[:, 1], unique[:, 0]))
    pts = unique[order]

    def half(seq: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for p in seq:
            while len(out) >= 2:
                a, b = out[-2], out[-1]
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) <= 0.0:
                    out.pop()
                else:
                    break
            out.append(p)
        return out

    lower = half(pts)
    upper = half(pts[::-1])
    hull = np.asarray(lower[:-1] + upper[:-1])
    return hull if len(hull) >= 3 else np.zeros((0, 2))


def _footprint_area(xy: np.ndarray) -> float:
    """Area of the 2D convex hull of ``xy`` (m^2)."""

    hull = _convex_hull_2d(xy)
    if len(hull) < 3:
        return 0.0
    x, y = hull[:, 0], hull[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _initial_tetrahedron(pts: np.ndarray, tol: float) -> list[int] | None:
    """Four non-coplanar points, each a fresh extreme of the cloud (None if degenerate)."""

    p0 = int(np.argmin(pts[:, 0]))
    d01 = np.linalg.norm(pts - pts[p0], axis=1)
    p1 = int(np.argmax(d01))
    if d01[p1] <= tol:
        return None
    along = pts[p1] - pts[p0]
    rel = pts - pts[p0]
    cross = np.cross(rel, along)
    far = np.einsum("ij,ij->i", cross, cross)
    p2 = int(np.argmax(far))
    if np.sqrt(far[p2]) <= tol * float(np.linalg.norm(along)):
        return None
    normal = np.cross(pts[p1] - pts[p0], pts[p2] - pts[p0])
    norm = float(np.linalg.norm(normal))
    if norm <= 0.0:
        return None
    normal = normal / norm
    off = np.abs((pts - pts[p0]) @ normal)
    p3 = int(np.argmax(off))
    if off[p3] <= tol:
        return None
    return [p0, p1, p2, p3]


def _quickhull(pts: np.ndarray, tol: float) -> tuple[float, np.ndarray, str, int]:
    """Volume and volume centroid of the convex hull of ``pts`` (incremental, numpy only).

    Faces are kept outward-oriented and the hull is grown one point at a time; a point that
    is not strictly outside the current hull is inside the final one too (the hull only
    grows), so it can never become a vertex.  Returns ``(volume, centroid, method, faces)``
    where ``method`` is ``"quickhull"`` when the final mesh is closed (every edge shared by
    exactly two faces) and ``"unclosed"`` otherwise; the caller then falls back to a bound.
    """

    tet = _initial_tetrahedron(pts, tol)
    if tet is None:
        return 0.0, pts.mean(axis=0), "degenerate", 0
    i0, i1, i2, i3 = tet
    raw = np.asarray([(i0, i1, i2), (i0, i1, i3), (i0, i2, i3), (i1, i2, i3)], dtype=np.int64)
    centre = pts[tet].mean(axis=0)
    tri = pts[raw]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", normals, centre - tri[:, 0]) > 0.0
    raw[flip] = raw[flip][:, [0, 2, 1]]
    faces = raw
    stride = len(pts) + 1
    for index in range(len(pts)):
        if index in tet:
            continue
        p = pts[index]
        tri = pts[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        good = lengths > 0.0
        signed = np.einsum("ij,ij->i", normals, p - tri[:, 0])
        visible = good & (signed > tol * np.where(good, lengths, 1.0))
        if not visible.any():
            continue
        # the horizon is every directed edge of the visible cap whose reverse is not in it
        edges = np.concatenate(
            [
                faces[visible][:, [0, 1]],
                faces[visible][:, [1, 2]],
                faces[visible][:, [2, 0]],
            ]
        )
        keys = edges[:, 0] * stride + edges[:, 1]
        reverse = edges[:, 1] * stride + edges[:, 0]
        reverse_set = set(int(v) for v in reverse)
        horizon = edges[[int(k) not in reverse_set for k in keys]]
        new = np.column_stack(
            (horizon[:, 0], horizon[:, 1], np.full(len(horizon), index, dtype=np.int64))
        )
        faces = np.vstack((faces[~visible], new))
    tri = pts[faces]
    tet_volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    total = float(tet_volume.sum())
    if abs(total) <= 0.0:
        return 0.0, pts.mean(axis=0), "degenerate", len(faces)
    centroid = np.einsum("i,ij->j", tet_volume, tri.sum(axis=1) / 4.0) / total
    edges = np.sort(
        np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
        axis=1,
    )
    _, counts = np.unique(edges, axis=0, return_counts=True)
    closed = bool(len(counts) and np.all(counts == 2))
    return abs(total), centroid, ("quickhull" if closed else "unclosed"), len(faces)


def _thin_hull_points(pts: np.ndarray, limit: int) -> np.ndarray:
    """At most ``limit`` points that still support the cloud's convex hull.

    The extreme point in 26 directions is taken first (it keeps a box's corners and a
    cylinder's rims), then farthest-point sampling fills up.  Farthest-point sampling keeps
    the selected points spread over the surface, so the hull of the selection is a small
    underestimate of the full hull — a couple of percent for a ball — rather than the much
    larger underestimate a stride or a random subset would give.
    """

    if len(pts) <= limit:
        return pts
    directions = np.asarray(
        [
            (x, y, z)
            for x in (-1.0, 0.0, 1.0)
            for y in (-1.0, 0.0, 1.0)
            for z in (-1.0, 0.0, 1.0)
            if (x, y, z) != (0.0, 0.0, 0.0)
        ]
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    chosen: list[int] = []
    for direction in directions:
        index = int(np.argmax(pts @ direction))
        if index not in chosen:
            chosen.append(index)
        if len(chosen) >= limit:
            break
    nearest = np.full(len(pts), np.inf)
    for index in chosen:
        nearest = np.minimum(nearest, np.linalg.norm(pts - pts[index], axis=1))
    while len(chosen) < limit:
        index = int(np.argmax(nearest))
        if nearest[index] <= 0.0:
            break
        chosen.append(index)
        nearest = np.minimum(nearest, np.linalg.norm(pts - pts[index], axis=1))
    return pts[chosen]


def _voxel_support(pts: np.ndarray, lo: np.ndarray, voxel: float) -> int:
    """How many cells of a ``voxel`` grid (anchored at ``lo``) hold at least one point."""

    cells = np.floor((pts - lo) / voxel).astype(np.int64)
    return int(len(np.unique(cells, axis=0)))


def vh_cloud(
    points: Any,
    *,
    voxel_m: float | None = None,
    max_hull_points: int = DEFAULT_HULL_POINTS,
) -> dict[str, Any]:
    """Extent, volume and inflation of a visual-hull surface cloud.

    ``points`` is the (N, 3) cloud ``measure`` returns (or any world points).  Returns:

    ``points``
        the cleaned cloud (non-finite rows dropped), (N, 3) float64;
    ``bbox``
        ``{"lo": [x, y, z], "hi": [...], "size_m": [...]}`` or ``None`` for an empty cloud;
    ``centroid``
        the centre of the convex hull when the hull is sound, otherwise the mean of the
        points (``None`` for an empty cloud); ``point_centroid`` is always the mean;
    ``convex_hull_volume_m3``
        volume of the convex hull of the (thinned) cloud, m^3;
    ``voxel_volume_m3``
        number of occupied cells times the cell volume at ``voxel_m``; the cell defaults to
        :data:`VOXEL_EXTENT_SHARE` of the cloud's longest side, clamped to
        [:data:`VOXEL_MIN_M`, :data:`VOXEL_MAX_M`], so the grid is comparable across objects
        (a thin or scattered surface has many cells for its hull, a compact solid ~1 layer);
    ``volume_inflation``
        ``voxel_volume_m3 / max(convex_hull_volume_m3, voxel_m**3)``, floored at 1.0.  One
        means the voxel support fits inside the hull; larger means the surface is thin,
        hollow or scattered, or the cloud is too sparse to bound a solid — the visual hull is
        then *inflated* relative to what the points support.  It is 1.0 when there are too
        few points for a hull at all;
    ``hull_method``/``hull_points``/``voxel_count``/``n_points``/``enough``
        provenance and whether there were enough points for a volume at all.

    Four non-coplanar points are the minimum for a hull; a coplanar cloud is reported with
    ``convex_hull_volume_m3 = 0`` and ``hull_method = "degenerate"``.  A hull whose mesh does
    not close (numerical trouble) falls back to the prism over the 2D footprint, an upper
    bound, and says so in ``hull_method = "prism_bound"``.
    """

    pts = _as_points(points)
    out: dict[str, Any] = {
        "points": pts,
        "n_points": int(len(pts)),
        "enough": False,
        "bbox": None,
        "bbox_volume_m3": 0.0,
        "footprint_area_m2": 0.0,
        "convex_hull_volume_m3": 0.0,
        "convex_hull_centroid": None,
        "voxel_volume_m3": 0.0,
        "voxel_m": 0.0,
        "voxel_count": 0,
        "volume_inflation": 1.0,
        "centroid": None,
        "point_centroid": None,
        "hull_method": "insufficient",
        "hull_points": 0,
    }
    if len(pts) == 0:
        return out
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    extent = hi - lo
    longest = float(extent.max())
    out["bbox"] = {
        "lo": [round(float(v), 6) for v in lo],
        "hi": [round(float(v), 6) for v in hi],
        "size_m": [round(float(v), 6) for v in extent],
    }
    out["bbox_volume_m3"] = float(np.prod(extent))
    out["footprint_area_m2"] = _footprint_area(pts[:, :2])
    out["point_centroid"] = [round(float(v), 6) for v in pts.mean(axis=0)]
    out["centroid"] = list(out["point_centroid"])
    if voxel_m is None:
        voxel = float(np.clip(VOXEL_EXTENT_SHARE * longest, VOXEL_MIN_M, VOXEL_MAX_M))
    else:
        voxel = max(float(voxel_m), 1e-6)
    out["voxel_m"] = voxel
    out["voxel_count"] = _voxel_support(pts, lo, voxel)
    out["voxel_volume_m3"] = float(out["voxel_count"]) * voxel**3
    if len(pts) < MIN_CLOUD_POINTS or longest <= 0.0:
        # no hull to compare against: report no inflation rather than a meaningless ratio
        out["volume_inflation"] = 1.0
        return out
    out["enough"] = True
    thinned = _thin_hull_points(pts, max(int(max_hull_points), MIN_CLOUD_POINTS))
    out["hull_points"] = int(len(thinned))
    diag = max(float(np.linalg.norm(extent)), 1e-12)
    volume, centroid, method, _faces = _quickhull(thinned, tol=1e-9 * diag)
    if method == "unclosed":
        # the mesh is not a closed surface, so its signed volume means nothing: use the
        # prism over the footprint, which contains the hull, and flag the bound
        volume = float(out["footprint_area_m2"] * extent[2])
        centroid = pts.mean(axis=0)
        method = "prism_bound"
    out["convex_hull_volume_m3"] = float(volume)
    out["hull_method"] = method
    if method == "quickhull":
        out["convex_hull_centroid"] = [round(float(v), 6) for v in centroid]
        out["centroid"] = list(out["convex_hull_centroid"])
    floor = max(voxel**3, 1e-18)
    out["volume_inflation"] = max(1.0, float(out["voxel_volume_m3"] / max(volume, floor)))
    return out


# ---------------------------------------------------------------------------
# mask overlap
# ---------------------------------------------------------------------------


def _as_view(view: Any) -> Any:
    """Accept a ``Sight`` as well as a ``View`` (the former wraps the latter)."""

    if not hasattr(view, "project") and hasattr(view, "view"):
        return view.view
    return view


def _iou_detail(
    view: Any,
    points: Any,
    mask: Any,
    *,
    stride: int = DEFAULT_STRIDE,
    min_points: int = MIN_IOU_POINTS,
) -> tuple[float | None, int]:
    """(IoU, points projected in-frame) of the cloud against one mask.

    The mask and the projected points are both binned to an ``stride`` x ``stride`` coarse
    grid and compared there: a dense cloud puts a point in every cell the object covers, and
    the coarse grid absorbs the sub-pixel jitter of the projection (and the gaps a point
    cloud has at pixel scale).  Points behind the camera (depth <= 0) or outside the image
    are dropped; their absence lowers the overlap, it does not count as agreement.
    """

    grid = max(int(stride), 1)
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D boolean array")
    height, width = mask.shape
    pts = _as_points(points)
    if len(pts) == 0 or not mask.any():
        return None, 0
    view = _as_view(view)
    projected = view.project(pts)
    if not isinstance(projected, (tuple, list)) or len(projected) < 2:
        raise TypeError("view.project(points) must return (rows, cols[, depth])")
    rows = np.asarray(projected[0], dtype=np.float64).reshape(-1)
    cols = np.asarray(projected[1], dtype=np.float64).reshape(-1)
    depth = (
        np.asarray(projected[2], dtype=np.float64).reshape(-1)
        if len(projected) >= 3
        else np.full(len(rows), 1.0)
    )
    count = min(len(rows), len(cols), len(depth))
    rows, cols, depth = rows[:count], cols[:count], depth[:count]
    valid = np.isfinite(rows) & np.isfinite(cols) & np.isfinite(depth) & (depth > 1e-6)
    rows, cols = rows[valid], cols[valid]
    if len(rows) < min_points:
        return None, int(len(rows))
    pixel_rows = np.rint(rows).astype(np.int64)
    pixel_cols = np.rint(cols).astype(np.int64)
    inside = (pixel_rows >= 0) & (pixel_rows < height) & (pixel_cols >= 0) & (pixel_cols < width)
    pixel_rows, pixel_cols = pixel_rows[inside], pixel_cols[inside]
    if len(pixel_rows) < min_points:
        return None, int(len(pixel_rows))
    grid_h = (height + grid - 1) // grid
    grid_w = (width + grid - 1) // grid
    seen = np.zeros((grid_h, grid_w), dtype=bool)
    seen[pixel_rows // grid, pixel_cols // grid] = True
    covered = np.zeros((grid_h, grid_w), dtype=bool)
    mask_rows, mask_cols = np.nonzero(mask)
    covered[mask_rows // grid, mask_cols // grid] = True
    union = int(np.count_nonzero(seen | covered))
    if union == 0:
        return None, int(len(pixel_rows))
    intersection = int(np.count_nonzero(seen & covered))
    return float(intersection / union), int(len(pixel_rows))


def project_iou(
    view: Any,
    points: Any,
    mask: Any,
    *,
    stride: int = DEFAULT_STRIDE,
    min_points: int = MIN_IOU_POINTS,
) -> float | None:
    """IoU between the projected cloud and one camera's mask, or None when it cannot say.

    ``points`` are projected with ``view.project`` (world metres); every point in front of the
    camera and inside the image marks its ``stride``-sized cell, the mask marks its own, and
    IoU is ``intersection / union`` on that grid.  ``None`` is returned when fewer than
    ``min_points`` points project in front of the camera and inside the image, when the mask
    is empty, or when the union is empty: those are "not measurable", not "zero overlap".
    """

    iou, _used = _iou_detail(view, points, mask, stride=stride, min_points=min_points)
    return iou


def cross_view_iou(
    points: Any,
    views: Sequence[Any],
    masks: Sequence[Any],
    *,
    stride: int = DEFAULT_STRIDE,
    min_points: int = MIN_IOU_POINTS,
) -> dict[str, Any]:
    """Overlap of one cloud with every camera's mask, and the view-to-view summary.

    ``masks[i]`` is the mask of ``views[i]`` (``None`` to leave that camera out).  Returns:

    ``per_view``
        one row per camera: ``{"view": i, "iou": float|None, "points": int}``;
    ``pairwise``
        one row per camera pair whose two overlaps are both measurable:
        ``{"i": i, "j": j, "iou": min(iou_i, iou_j), "mean": ...}`` — the pair has to be
        explained by the one cloud in both views, so the weaker view is what the pair is
        worth;
    ``mean_iou``
        mean of the measurable per-view overlaps (None when none);
    ``cross_iou``
        mean of the measurable overlaps with the best one left out (None with fewer than two
        measurable views).  The camera the cloud was measured from reproduces its own mask
        almost exactly, so including it would flatter the number; this is the cross-view
        value :func:`assess` reports as ``mask_iou``;
    ``min_iou``/``max_iou``/``valid_views``/``views``
        the rest of the summary.

    ``views`` and ``masks`` must have the same length.
    """

    views = list(views)
    masks = list(masks)
    if len(views) != len(masks):
        raise ValueError("views and masks must have the same length")
    rows: list[dict[str, Any]] = []
    for index, (view, mask) in enumerate(zip(views, masks, strict=True)):
        if mask is None:
            rows.append({"view": index, "iou": None, "points": 0})
            continue
        iou, used = _iou_detail(view, points, mask, stride=stride, min_points=min_points)
        rows.append(
            {
                "view": index,
                "iou": None if iou is None else round(float(iou), 6),
                "points": int(used),
            }
        )
    measurable = [row["iou"] for row in rows if row["iou"] is not None]
    pairs: list[dict[str, Any]] = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            first, second = rows[i]["iou"], rows[j]["iou"]
            if first is None or second is None:
                pairs.append({"i": i, "j": j, "iou": None, "mean": None})
                continue
            pairs.append(
                {
                    "i": i,
                    "j": j,
                    "iou": round(float(min(first, second)), 6),
                    "mean": round(float((first + second) / 2.0), 6),
                }
            )
    pair_values = [pair["iou"] for pair in pairs if pair["iou"] is not None]
    return {
        "per_view": rows,
        "pairwise": pairs,
        "mean_iou": (None if not measurable else round(float(np.mean(measurable)), 6)),
        "cross_iou": (
            None if len(measurable) < 2 else round(float(np.mean(sorted(measurable)[:-1])), 6)
        ),
        "pairwise_mean_iou": (None if not pair_values else round(float(np.mean(pair_values)), 6)),
        "min_iou": None if not measurable else round(float(min(measurable)), 6),
        "max_iou": None if not measurable else round(float(max(measurable)), 6),
        "valid_views": len(measurable),
        "views": len(rows),
    }


# ---------------------------------------------------------------------------
# sigma
# ---------------------------------------------------------------------------


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _view_count(views: Any) -> int:
    """How many views were given: an int, or anything with a length (a list of views)."""

    if views is None:
        return 0
    if hasattr(views, "__len__") and not isinstance(views, (str, bytes)):
        try:
            return max(len(views), 0)
        except TypeError:  # a 0-d array has __len__ but nothing to count
            pass
    try:
        return max(int(views), 0)
    except (TypeError, ValueError):
        return 0


def _sigma_parts(
    views: Any,
    mask_iou: float | None,
    volume_inflation: float | None,
    height_guess: bool,
) -> dict[str, Any]:
    """The factors :func:`vh_sigma` multiplies, before the floors/clip are applied."""

    count = _view_count(views)
    base = SIGMA_BASE_M / (1.0 + SIGMA_VIEW_DECAY * count)
    overlap = _finite_or_none(mask_iou)
    if overlap is None:
        # no cross-check was possible: neither rewarded nor punished (the view count says
        # how many cameras saw the object; this only says whether they agreed)
        iou_factor = 1.0
    else:
        overlap = min(max(overlap, 0.0), 1.0)
        iou_factor = SIGMA_IOU_FLOOR + SIGMA_IOU_GAIN * (1.0 - overlap)
    inflation = _finite_or_none(volume_inflation)
    if inflation is None:
        inflation_factor = 1.0
    else:
        excess = min(max(inflation - 1.0, 0.0), SIGMA_INFLATION_CAP)
        inflation_factor = 1.0 + SIGMA_INFLATION_GAIN * excess
    guess_factor = SIGMA_GUESS_FACTOR if height_guess else 1.0
    sigma = base * iou_factor * inflation_factor * guess_factor
    if count <= 0:
        sigma = max(sigma, SIGMA_NO_VIEW_M)
    elif count == 1:
        sigma = max(sigma, SIGMA_ONE_VIEW_M * guess_factor)
    sigma = min(max(sigma, SIGMA_MIN_M), SIGMA_MAX_M)
    return {
        "base_m": float(base),
        "iou_factor": float(iou_factor),
        "inflation_factor": float(inflation_factor),
        "height_factor": float(guess_factor),
        "sigma_m": float(sigma),
    }


def vh_sigma(
    views: int | Sequence[Any],
    mask_iou: float | None,
    volume_inflation: float | None,
    height_guess: bool = False,
) -> float:
    """A metres-scale sigma for a visual-hull measurement, from its own quality signals.

    The heuristic, stated once (all constants at the top of the module):

    *   ``base = 0.022 / (1 + 0.8 * views)`` — no view 22 mm, one 12 mm, two 8.5 mm, four
        5.4 mm; then floored at 30 mm for no views and 10 mm for one view, because one mask
        cannot cross-check a height whatever its overlap says.
    *   each unit of missing overlap multiplies by up to 1.8 (a perfect overlap multiplies
        by 0.55); an unmeasurable overlap is ``None`` and leaves the factor at 1 — not
        measurable is not the same as zero agreement.
    *   each unit of ``volume_inflation`` above 1 multiplies by 1.22, up to 5 units.
    *   a guessed height multiplies by 1.5.
    *   the result is clipped to [2 mm, 60 mm].

    Monotone as documented: at fixed inflation and height, more views and a higher overlap
    never increase sigma; at fixed views and overlap, a higher inflation and a guessed height
    never decrease it.  It is a heuristic, not a calibrated covariance — the constants are
    anchored on the base placeholders (one view 12 mm, no view 30 mm) and should be fitted on
    dev measurements before being read as a probability.
    """

    return _sigma_parts(views, mask_iou, volume_inflation, height_guess)["sigma_m"]


# ---------------------------------------------------------------------------
# one call for measure
# ---------------------------------------------------------------------------


def assess(
    points: Any,
    views: Sequence[Any],
    masks: Sequence[Any],
    *,
    height_guess: bool = False,
    stride: int = DEFAULT_STRIDE,
    voxel_m: float | None = None,
    max_hull_points: int = DEFAULT_HULL_POINTS,
) -> dict[str, Any]:
    """Everything the cloud, the masks and the view count say about one measurement.

    Returns ``sigma_m`` (metres, None when there are too few points to measure anything),
    ``mask_iou`` (the cross-view overlap, None with fewer than two measurable views),
    ``volume_inflation``, ``views`` (cameras given) and ``quality``, the diagnostic bundle
    ``measure`` can put in ``Candidate.quality``: point count, hull method and volumes,
    per-view overlaps, the sigma factors, and a ``reason`` when the cloud was insufficient.
    ``vh_cloud``/``cross_view_iou``/``vh_sigma`` can be called separately for the same
    numbers.

    ``views``/``masks`` are the object's other sightings: pass the camera the points were
    measured from too if it is available — its overlap is the self-consistency check and is
    left out of ``mask_iou`` (:func:`cross_view_iou`'s ``cross_iou``) — or only the others,
    which is the stricter reading.
    """

    pts = _as_points(points)
    cloud = vh_cloud(pts, voxel_m=voxel_m, max_hull_points=max_hull_points)
    views = list(views)
    masks = list(masks)
    cross = cross_view_iou(pts, views, masks, stride=stride)
    view_count = int(cross["views"])
    # cross_iou already leaves the best view out and needs two measurable views; a single
    # view reproduces its own mask, which is not a cross-check
    mask_iou = cross["cross_iou"]
    inflation: float | None = float(cloud["volume_inflation"])
    parts = _sigma_parts(view_count, mask_iou, inflation, height_guess)
    sigma_m = parts["sigma_m"] if cloud["enough"] else None
    quality: dict[str, Any] = {
        "points": int(cloud["n_points"]),
        "enough": bool(cloud["enough"]),
        "hull_method": cloud["hull_method"],
        "hull_points": int(cloud["hull_points"]),
        "views": view_count,
        "valid_views": int(cross["valid_views"]),
        "height_guess": bool(height_guess),
        "mask_iou": None if mask_iou is None else round(float(mask_iou), 6),
        "mean_iou": cross["mean_iou"],
        "min_iou": cross["min_iou"],
        "per_view_iou": [row["iou"] for row in cross["per_view"]],
        "pairwise_iou": [
            {"i": pair["i"], "j": pair["j"], "iou": pair["iou"]} for pair in cross["pairwise"]
        ],
        "volume_inflation": round(float(inflation), 6),
        "volumes": {
            "bbox_m3": round(float(cloud["bbox_volume_m3"]), 9),
            "convex_hull_m3": round(float(cloud["convex_hull_volume_m3"]), 9),
            "voxel_m3": round(float(cloud["voxel_volume_m3"]), 9),
            "voxel_m": round(float(cloud["voxel_m"]), 6),
            "voxel_cells": int(cloud["voxel_count"]),
            "footprint_m2": round(float(cloud["footprint_area_m2"]), 9),
        },
        "sigma_parts": {
            "base_m": round(float(parts["base_m"]), 6),
            "iou_factor": round(float(parts["iou_factor"]), 4),
            "inflation_factor": round(float(parts["inflation_factor"]), 4),
            "height_factor": round(float(parts["height_factor"]), 4),
        },
        "reason": (
            "" if cloud["enough"] else "fewer than four distinct points: no volume to bound"
        ),
        "sigma_source": "vh_views_iou_inflation",
    }
    return {
        "sigma_m": None if sigma_m is None else round(float(sigma_m), 6),
        "mask_iou": None if mask_iou is None else round(float(mask_iou), 6),
        "volume_inflation": round(float(inflation), 6),
        "views": view_count,
        "quality": quality,
    }


__all__ = [
    "DEFAULT_HULL_POINTS",
    "DEFAULT_STRIDE",
    "MIN_CLOUD_POINTS",
    "MIN_IOU_POINTS",
    "assess",
    "cross_view_iou",
    "project_iou",
    "vh_cloud",
    "vh_sigma",
]
