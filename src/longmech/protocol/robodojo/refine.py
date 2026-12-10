# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Generic multi-view hand-eye local feature triangulation refiner.

Read-only refinement callback for contact ``insert`` and ``press`` contracts. Uses
only whitelisted hand-eye cameras (``cam_left_wrist``, ``cam_right_wrist``,
``cam_head``), known camera intrinsics/extrinsics, robot self-occlusion masking,
and local multi-view gradient/corner correspondence with tangent-plane ZNCC
verification. Contains no task-specific or object-specific logic.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ...mechanisms.contact import RefinementResult
from ...mechanisms.contact import geometry as contact_geo
from ..types import CAMERAS
from . import kinematics as kin
from . import measure, sight, tools

#: Whitelisted cameras inspected for local refinement (close-up wrists prioritized).
REFINEMENT_CAMERAS: tuple[str, ...] = ("cam_left_wrist", "cam_right_wrist", "cam_head")
assert set(REFINEMENT_CAMERAS) == set(CAMERAS)

#: Minimum distinct views required for triangulation.
MIN_VIEWS = 2
#: Valid camera depth range along the optical axis (metres).
MIN_DEPTH_M = 0.04
MAX_DEPTH_M = 2.0
#: Local physical 3D ROI radius bounds around the coarse target (metres),
#: aligned with ContactServo's 25 mm coarse observation envelope.
MIN_ROI_M = 0.025
MAX_ROI_M = 0.032
#: Local image ROI half-size bounds (pixels).
MIN_ROI_PX = 12
MAX_ROI_PX = 72
#: Tangent-plane ZNCC grid half-width (grid is (2*PATCH_HALF_GRID + 1)^2 = 11x11).
PATCH_HALF_GRID = 5
#: Minimum fraction of unoccluded ROI pixels required to trust a view.
MIN_VISIBLE_FRACTION = 0.35
#: Minimum normalized luminance gradient magnitude inside the ROI.
MIN_GRADIENT_CONTRAST = 0.03
#: Minimum pairwise ray intersection angle (degrees); rejects collinear views.
MIN_RAY_ANGLE_DEG = 5.0
#: Maximum RMS ray-to-point triangulation residual (metres).
MAX_TRIANGULATION_RMS_M = 0.003
#: Maximum multi-view reprojection residual (pixels).
MAX_REPROJ_ERR_PX = 2.5
#: Minimum cross-view tangent-plane ZNCC score.
MIN_ZNCC_SCORE = 0.50
#: Maximum salient 2D keypoints extracted per view.
MAX_KEYPOINTS_PER_VIEW = 12
#: Non-maximum suppression radius for corner peaks (pixels).
NMS_RADIUS_PX = 3
#: Minimum normalized luminance std-dev for a non-flat tangent patch.
MIN_PATCH_STD = 0.015
#: Proximity within which a target matches a live arm grasp point (hand-held tool/object root).
TCP_OCCLUSION_PROXIMITY_M = 0.045
#: Axial probe offsets along motion direction when the coarse root is gripper-occluded.
AXIAL_PROBE_OFFSETS_M: tuple[float, ...] = (0.035, 0.065, 0.095, 0.125, 0.155)


@dataclass(frozen=True)
class _ViewFrame:
    name: str
    view: sight.View
    luma: np.ndarray
    robot_mask: np.ndarray
    scale_px_per_m: float
    proj_rc: tuple[float, float]
    proj_depth: float


@dataclass(frozen=True)
class _Feature2D:
    row: float
    col: float
    strength: float
    kind: str


def _decode_rgb(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    if isinstance(raw, np.ndarray) and raw.ndim == 3 and raw.shape[2] == 3:
        arr = raw
    else:
        from .native import decode_image

        try:
            arr = decode_image(raw)
        except Exception:
            return None
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 16 or arr.shape[1] < 16:
        return None
    return np.asarray(arr, dtype=np.float64) / 255.0


def _build_view(
    name: str, cam: Mapping[str, Any], state: Mapping[str, Any], shape: tuple[int, int]
) -> sight.View | None:
    intrinsic = cam.get("intrinsic_matrix")
    extrinsic = tools.extrinsic_of(dict(cam))
    if intrinsic is not None and extrinsic is not None:
        k = np.asarray(intrinsic, dtype=np.float64)
        ext = np.asarray(extrinsic, dtype=np.float64)
        if (
            k.shape == (3, 3)
            and ext.shape == (4, 4)
            and np.isfinite(k).all()
            and np.isfinite(ext).all()
            and k[0, 0] > 1.0
            and k[1, 1] > 1.0
        ):
            return sight.View(k, ext, shape=shape)

    scale_r = shape[0] / float(sight.IMAGE_SHAPE[0])
    scale_c = shape[1] / float(sight.IMAGE_SHAPE[1])

    if name == "cam_head":
        base = sight.head_view()
        k = np.array(
            [
                [base.fx * scale_c, 0.0, base.cx * scale_c],
                [0.0, base.fy * scale_r, base.cy * scale_r],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return sight.View(k, base.pose, shape=shape)

    if name in ("cam_left_wrist", "cam_right_wrist"):
        side = "left" if name == "cam_left_wrist" else "right"
        ee_pose = state.get(f"{side}_ee_pose")
        if ee_pose is not None and len(ee_pose) == 7:
            base = sight.wrist_view(ee_pose)
            k = np.array(
                [
                    [base.fx * scale_c, 0.0, base.cx * scale_c],
                    [0.0, base.fy * scale_r, base.cy * scale_r],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            return sight.View(k, base.pose, shape=shape)
        joints = state.get(f"{side}_arm_joint_state")
        if joints is not None and len(joints) == 6:
            fk = kin.fk(side, joints)
            pose = fk @ np.asarray(sight.WRIST_MOUNT, dtype=np.float64)
            k = np.array(
                [
                    [sight.WRIST_FOCAL_PX * scale_c, 0.0, shape[1] / 2.0],
                    [0.0, sight.WRIST_FOCAL_PX * scale_r, shape[0] / 2.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            return sight.View(k, pose, shape=shape)
    return None


def _dilate_mask(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    if not mask.any() or radius <= 0:
        return mask
    out = mask.copy()
    h, w = mask.shape
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue
            r_src = slice(max(0, -dr), min(h, h - dr))
            c_src = slice(max(0, -dc), min(w, w - dc))
            r_dst = slice(max(0, dr), min(h, h + dr))
            c_dst = slice(max(0, dc), min(w, w + dc))
            out[r_dst, c_dst] |= mask[r_src, c_src]
    return out


def _box_filter_3x3(field: np.ndarray) -> np.ndarray:
    padded = np.pad(field, 1, mode="edge")
    return (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 1:-1]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    ) / 9.0


def _subpixel_peak(field: np.ndarray, r: int, c: int) -> tuple[float, float]:
    h, w = field.shape
    dr = 0.0
    dc = 0.0
    if 0 < r < h - 1:
        denom = field[r - 1, c] - 2.0 * field[r, c] + field[r + 1, c]
        if abs(denom) > 1e-12:
            dr = float(np.clip(0.5 * (field[r - 1, c] - field[r + 1, c]) / denom, -0.5, 0.5))
    if 0 < c < w - 1:
        denom = field[r, c - 1] - 2.0 * field[r, c] + field[r, c + 1]
        if abs(denom) > 1e-12:
            dc = float(np.clip(0.5 * (field[r, c - 1] - field[r, c + 1]) / denom, -0.5, 0.5))
    return float(r) + dr, float(c) + dc


def _extract_view_frames(
    obs: Mapping[str, Any], target_xyz: np.ndarray
) -> tuple[list[_ViewFrame], tuple[str, ...]]:
    vision = obs.get("vision")
    if not isinstance(vision, Mapping):
        return [], ()
    state = obs.get("image_state")
    if not isinstance(state, Mapping):
        state = obs.get("state") if isinstance(obs.get("state"), Mapping) else {}

    considered: list[str] = []
    frames: list[_ViewFrame] = []
    has_robot_state = any(
        isinstance(state.get(f"{arm}_arm_joint_state"), (list, tuple, np.ndarray))
        and len(state.get(f"{arm}_arm_joint_state", ())) == 6
        for arm in kin.ARMS
    )

    for name in REFINEMENT_CAMERAS:
        cam = vision.get(name)
        if not isinstance(cam, Mapping) or "color" not in cam:
            continue
        considered.append(name)
        rgb = _decode_rgb(cam.get("color"))
        if rgb is None:
            continue
        shape = (rgb.shape[0], rgb.shape[1])
        view = _build_view(name, cam, state, shape)
        if view is None:
            continue
        r_arr, c_arr, d_arr = view.project(target_xyz[None, :])
        r0, c0, depth0 = float(r_arr[0]), float(c_arr[0]), float(d_arr[0])
        if not (math.isfinite(r0) and math.isfinite(c0) and math.isfinite(depth0)):
            continue
        if not (MIN_DEPTH_M <= depth0 <= MAX_DEPTH_M):
            continue
        margin = float(PATCH_HALF_GRID + 1)
        if not (margin <= r0 <= shape[0] - 1 - margin and margin <= c0 <= shape[1] - 1 - margin):
            continue

        luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        if has_robot_state:
            own = "left" if name == "cam_left_wrist" else (
                "right" if name == "cam_right_wrist" else None
            )
            try:
                robot_mask = sight.robot_pixels(view, dict(state), own=own)
            except Exception:
                robot_mask = np.zeros(shape, dtype=bool)
        else:
            robot_mask = np.zeros(shape, dtype=bool)

        frames.append(
            _ViewFrame(
                name=name,
                view=view,
                luma=luma,
                robot_mask=robot_mask,
                scale_px_per_m=float(view.fx / depth0),
                proj_rc=(r0, c0),
                proj_depth=depth0,
            )
        )
    return frames, tuple(considered)


def _detect_local_features(
    frame: _ViewFrame, roi_radius_m: float
) -> tuple[list[_Feature2D], str | None]:
    h, w = frame.luma.shape
    r0, c0 = frame.proj_rc
    roi_px = int(np.clip(round(frame.scale_px_per_m * roi_radius_m), MIN_ROI_PX, MAX_ROI_PX))

    r_lo = max(0, int(math.floor(r0)) - roi_px)
    r_hi = min(h, int(math.ceil(r0)) + roi_px + 1)
    c_lo = max(0, int(math.floor(c0)) - roi_px)
    c_hi = min(w, int(math.ceil(c0)) + roi_px + 1)
    if r_hi - r_lo < 7 or c_hi - c_lo < 7:
        return [], "roi_too_small"

    crop = frame.luma[r_lo:r_hi, c_lo:c_hi]
    robot_crop = _dilate_mask(frame.robot_mask[r_lo:r_hi, c_lo:c_hi], radius=2)
    ch, cw = crop.shape
    rr, cc = np.mgrid[0:ch, 0:cw]
    in_circle = ((rr + r_lo - r0) ** 2 + (cc + c_lo - c0) ** 2) <= float(roi_px) ** 2
    interior = np.zeros((ch, cw), dtype=bool)
    interior[1:-1, 1:-1] = True
    valid = in_circle & interior & ~robot_crop
    circle_count = int(in_circle.sum())
    if circle_count == 0 or float(valid.sum()) / float(circle_count) < MIN_VISIBLE_FRACTION:
        return [], "occluded"

    gx = np.zeros_like(crop)
    gy = np.zeros_like(crop)
    gx[:, 1:-1] = 0.5 * (crop[:, 2:] - crop[:, :-2])
    gy[1:-1, :] = 0.5 * (crop[2:, :] - crop[:-2, :])
    grad = np.hypot(gx, gy) * valid

    max_grad = float(grad.max())
    if max_grad < MIN_GRADIENT_CONTRAST:
        return [], "low_contrast"

    candidates: list[_Feature2D] = []

    # 1) Gradient-energy cluster centers (handles rims, apertures, and symmetric local features).
    strong = grad >= max(0.35 * max_grad, MIN_GRADIENT_CONTRAST)
    if strong.any():
        weights = np.where(strong, grad * grad, 0.0)
        total_w = float(weights.sum())
        if total_w > 1e-12:
            cr = float((weights * rr).sum() / total_w)
            cc_val = float((weights * cc).sum() / total_w)
            for frac in (0.38, 0.22):
                cur_r, cur_c = cr, cc_val
                sigma_px = max(3.5, frac * float(roi_px))
                inv_2sig2 = 0.5 / (sigma_px * sigma_px)
                for _ in range(4):
                    spatial = np.exp(-((rr - cur_r) ** 2 + (cc - cur_c) ** 2) * inv_2sig2)
                    w_loc = weights * spatial
                    sw = float(w_loc.sum())
                    if sw <= 1e-12:
                        break
                    cur_r = float((w_loc * rr).sum() / sw)
                    cur_c = float((w_loc * cc).sum() / sw)
                candidates.append(_Feature2D(r_lo + cur_r, c_lo + cur_c, 1.0, "centroid"))

        # Peak-seeded local gradient cluster (isolates a compact feature near background edges).
        peak_idx = int(np.argmax(grad))
        pr, pc = divmod(peak_idx, cw)
        cur_r, cur_c = float(pr), float(pc)
        sigma_px = max(3.5, 0.25 * float(roi_px))
        inv_2sig2 = 0.5 / (sigma_px * sigma_px)
        for _ in range(4):
            spatial = np.exp(-((rr - cur_r) ** 2 + (cc - cur_c) ** 2) * inv_2sig2)
            w_loc = weights * spatial
            sw = float(w_loc.sum())
            if sw <= 1e-12:
                break
            cur_r = float((w_loc * rr).sum() / sw)
            cur_c = float((w_loc * cc).sum() / sw)
        candidates.append(_Feature2D(r_lo + cur_r, c_lo + cur_c, 0.92, "cluster"))

    # 2) Sub-pixel Shi-Tomasi structure-tensor corner peaks (handles corners & textured marks).
    sxx = _box_filter_3x3(gx * gx)
    syy = _box_filter_3x3(gy * gy)
    sxy = _box_filter_3x3(gx * gy)
    disc = np.sqrt(np.maximum(0.0, (sxx - syy) ** 2 + 4.0 * sxy * sxy))
    corner = 0.5 * (sxx + syy - disc) * valid
    max_corner = float(corner.max())
    if max_corner >= 1e-4:
        thresh = max(0.15 * max_corner, 1e-4)
        peaks: list[tuple[float, int, int]] = []
        ys, xs = np.nonzero(corner >= thresh)
        for r_idx, c_idx in zip(ys.tolist(), xs.tolist(), strict=True):
            val = float(corner[r_idx, c_idx])
            r0_n = max(0, r_idx - NMS_RADIUS_PX)
            r1_n = min(ch, r_idx + NMS_RADIUS_PX + 1)
            c0_n = max(0, c_idx - NMS_RADIUS_PX)
            c1_n = min(cw, c_idx + NMS_RADIUS_PX + 1)
            if val >= float(corner[r0_n:r1_n, c0_n:c1_n].max()) - 1e-12:
                peaks.append((val, r_idx, c_idx))
        peaks.sort(key=lambda item: item[0], reverse=True)
        for val, r_idx, c_idx in peaks[:MAX_KEYPOINTS_PER_VIEW]:
            sr, sc = _subpixel_peak(corner, r_idx, c_idx)
            candidates.append(
                _Feature2D(r_lo + sr, c_lo + sc, float(val / max_corner), "corner")
            )

    # Deduplicate nearby 2D candidates while preserving strongest estimates.
    deduped: list[_Feature2D] = []
    for cand in candidates:
        if all(math.hypot(cand.row - prev.row, cand.col - prev.col) >= 1.25 for prev in deduped):
            deduped.append(cand)
    if not deduped:
        return [], "low_contrast"
    return deduped, None


def _sample_bilinear(
    field: np.ndarray, mask: np.ndarray, rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    h, w = field.shape
    ok = (rows >= 0.0) & (rows <= h - 1.0001) & (cols >= 0.0) & (cols <= w - 1.0001)
    r0 = np.clip(np.floor(np.where(ok, rows, 0.0)).astype(np.int64), 0, h - 2)
    c0 = np.clip(np.floor(np.where(ok, cols, 0.0)).astype(np.int64), 0, w - 2)
    fr = np.clip(rows - r0, 0.0, 1.0)
    fc = np.clip(cols - c0, 0.0, 1.0)
    vals = (
        field[r0, c0] * (1.0 - fr) * (1.0 - fc)
        + field[r0 + 1, c0] * fr * (1.0 - fc)
        + field[r0, c0 + 1] * (1.0 - fr) * fc
        + field[r0 + 1, c0 + 1] * fr * fc
    )
    occ = mask[r0, c0] | mask[r0 + 1, c0] | mask[r0, c0 + 1] | mask[r0 + 1, c0 + 1]
    return vals, ok & ~occ


def _tangent_patch_zncc(
    point_xyz: np.ndarray,
    frames: list[_ViewFrame],
    u: np.ndarray,
    v: np.ndarray,
    step_m: float,
) -> float:
    offsets = np.arange(-PATCH_HALF_GRID, PATCH_HALF_GRID + 1, dtype=np.float64) * step_m
    gu, gv = np.meshgrid(offsets, offsets)
    pts = (
        point_xyz[None, :]
        + gu.ravel()[:, None] * u[None, :]
        + gv.ravel()[:, None] * v[None, :]
    )
    patches: list[tuple[np.ndarray, np.ndarray]] = []
    for frame in frames:
        rows, cols, depths = frame.view.project(pts)
        vals, ok = _sample_bilinear(frame.luma, frame.robot_mask, rows, cols)
        ok &= depths > MIN_DEPTH_M
        if float(ok.mean()) < 0.75:
            return -1.0
        patches.append((vals, ok))

    scores: list[float] = []
    for i in range(len(patches)):
        vi, oi = patches[i]
        for j in range(i + 1, len(patches)):
            vj, oj = patches[j]
            joint = oi & oj
            if int(joint.sum()) < max(16, int(0.65 * len(pts))):
                return -1.0
            a = vi[joint]
            b = vj[joint]
            a_std = float(np.std(a))
            b_std = float(np.std(b))
            if a_std < MIN_PATCH_STD or b_std < MIN_PATCH_STD:
                return -1.0
            a_z = a - float(np.mean(a))
            b_z = b - float(np.mean(b))
            scores.append(float(np.mean(a_z * b_z)) / (a_std * b_std))
    return float(np.mean(scores)) if scores else -1.0


def _max_ray_angle_deg(point_xyz: np.ndarray, frames: list[_ViewFrame]) -> float:
    rays = []
    for frame in frames:
        vec = point_xyz - frame.view.pos
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            rays.append(vec / norm)
    best = 0.0
    for i in range(len(rays)):
        for j in range(i + 1, len(rays)):
            cos_val = float(np.clip(rays[i] @ rays[j], -1.0, 1.0))
            best = max(best, math.degrees(math.acos(cos_val)))
    return best


def _ray_unit(frame: _ViewFrame, row: float, col: float) -> np.ndarray:
    d = np.asarray(frame.view.rays(np.array([row]), np.array([col]))[0], dtype=np.float64)
    norm = float(np.linalg.norm(d))
    return d / norm if norm > 1e-12 else d


def _reproj_error_px(
    point_xyz: np.ndarray, matched: list[tuple[_ViewFrame, _Feature2D]]
) -> float:
    errs: list[float] = []
    for frame, feat in matched:
        r, c, d = frame.view.project(point_xyz[None, :])
        if float(d[0]) <= MIN_DEPTH_M:
            return math.inf
        errs.append(math.hypot(float(r[0]) - feat.row, float(c[0]) - feat.col))
    return max(errs) if errs else math.inf


def _near_live_tcp(state: Any, point_xyz: np.ndarray) -> bool:
    if not isinstance(state, Mapping):
        return False
    for arm in ("left", "right"):
        q = state.get(f"{arm}_arm_joint_state")
        if isinstance(q, (list, tuple, np.ndarray)) and len(q) >= 6:
            try:
                tcp = kin.tcp(kin.fk(arm, [float(v) for v in q[:6]]))
                if float(np.linalg.norm(tcp - point_xyz)) <= TCP_OCCLUSION_PROXIMITY_M:
                    return True
            except Exception:
                continue
    return False


def _refine_at_center(
    obs: Mapping[str, Any],
    coarse: np.ndarray,
    direction: np.ndarray,
    roi_radius_m: float,
) -> RefinementResult:
    frames, considered = _extract_view_frames(obs, coarse)
    if len(frames) < MIN_VIEWS:
        return RefinementResult(
            xyz=None,
            status="fallback_insufficient_views",
            cameras_considered=considered,
            cameras_used=tuple(f.name for f in frames),
            views_used=len(frames),
            reason=f"only {len(frames)} whitelisted view(s) observe the coarse target ROI",
        )

    angle_all = _max_ray_angle_deg(coarse, frames)
    if angle_all < MIN_RAY_ANGLE_DEG:
        return RefinementResult(
            xyz=None,
            status="fallback_degenerate_geometry",
            cameras_considered=considered,
            cameras_used=tuple(f.name for f in frames),
            views_used=len(frames),
            ray_angle_deg=angle_all,
            reason=f"camera ray convergence angle {angle_all:.2f} deg < {MIN_RAY_ANGLE_DEG} deg",
        )

    # Sort views by pixel resolution at target (close-up wrist cameras come first).
    frames.sort(key=lambda item: item.scale_px_per_m, reverse=True)

    valid_frames: list[_ViewFrame] = []
    features_by_view: list[list[_Feature2D]] = []
    failure_reasons: list[str] = []
    for frame in frames:
        feats, why = _detect_local_features(frame, roi_radius_m)
        if feats:
            valid_frames.append(frame)
            features_by_view.append(feats)
        elif why:
            failure_reasons.append(f"{frame.name}:{why}")

    if len(valid_frames) < MIN_VIEWS:
        only_low_contrast = bool(failure_reasons) and all(
            reason.endswith(":low_contrast") for reason in failure_reasons
        )
        return RefinementResult(
            xyz=None,
            status="fallback_low_contrast" if only_low_contrast else "fallback_insufficient_views",
            cameras_considered=considered,
            cameras_used=tuple(f.name for f in valid_frames),
            views_used=len(valid_frames),
            reason="; ".join(failure_reasons) or "fewer than two valid unoccluded feature views",
        )

    angle_valid = _max_ray_angle_deg(coarse, valid_frames)
    if angle_valid < MIN_RAY_ANGLE_DEG:
        return RefinementResult(
            xyz=None,
            status="fallback_degenerate_geometry",
            cameras_considered=considered,
            cameras_used=tuple(f.name for f in valid_frames),
            views_used=len(valid_frames),
            ray_angle_deg=angle_valid,
            reason=f"valid view ray angle {angle_valid:.2f} deg < {MIN_RAY_ANGLE_DEG} deg",
        )

    u, v = contact_geo.basis(direction)
    anchor = valid_frames[0]
    patch_step_m = float(np.clip(2.2 / max(anchor.scale_px_per_m, 1.0), 0.0014, 0.0025))

    best: tuple[float, np.ndarray, list[_ViewFrame], float, float, float, float] | None = None
    # Tuple: (score, xyz, used_frames, zncc, rms_m, reproj_px, ray_angle_deg)

    # Path A: Multi-view 2D salient feature correspondence & least-squares ray triangulation.
    # Evaluate every geometrically valid pair seed (immune to accidental 2-ray epipolar crossings)
    # and expand each seed into its full multi-view consensus clique.
    anchor_feats = features_by_view[0]
    seen_cliques: set[tuple[tuple[int, int], ...]] = set()
    for f0_idx, f0 in enumerate(anchor_feats):
        o0 = anchor.view.pos
        d0 = _ray_unit(anchor, f0.row, f0.col)

        for idx in range(1, len(valid_frames)):
            vk = valid_frames[idx]
            for fk_idx, fk in enumerate(features_by_view[idx]):
                ok = vk.view.pos
                dk = _ray_unit(vk, fk.row, fk.col)
                seed_xyz, seed_rms, n_pair = measure.triangulate_rays([o0, ok], [d0, dk])
                if seed_xyz is None or seed_rms is None or n_pair < 2:
                    continue
                if seed_rms > MAX_TRIANGULATION_RMS_M:
                    continue
                if float(np.linalg.norm(seed_xyz - coarse)) > roi_radius_m:
                    continue
                if _max_ray_angle_deg(seed_xyz, [anchor, vk]) < MIN_RAY_ANGLE_DEG:
                    continue
                if _reproj_error_px(seed_xyz, [(anchor, f0), (vk, fk)]) > MAX_REPROJ_ERR_PX:
                    continue

                matched: list[tuple[_ViewFrame, _Feature2D]] = [(anchor, f0), (vk, fk)]
                clique_key: list[tuple[int, int]] = [(0, f0_idx), (idx, fk_idx)]
                for other_idx in range(1, len(valid_frames)):
                    if other_idx == idx:
                        continue
                    vo = valid_frames[other_idx]
                    r_p, c_p, d_p = vo.view.project(seed_xyz[None, :])
                    if float(d_p[0]) <= MIN_DEPTH_M:
                        continue
                    best_other: tuple[float, int, _Feature2D] | None = None
                    for fo_idx, fo in enumerate(features_by_view[other_idx]):
                        dist_px = math.hypot(float(r_p[0]) - fo.row, float(c_p[0]) - fo.col)
                        if dist_px <= MAX_REPROJ_ERR_PX and (
                            best_other is None or dist_px < best_other[0]
                        ):
                            best_other = (dist_px, fo_idx, fo)
                    if best_other is not None:
                        matched.append((vo, best_other[2]))
                        clique_key.append((other_idx, best_other[1]))

                key_tuple = tuple(sorted(clique_key))
                if key_tuple in seen_cliques:
                    continue
                seen_cliques.add(key_tuple)

                origins = [fr.view.pos for fr, _ in matched]
                dirs = [_ray_unit(fr, ft.row, ft.col) for fr, ft in matched]
                xyz_tri, rms_tri, n_used = measure.triangulate_rays(origins, dirs)
                if xyz_tri is None or rms_tri is None or n_used < MIN_VIEWS:
                    continue
                if rms_tri > MAX_TRIANGULATION_RMS_M:
                    continue
                if float(np.linalg.norm(xyz_tri - coarse)) > roi_radius_m:
                    continue
                used_frames = [fr for fr, _ in matched]
                ray_ang = _max_ray_angle_deg(xyz_tri, used_frames)
                if ray_ang < MIN_RAY_ANGLE_DEG:
                    continue
                reproj_px = _reproj_error_px(xyz_tri, matched)
                if reproj_px > MAX_REPROJ_ERR_PX:
                    continue

                zncc = _tangent_patch_zncc(xyz_tri, used_frames, u, v, patch_step_m)
                if zncc < MIN_ZNCC_SCORE:
                    continue

                # Prefer high ZNCC, multi-view consensus, geometric center salience, and low reproj.
                mean_strength = float(np.mean([ft.strength for _, ft in matched]))
                center_bonus = 0.05 if all(ft.kind != "corner" for _, ft in matched) else 0.0
                score = (
                    zncc
                    + 0.14 * (len(used_frames) - 2)
                    + 0.08 * mean_strength
                    + center_bonus
                    - 0.08 * (reproj_px / MAX_REPROJ_ERR_PX)
                )
                if best is None or score > best[0]:
                    best = (score, xyz_tri, used_frames, zncc, rms_tri, reproj_px, ray_ang)

    # Path B: Epipolar tangent-plane ZNCC sweep along anchor salient rays (fallback when a
    # secondary view is too low-resolution for discrete keypoint pairing).
    if best is None and anchor_feats:
        for f0 in anchor_feats[:4]:
            o0 = anchor.view.pos
            d0 = _ray_unit(anchor, f0.row, f0.col)
            t_center = float((coarse - o0) @ d0)
            if t_center <= MIN_DEPTH_M:
                continue
            ts_coarse = np.linspace(
                max(MIN_DEPTH_M, t_center - roi_radius_m),
                min(MAX_DEPTH_M, t_center + roi_radius_m),
                25,
            )
            coarse_scores = [
                _tangent_patch_zncc(o0 + float(t) * d0, valid_frames, u, v, patch_step_m)
                for t in ts_coarse
            ]
            best_i = int(np.argmax(coarse_scores))
            if coarse_scores[best_i] < MIN_ZNCC_SCORE:
                continue
            t0 = float(ts_coarse[best_i])
            ts_fine = np.linspace(max(MIN_DEPTH_M, t0 - 0.0025), min(MAX_DEPTH_M, t0 + 0.0025), 11)
            fine_scores = [
                _tangent_patch_zncc(o0 + float(t) * d0, valid_frames, u, v, patch_step_m)
                for t in ts_fine
            ]
            j = int(np.argmax(fine_scores))
            t_best = float(ts_fine[j])
            zncc_best = float(fine_scores[j])
            if 0 < j < len(ts_fine) - 1:
                denom = fine_scores[j - 1] - 2.0 * fine_scores[j] + fine_scores[j + 1]
                if denom < -1e-9:
                    dt = float(ts_fine[1] - ts_fine[0])
                    shift = float(
                        np.clip(0.5 * (fine_scores[j - 1] - fine_scores[j + 1]) / denom, -0.5, 0.5)
                    )
                    t_interp = t_best + shift * dt
                    z_interp = _tangent_patch_zncc(
                        o0 + t_interp * d0, valid_frames, u, v, patch_step_m
                    )
                    if z_interp >= zncc_best:
                        t_best, zncc_best = t_interp, z_interp
            # Require genuine parallax peak (rejects ambiguous flat / periodic strips).
            off_scores = [
                _tangent_patch_zncc(o0 + (t_best + off) * d0, valid_frames, u, v, patch_step_m)
                for off in (-0.008, 0.008)
            ]
            if zncc_best < MIN_ZNCC_SCORE or zncc_best - max(off_scores) < 0.05:
                continue
            xyz_epi = o0 + t_best * d0
            if float(np.linalg.norm(xyz_epi - coarse)) > roi_radius_m:
                continue
            ray_ang = _max_ray_angle_deg(xyz_epi, valid_frames)
            if ray_ang < MIN_RAY_ANGLE_DEG:
                continue
            score = zncc_best + 0.08 * f0.strength - 0.05
            if best is None or score > best[0]:
                best = (score, xyz_epi, valid_frames, zncc_best, 0.0, 0.0, ray_ang)

    if best is None:
        return RefinementResult(
            xyz=None,
            status="fallback_low_confidence",
            cameras_considered=considered,
            cameras_used=tuple(f.name for f in valid_frames),
            views_used=len(valid_frames),
            ray_angle_deg=angle_valid,
            reason="no multi-view local feature correspondence met triangulation and ZNCC gates",
        )

    _score, xyz_out, used_frames, zncc_out, rms_out, reproj_out, ray_ang_out = best
    delta_mm = float(np.linalg.norm(xyz_out - coarse)) * 1000.0
    return RefinementResult(
        xyz=(float(xyz_out[0]), float(xyz_out[1]), float(xyz_out[2])),
        status="refined",
        cameras_considered=considered,
        cameras_used=tuple(f.name for f in used_frames),
        views_used=len(used_frames),
        confidence=float(zncc_out),
        triangulation_rms_mm=float(rms_out) * 1000.0,
        reproj_error_px=float(reproj_out),
        ray_angle_deg=float(ray_ang_out),
        delta_mm=delta_mm,
        reason="multi-view local feature triangulation converged",
    )


def refine_target_from_observation(
    obs: Mapping[str, Any],
    target_xyz: Any,
    axis: Any,
    tol_m: float,
) -> RefinementResult:
    """Estimate a refined 3D local feature target from whitelisted multi-view observations.

    Always returns a :class:`RefinementResult`; falls back with ``xyz=None`` and
    diagnostic telemetry whenever view overlap, contrast, geometry, or cross-view
    agreement is insufficient. Never mutates state or takes native actions.
    """

    try:
        coarse = np.asarray([float(v) for v in target_xyz], dtype=np.float64)
        direction = contact_geo.unit(axis)
        tol = float(tol_m)
    except Exception:
        return RefinementResult(
            xyz=None,
            status="fallback_no_observation",
            reason="invalid coarse target or axis input",
        )
    if coarse.shape != (3,) or not np.isfinite(coarse).all() or not math.isfinite(tol):
        return RefinementResult(
            xyz=None,
            status="fallback_no_observation",
            reason="non-finite coarse target or tolerance",
        )

    roi_radius_m = min(MAX_ROI_M, max(MIN_ROI_M, 2.5 * max(tol, 0.0)))
    res0 = _refine_at_center(obs, coarse, direction, roi_radius_m)
    if res0.status == "refined" and res0.xyz is not None:
        return res0

    state = obs.get("state") if isinstance(obs, Mapping) else None
    if not (_near_live_tcp(state, coarse) or "occluded" in res0.reason):
        return res0

    best_pick: (
        tuple[tuple[float, int, float], RefinementResult, np.ndarray, float, float] | None
    ) = None
    for offset_m in AXIAL_PROBE_OFFSETS_M:
        probe_xyz = coarse + offset_m * direction
        if float(probe_xyz[2]) < kin.TABLE_Z - 0.005:
            continue
        cand = _refine_at_center(obs, probe_xyz, direction, roi_radius_m)
        if cand.status != "refined" or cand.xyz is None:
            continue
        diff = np.asarray(cand.xyz, dtype=np.float64) - coarse
        delta_perp = diff - float(diff @ direction) * direction
        lateral_m = float(np.linalg.norm(delta_perp))
        if lateral_m > roi_radius_m:
            continue
        key = (cand.confidence, cand.views_used, -(cand.reproj_error_px or 0.0))
        if best_pick is None or key > best_pick[0]:
            best_pick = (key, cand, delta_perp, lateral_m, offset_m)

    if best_pick is None:
        return res0
    _key, cand, delta_perp, lateral_m, best_offset_m = best_pick
    shadow = {
        "probe_offset_m": round(float(best_offset_m), 4),
        "candidate_delta_mm": round(float(lateral_m) * 1000.0, 3),
        "candidate_xyz": [round(float(v), 5) for v in (coarse + delta_perp)],
        "confidence": round(float(cand.confidence), 4),
        "views_used": int(cand.views_used),
        "cameras_used": list(cand.cameras_used),
    }
    return replace(res0, axial_shadow=shadow)


class MultiViewLocalRefiner:
    """Read-only callable bound to an episode observation getter for ``robo.serve``."""

    def __init__(self, get_obs: Callable[[], Mapping[str, Any]]) -> None:
        self._get_obs = get_obs

    def __call__(self, target_xyz: Any, axis: Any, tol_m: float) -> RefinementResult:
        try:
            obs = self._get_obs()
        except Exception as exc:
            if type(exc).__name__ == "EpisodeFinished":
                raise
            return RefinementResult(
                xyz=None,
                status="fallback_no_observation",
                reason=f"observation unavailable: {type(exc).__name__}",
            )
        if not isinstance(obs, Mapping):
            return RefinementResult(
                xyz=None,
                status="fallback_no_observation",
                reason="observation is not a mapping",
            )
        return refine_target_from_observation(obs, target_xyz, axis, tol_m)


__all__ = [
    "MAX_DEPTH_M",
    "MAX_KEYPOINTS_PER_VIEW",
    "MAX_REPROJ_ERR_PX",
    "MAX_ROI_M",
    "MAX_ROI_PX",
    "MAX_TRIANGULATION_RMS_M",
    "MIN_DEPTH_M",
    "MIN_GRADIENT_CONTRAST",
    "MIN_PATCH_STD",
    "MIN_RAY_ANGLE_DEG",
    "MIN_ROI_M",
    "MIN_ROI_PX",
    "MIN_VIEWS",
    "MIN_VISIBLE_FRACTION",
    "MIN_ZNCC_SCORE",
    "NMS_RADIUS_PX",
    "PATCH_HALF_GRID",
    "REFINEMENT_CAMERAS",
    "MultiViewLocalRefiner",
    "refine_target_from_observation",
]
