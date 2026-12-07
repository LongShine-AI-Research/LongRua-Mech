"""Pose geometry derived from sightings and robot calibration."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

from ..evidence import Calibration, Sighting, as_detection

Vec3 = tuple[float, float, float]
Matrix = Sequence[Sequence[float]]

# Upright tip extends 13 mm below the TCP. Keep 2 mm of tip clearance and
# another 0.5 mm at the commanded probe pose for tracking error.
TOP_TCP_CLEARANCE_M = 0.015
PROBE_CLEARANCE_M = TOP_TCP_CLEARANCE_M + 0.0005
PROBE_POSITION_TOL_M = 0.001


def choose_arm(cal: Calibration, x: float) -> str:
    """Choose the nearest calibrated arm base, with a stable tie break."""

    if not cal.arm_x:
        raise ValueError("choose_arm needs cal.arm_x")
    return min(sorted(cal.arm_x), key=lambda arm: abs(float(x) - float(cal.arm_x[arm])))


def reaches(cal: Calibration, x: float, y: float, pitch: float = 90.0) -> bool:
    """Check the calibrated envelope before asking the device to solve IK."""

    x_lo, x_hi, y_lo, y_hi, z_max = cal.reach_envelope
    return (
        x_lo <= x <= x_hi
        and y_lo <= y <= y_hi
        and abs(wrap_pi(pitch)) <= 90.0
        and cal.table_z <= z_max
    )


def wrap_pi(angle: float) -> float:
    """Fold an angle in degrees into (-180, 180]."""

    angle = float(angle) % 360.0
    return angle - 360.0 if angle > 180.0 else angle


def orient(yaw: float, pitch: float, roll: float = 0.0) -> Vec3:
    """Return the device's (pitch, yaw, roll) ordering in wrapped degrees."""

    return wrap_pi(pitch), wrap_pi(yaw), wrap_pi(roll)


def ray_plane(ke: tuple[Matrix, Matrix], row: float, col: float, z: float) -> Vec3:
    """Intersect a calibrated pixel ray with the horizontal plane at z.

    The extrinsic stores world-to-camera rotation rows and the camera origin in
    world coordinates. The camera looks along local -Z and rows increase down.
    """

    k, e = ke
    fx, fy = float(k[0][0]), float(k[1][1])
    if fx == 0 or fy == 0:
        raise ValueError("camera intrinsics have a zero focal length")
    direction = ((col - k[0][2]) / fx, (k[1][2] - row) / fy, -1.0)
    dx, dy, dz = (sum(e[j][i] * direction[j] for j in range(3)) for i in range(3))
    if abs(dz) < 1e-9:
        raise ValueError("ray is parallel to the target plane")
    scale = (z - e[2][3]) / dz
    return float(e[0][3] + dx * scale), float(e[1][3] + dy * scale), float(z)


def project(
    ke: tuple[Matrix, Matrix], points: Iterable[Sequence[float]]
) -> list[tuple[float, float]]:
    """Project world points to (row, column) in the same convention as ray_plane."""

    k, e = ke
    pixels = []
    for point in points:
        delta = [float(point[i]) - e[i][3] for i in range(3)]
        x, y, z = (sum(e[i][j] * delta[j] for j in range(3)) for i in range(3))
        if z == 0.0:
            raise ValueError("point lies in the camera plane; it has no pixel")
        pixels.append((float(k[1][2] + k[1][1] * y / z), float(k[0][2] - k[0][0] * x / z)))
    return pixels


def manhattan(a: Sequence[float], b: Sequence[float]) -> float:
    """L1 distance between two poses."""

    return sum(abs(float(x) - float(y)) for x, y in zip(a, b, strict=True))


def hypot3(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean distance between positions."""

    return math.dist(a, b)


def observe_height(det: Sighting, cal: Calibration) -> float:
    """Measure the object's height above the calibrated surface."""

    if det.top_z is None:
        raise LookupError("sighting has no top_z")
    height = float(det.top_z) - cal.table_z
    if not math.isfinite(height) or height <= 0.0:
        raise LookupError("sighting top_z is non-finite or at or below the table")
    return height


def approach_pose(det: Sighting, cal: Calibration, hover_m: float = 0.08) -> Vec3:
    """Place the TCP above the observed top at the object's x/y."""

    if not det.complete(("center_xyz", "top_z")):
        raise LookupError("approach pose needs center_xyz and top_z")
    return det.center_xyz[0], det.center_xyz[1], float(det.top_z) + float(hover_m)


def grasp_pose(
    det: Sighting,
    cal: Calibration,
    depth_fraction: float = 0.5,
    min_depth_m: float = 0.004,
    max_depth_m: float = 0.045,
    wrist_clearance_m: float = 0.008,
) -> Vec3:
    """Close part-way down the object, subject to the wrist's table clearance."""

    x, y, top = approach_pose(det, cal, hover_m=0.0)
    height = observe_height(det, cal)
    depth = max(min(height * float(depth_fraction), float(max_depth_m)), float(min_depth_m))
    return x, y, max(top - depth, cal.table_z + float(wrist_clearance_m))


def _contact_grasp_poses(
    det: Sighting, cal: Calibration, pose: Vec3, pitch: float
) -> list[tuple[Vec3, float]]:
    """Three poses at most, with one slot for a tilted probe on low objects."""

    x, y, z = pose
    floor = cal.table_z + PROBE_CLEARANCE_M
    heights = list(dict.fromkeys(max(z - offset, floor) for offset in (0.003, 0.005, 0.008)))
    probes = [((x, y, h), pitch) for h in heights]
    if observe_height(det, cal) < 0.018 and pitch != 55.0:
        probes = probes[:2]
        probes.append(((x, y, heights[-1]), 55.0))
    return probes


def side_grasp_pose(
    det: Sighting,
    cal: Calibration,
    approach_pitch: float = 0.0,
    standoff_m: float = 0.0,
) -> Vec3:
    """Place the TCP at mid-height, optionally offset along the measured bearing."""

    x, y, _ = approach_pose(det, cal, hover_m=0.0)
    height = observe_height(det, cal)
    if standoff_m:
        theta = math.radians(float(det.long_axis_deg or 0.0))
        offset = min(float(standoff_m), max(height, 0.002))
        x -= math.cos(theta) * offset
        y -= math.sin(theta) * offset
    return x, y, cal.table_z + height / 2.0


def top_graspable(
    det: Sighting,
    cal: Calibration,
    min_height_m: float = 0.004,
    max_height_m: float = 0.25,
    min_width_m: float = 0.0,
    max_width_m: float = 0.09,
) -> tuple[bool, str]:
    """Check that the pads can straddle the object without violating table clearance."""

    if not det.located:
        return False, "sighting is not located"
    try:
        height = observe_height(det, cal)
    except LookupError as exc:
        return False, str(exc)
    if not min_height_m <= height <= max_height_m:
        return False, f"height {height:.4f} m is outside the top-grasp range"
    width = det.width_m if det.width_m is not None else det.length_m
    if width is not None and not min_width_m <= float(width) <= max_width_m:
        return False, f"width {float(width):.4f} m is outside the jaw span"
    if grasp_pose(det, cal)[2] > float(det.top_z):
        return False, "wrist clearance puts the top-grasp pose above the object's top"
    return True, ""


def grasp_choice(
    det: Sighting, cal: Calibration, **top_options: Any
) -> tuple[str, Vec3 | None, str]:
    """Choose a top or side grasp using the same measured geometry."""

    ok, why = top_graspable(det, cal, **top_options)
    if ok:
        return "top", grasp_pose(det, cal), ""
    if not det.located:
        return "none", None, why
    width = det.width_m if det.width_m is not None else det.length_m
    if width is not None and not 0 <= float(width) <= float(top_options.get("max_width_m", 0.09)):
        return "none", None, f"{why}; side grasp is outside the jaw span"
    try:
        pose = side_grasp_pose(det, cal)
    except LookupError as exc:
        return "none", None, str(exc)
    return "side", pose, f"top grasp refused ({why}); using a side grasp"


def release_pose(
    det: Sighting,
    cal: Calibration,
    target_xy: Sequence[float],
    carry_z: float | None = None,
    clearance_m: float = 0.0,
) -> Vec3:
    """Use an explicit set-down height, or preserve the object's grasp height."""

    z = float(carry_z) if carry_z is not None else grasp_pose(det, cal)[2] + float(clearance_m)
    return float(target_xy[0]), float(target_xy[1]), z


def locate_with_relook(
    robo: Any,
    prompts: Sequence[str],
    cameras: Sequence[str] = ("cam_head",),
    min_score: float = 0.2,
    min_views: int = 2,
    need_across: Sequence[str] = (),
    attempts: int = 2,
) -> Sighting:
    """Relook across descriptions and cameras until one sighting meets the evidence gate."""

    prompts = tuple(prompts)
    if not prompts:
        raise ValueError("locate_with_relook needs at least one prompt")
    best = Sighting(found=False)
    best_rank = (False, False, False, False, 0, 0)
    for attempt in range(max(1, int(attempts))):
        start = attempt % len(prompts)
        for camera in cameras:
            for prompt in prompts[start:] + prompts[:start]:
                det = as_detection(robo.locate(prompt, camera=camera, min_score=min_score))
                ok, _ = det.accept(need_across=need_across, min_views=min_views)
                if ok:
                    return det
                rank = (
                    det.located,
                    det.found,
                    not det.uncertain,
                    det.evidence_strong,
                    sum(det.complete((key,)) for key in need_across),
                    det.views,
                )
                if rank > best_rank:
                    best, best_rank = det, rank
    return best
