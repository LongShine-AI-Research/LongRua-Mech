# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Host-pinned evidence checks for guarded release and landing.

Release and landing predicates are specialized by generic physical support geometry
(``planar``, ``container``, ``hanging``, ``seated_insertion``) and reduced under
standard strong Kleene conjunction (``false (refused) < provisional < true (pass)``)
shared with ``longmech.evidence.Gate.all``. Refused and provisional decisions block
release; an observed physical violation is never masked by a missing sensor channel.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..evidence.read import read_field
from ..evidence.types import Gate

RELEASE_GUARD_ENV = "LONGMECH_RELEASE_GUARD"
RELEASE_GUARD_CODE = "release_guard"
#: How far the held object's principal axis may lean from vertical in planar support (degrees).
UPRIGHT_TOL_DEG = 7.0
#: How far the release plane may sit from the measured planar support (metres).
SUPPORT_TOL_M = 0.02
#: Keep the object's footprint centre this far inside the receptacle's footprint (metres).
FOOTPRINT_MARGIN_M = 0.0
#: Minimum measured gripper opening for retention.
GRIP_HOLD_OPENING_MIN = 0.01
#: A receptacle footprint shorter than this along both axes is not a measured container
#: (metres): a few millimetres of mask is a mis-segmentation, not an opening.
MIN_RECEPTACLE_M = 0.02
#: After a planar release the object's top must sit above the measured seat surface
#: by at least the multi-view seed floor (4 mm, matching ``sight.SEED_HEIGHTS_M[0]``).
MIN_ABOVE_SEAT_M = 0.004
#: A landed object's top-view footprint may not be this much wider (short/long side) than
#: the footprint it had while held upright; the slack absorbs yaw and segmentation noise.
STANDING_RATIO_FACTOR = 1.5
STANDING_RATIO_SLACK = 0.12

#: Maximum drop-in clearance above a volumetric container's measured rim (metres):
#: nominal 0.08 m approach hover plus one 0.02 m arrival band.
CONTAINER_DROP_CLEARANCE_M = 0.10
#: Maximum 3D engagement distance from a hanging support anchor (metres):
#: 0.02 m support band plus 0.01 m ordinary arrival tolerance (30 mm local standoff scale).
HANGING_ENGAGE_TOL_M = 0.03
#: Maximum post-release vertical settle below a hanging support anchor (metres):
#: equals the 0.08 m nominal hover span (four 20 mm planner increments).
HANGING_DROP_TOL_M = 0.08
#: Maximum post-release horizontal offset from a hanging support anchor (metres):
#: twice the engagement proximity tolerance.
HANGING_LANDING_XY_TOL_M = 0.06
#: Depth slack for seated insertion release (metres), matching controller DEPTH_SLACK_M.
INSERTION_DEPTH_SLACK_M = 0.002
#: Lateral bore-axis offset tolerance for seated insertion (metres), matching schema lateral_tol_mm.
INSERTION_LATERAL_TOL_M = 0.003
#: Insertion axis angular tolerance (degrees), matching schema axis_tol_deg (2x 1 deg IK tol).
INSERTION_AXIS_TOL_DEG = 2.0
#: Post-withdrawal 3D retention tolerance for seated insertion (metres), matching SUPPORT_TOL_M.
INSERTION_RETENTION_TOL_M = 0.02


class SupportGeometry(str, Enum):
    """Generic physical support geometry family for guarded placement."""

    PLANAR = "planar"
    CONTAINER = "container"
    HANGING = "hanging"
    SEATED_INSERTION = "seated_insertion"


#: Canonical support geometry names.
SUPPORT_GEOMETRIES: tuple[str, ...] = tuple(item.value for item in SupportGeometry)

_CHECK_TO_GATE: dict[str, bool | None] = {
    "fail": False,
    "unknown": None,
    "pass": True,
}
_GATE_TO_GUARD_STATUS: dict[str, str] = {
    "false": "refused",
    "provisional": "provisional",
    "true": "pass",
}

#: What a failed check asks the caller to do (``needs``) and how to clear it
#: (``clear_with``).  Keys are check names.
NEEDS: dict[str, tuple[str, str]] = {
    "holding": (
        "grasp",
        "close the gripper on the object and lift it first; an empty gripper is never "
        "treated as a release",
    ),
    "upright": (
        "upright",
        "reorient the object so it hangs within the upright tolerance of vertical, then "
        "call serve(mode='place') again; do not release a tilted object",
    ),
    "object_footprint": (
        "locate_object",
        "use look_from to obtain a measured footprint of the held object",
    ),
    "receptacle_footprint": (
        "locate_receptacle",
        "use look_from to obtain a measured receptacle footprint",
    ),
    "in_footprint": (
        "in_footprint",
        "move the release point inside the measured receptacle footprint (re-locate the "
        "receptacle); the object must sit over the opening, not at its edge",
    ),
    "support_height": (
        "support_height",
        "adjust the release height to the measured support (or re-measure the receptacle); "
        "releasing below or above the measured support is not a place",
    ),
    "standing_shape": (
        "upright",
        "the measured top view widened after release. Re-observe before grasping again",
    ),
    "above_seat": (
        "support_height",
        "the object's top is not above the measured seat after the release: it fell through "
        "or is lying at the support plane; measure it and decide the next phase from that",
    ),
    "cavity_height": (
        "cavity_height",
        "adjust the release height into the measured cavity aperture band (between the "
        "cavity floor and drop clearance above the rim); do not release mid-air or below "
        "the cavity floor",
    ),
    "cavity_containment": (
        "cavity_height",
        "the released object is outside the measured cavity vertical envelope after "
        "release; re-observe before grasping again",
    ),
    "engagement_proximity": (
        "engagement_proximity",
        "move the release point within the measured support anchor engagement tolerance "
        "before opening",
    ),
    "contact_engaged": (
        "contact_engaged",
        "establish measured physical contact or engagement with the support before releasing",
    ),
    "hanging_retention": (
        "engagement_proximity",
        "the released object did not remain retained near the elevated support anchor; "
        "re-observe before grasping again",
    ),
    "seated_depth": (
        "seated_depth",
        "advance along the insertion axis until measured depth reaches the target seating "
        "depth within slack before releasing",
    ),
    "insertion_alignment": (
        "insertion_alignment",
        "align lateral offset and insertion axis within tolerance before releasing",
    ),
    "seated_retention": (
        "seated_depth",
        "the released object did not remain seated at the insertion reference after "
        "withdrawal; re-observe before proceeding",
    ),
}


def _finite(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _vector(value: Any, size: int) -> tuple[float, ...] | None:
    try:
        out = tuple(map(float, value))
    except (TypeError, ValueError, OverflowError):
        return None
    return out if len(out) == size and all(map(math.isfinite, out)) else None


def normalize_support_geometry(value: SupportGeometry | str | None) -> SupportGeometry | None:
    """Validate and normalize an optional support geometry identifier."""

    if value is None:
        return None
    if isinstance(value, SupportGeometry):
        return value
    if not isinstance(value, str):
        raise ValueError(f"support_geometry must be a string or SupportGeometry, got {value!r}")
    key = value.strip().lower()
    if not key:
        return None
    try:
        return SupportGeometry(key)
    except ValueError as exc:
        raise ValueError(
            f"support_geometry must be one of {SUPPORT_GEOMETRIES}, got {value!r}"
        ) from exc


def _read_nested(payload: Any, name: str) -> Any:
    value = read_field(payload, name)
    if value is not None:
        return value
    locate = read_field(payload, "locate")
    if locate is not None:
        value = read_field(locate, name)
        if value is not None:
            return value
    quality = read_field(locate if locate is not None else payload, "quality")
    return read_field(quality, name) if quality is not None else None


def resolve_support_geometry(
    *,
    support_geometry: SupportGeometry | str | None = None,
    policy_geometry: SupportGeometry | str | None = None,
    receptacle_payload: Any = None,
    cavity_depth_m: Any = None,
    cavity_rim_z: Any = None,
    support_anchor_xyz: Any = None,
    engagement_distance_m: Any = None,
    contact_engaged: Any = None,
    insertion_depth_m: Any = None,
    target_depth_m: Any = None,
) -> SupportGeometry:
    """Resolve the active support geometry strictly from generic geometric parameters.

    Precedence:
    1. Explicit ``support_geometry`` argument.
    2. Explicit ``policy_geometry`` default.
    3. Explicit ``support_geometry`` attribute/key on ``receptacle_payload``.
    4. Generic geometric channel inference:
       - ``insertion_depth_m`` or ``target_depth_m`` present -> ``seated_insertion``
       - ``support_anchor_xyz``, ``engagement_distance_m``, or ``contact_engaged`` present
         -> ``hanging``
       - positive finite ``cavity_depth_m`` (explicit or on ``receptacle_payload``) or
         ``cavity_rim_z`` present -> ``container``
       - otherwise -> ``planar`` (backward-compatible default).
    """

    explicit = normalize_support_geometry(support_geometry)
    if explicit is not None:
        return explicit
    policy = normalize_support_geometry(policy_geometry)
    if policy is not None:
        return policy
    payload_geom = normalize_support_geometry(_read_nested(receptacle_payload, "support_geometry"))
    if payload_geom is not None:
        return payload_geom
    if insertion_depth_m is not None or target_depth_m is not None:
        return SupportGeometry.SEATED_INSERTION
    if (
        support_anchor_xyz is not None
        or engagement_distance_m is not None
        or contact_engaged is not None
    ):
        return SupportGeometry.HANGING
    raw_cavity_depth = (
        cavity_depth_m
        if cavity_depth_m is not None
        else _read_nested(receptacle_payload, "cavity_depth_m")
    )
    if (
        (_finite(raw_cavity_depth) and float(raw_cavity_depth) > 0.0)
        or cavity_rim_z is not None
    ):
        return SupportGeometry.CONTAINER
    return SupportGeometry.PLANAR


def _pointing_axis(rotation: Any) -> tuple[float, ...] | None:
    try:
        rows = [_vector(row, 3) for row in rotation]
    except TypeError:
        return None
    if len(rows) != 3 or any(row is None for row in rows):
        return None
    return tuple(row[0] for row in rows)


def upright_axis_deg(rotation: Any) -> float | None:
    """Angle between the measured wrist pointing axis (column 0) and vertical down."""

    axis = _pointing_axis(rotation)
    if axis is None:
        return None
    norm = math.hypot(*axis)
    if norm < 1e-9:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, -axis[2] / norm))))


def release_point(target_xyz: Any, axis: Any, depth_m: Any) -> tuple[float, ...] | None:
    """Compute the planned release point at target + unit(axis) * depth, in metres."""

    target = _vector(target_xyz, 3)
    direction = _vector(axis, 3)
    if target is None or direction is None or not _finite(depth_m):
        return None
    norm = math.hypot(*direction)
    if norm < 1e-12:
        return None
    return tuple(x + v / norm * float(depth_m) for x, v in zip(target, direction, strict=True))


def _footprint_from_locate(locate: Any) -> dict[str, Any] | None:
    if not read_field(locate, "found"):
        return None
    quality = read_field(locate, "quality")
    if (
        read_field(locate, "note")
        or read_field(locate, "uncertain")
        or read_field(quality, "note")
        or read_field(quality, "uncertain")
        or read_field(locate, "agree") is False
        or read_field(quality, "agree") is False
    ):
        return None
    center = _vector(read_field(locate, "center_xyz"), 3)
    length = read_field(locate, "length_m")
    width = read_field(locate, "width_m")
    heading = read_field(locate, "long_axis_deg")
    if center is None or not all(map(_finite, (length, width, heading))):
        return None
    if float(length) <= 0.0 or float(width) <= 0.0:
        return None
    top = read_field(locate, "top_z")
    sigma = read_field(locate, "sigma_m", read_field(quality, "sigma_m"))
    score = read_field(locate, "score", read_field(quality, "score"))
    views = read_field(locate, "views", read_field(quality, "views"))
    return {
        "center_xyz": center,
        "length_m": float(length),
        "width_m": float(width),
        "heading_deg": float(heading),
        "top_z": float(top) if _finite(top) else None,
        "views": int(float(views)) if _finite(views) else 0,
        "sigma_m": float(sigma) if _finite(sigma) else None,
        "source": "locate",
        "score": float(score) if _finite(score) else None,
        "area_px": read_field(locate, "area_px"),
    }


def footprint_of(payload: Any) -> dict[str, Any] | None:
    """Read a located footprint from a sighting or a merged locate/measure payload."""

    return _footprint_from_locate(read_field(payload, "locate", payload))


def _measure_summary(payload: Any) -> dict[str, Any] | None:
    """A small, JSON-safe summary of the cross-check measurement (never a footprint)."""

    if not isinstance(payload, dict) or payload.get("measure") is None:
        return None
    measure = payload["measure"]
    if not isinstance(measure, dict):
        return None
    primary = measure.get("primary") if isinstance(measure.get("primary"), dict) else None
    confidence = measure.get("confidence") if isinstance(measure.get("confidence"), dict) else None
    return {
        "primary_valid": bool(primary and primary.get("valid")),
        "primary_center_xyz": primary.get("center_xyz") if primary else None,
        "primary_views": primary.get("views") if primary else None,
        "confidence": confidence.get("level") if confidence else None,
        "needs_view": bool(measure.get("needs_view")),
        "error": measure.get("error"),
    }


def measurement_summary(payload: Any) -> dict[str, Any]:
    """What one guard perception call returned, small enough for every log line."""

    if payload is None:
        return {"found": False, "reason": "no payload"}
    locate = read_field(payload, "locate", payload)
    summary: dict[str, Any] = {
        "camera": read_field(payload, "camera") or read_field(locate, "camera"),
        "prompt": read_field(payload, "prompt") or read_field(locate, "text_prompt"),
        "found": bool(read_field(locate, "found")),
        "geometry": footprint_of(payload) is not None,
    }
    for key in ("views", "geometry_error", "score", "sigma_m"):
        value = read_field(locate, key)
        if value is not None:
            summary[key] = value
    measure = _measure_summary(payload)
    if measure is not None:
        summary["measure"] = measure
    if error := read_field(payload, "error"):
        summary["error"] = str(error)
    return summary


def containment(
    object_footprint: dict[str, Any],
    receptacle_footprint: dict[str, Any],
    margin_m: float = FOOTPRINT_MARGIN_M,
) -> dict[str, Any]:
    """Whether an object's footprint centre is inside the receptacle's oriented rectangle.

    Both rectangles are ``{center_xyz, length_m, width_m, heading_deg}`` from ``locate``:
    ``length_m`` is the long side, along ``heading_deg``.  ``clearance_m`` is the distance
    from the centre to the nearest inner edge, minus the margin (negative means outside).
    """

    ox, oy = object_footprint["center_xyz"][:2]
    rx, ry = receptacle_footprint["center_xyz"][:2]
    angle = math.radians(float(receptacle_footprint["heading_deg"]))
    cosine, sine = math.cos(angle), math.sin(angle)
    dx, dy = ox - rx, oy - ry
    du, dv = dx * cosine + dy * sine, -dx * sine + dy * cosine
    half_length = float(receptacle_footprint["length_m"]) / 2.0
    half_width = float(receptacle_footprint["width_m"]) / 2.0
    margin = max(0.0, float(margin_m))
    inside = (abs(du) <= half_length - margin) and (abs(dv) <= half_width - margin)
    clearance = min(half_length - abs(du), half_width - abs(dv)) - margin
    return {
        "inside": bool(inside),
        "offset_u_m": round(du, 6),
        "offset_v_m": round(dv, 6),
        "half_length_m": round(half_length, 6),
        "half_width_m": round(half_width, 6),
        "clearance_m": round(clearance, 6),
        "margin_m": round(margin, 6),
    }


def _resolve_cavity_bounds(
    receptacle_footprint: dict[str, Any] | None,
    *,
    receptacle_payload: Any = None,
    cavity_rim_z: Any = None,
    cavity_depth_m: Any = None,
    fallback_rim_z: Any = None,
) -> tuple[float | None, float | None, float]:
    """Resolve ``(rim_z, floor_z, depth_m)`` for a volumetric container."""

    if _finite(cavity_rim_z):
        rim_z: float | None = float(cavity_rim_z)
    elif receptacle_footprint is not None and _finite(receptacle_footprint.get("top_z")):
        rim_z = float(receptacle_footprint["top_z"])
    elif _finite(fallback_rim_z):
        rim_z = float(fallback_rim_z)
    else:
        rim_z = None

    raw_depth = (
        cavity_depth_m
        if cavity_depth_m is not None
        else _read_nested(receptacle_payload, "cavity_depth_m")
    )
    if _finite(raw_depth) and float(raw_depth) >= 0.0:
        depth = float(raw_depth)
    elif receptacle_footprint is not None and rim_z is not None:
        depth = max(0.0, 2.0 * (rim_z - float(receptacle_footprint["center_xyz"][2])))
    else:
        depth = 0.0

    floor_z = None if rim_z is None else rim_z - depth
    return rim_z, floor_z, depth


def cavity_containment(
    object_footprint: dict[str, Any],
    receptacle_footprint: dict[str, Any],
    release_xyz: Sequence[float],
    *,
    cavity_rim_z: float | None = None,
    cavity_depth_m: float | None = None,
    margin_m: float = FOOTPRINT_MARGIN_M,
    support_tol_m: float = SUPPORT_TOL_M,
    drop_clearance_m: float = CONTAINER_DROP_CLEARANCE_M,
) -> dict[str, Any]:
    """3D aperture containment check for a volumetric container drop-in.

    Checks horizontal centre containment within the oriented aperture rectangle and
    vertical release placement within ``[floor_z - support_tol_m, rim_z + drop_clearance_m]``.
    """

    planar = containment(object_footprint, receptacle_footprint, margin_m)
    rim_z, floor_z, depth = _resolve_cavity_bounds(
        receptacle_footprint,
        cavity_rim_z=cavity_rim_z,
        cavity_depth_m=cavity_depth_m,
    )
    release = _vector(release_xyz, 3)
    if release is None or rim_z is None or floor_z is None:
        return {
            **planar,
            "inside_3d": None,
            "height_ok": None,
            "release_z": None if release is None else round(release[2], 5),
            "rim_z": None if rim_z is None else round(rim_z, 5),
            "floor_z": None if floor_z is None else round(floor_z, 5),
            "cavity_depth_m": round(depth, 5),
        }
    z_min = floor_z - float(support_tol_m)
    z_max = rim_z + float(drop_clearance_m)
    height_ok = z_min <= release[2] <= z_max
    return {
        **planar,
        "inside_3d": bool(planar["inside"] and height_ok),
        "height_ok": bool(height_ok),
        "release_z": round(release[2], 5),
        "rim_z": round(rim_z, 5),
        "floor_z": round(floor_z, 5),
        "cavity_depth_m": round(depth, 5),
        "z_min_m": round(z_min, 5),
        "z_max_m": round(z_max, 5),
    }


def aspect_ratio(footprint: dict[str, Any]) -> float:
    """Short side over long side of a measured footprint (0 = a line, 1 = a square)."""

    length = float(footprint["length_m"])
    width = float(footprint["width_m"])
    long_side = max(length, width)
    return float(min(length, width)) / long_side if long_side > 1e-9 else 1.0


def _check(
    name: str,
    status: str,
    observed: dict[str, Any],
    limit: dict[str, Any],
    note: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": name,
        "status": status,
        "observed": observed,
        "limit": limit,
    }
    if note:
        out["note"] = note
    return out


def _verdict(checks: list[dict[str, Any]], stage: str) -> dict[str, Any]:
    """Reduce check outcomes via strong Kleene Gate.all (refused < provisional < pass)."""

    gates = [
        Gate(
            passed=_CHECK_TO_GATE[check["status"]],
            reason=check["name"] if check["status"] == "fail" else "",
            evidence_gap=(check["name"],) if check["status"] == "unknown" else (),
        )
        for check in checks
    ]
    reduced = Gate.all(*gates)
    status = _GATE_TO_GUARD_STATUS[reduced.status]
    failed = [check for check in checks if check["status"] == "fail"]
    unknown = [check for check in checks if check["status"] == "unknown"]
    first = failed[0] if failed else (unknown[0] if unknown else None)
    needs, clear_with = (None, None)
    if first is not None:
        needs, clear_with = NEEDS[first["name"]]
        if (
            first["name"] in ("object_footprint", "receptacle_footprint")
            and first["observed"].get("prompt") is None
        ):
            clear_with = (
                "call robo.prepare_release(arm, object_prompt, support_prompt, mode=...) "
                "to register measured object and support prompts before opening"
            )
    return {
        "stage": stage,
        "status": status,
        "code": RELEASE_GUARD_CODE,
        "needs": needs,
        "clear_with": clear_with,
        "evidence_gap": list(reduced.evidence_gap),
        "checks": checks,
    }


def _check_footprint_pair(
    checks: list[dict[str, Any]],
    *,
    object_payload: Any,
    receptacle_payload: Any,
    object_prompt: Any,
    receptacle_prompt: Any,
    object_footprint: dict[str, Any] | None,
    receptacle_footprint: dict[str, Any] | None,
    footprint_margin_m: float,
) -> bool:
    """Append object_footprint, receptacle_footprint, and in_footprint checks.

    Returns whether ``receptacle_footprint`` passed measurement quality validation.
    """

    object_prompt_ok = isinstance(object_prompt, str) and bool(object_prompt.strip())
    if not object_prompt_ok:
        checks.append(_check(
            "object_footprint", "unknown", {"found": False, "prompt": None},
            {"prompt": "object"}, "no object text prompt was given to measure the held object",
        ))
    elif object_footprint is None:
        checks.append(_check(
            "object_footprint", "unknown",
            {"found": False, "prompt": object_prompt,
             "measurement": measurement_summary(object_payload)},
            {"prompt": object_prompt}, "locate/measure returned no footprint for the object",
        ))
    else:
        checks.append(_check(
            "object_footprint", "pass",
            {
                "center_xyz": [round(float(v), 5) for v in object_footprint["center_xyz"]],
                "length_m": round(object_footprint["length_m"], 5),
                "width_m": round(object_footprint["width_m"], 5),
                "heading_deg": round(object_footprint["heading_deg"], 2),
                "views": object_footprint["views"],
            },
            {"prompt": object_prompt},
        ))

    receptacle_prompt_ok = isinstance(receptacle_prompt, str) and bool(receptacle_prompt.strip())
    receptacle_measured = False
    if not receptacle_prompt_ok:
        checks.append(_check(
            "receptacle_footprint", "unknown", {"found": False, "prompt": None},
            {"prompt": "receptacle"},
            "no receptacle text prompt was given to measure the opening",
        ))
    elif receptacle_footprint is None:
        checks.append(_check(
            "receptacle_footprint", "unknown",
            {"found": False, "prompt": receptacle_prompt,
             "measurement": measurement_summary(receptacle_payload)},
            {"prompt": receptacle_prompt},
            "locate/measure returned no footprint for the receptacle",
        ))
    elif max(receptacle_footprint["length_m"], receptacle_footprint["width_m"]) < MIN_RECEPTACLE_M:
        checks.append(_check(
            "receptacle_footprint", "unknown",
            {
                "prompt": receptacle_prompt,
                "length_m": round(receptacle_footprint["length_m"], 5),
                "width_m": round(receptacle_footprint["width_m"], 5),
            },
            {"min_extent_m": MIN_RECEPTACLE_M},
            "the measured receptacle footprint is too small to be an opening",
        ))
    else:
        receptacle_measured = True
        checks.append(_check(
            "receptacle_footprint", "pass",
            {
                "center_xyz": [round(float(v), 5) for v in receptacle_footprint["center_xyz"]],
                "length_m": round(receptacle_footprint["length_m"], 5),
                "width_m": round(receptacle_footprint["width_m"], 5),
                "heading_deg": round(receptacle_footprint["heading_deg"], 2),
                "top_z": receptacle_footprint["top_z"],
                "views": receptacle_footprint["views"],
            },
            {"prompt": receptacle_prompt},
        ))

    if not object_prompt_ok or object_footprint is None or not receptacle_measured:
        checks.append(_check(
            "in_footprint", "unknown", {"inside": None, "reason": "a footprint is missing"},
            {"margin_m": float(footprint_margin_m)},
        ))
    else:
        place = containment(object_footprint, receptacle_footprint, footprint_margin_m)
        checks.append(_check(
            "in_footprint", "pass" if place["inside"] else "fail", place,
            {"margin_m": round(max(0.0, float(footprint_margin_m)), 6)},
        ))

    return receptacle_measured


def evaluate_release_guard(
    *,
    rotation: Any,
    opening: Any,
    release_xyz: Any,
    object_payload: Any,
    receptacle_payload: Any,
    object_prompt: Any = None,
    receptacle_prompt: Any = None,
    camera: str = "cam_head",
    upright_tol_deg: float = UPRIGHT_TOL_DEG,
    support_tol_m: float = SUPPORT_TOL_M,
    footprint_margin_m: float = FOOTPRINT_MARGIN_M,
    support_geometry: SupportGeometry | str | None = None,
    cavity_depth_m: float | None = None,
    cavity_rim_z: float | None = None,
    container_drop_clearance_m: float = CONTAINER_DROP_CLEARANCE_M,
    support_anchor_xyz: Sequence[float] | None = None,
    engagement_distance_m: float | None = None,
    contact_engaged: bool | None = None,
    hanging_engage_tol_m: float = HANGING_ENGAGE_TOL_M,
    insertion_depth_m: float | None = None,
    target_depth_m: float | None = None,
    insertion_depth_slack_m: float = INSERTION_DEPTH_SLACK_M,
    lateral_error_m: float | None = None,
    axis_error_deg: float | None = None,
    insertion_lateral_tol_m: float = INSERTION_LATERAL_TOL_M,
    insertion_axis_tol_deg: float = INSERTION_AXIS_TOL_DEG,
    stage: str = "pre_release",
) -> dict[str, Any]:
    """Decide whether one ``place`` release may proceed, from measurements only.

    Specializes release predicates by generic ``support_geometry``:
    - ``planar``: retention + upright tilt (``<= upright_tol_deg``) + 2D footprint
      containment + planar support height band (``|z_rel - z_r| <= support_tol_m``).
    - ``container``: retention + 2D aperture footprint containment + 3D cavity height
      envelope (``[floor_z - support_tol_m, rim_z + container_drop_clearance_m]``),
      without requiring floor contact or strict 7 deg verticality.
    - ``hanging``: retention + 3D anchor engagement proximity + contact engagement,
      allowing non-vertical release orientation.
    - ``seated_insertion``: retention + verified seated insertion depth within slack +
      contact engagement (plus optional lateral/axis alignment when observed).

    Returns ``status`` ``"pass"``, ``"refused"`` (at least one measured predicate failed),
    or ``"provisional"`` (no predicate failed and at least one required channel is missing).
    The caller opens the gripper only on ``"pass"``.  No native action is taken here.
    """

    geometry = resolve_support_geometry(
        support_geometry=support_geometry,
        receptacle_payload=receptacle_payload,
        cavity_depth_m=cavity_depth_m,
        cavity_rim_z=cavity_rim_z,
        support_anchor_xyz=support_anchor_xyz,
        engagement_distance_m=engagement_distance_m,
        contact_engaged=contact_engaged,
        insertion_depth_m=insertion_depth_m,
        target_depth_m=target_depth_m,
    )

    checks: list[dict[str, Any]] = []
    object_footprint = footprint_of(object_payload)
    receptacle_footprint = footprint_of(receptacle_payload)
    release = _vector(release_xyz, 3)

    # -- retention (required for every support geometry) -------------------
    if opening is None or not _finite(opening):
        checks.append(_check(
            "holding", "unknown", {"opening": None},
            {"min_opening": GRIP_HOLD_OPENING_MIN}, "the gripper opening is unreadable",
        ))
    else:
        held = float(opening) >= GRIP_HOLD_OPENING_MIN
        checks.append(_check(
            "holding", "pass" if held else "fail",
            {"opening": round(float(opening), 4)},
            {"min_opening": GRIP_HOLD_OPENING_MIN},
        ))

    resolved_rim_z: float | None = None
    resolved_cavity_depth: float | None = None
    resolved_anchor: tuple[float, ...] | None = None

    if geometry is SupportGeometry.PLANAR:
        # -- upright -------------------------------------------------------
        angle = upright_axis_deg(rotation)
        if angle is None:
            checks.append(_check(
                "upright", "unknown", {"axis_deg": None},
                {"tol_deg": float(upright_tol_deg)}, "the end-effector rotation is unreadable",
            ))
        else:
            upright_ok = angle <= float(upright_tol_deg)
            axis = _pointing_axis(rotation)
            checks.append(_check(
                "upright", "pass" if upright_ok else "fail",
                {
                    "axis_deg": round(float(angle), 2),
                    "pointing_axis": [round(float(v), 4) for v in axis],
                    "source": "wrist_axis",
                },
                {"tol_deg": float(upright_tol_deg)},
            ))

        receptacle_measured = _check_footprint_pair(
            checks,
            object_payload=object_payload,
            receptacle_payload=receptacle_payload,
            object_prompt=object_prompt,
            receptacle_prompt=receptacle_prompt,
            object_footprint=object_footprint,
            receptacle_footprint=receptacle_footprint,
            footprint_margin_m=footprint_margin_m,
        )

        # -- planar support height -----------------------------------------
        seat_z = (
            receptacle_footprint["top_z"]
            if receptacle_measured and receptacle_footprint is not None
            else None
        )
        if release is None:
            checks.append(_check(
                "support_height", "unknown", {"release_z": None, "seat_z": seat_z},
                {"tol_m": float(support_tol_m)}, "the release plane is unreadable",
            ))
        elif seat_z is None:
            checks.append(_check(
                "support_height", "unknown",
                {"release_z": round(float(release[2]), 5), "seat_z": None},
                {"tol_m": float(support_tol_m)},
                "the receptacle measurement carries no support height (top_z)",
            ))
        else:
            delta = abs(float(release[2]) - float(seat_z))
            checks.append(_check(
                "support_height", "pass" if delta <= float(support_tol_m) else "fail",
                {
                    "release_z": round(float(release[2]), 5),
                    "seat_z": round(float(seat_z), 5),
                    "delta_m": round(delta, 5),
                },
                {"tol_m": float(support_tol_m)},
            ))

    elif geometry is SupportGeometry.CONTAINER:
        receptacle_measured = _check_footprint_pair(
            checks,
            object_payload=object_payload,
            receptacle_payload=receptacle_payload,
            object_prompt=object_prompt,
            receptacle_prompt=receptacle_prompt,
            object_footprint=object_footprint,
            receptacle_footprint=receptacle_footprint,
            footprint_margin_m=footprint_margin_m,
        )

        rim_z, floor_z, depth = _resolve_cavity_bounds(
            receptacle_footprint if receptacle_measured else None,
            receptacle_payload=receptacle_payload,
            cavity_rim_z=cavity_rim_z,
            cavity_depth_m=cavity_depth_m,
        )
        resolved_rim_z = rim_z
        resolved_cavity_depth = depth
        if release is None:
            checks.append(_check(
                "cavity_height", "unknown",
                {"release_z": None, "rim_z": rim_z, "floor_z": floor_z},
                {
                    "support_tol_m": float(support_tol_m),
                    "drop_clearance_m": float(container_drop_clearance_m),
                },
                "the release height is unreadable",
            ))
        elif rim_z is None or floor_z is None:
            checks.append(_check(
                "cavity_height", "unknown",
                {"release_z": round(float(release[2]), 5), "rim_z": None, "floor_z": None},
                {
                    "support_tol_m": float(support_tol_m),
                    "drop_clearance_m": float(container_drop_clearance_m),
                },
                "the container measurement carries no rim height",
            ))
        else:
            z_min = floor_z - float(support_tol_m)
            z_max = rim_z + float(container_drop_clearance_m)
            z_ok = z_min <= float(release[2]) <= z_max
            checks.append(_check(
                "cavity_height", "pass" if z_ok else "fail",
                {
                    "release_z": round(float(release[2]), 5),
                    "rim_z": round(rim_z, 5),
                    "floor_z": round(floor_z, 5),
                    "cavity_depth_m": round(depth, 5),
                },
                {
                    "z_min_m": round(z_min, 5),
                    "z_max_m": round(z_max, 5),
                    "support_tol_m": float(support_tol_m),
                    "drop_clearance_m": float(container_drop_clearance_m),
                },
            ))

    elif geometry is SupportGeometry.HANGING:
        anchor = _vector(support_anchor_xyz, 3)
        if anchor is None and receptacle_footprint is not None:
            anchor = receptacle_footprint["center_xyz"]
        resolved_anchor = anchor

        if _finite(engagement_distance_m) and float(engagement_distance_m) >= 0.0:
            dist: float | None = float(engagement_distance_m)
        elif release is not None and anchor is not None:
            dist = math.dist(release, anchor)
        else:
            dist = None

        if dist is None:
            checks.append(_check(
                "engagement_proximity", "unknown",
                {
                    "distance_m": None,
                    "release_xyz": None if release is None else [round(v, 5) for v in release],
                    "anchor_xyz": None if anchor is None else [round(v, 5) for v in anchor],
                },
                {"tol_m": float(hanging_engage_tol_m)},
                "support anchor or release position is unreadable",
            ))
        else:
            checks.append(_check(
                "engagement_proximity",
                "pass" if dist <= float(hanging_engage_tol_m) else "fail",
                {
                    "distance_m": round(dist, 5),
                    "release_xyz": None if release is None else [round(v, 5) for v in release],
                    "anchor_xyz": None if anchor is None else [round(v, 5) for v in anchor],
                },
                {"tol_m": float(hanging_engage_tol_m)},
            ))

        if isinstance(contact_engaged, bool):
            checks.append(_check(
                "contact_engaged", "pass" if contact_engaged else "fail",
                {"contact_engaged": contact_engaged},
                {"expected": True},
            ))
        else:
            checks.append(_check(
                "contact_engaged", "unknown",
                {"contact_engaged": None},
                {"expected": True},
                "engagement contact evidence is unavailable",
            ))

    elif geometry is SupportGeometry.SEATED_INSERTION:
        anchor = _vector(support_anchor_xyz, 3)
        if anchor is None and receptacle_footprint is not None:
            anchor = receptacle_footprint["center_xyz"]
        resolved_anchor = anchor

        if (
            not _finite(insertion_depth_m)
            or not _finite(target_depth_m)
            or float(target_depth_m) < 0.0
        ):
            checks.append(_check(
                "seated_depth", "unknown",
                {
                    "insertion_depth_m": (
                        round(float(insertion_depth_m), 5) if _finite(insertion_depth_m) else None
                    ),
                    "target_depth_m": (
                        round(float(target_depth_m), 5) if _finite(target_depth_m) else None
                    ),
                },
                {"depth_slack_m": float(insertion_depth_slack_m)},
                "measured insertion depth or target depth is unavailable",
            ))
        else:
            depth_val = float(insertion_depth_m)
            target_val = float(target_depth_m)
            required = max(0.0, target_val - float(insertion_depth_slack_m))
            checks.append(_check(
                "seated_depth", "pass" if depth_val >= required else "fail",
                {
                    "insertion_depth_m": round(depth_val, 5),
                    "target_depth_m": round(target_val, 5),
                    "required_depth_m": round(required, 5),
                },
                {"depth_slack_m": float(insertion_depth_slack_m)},
            ))

        if isinstance(contact_engaged, bool):
            checks.append(_check(
                "contact_engaged", "pass" if contact_engaged else "fail",
                {"contact_engaged": contact_engaged},
                {"expected": True},
            ))
        else:
            checks.append(_check(
                "contact_engaged", "unknown",
                {"contact_engaged": None},
                {"expected": True},
                "seated contact evidence is unavailable",
            ))

        if lateral_error_m is not None or axis_error_deg is not None:
            lat_ok: bool | None = None
            axis_ok: bool | None = None
            if lateral_error_m is not None:
                lat_ok = (
                    abs(float(lateral_error_m)) <= float(insertion_lateral_tol_m)
                    if _finite(lateral_error_m)
                    else None
                )
            if axis_error_deg is not None:
                axis_ok = (
                    abs(float(axis_error_deg)) <= float(insertion_axis_tol_deg)
                    if _finite(axis_error_deg)
                    else None
                )
            sub_gates: list[Gate] = []
            if lateral_error_m is not None:
                sub_gates.append(Gate(lat_ok))
            if axis_error_deg is not None:
                sub_gates.append(Gate(axis_ok))
            align_reduced = Gate.all(*sub_gates) if sub_gates else Gate(True)
            align_status = (
                "fail"
                if align_reduced.passed is False
                else "unknown"
                if align_reduced.passed is None
                else "pass"
            )
            checks.append(_check(
                "insertion_alignment", align_status,
                {
                    "lateral_error_m": (
                        round(abs(float(lateral_error_m)), 5) if _finite(lateral_error_m) else None
                    ),
                    "axis_error_deg": (
                        round(abs(float(axis_error_deg)), 2) if _finite(axis_error_deg) else None
                    ),
                },
                {
                    "lateral_tol_m": float(insertion_lateral_tol_m),
                    "axis_tol_deg": float(insertion_axis_tol_deg),
                },
            ))

    verdict = _verdict(checks, stage)
    verdict["support_geometry"] = geometry.value
    verdict["inputs"] = {
        "support_geometry": geometry.value,
        "object_prompt": object_prompt,
        "receptacle_prompt": receptacle_prompt,
        "camera": camera,
        "upright_tol_deg": float(upright_tol_deg),
        "support_tol_m": float(support_tol_m),
        "footprint_margin_m": float(footprint_margin_m),
        "container_drop_clearance_m": float(container_drop_clearance_m),
        "hanging_engage_tol_m": float(hanging_engage_tol_m),
        "insertion_depth_slack_m": float(insertion_depth_slack_m),
        "insertion_lateral_tol_m": float(insertion_lateral_tol_m),
        "insertion_axis_tol_deg": float(insertion_axis_tol_deg),
    }
    verdict["measurements"] = {
        "object": measurement_summary(object_payload),
        "receptacle": measurement_summary(receptacle_payload),
    }
    # Kept out of the JSON log by guard_evidence(); used for post-release re-check.
    verdict["_object_footprint"] = object_footprint
    verdict["_receptacle_footprint"] = receptacle_footprint
    verdict["_support_geometry"] = geometry.value
    verdict["_cavity_rim_z"] = resolved_rim_z
    verdict["_cavity_depth_m"] = resolved_cavity_depth
    verdict["_support_anchor_xyz"] = resolved_anchor
    verdict["_target_depth_m"] = float(target_depth_m) if _finite(target_depth_m) else None
    return verdict


def _append_post_object_footprint(
    checks: list[dict[str, Any]],
    *,
    object_payload: Any,
    object_prompt: Any,
) -> dict[str, Any] | None:
    prompt_ok = isinstance(object_prompt, str) and bool(object_prompt.strip())
    footprint = footprint_of(object_payload) if prompt_ok else None
    if not prompt_ok:
        checks.append(_check(
            "object_footprint", "unknown", {"found": False, "prompt": None},
            {"prompt": "object"}, "no object text prompt was given to re-locate the object",
        ))
    elif footprint is None:
        checks.append(_check(
            "object_footprint", "unknown",
            {"found": False, "prompt": object_prompt,
             "measurement": measurement_summary(object_payload)},
            {"prompt": object_prompt},
            "the object is not measurable after the release (occluded or fallen out of view)",
        ))
    else:
        checks.append(_check(
            "object_footprint", "pass",
            {
                "center_xyz": [round(float(v), 5) for v in footprint["center_xyz"]],
                "length_m": round(footprint["length_m"], 5),
                "width_m": round(footprint["width_m"], 5),
                "heading_deg": round(footprint["heading_deg"], 2),
                "views": footprint["views"],
            },
            {"prompt": object_prompt},
        ))
    return footprint


def evaluate_landing_guard(
    *,
    object_payload: Any,
    receptacle_footprint: Any,
    previous_footprint: Any,
    seat_z: Any,
    object_prompt: Any = None,
    camera: str = "cam_head",
    margin_m: float = FOOTPRINT_MARGIN_M,
    min_above_seat_m: float = MIN_ABOVE_SEAT_M,
    support_geometry: SupportGeometry | str | None = None,
    cavity_rim_z: Any = None,
    cavity_depth_m: Any = None,
    support_tol_m: float = SUPPORT_TOL_M,
    container_drop_clearance_m: float = CONTAINER_DROP_CLEARANCE_M,
    support_anchor_xyz: Sequence[float] | None = None,
    hanging_drop_tol_m: float = HANGING_DROP_TOL_M,
    hanging_landing_xy_tol_m: float = HANGING_LANDING_XY_TOL_M,
    insertion_depth_m: float | None = None,
    target_depth_m: float | None = None,
    insertion_depth_slack_m: float = INSERTION_DEPTH_SLACK_M,
    insertion_retention_tol_m: float = INSERTION_RETENTION_TOL_M,
    contact_engaged: bool | None = None,
    stage: str = "post_release",
) -> dict[str, Any]:
    """Re-check one released object after withdrawal under the active support geometry.

    - ``planar``: ``object_footprint``, ``in_footprint``, ``standing_shape``, ``above_seat``.
    - ``container``: ``object_footprint``, ``in_footprint``, ``cavity_containment``
      (no upright standing or above-rim height requirement).
    - ``hanging``: ``object_footprint``, ``hanging_retention`` (horizontal proximity and
      bounded settle relative to the elevated support anchor).
    - ``seated_insertion``: ``seated_depth`` / ``contact_engaged`` (when observed) and/or
      ``seated_retention`` (post-withdrawal 3D proximity to the seated reference).
    """

    geometry = resolve_support_geometry(
        support_geometry=support_geometry,
        cavity_depth_m=cavity_depth_m,
        cavity_rim_z=cavity_rim_z,
        support_anchor_xyz=support_anchor_xyz,
        contact_engaged=contact_engaged,
        insertion_depth_m=insertion_depth_m,
        target_depth_m=target_depth_m,
    )
    checks: list[dict[str, Any]] = []
    footprint: dict[str, Any] | None = None

    if geometry is SupportGeometry.PLANAR:
        footprint = _append_post_object_footprint(
            checks, object_payload=object_payload, object_prompt=object_prompt,
        )
        # land in the receptacle
        if footprint is None or not isinstance(receptacle_footprint, dict):
            checks.append(_check(
                "in_footprint", "unknown", {"inside": None, "reason": "a footprint is missing"},
                {"margin_m": float(margin_m)},
            ))
        else:
            place = containment(footprint, receptacle_footprint, margin_m)
            checks.append(_check(
                "in_footprint", "pass" if place["inside"] else "fail", place,
                {"margin_m": round(max(0.0, float(margin_m)), 6)},
            ))

        # shape-relative standing test
        if footprint is None or not isinstance(previous_footprint, dict):
            checks.append(_check(
                "standing_shape", "unknown",
                {"ratio": None, "previous_ratio": None, "reason": "a footprint is missing"},
                {
                    "ratio_factor": STANDING_RATIO_FACTOR,
                    "ratio_slack": STANDING_RATIO_SLACK,
                },
            ))
        else:
            ratio = aspect_ratio(footprint)
            previous_ratio = aspect_ratio(previous_footprint)
            bound = max(
                STANDING_RATIO_FACTOR * previous_ratio,
                previous_ratio + STANDING_RATIO_SLACK,
            )
            checks.append(_check(
                "standing_shape", "pass" if ratio <= bound else "fail",
                {
                    "ratio": round(ratio, 4),
                    "previous_ratio": round(previous_ratio, 4),
                },
                {
                    "ratio_factor": STANDING_RATIO_FACTOR,
                    "ratio_slack": STANDING_RATIO_SLACK,
                },
            ))

        # above the measured seat
        if footprint is None or not _finite(seat_z) or footprint.get("top_z") is None:
            checks.append(_check(
                "above_seat", "unknown",
                {
                    "top_z": None if footprint is None else footprint.get("top_z"),
                    "seat_z": float(seat_z) if _finite(seat_z) else None,
                },
                {"min_above_seat_m": float(min_above_seat_m)},
            ))
        else:
            above = float(footprint["top_z"]) - float(seat_z)
            checks.append(_check(
                "above_seat", "pass" if above >= float(min_above_seat_m) else "fail",
                {
                    "top_z": round(float(footprint["top_z"]), 5),
                    "seat_z": round(float(seat_z), 5),
                    "above_seat_m": round(above, 5),
                },
                {"min_above_seat_m": float(min_above_seat_m)},
            ))

    elif geometry is SupportGeometry.CONTAINER:
        footprint = _append_post_object_footprint(
            checks, object_payload=object_payload, object_prompt=object_prompt,
        )
        if footprint is None or not isinstance(receptacle_footprint, dict):
            checks.append(_check(
                "in_footprint", "unknown", {"inside": None, "reason": "a footprint is missing"},
                {"margin_m": float(margin_m)},
            ))
        else:
            place = containment(footprint, receptacle_footprint, margin_m)
            checks.append(_check(
                "in_footprint", "pass" if place["inside"] else "fail", place,
                {"margin_m": round(max(0.0, float(margin_m)), 6)},
            ))

        rim_z, floor_z, depth = _resolve_cavity_bounds(
            receptacle_footprint if isinstance(receptacle_footprint, dict) else None,
            cavity_rim_z=cavity_rim_z,
            cavity_depth_m=cavity_depth_m,
            fallback_rim_z=seat_z,
        )
        if footprint is None or rim_z is None or floor_z is None:
            checks.append(_check(
                "cavity_containment", "unknown",
                {
                    "object_z": None if footprint is None else footprint["center_xyz"][2],
                    "rim_z": rim_z,
                    "floor_z": floor_z,
                },
                {
                    "support_tol_m": float(support_tol_m),
                    "drop_clearance_m": float(container_drop_clearance_m),
                },
            ))
        else:
            obj_z = float(footprint["center_xyz"][2])
            z_min = floor_z - float(support_tol_m)
            z_max = rim_z + float(container_drop_clearance_m)
            z_ok = z_min <= obj_z <= z_max
            checks.append(_check(
                "cavity_containment", "pass" if z_ok else "fail",
                {
                    "object_z": round(obj_z, 5),
                    "rim_z": round(rim_z, 5),
                    "floor_z": round(floor_z, 5),
                    "cavity_depth_m": round(depth, 5),
                },
                {
                    "z_min_m": round(z_min, 5),
                    "z_max_m": round(z_max, 5),
                },
            ))

    elif geometry is SupportGeometry.HANGING:
        footprint = _append_post_object_footprint(
            checks, object_payload=object_payload, object_prompt=object_prompt,
        )
        anchor = _vector(support_anchor_xyz, 3)
        if anchor is None and isinstance(receptacle_footprint, dict):
            anchor = _vector(receptacle_footprint.get("center_xyz"), 3)
        if footprint is None or anchor is None:
            checks.append(_check(
                "hanging_retention", "unknown",
                {
                    "xy_dist_m": None,
                    "z_drop_m": None,
                    "anchor_xyz": None if anchor is None else [round(v, 5) for v in anchor],
                },
                {
                    "xy_tol_m": float(hanging_landing_xy_tol_m),
                    "drop_tol_m": float(hanging_drop_tol_m),
                },
            ))
        else:
            xy_dist = math.hypot(
                float(footprint["center_xyz"][0]) - anchor[0],
                float(footprint["center_xyz"][1]) - anchor[1],
            )
            ref_z = (
                float(footprint["top_z"])
                if footprint.get("top_z") is not None
                else float(footprint["center_xyz"][2])
            )
            z_drop = anchor[2] - ref_z
            retained = (
                xy_dist <= float(hanging_landing_xy_tol_m)
                and -float(hanging_drop_tol_m) <= z_drop <= float(hanging_drop_tol_m)
            )
            checks.append(_check(
                "hanging_retention", "pass" if retained else "fail",
                {
                    "xy_dist_m": round(xy_dist, 5),
                    "z_drop_m": round(z_drop, 5),
                    "ref_z": round(ref_z, 5),
                    "anchor_xyz": [round(v, 5) for v in anchor],
                },
                {
                    "xy_tol_m": float(hanging_landing_xy_tol_m),
                    "drop_tol_m": float(hanging_drop_tol_m),
                },
            ))

    elif geometry is SupportGeometry.SEATED_INSERTION:
        has_direct_evidence = False
        if insertion_depth_m is not None or target_depth_m is not None:
            if (
                _finite(insertion_depth_m)
                and _finite(target_depth_m)
                and float(target_depth_m) >= 0.0
            ):
                has_direct_evidence = True
                depth_val = float(insertion_depth_m)
                target_val = float(target_depth_m)
                required = max(0.0, target_val - float(insertion_depth_slack_m))
                checks.append(_check(
                    "seated_depth", "pass" if depth_val >= required else "fail",
                    {
                        "insertion_depth_m": round(depth_val, 5),
                        "target_depth_m": round(target_val, 5),
                        "required_depth_m": round(required, 5),
                    },
                    {"depth_slack_m": float(insertion_depth_slack_m)},
                ))
            elif insertion_depth_m is not None:
                checks.append(_check(
                    "seated_depth", "unknown",
                    {"insertion_depth_m": None, "target_depth_m": target_depth_m},
                    {"depth_slack_m": float(insertion_depth_slack_m)},
                ))
        if isinstance(contact_engaged, bool):
            has_direct_evidence = True
            checks.append(_check(
                "contact_engaged", "pass" if contact_engaged else "fail",
                {"contact_engaged": contact_engaged},
                {"expected": True},
            ))

        prompt_ok = object_prompt is None or (
            isinstance(object_prompt, str) and bool(object_prompt.strip())
        )
        footprint = footprint_of(object_payload) if prompt_ok else None
        reference_xyz = (
            _vector(previous_footprint.get("center_xyz"), 3)
            if isinstance(previous_footprint, dict)
            else None
        )
        if reference_xyz is None:
            reference_xyz = _vector(support_anchor_xyz, 3)
        if reference_xyz is None and isinstance(receptacle_footprint, dict):
            reference_xyz = _vector(receptacle_footprint.get("center_xyz"), 3)

        if footprint is not None and reference_xyz is not None:
            checks.append(_check(
                "object_footprint", "pass",
                {
                    "center_xyz": [round(float(v), 5) for v in footprint["center_xyz"]],
                    "length_m": round(footprint["length_m"], 5),
                    "width_m": round(footprint["width_m"], 5),
                    "heading_deg": round(footprint["heading_deg"], 2),
                    "views": footprint["views"],
                },
                {"prompt": object_prompt or "object"},
            ))
            shift = math.dist(footprint["center_xyz"], reference_xyz)
            checks.append(_check(
                "seated_retention",
                "pass" if shift <= float(insertion_retention_tol_m) else "fail",
                {
                    "shift_m": round(shift, 5),
                    "reference_xyz": [round(v, 5) for v in reference_xyz],
                },
                {"tol_m": float(insertion_retention_tol_m)},
            ))
        elif not has_direct_evidence:
            checks.append(_check(
                "seated_retention", "unknown",
                {"shift_m": None, "reference_xyz": None},
                {"tol_m": float(insertion_retention_tol_m)},
                "no post-release seated depth, contact, or visual retention evidence available",
            ))

    verdict = _verdict(checks, stage)
    verdict["support_geometry"] = geometry.value
    verdict["inputs"] = {
        "support_geometry": geometry.value,
        "object_prompt": object_prompt,
        "camera": camera,
        "margin_m": float(margin_m),
        "min_above_seat_m": float(min_above_seat_m),
        "support_tol_m": float(support_tol_m),
        "container_drop_clearance_m": float(container_drop_clearance_m),
        "hanging_drop_tol_m": float(hanging_drop_tol_m),
        "hanging_landing_xy_tol_m": float(hanging_landing_xy_tol_m),
        "insertion_depth_slack_m": float(insertion_depth_slack_m),
        "insertion_retention_tol_m": float(insertion_retention_tol_m),
    }
    verdict["measurements"] = {"object": measurement_summary(object_payload)}
    verdict["_object_footprint"] = footprint
    return verdict


@dataclass(frozen=True, slots=True)
class HostGuardPolicy:
    """Placement enablement, support geometry default, and tolerances set by the host."""

    release_guard: bool = False
    upright_tol_deg: float = UPRIGHT_TOL_DEG
    support_tol_m: float = SUPPORT_TOL_M
    footprint_margin_m: float = FOOTPRINT_MARGIN_M
    support_geometry: SupportGeometry | str | None = None
    container_drop_clearance_m: float = CONTAINER_DROP_CLEARANCE_M
    hanging_engage_tol_m: float = HANGING_ENGAGE_TOL_M
    hanging_drop_tol_m: float = HANGING_DROP_TOL_M
    hanging_landing_xy_tol_m: float = HANGING_LANDING_XY_TOL_M
    insertion_depth_slack_m: float = INSERTION_DEPTH_SLACK_M
    insertion_lateral_tol_m: float = INSERTION_LATERAL_TOL_M
    insertion_axis_tol_deg: float = INSERTION_AXIS_TOL_DEG
    insertion_retention_tol_m: float = INSERTION_RETENTION_TOL_M

    def __post_init__(self) -> None:
        if not isinstance(self.release_guard, bool):
            raise ValueError("release_guard policy must be a boolean")
        object.__setattr__(
            self, "support_geometry", normalize_support_geometry(self.support_geometry),
        )
        for name in (
            "upright_tol_deg",
            "support_tol_m",
            "footprint_margin_m",
            "container_drop_clearance_m",
            "hanging_engage_tol_m",
            "hanging_drop_tol_m",
            "hanging_landing_xy_tol_m",
            "insertion_depth_slack_m",
            "insertion_lateral_tol_m",
            "insertion_axis_tol_deg",
            "insertion_retention_tol_m",
        ):
            value = getattr(self, name)
            if not _finite(value) or float(value) < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, float(value))

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> HostGuardPolicy:
        """Read the host pin. An unset pin leaves the guard disabled."""

        source = os.environ if environ is None else environ
        value = source.get(RELEASE_GUARD_ENV, "").strip().lower()
        if value in {"", "0", "off", "false", "no"}:
            return cls()
        if value in {"1", "on", "true", "yes"}:
            return cls(release_guard=True)
        raise ValueError(f"{RELEASE_GUARD_ENV} must be a boolean pin")


@dataclass(frozen=True, slots=True)
class GuardObservation:
    """One read-only host observation. Missing values remain evidence gaps."""

    rotation: Any = None
    opening: float | None = None
    object_payload: Any = None
    receptacle_payload: Any = None
    object_prompt: str | None = None
    receptacle_prompt: str | None = None
    camera: str = "cam_head"
    release_xyz: Sequence[float] | None = None
    support_geometry: SupportGeometry | str | None = None
    cavity_depth_m: float | None = None
    cavity_rim_z: float | None = None
    support_anchor_xyz: Sequence[float] | None = None
    engagement_distance_m: float | None = None
    contact_engaged: bool | None = None
    insertion_depth_m: float | None = None
    target_depth_m: float | None = None
    lateral_error_m: float | None = None
    axis_error_deg: float | None = None


@dataclass(frozen=True, slots=True)
class PlacementGuard:
    """Bind one trusted policy and read-only observation callback to a device.

    Set ``device.placement_guard`` or ``backend.placement_guard`` to this object
    before exposing the mechanism. The callback receives (stage, arm, release_xyz).
    Stages are preflight, pre_release, and post_release. The two release checks use
    the planned and measured release positions respectively. The host can supply
    a measured release_xyz in the pre_release observation.
    """

    policy: HostGuardPolicy
    observe: Callable[[str, str, Sequence[float] | None], GuardObservation] | None = None
    enforce: bool = True
    audit: Callable[[dict[str, Any]], None] | None = None

    def _observe(self, stage: str, arm: str, xyz: Sequence[float] | None) -> GuardObservation:
        if self.observe is None:
            return GuardObservation()
        try:
            observation = self.observe(stage, arm, xyz)
        except (AttributeError, NameError, SyntaxError, ImportError, TypeError):
            # Surface programming bugs loudly instead of masking them as provisional sensor gaps.
            raise
        except Exception as exc:  # Observation failures are evidence gaps.
            if type(exc).__name__ == "EpisodeFinished":
                raise
            return GuardObservation()
        return observation if isinstance(observation, GuardObservation) else GuardObservation()

    def check_release(self, stage: str, arm: str, xyz: Sequence[float] | None) -> dict[str, Any]:
        """Read fresh release evidence using the pinned tolerances."""

        obs = self._observe(stage, arm, xyz)
        measured_xyz = obs.release_xyz if stage == "pre_release" else None
        geometry = resolve_support_geometry(
            support_geometry=obs.support_geometry,
            policy_geometry=self.policy.support_geometry,
            receptacle_payload=obs.receptacle_payload,
            cavity_depth_m=obs.cavity_depth_m,
            cavity_rim_z=obs.cavity_rim_z,
            support_anchor_xyz=obs.support_anchor_xyz,
            engagement_distance_m=obs.engagement_distance_m,
            contact_engaged=obs.contact_engaged,
            insertion_depth_m=obs.insertion_depth_m,
            target_depth_m=obs.target_depth_m,
        )
        decision = evaluate_release_guard(
            rotation=obs.rotation,
            opening=obs.opening,
            release_xyz=measured_xyz if measured_xyz is not None else xyz,
            object_payload=obs.object_payload,
            receptacle_payload=obs.receptacle_payload,
            object_prompt=obs.object_prompt,
            receptacle_prompt=obs.receptacle_prompt,
            camera=obs.camera,
            upright_tol_deg=self.policy.upright_tol_deg,
            support_tol_m=self.policy.support_tol_m,
            footprint_margin_m=self.policy.footprint_margin_m,
            support_geometry=geometry,
            cavity_depth_m=obs.cavity_depth_m,
            cavity_rim_z=obs.cavity_rim_z,
            container_drop_clearance_m=self.policy.container_drop_clearance_m,
            support_anchor_xyz=obs.support_anchor_xyz,
            engagement_distance_m=obs.engagement_distance_m,
            contact_engaged=obs.contact_engaged,
            hanging_engage_tol_m=self.policy.hanging_engage_tol_m,
            insertion_depth_m=obs.insertion_depth_m,
            target_depth_m=obs.target_depth_m,
            insertion_depth_slack_m=self.policy.insertion_depth_slack_m,
            lateral_error_m=obs.lateral_error_m,
            axis_error_deg=obs.axis_error_deg,
            insertion_lateral_tol_m=self.policy.insertion_lateral_tol_m,
            insertion_axis_tol_deg=self.policy.insertion_axis_tol_deg,
            stage=stage,
        )
        if self.audit is not None and stage == "preflight":
            self.audit({
                "stage": stage, "arm": arm, "status": decision["status"],
                "vetoed": self.enforce and decision["status"] != "pass", "applied": False,
            })
        return decision

    def check_landing(self, arm: str, release: Mapping[str, Any]) -> dict[str, Any]:
        """Re-observe the released object against the last measured support geometry."""

        obs = self._observe("post_release", arm, None)
        receptacle = release.get("_receptacle_footprint")
        geometry = resolve_support_geometry(
            support_geometry=obs.support_geometry,
            policy_geometry=release.get("_support_geometry") or self.policy.support_geometry,
            receptacle_payload=obs.receptacle_payload,
            cavity_depth_m=obs.cavity_depth_m,
            cavity_rim_z=obs.cavity_rim_z,
            support_anchor_xyz=obs.support_anchor_xyz,
            engagement_distance_m=obs.engagement_distance_m,
            contact_engaged=obs.contact_engaged,
            insertion_depth_m=obs.insertion_depth_m,
            target_depth_m=obs.target_depth_m,
        )
        return evaluate_landing_guard(
            object_payload=obs.object_payload,
            receptacle_footprint=receptacle,
            previous_footprint=release.get("_object_footprint"),
            seat_z=read_field(receptacle, "top_z"),
            object_prompt=obs.object_prompt,
            camera=obs.camera,
            margin_m=self.policy.footprint_margin_m,
            support_geometry=geometry,
            cavity_rim_z=(
                obs.cavity_rim_z if obs.cavity_rim_z is not None else release.get("_cavity_rim_z")
            ),
            cavity_depth_m=(
                obs.cavity_depth_m
                if obs.cavity_depth_m is not None
                else release.get("_cavity_depth_m")
            ),
            support_tol_m=self.policy.support_tol_m,
            container_drop_clearance_m=self.policy.container_drop_clearance_m,
            support_anchor_xyz=(
                obs.support_anchor_xyz
                if obs.support_anchor_xyz is not None
                else release.get("_support_anchor_xyz")
            ),
            hanging_drop_tol_m=self.policy.hanging_drop_tol_m,
            hanging_landing_xy_tol_m=self.policy.hanging_landing_xy_tol_m,
            insertion_depth_m=obs.insertion_depth_m,
            target_depth_m=(
                obs.target_depth_m
                if obs.target_depth_m is not None
                else release.get("_target_depth_m")
            ),
            insertion_depth_slack_m=self.policy.insertion_depth_slack_m,
            insertion_retention_tol_m=self.policy.insertion_retention_tol_m,
            contact_engaged=obs.contact_engaged,
        )


def placement_guard_for(device: Any) -> PlacementGuard | None:
    """Resolve placement policy from the trusted device binding or the host environment."""

    guard = getattr(device, "placement_guard", None)
    if guard is None:
        guard = PlacementGuard(HostGuardPolicy.from_env())
    elif not isinstance(guard, PlacementGuard):
        raise TypeError("device.placement_guard must be a PlacementGuard")
    return guard if guard.policy.release_guard else None


def guard_evidence(decisions: Sequence[Mapping[str, Any]], *, released: bool) -> dict[str, Any]:
    """Attach guard decisions to a mechanism result without exposing private geometry."""

    if not decisions:
        return {}
    public = [
        {key: value for key, value in decision.items() if not key.startswith("_")}
        for decision in decisions
    ]
    last = public[-1]
    return {
        "code": last["code"],
        "status": last["status"],
        "needs": last["needs"],
        "clear_with": last["clear_with"],
        "evidence_gap": last["evidence_gap"],
        "release_guard": last,
        "guard_decisions": public,
        "released": released,
        "provisional": last["status"] == "provisional",
    }


__all__ = [
    "CONTAINER_DROP_CLEARANCE_M",
    "FOOTPRINT_MARGIN_M",
    "GRIP_HOLD_OPENING_MIN",
    "HANGING_DROP_TOL_M",
    "HANGING_ENGAGE_TOL_M",
    "HANGING_LANDING_XY_TOL_M",
    "INSERTION_AXIS_TOL_DEG",
    "INSERTION_DEPTH_SLACK_M",
    "INSERTION_LATERAL_TOL_M",
    "INSERTION_RETENTION_TOL_M",
    "MIN_ABOVE_SEAT_M",
    "MIN_RECEPTACLE_M",
    "NEEDS",
    "RELEASE_GUARD_CODE",
    "RELEASE_GUARD_ENV",
    "STANDING_RATIO_FACTOR",
    "STANDING_RATIO_SLACK",
    "SUPPORT_GEOMETRIES",
    "SUPPORT_TOL_M",
    "UPRIGHT_TOL_DEG",
    "GuardObservation",
    "HostGuardPolicy",
    "PlacementGuard",
    "SupportGeometry",
    "aspect_ratio",
    "cavity_containment",
    "containment",
    "evaluate_landing_guard",
    "evaluate_release_guard",
    "footprint_of",
    "guard_evidence",
    "measurement_summary",
    "normalize_support_geometry",
    "placement_guard_for",
    "release_point",
    "resolve_support_geometry",
    "upright_axis_deg",
]
