"""Clean-room synthetic fixtures for geometry-typed PlacementGuard & strong Kleene gates.

Verifies all four generic support geometry families:
1. ``planar``: flat support plane with upright vertical tilt & floor height band.
2. ``container``: volumetric cavity / open-top enclosure drop-in without bottom contact
   or strict 7 deg verticality.
3. ``hanging``: elevated rod/peg engagement allowing non-vertical release orientation.
4. ``seated_insertion``: verified depth & contact seating along arbitrary insertion axes.

Each family is tested across valid geometric sweeps (asserting zero false rejection /
zero deadlock) as well as genuine blind, mid-air, off-target, empty-gripper, and failed
landing cases (asserting strict refusal or provisional hold under strong Kleene logic).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from longmech.evidence import Gate, Sighting, evaluate
from longmech.runtime.guards import (
    CONTAINER_DROP_CLEARANCE_M,
    HANGING_DROP_TOL_M,
    HANGING_ENGAGE_TOL_M,
    INSERTION_AXIS_TOL_DEG,
    INSERTION_DEPTH_SLACK_M,
    INSERTION_LATERAL_TOL_M,
    INSERTION_RETENTION_TOL_M,
    SUPPORT_TOL_M,
    UPRIGHT_TOL_DEG,
    GuardObservation,
    HostGuardPolicy,
    PlacementGuard,
    SupportGeometry,
    evaluate_release_guard,
)


def _rotation_with_tilt(tilt_deg: float, azimuth_deg: float = 0.0) -> tuple[tuple[float, ...], ...]:
    """Build a right-handed 3x3 wrist rotation whose pointing axis (col 0) tilts from -Z."""

    theta = math.radians(tilt_deg)
    phi = math.radians(azimuth_deg)
    # Column 0 = pointing axis: at tilt=0 -> (0, 0, -1); at tilt=90 -> (cos phi, sin phi, 0).
    c0 = np.array([
        math.sin(theta) * math.cos(phi),
        math.sin(theta) * math.sin(phi),
        -math.cos(theta),
    ])
    ref = np.array([0.0, 1.0, 0.0]) if abs(c0[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    c1 = np.cross(ref, c0)
    c1 /= np.linalg.norm(c1)
    c2 = np.cross(c0, c1)
    mat = np.column_stack([c0, c1, c2])
    return tuple(tuple(float(v) for v in row) for row in mat)


def _sighting(
    xyz: tuple[float, float, float],
    *,
    width_m: float = 0.025,
    length_m: float = 0.070,
    heading_deg: float = 0.0,
    top_z: float | None = None,
) -> Sighting:
    return Sighting(
        True,
        xyz,
        heading_deg,
        width_m,
        length_m,
        xyz[2] + 0.03 if top_z is None else top_z,
        {"views": 2},
    )


def _run_three_stage(guard: PlacementGuard, planned_xyz: tuple[float, float, float]):
    """Run preflight -> pre_release -> post_release through a PlacementGuard."""

    preflight = guard.check_release("preflight", "right", planned_xyz)
    if preflight["status"] != "pass":
        return [preflight]
    pre_release = guard.check_release("pre_release", "right", planned_xyz)
    if pre_release["status"] != "pass":
        return [preflight, pre_release]
    post_release = guard.check_landing("right", pre_release)
    return [preflight, pre_release, post_release]


def test_planar_family_sweep_passes_valid_and_blocks_invalid():
    """Planar support passes upright releases within 7 deg / 20 mm and blocks tilt/mid-air."""

    seat_z = 0.75
    receptacle = _sighting(
        (0.15, 0.02, seat_z), width_m=0.08, length_m=0.12, heading_deg=25.0, top_z=seat_z,
    )
    passed = 0
    for tilt_deg in (0.0, 2.5, 5.0, UPRIGHT_TOL_DEG - 0.1):
        for dz_m in (-SUPPORT_TOL_M + 0.002, 0.0, SUPPORT_TOL_M - 0.002):
            for offset_u in (-0.03, 0.0, 0.03):
                theta = math.radians(25.0)
                ox = 0.15 + offset_u * math.cos(theta)
                oy = 0.02 + offset_u * math.sin(theta)
                rel_xyz = (ox, oy, seat_z + dz_m)

                def observe(stage, _arm, _xyz, _t=tilt_deg, _ox=ox, _oy=oy, _r=rel_xyz):
                    return GuardObservation(
                        rotation=_rotation_with_tilt(_t),
                        opening=0.35,
                        object_payload=_sighting((_ox, _oy, seat_z + 0.02), top_z=seat_z + 0.06),
                        receptacle_payload=receptacle,
                        object_prompt="workpiece",
                        receptacle_prompt="support_plane",
                        release_xyz=_r if stage == "pre_release" else None,
                    )

                guard = PlacementGuard(HostGuardPolicy(release_guard=True), observe)
                decisions = _run_three_stage(guard, rel_xyz)
                assert [d["status"] for d in decisions] == ["pass", "pass", "pass"]
                assert all(d["support_geometry"] == "planar" for d in decisions)
                passed += 1
    assert passed == 36

    # Invalid planar drops: tilted, mid-air, off-target, empty gripper, blind (missing perception).
    base = dict(
        rotation=_rotation_with_tilt(0.0),
        opening=0.35,
        release_xyz=(0.15, 0.02, seat_z),
        object_payload=_sighting((0.15, 0.02, seat_z + 0.02), top_z=seat_z + 0.06),
        receptacle_payload=receptacle,
        object_prompt="workpiece",
        receptacle_prompt="support_plane",
    )
    tilted = evaluate_release_guard(**(base | {"rotation": _rotation_with_tilt(15.0)}))
    midair = evaluate_release_guard(**(base | {"release_xyz": (0.15, 0.02, seat_z + 0.06)}))
    outside = evaluate_release_guard(**(base | {"object_payload": _sighting((0.40, 0.02, seat_z))}))
    empty = evaluate_release_guard(**(base | {"opening": 0.0}))
    blind = evaluate_release_guard(**(base | {"receptacle_payload": None}))
    assert tilted["status"] == "refused"
    assert midair["status"] == "refused"
    assert outside["status"] == "refused"
    assert empty["status"] == "refused"
    assert blind["status"] == "provisional"


def test_container_family_zero_deadlock_and_blocks_blind_or_midair_drops():
    """Volumetric cavity drop-ins pass across oblique tilts and interior/rim heights."""

    rim_z = 0.92
    cavity_depth = 0.16
    floor_z = rim_z - cavity_depth  # 0.76 m
    cavity = _sighting(
        (0.20, -0.05, rim_z - cavity_depth / 2.0),
        width_m=0.14,
        length_m=0.18,
        heading_deg=-30.0,
        top_z=rim_z,
    )

    # Sweep tilts (0..90 deg) and heights from cavity interior up to rim drop clearance.
    passed = 0
    planar_would_reject = 0
    heights = (
        floor_z + 0.01,
        floor_z + 0.08,
        rim_z,
        rim_z + CONTAINER_DROP_CLEARANCE_M - 0.01,
    )
    for tilt_deg in (0.0, 35.0, 65.0, 90.0):
        for rel_z in heights:
            rel_xyz = (0.20, -0.05, rel_z)
            # Confirm planar-only guard would falsely deadlock on tilted or deep-interior releases.
            planar_dec = evaluate_release_guard(
                rotation=_rotation_with_tilt(tilt_deg),
                opening=0.30,
                release_xyz=rel_xyz,
                object_payload=_sighting((0.20, -0.05, rel_z), top_z=rel_z + 0.03),
                receptacle_payload=cavity,
                object_prompt="workpiece",
                receptacle_prompt="cavity",
                support_geometry=SupportGeometry.PLANAR,
            )
            if planar_dec["status"] == "refused":
                planar_would_reject += 1

            def observe(stage, _arm, _xyz, _t=tilt_deg, _z=rel_z, _r=rel_xyz):
                # Post-release object may rest flat on its side at the cavity bottom (below rim_z).
                if stage == "post_release":
                    obj = _sighting(
                        (0.20, -0.05, floor_z + 0.02),
                        width_m=0.065,
                        length_m=0.070,
                        top_z=floor_z + 0.04,
                    )
                else:
                    obj = _sighting((0.20, -0.05, _z), top_z=_z + 0.03)
                return GuardObservation(
                    rotation=_rotation_with_tilt(_t),
                    opening=0.30,
                    object_payload=obj,
                    receptacle_payload=cavity,
                    object_prompt="workpiece",
                    receptacle_prompt="cavity",
                    release_xyz=_r if stage == "pre_release" else None,
                    cavity_depth_m=cavity_depth,
                )

            guard = PlacementGuard(HostGuardPolicy(release_guard=True), observe)
            decisions = _run_three_stage(guard, rel_xyz)
            assert [d["status"] for d in decisions] == ["pass", "pass", "pass"]
            assert all(d["support_geometry"] == "container" for d in decisions)
            passed += 1

    assert passed == 16
    assert planar_would_reject >= 12  # Demonstrates deadlock elimination vs planar-only guard.

    # Genuine bad container drops MUST be blocked.
    base = dict(
        rotation=_rotation_with_tilt(60.0),
        opening=0.30,
        release_xyz=(0.20, -0.05, rim_z + 0.02),
        object_payload=_sighting((0.20, -0.05, rim_z + 0.02)),
        receptacle_payload=cavity,
        object_prompt="workpiece",
        receptacle_prompt="cavity",
        cavity_depth_m=cavity_depth,
    )
    # Mid-air drop well above rim clearance -> refused.
    midair = evaluate_release_guard(
        **(base | {"release_xyz": (0.20, -0.05, rim_z + CONTAINER_DROP_CLEARANCE_M + 0.08)})
    )
    assert midair["status"] == "refused" and midair["needs"] == "cavity_height"
    # Below cavity floor -> refused.
    below = evaluate_release_guard(
        **(base | {"release_xyz": (0.20, -0.05, floor_z - SUPPORT_TOL_M - 0.05)})
    )
    assert below["status"] == "refused" and below["needs"] == "cavity_height"
    # Horizontally outside aperture -> refused.
    off_target = evaluate_release_guard(
        **(base | {"object_payload": _sighting((0.45, -0.05, rim_z))})
    )
    assert off_target["status"] == "refused" and off_target["needs"] == "in_footprint"
    # Empty gripper -> refused.
    empty = evaluate_release_guard(**(base | {"opening": 0.0}))
    assert empty["status"] == "refused" and empty["needs"] == "grasp"
    # Blind drop (missing object or receptacle footprint) -> provisional.
    blind = evaluate_release_guard(**(base | {"object_payload": None}))
    assert blind["status"] == "provisional" and "object_footprint" in blind["evidence_gap"]

    # Post-release bounce-out outside cavity footprint -> refused.
    def observe_bounced(stage, _arm, _xyz):
        obj = (
            _sighting((0.45, 0.20, floor_z + 0.02))
            if stage == "post_release"
            else _sighting((0.20, -0.05, rim_z))
        )
        return GuardObservation(
            rotation=_rotation_with_tilt(55.0),
            opening=0.30,
            object_payload=obj,
            receptacle_payload=cavity,
            object_prompt="workpiece",
            receptacle_prompt="cavity",
            cavity_depth_m=cavity_depth,
        )

    bounced = _run_three_stage(
        PlacementGuard(HostGuardPolicy(release_guard=True), observe_bounced),
        (0.20, -0.05, rim_z),
    )
    assert [d["status"] for d in bounced] == ["pass", "pass", "refused"]
    assert bounced[-1]["needs"] == "in_footprint"


def test_hanging_family_zero_deadlock_and_blocks_midair_or_unengaged():
    """Elevated hook/rod engagement passes non-vertical orientations and blocks unengaged drops."""

    passed = 0
    for tilt_deg in (30.0, 60.0, 90.0, 115.0):
        for anchor_z in (0.88, 0.98, 1.12):
            anchor = (0.18, 0.06, anchor_z)
            rel_xyz = (0.18 + 0.01, 0.06, anchor_z - 0.01)

            def observe(stage, _arm, _xyz, _t=tilt_deg, _a=anchor, _r=rel_xyz):
                if stage == "post_release":
                    # Workpiece hangs stably with its top right near the elevated anchor.
                    obj = _sighting((_a[0], _a[1], _a[2] - 0.05), top_z=_a[2] - 0.01)
                else:
                    obj = None
                return GuardObservation(
                    rotation=_rotation_with_tilt(_t),
                    opening=0.28,
                    object_payload=obj,
                    object_prompt="workpiece" if stage == "post_release" else None,
                    release_xyz=_r if stage == "pre_release" else None,
                    support_anchor_xyz=_a,
                    contact_engaged=True,
                )

            guard = PlacementGuard(HostGuardPolicy(release_guard=True), observe)
            decisions = _run_three_stage(guard, rel_xyz)
            assert [d["status"] for d in decisions] == ["pass", "pass", "pass"]
            assert all(d["support_geometry"] == "hanging" for d in decisions)
            passed += 1
    assert passed == 12

    anchor = (0.18, 0.06, 1.00)
    # Mid-air release far from anchor -> refused.
    far = evaluate_release_guard(
        rotation=_rotation_with_tilt(85.0),
        opening=0.28,
        release_xyz=(0.18, 0.06, 1.00 + HANGING_ENGAGE_TOL_M + 0.07),
        object_payload=None,
        receptacle_payload=None,
        support_anchor_xyz=anchor,
        contact_engaged=True,
    )
    assert far["status"] == "refused" and far["needs"] == "engagement_proximity"

    # Near anchor without physical engagement -> refused.
    unengaged = evaluate_release_guard(
        rotation=_rotation_with_tilt(85.0),
        opening=0.28,
        release_xyz=anchor,
        object_payload=None,
        receptacle_payload=None,
        support_anchor_xyz=anchor,
        contact_engaged=False,
    )
    assert unengaged["status"] == "refused" and unengaged["needs"] == "contact_engaged"

    # Missing contact channel with valid proximity -> provisional (blocks blind release).
    missing_contact = evaluate_release_guard(
        rotation=_rotation_with_tilt(85.0),
        opening=0.28,
        release_xyz=anchor,
        object_payload=None,
        receptacle_payload=None,
        support_anchor_xyz=anchor,
        contact_engaged=None,
    )
    assert missing_contact["status"] == "provisional"
    assert missing_contact["evidence_gap"] == ["contact_engaged"]

    # Post-release fall to tabletop well below anchor -> refused.
    def observe_fallen(stage, _arm, _xyz):
        obj = (
            _sighting((0.18, 0.06, 0.76), top_z=0.79)
            if stage == "post_release"
            else None
        )
        return GuardObservation(
            rotation=_rotation_with_tilt(85.0),
            opening=0.28,
            object_payload=obj,
            object_prompt="workpiece" if stage == "post_release" else None,
            support_anchor_xyz=anchor,
            contact_engaged=True,
        )

    fallen = _run_three_stage(
        PlacementGuard(HostGuardPolicy(release_guard=True), observe_fallen),
        anchor,
    )
    assert [d["status"] for d in fallen] == ["pass", "pass", "refused"]
    assert fallen[-1]["needs"] == "engagement_proximity"
    assert anchor[2] - 0.79 > HANGING_DROP_TOL_M


def test_seated_insertion_family_zero_deadlock_and_blocks_shallow_or_unseated():
    """Seated insertion passes vertical/horizontal/oblique axes and blocks shallow drops."""

    passed = 0
    for tilt_deg in (0.0, 45.0, 90.0):
        for target_depth in (0.012, 0.025, 0.040):
            achieved_depth = target_depth - INSERTION_DEPTH_SLACK_M * 0.5
            anchor = (0.22, -0.03, 0.84)

            def observe(
                stage,
                _arm,
                _xyz,
                _t=tilt_deg,
                _d=achieved_depth,
                _td=target_depth,
                _a=anchor,
            ):
                if stage == "post_release":
                    # Verify both occluded depth-only confirmation and visual retention modes.
                    if _td > 0.03:
                        return GuardObservation(
                            insertion_depth_m=_d,
                            target_depth_m=_td,
                            contact_engaged=True,
                        )
                    return GuardObservation(
                        object_payload=_sighting((_a[0] + 0.002, _a[1], _a[2])),
                        object_prompt="workpiece",
                        support_anchor_xyz=_a,
                    )
                return GuardObservation(
                    rotation=_rotation_with_tilt(_t),
                    opening=0.22,
                    release_xyz=_a,
                    support_anchor_xyz=_a,
                    insertion_depth_m=_d,
                    target_depth_m=_td,
                    contact_engaged=True,
                    lateral_error_m=INSERTION_LATERAL_TOL_M * 0.4,
                    axis_error_deg=INSERTION_AXIS_TOL_DEG * 0.4,
                )

            guard = PlacementGuard(HostGuardPolicy(release_guard=True), observe)
            decisions = _run_three_stage(guard, anchor)
            assert [d["status"] for d in decisions] == ["pass", "pass", "pass"]
            assert all(d["support_geometry"] == "seated_insertion" for d in decisions)
            passed += 1
    assert passed == 9

    base = dict(
        rotation=_rotation_with_tilt(90.0),
        opening=0.22,
        release_xyz=(0.22, -0.03, 0.84),
        object_payload=None,
        receptacle_payload=None,
        insertion_depth_m=0.020,
        target_depth_m=0.020,
        contact_engaged=True,
        lateral_error_m=0.001,
        axis_error_deg=0.5,
    )
    # Shallow / premature mid-air release -> refused.
    shallow = evaluate_release_guard(**(base | {"insertion_depth_m": 0.010}))
    assert shallow["status"] == "refused" and shallow["needs"] == "seated_depth"
    # No physical contact -> refused.
    no_contact = evaluate_release_guard(**(base | {"contact_engaged": False}))
    assert no_contact["status"] == "refused" and no_contact["needs"] == "contact_engaged"
    # Misaligned bore offset -> refused.
    misaligned = evaluate_release_guard(
        **(base | {"lateral_error_m": INSERTION_LATERAL_TOL_M + 0.004})
    )
    assert misaligned["status"] == "refused" and misaligned["needs"] == "insertion_alignment"
    # Missing depth evidence -> provisional.
    blind_depth = evaluate_release_guard(**(base | {"insertion_depth_m": None}))
    assert blind_depth["status"] == "provisional" and "seated_depth" in blind_depth["evidence_gap"]

    # Post-release pop-out (shifted > 20 mm from seated anchor) -> refused.
    anchor = (0.22, -0.03, 0.84)

    def observe_popout(stage, _arm, _xyz):
        if stage == "post_release":
            return GuardObservation(
                object_payload=_sighting(
                    (anchor[0] + INSERTION_RETENTION_TOL_M + 0.04, anchor[1], anchor[2])
                ),
                object_prompt="workpiece",
                support_anchor_xyz=anchor,
            )
        return GuardObservation(
            rotation=_rotation_with_tilt(90.0),
            opening=0.22,
            release_xyz=anchor,
            support_anchor_xyz=anchor,
            insertion_depth_m=0.020,
            target_depth_m=0.020,
            contact_engaged=True,
        )

    popout = _run_three_stage(
        PlacementGuard(HostGuardPolicy(release_guard=True), observe_popout),
        anchor,
    )
    assert [d["status"] for d in popout] == ["pass", "pass", "refused"]
    assert popout[-1]["needs"] == "seated_depth"


@pytest.mark.parametrize(
    "geometry",
    [
        SupportGeometry.PLANAR,
        SupportGeometry.CONTAINER,
        SupportGeometry.HANGING,
        SupportGeometry.SEATED_INSERTION,
    ],
)
def test_strong_kleene_non_masking_invariant_across_all_four_geometries(geometry):
    """Across every support geometry, an observed violation is NEVER masked by missing channels."""

    # Observed violation: empty gripper (opening=0.0) while ALL other channels are missing.
    decision = evaluate_release_guard(
        rotation=None,
        opening=0.0,
        release_xyz=None,
        object_payload=None,
        receptacle_payload=None,
        object_prompt=None,
        receptacle_prompt=None,
        support_geometry=geometry,
    )
    assert decision["support_geometry"] == geometry.value
    assert decision["status"] == "refused"
    assert decision["needs"] == "grasp"
    assert len(decision["evidence_gap"]) >= 1

    # Purely missing channels with holding=pass -> provisional (blocks blind release).
    provisional = evaluate_release_guard(
        rotation=None,
        opening=0.35,
        release_xyz=None,
        object_payload=None,
        receptacle_payload=None,
        object_prompt=None,
        receptacle_prompt=None,
        support_geometry=geometry,
    )
    assert provisional["status"] == "provisional"
    assert len(provisional["evidence_gap"]) >= 1

    # Confirm exact isomorphism with Gate.all & schema.evaluate strong Kleene order.
    gate = Gate.all(Gate(False, "violation"), Gate(None, evidence_gap=("missing",)))
    assert gate.status == "false"
    verdict = evaluate(
        "place", {"support": False, "upright": None, "footprint": True},
    )
    assert verdict["status"] == "false" and verdict["evidence_gap"] == ["upright"]
