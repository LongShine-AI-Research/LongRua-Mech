# Portions adapted from PyRUA-Lean (Copyright 2026 PyRUA-Lean Contributors, licensed
# under Apache-2.0); substantially refactored and extended by LongRua-Mech Contributors (2026).

# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Official joint-action primitives and RGB-derived geometric measurements."""

from __future__ import annotations

import math
import zlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from . import covariance as cov
from . import kinematics as kin
from . import plane as plane_unc
from . import sight as sight
from . import vh as vh

ARMS = kin.ARMS
HOME_MAX_ACTIONS = 25
HOME_TOL_RAD = 0.01
#: Extra native actions at the end of a motion while the joints settle on the target.
SETTLE_ACTIONS = 8
#: The motion has arrived when the grasp point is this close (metres) and turned this little.
ARRIVE_M = 0.01
ARRIVE_DEG = 5.0
#: A gripper stroke stops when the opening changes less than this in one action.
GRIP_STILL = 0.004
GRIP_MAX_ACTIONS = 10
#: Largest joint change commanded in one action of a joint-space swing (radians).
JOINT_STEP_RAD = 0.15
#: Nearest reachable IK fallback tolerances when an exact solution is unavailable
#: (inherited upstream defaults).
NEAR_M = 0.02
NEAR_DEG = 8.0
#: ``home`` first lifts a grasp point lower than this straight up (by up to HOME_LIFT_M)
#: for table clearance before returning to startup joints (inherited upstream defaults).
HOME_LIFT_BELOW = 1.0
HOME_LIFT_M = 0.06
#: ``locate`` measures a footprint on a grid this fine (metres), one point per occupied cell:
#: an oblique camera sees an object's sides edge-on, and counted pixel by pixel they outweigh
#: its top (a cube's sides pulled its long axis onto the diagonal).
FOOTPRINT_CELL_M = 0.002
#: A footprint spread at least this many times further along its principal axis than across it
#: (variances) is measured along its principal axes; one nearer to a square or a circle has no
#: axis of its own and takes the sides of the smallest rectangle around it.
LONG_FOOTPRINT = 1.4
#: The extents of a footprint leave this percentage of its cells outside at either end: a few
#: stray cells at the mask's edge do not stretch it, and a thin end (a brush's head) stays in.
FOOTPRINT_TRIM = 0.5
#: The lowest points of a mask are as often what the object stands on as the object (a pad
#: under a cube, 5 mm high, added 1.5 cm to its footprint): for an object taller than
#: FOOT_MIN_HEIGHT_M the footprint is taken from the points more than FOOT_M above its lowest.
FOOT_M = 0.003
FOOT_MIN_HEIGHT_M = 0.012
#: ``locate`` completes a round object's hidden far side: a slice this thick (metres) whose
#: points lie on an arc of a circle of a graspable size, within this fraction of the radius
#: (the two sides of a box corner miss their best circle by a tenth of it) and over at least
#: this much of the circle, counts as round.
SLICE_M = 0.01
ROUND_MIN_RADIUS_M = 0.008
ROUND_MAX_RADIUS_M = 0.12
ROUND_FIT = 0.04
ROUND_MIN_ARC_DEG = 100.0
#: ... and, of three or more such slices, one whose centre is further than this (metres) from
#: the median of their centres is dropped so sparse boundary slices do not bias the axis fit.
#: More than half of the slices must share one upright axis, or none is used.
ROUND_AXIS_M = 0.006
#: The gripper beyond the arm's links, in the end-effector link's frame (x the pointing
#: direction, y the closing axis; metres), as the head camera saw it at five openings: the rail
#: the fingers run on, 9 cm to either side at 7.5 cm out, and the two fingers from 9 cm out to
#: the tips, 1.3 cm off the axis closed and 5.8 cm open.  ``locate`` drops mask pixels on them.
RAIL_AT_M = 0.075
RAIL_HALF_M = 0.09
RAIL_RADIUS_M = 0.04
FINGER_FROM_M = 0.09
FINGER_CLOSED_M = 0.013
FINGER_TRAVEL_M = 0.045
FINGER_RADIUS_M = 0.035
#: Without a depth image an object is looked for in the other cameras at pixels at least this
#: far apart (pixels), and a pixel asked about lies on a measured object when one of that
#: object's measured pixels is this near.  A mask over more than PROBE_TABLE_SHARE of the image
#: is the table.
SEED_APART_PX = 6
#: Without depth, a mask is the robot's own arm when the segmenter was this unsure of it and
#: this share of it lies on the robot's outline in the picture (a block under an open gripper
#: lies on that outline too, but is found with a high score).
ROBOT_MASK_SCORE = 0.5
ROBOT_MASK_SHARE = 0.5
#: ... and a measured centre this far outside the table top is not an object on the table.
OFF_TABLE_M = 0.02
#: The robot is in front of part of an object when this share of the rim just outside its mask
#: (RIM_PX wide) lies on the robot's outline.
HIDDEN_RIM_SHARE = 0.15
RIM_PX = 3
#: Two cameras whose masks fit the measured solid less well than this (F1) agree only roughly,
#: indicating partial occlusion or silhouette mismatch across views (inherited upstream threshold).
ROUGH_MATCH = 0.9
PROBE_REACH_PX = 2.5
PROBE_TABLE_SHARE = 0.25
#: ``move_pose`` may take the half-turned pose (fingers swapped) only with a gripper this open.
OPEN_FOR_HALF_TURN = 0.9
#: A gripper closed on nothing reads an opening near 0.0; after a close, an opening above this
#: means the fingers stopped apart on thin geometry (~3.4 mm gap on the ARX-X5 jaw fit;
#: inherited unchanged from the upstream adapter).
HOLD_MIN_OPENING = 0.01
#: The width of what is held at a measured opening, metres: GRIP_ZERO_M + GRIP_SPAN_M x
#: opening.  Linear ARX-X5 jaw-aperture calibration inherited unchanged from the upstream adapter
#: (the parallel-jaw pad span differs from the raw 0.088 m URDF prismatic joint travel).
GRIP_ZERO_M = 0.0023
GRIP_SPAN_M = 0.1091

#: Host-side action preconditions a boot option can switch on for one episode (default: none).
ACTION_PRECONDITIONS = ("hold", "carry_rotation")


# ---------------------------------------------------------------------------
# observation and action plumbing
# ---------------------------------------------------------------------------


def _obs(primitives: Any) -> dict[str, Any]:
    obs = primitives.env.get_obs()
    primitives._last_obs = obs
    return obs


def _joints(state: dict[str, Any], arm: str) -> list[float]:
    return [float(v) for v in state[f"{arm}_arm_joint_state"]]


def _opening(state: dict[str, Any], arm: str) -> float:
    value = state.get(f"{arm}_ee_joint_state")
    for _ in range(4):
        if value is None or isinstance(value, (int, float)):
            break
        try:
            value = next(iter(value))
        except (TypeError, StopIteration):
            break
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _command(gripper: Any) -> float | None:
    """1 (close) -> 0.0, -1 (open) -> 1.0, 0 / None (keep) -> None."""

    if gripper is None:
        return None
    g = float(gripper)
    if g > 0:
        return 0.0
    if g < 0:
        return 1.0
    return None


def _act(
    primitives: Any,
    state: dict[str, Any],
    joints: dict[str, Sequence[float]],
    grips: dict[str, float | None],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One native action: the arms named in ``joints`` to those angles, the others held."""

    action: dict[str, list[float]] = {}
    for arm in ARMS:
        q = joints.get(arm)
        action[f"{arm}_arm_joint_state"] = [
            float(v) for v in (q if q is not None else _joints(state, arm))
        ]
        g = grips.get(arm)
        if g is None:
            g = _keep(primitives, state, arm)
        action[f"{arm}_ee_joint_state"] = [float(g)]
    _obs_step, _reward, _done, info = primitives.env.step(action)
    for arm in ARMS:
        _remember(primitives, arm, action[f"{arm}_ee_joint_state"][0])
    obs = _obs(primitives)
    status = (info.get("status") or {}) if isinstance(info, dict) else {}
    if _done:
        status = {**status, "over": True}
    return obs["state"], status


def _remember(primitives: Any, arm: str, command: float) -> None:
    commands = getattr(primitives, "_grip_commands", None)
    if commands is None:
        commands = {}
        try:
            primitives._grip_commands = commands
        except AttributeError:  # an object that takes no attributes: KEEP measures, as before
            return
    commands[arm] = float(command)


def _keep(primitives: Any, state: dict[str, Any], arm: str) -> float:
    """The opening to command for a gripper that keeps what it has.

    The last command again, not the measured opening: commanding the opening a held object
    leaves relaxes the squeeze (inherited upstream grip-hold behavior).  Unless the gripper is
    no longer where that command put it -> follow it.
    """

    measured = _opening(state, arm)
    last = (getattr(primitives, "_grip_commands", None) or {}).get(arm)
    if last is None:
        return measured
    if last <= 0.05:  # last told to close
        return 0.0 if measured < 0.95 else measured
    if abs(measured - last) <= 0.08:
        return last
    return 0.0 if measured < last else measured


def _ended(primitives: Any, status: Mapping[str, Any] | None = None) -> bool:
    if isinstance(status, Mapping) and status.get("over"):
        return True
    over = getattr(primitives.env, "episode_over", None)
    return bool(callable(over) and over())


def _tcp(arm: str, q: Sequence[float]) -> list[float]:
    return [round(float(v), 4) for v in kin.tcp(kin.fk(arm, q))]


def _pose_summary(arm: str, q: Sequence[float]) -> dict[str, Any]:
    pose = kin.fk(arm, q)
    pitch, yaw, roll = kin.angles(pose[:3, :3])
    return {
        "xyz": [round(float(v), 4) for v in kin.tcp(pose)],
        "pitch": round(pitch, 1),
        "yaw": round(yaw, 1),
        "roll": round(roll, 1),
    }


# ---------------------------------------------------------------------------
# motion
# ---------------------------------------------------------------------------


def _target(arm: str, q: Sequence[float], xyz, pitch, yaw, roll) -> tuple[np.ndarray, tuple]:
    cur = kin.angles(kin.fk(arm, q)[:3, :3])
    want = tuple(
        float(v) if v is not None else c for v, c in zip((pitch, yaw, roll), cur, strict=True)
    )
    t = np.eye(4)
    t[:3, :3] = kin.orientation(*want)
    t[:3, 3] = [float(v) for v in xyz]
    return t, want


def _joint_path_clear(arm: str, q0: Sequence[float], q1: Sequence[float]) -> bool:
    a, b = np.asarray(q0, float), np.asarray(q1, float)
    return all(
        not kin.clearance_violations(arm, a + (b - a) * t) for t in np.linspace(0, 1, 11)[1:]
    )


def _pose_of(arm: str, q: Sequence[float]) -> np.ndarray:
    """The grasp-point pose (rotation of link6, position of the grasp point) of joints ``q``."""

    t = kin.fk(arm, q)
    out = np.eye(4)
    out[:3, :3] = t[:3, :3]
    out[:3, 3] = kin.tcp(t)
    return out


def _plan(
    arm: str, q: Sequence[float], target: np.ndarray, path: str, start_joints
) -> tuple[list, str | None, str | None, str | None]:
    """(joint waypoints, the path taken, why nothing can be done, a note) for one target pose.

    The pose itself is solved first, so a refusal says whether the TARGET is out of reach or
    only the straight line to it.  A target missed by at most NEAR_M / NEAR_DEG is replaced by
    the closest reachable pose, and the note says so.
    """

    res = kin.best_solution(arm, target, q, extra_seeds=[start_joints[arm]])
    near = res.pos_err_m <= NEAR_M and res.rot_err_deg <= NEAR_DEG
    if not res.ok and not near:
        return [], None, _unreachable(res), None
    if res.collides:
        return [], None, "every solution puts part of the arm into the table", None
    note = None
    goal = target
    if not res.ok:
        goal = _pose_of(arm, res.q)
        note = (
            f"the exact pose is out of reach; went to the closest one, {res.pos_err_m:.3f} m "
            f"and {res.rot_err_deg:.0f} deg from it"
        )
    if path in ("line", "auto"):
        ways, why = kin.line_path(arm, q, goal)
        if why is None:
            return _followable(q, ways), "line", None, note
        if path == "line":
            return [], "line", why + " (the target itself is reachable: path='auto' swings)", None
    if not _joint_path_clear(arm, q, res.q):
        return [], "joint", "the joint-space swing to this pose passes through the table", None
    return _followable(q, [res.q]), "joint", None, note


def _unreachable(res: kin.IKResult) -> str:
    return (
        f"out of reach: the closest pose the arm can take is {res.pos_err_m:.3f} m and "
        f"{res.rot_err_deg:.0f} deg away"
    )


def _alternatives(
    arm: str, q: Sequence[float], xyz: Sequence[float], want: tuple, start_joints
) -> list[str]:
    """Nearby poses that ARE reachable: a less steep pitch here, or this pose higher / lower."""

    def ok(p: tuple[float, float, float], angles: tuple[float, float, float]) -> bool:
        t = np.eye(4)
        t[:3, :3] = kin.orientation(*angles)
        t[:3, 3] = p
        res = kin.best_solution(arm, t, q, extra_seeds=[start_joints[arm]])
        return res.ok and not res.collides

    out = []
    pitch, yaw, roll = want
    for p in (60.0, 45.0, 30.0, 0.0):
        if p < pitch - 5.0 and ok(tuple(xyz), (p, yaw, roll)):
            out.append(f"pitch={p:.0f} at this position")
            break
    for dz in (-0.03, -0.06, -0.10, 0.03, 0.06):
        z = xyz[2] + dz
        if z > kin.TABLE_Z + 0.015 and ok((xyz[0], xyz[1], z), want):
            out.append(f"z={z:.3f} with this orientation")
            break
    return out


def _followable(q: Sequence[float], ways: Sequence[Sequence[float]]) -> list[list[float]]:
    """Waypoints split into steps the simulator can follow in one action each.

    It turns a joint about 0.2 rad per action; an arm that then falls behind its waypoints is
    one that something stopped.
    """

    out: list[list[float]] = []
    a = np.asarray(q, float)
    for way in ways:
        b = np.asarray(way, float)
        n = max(1, math.ceil(float(np.max(np.abs(b - a))) / JOINT_STEP_RAD))
        out.extend(list(a + (b - a) * (i / n)) for i in range(1, n + 1))
        a = b
    return out


def move_pose(
    primitives: Any,
    start_joints: dict[str, list[float]],
    xyz: Sequence[float],
    arm: str = "right",
    gripper: float = 0,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    path: str = "auto",
    position_tolerance_m: float | None = None,
) -> dict[str, Any]:
    """Move one arm's grasp point to ``xyz`` and an orientation: the tool behind ``move_to``.

    ``pitch`` / ``yaw`` / ``roll`` in degrees (:mod:`.kinematics`); an angle left None
    keeps its current value, so a plain position move no longer turns the wrist.  The two
    fingers are interchangeable, so the target turned half a turn about the pointing axis is
    tried too and the one needing less joint travel is taken.  ``path``: ``"line"`` moves the
    grasp point along a straight line (waypoints every 2.5 cm or 8 degrees, each solved from the
    last), ``"joint"`` swings the joints straight to the solution, ``"auto"`` takes the line and
    falls back to the swing when the line cannot be followed.  Nothing moves when the target is
    out of reach or the motion would take the arm into the table: the result says why.
    An explicit ``position_tolerance_m`` (0.0001..0.01 m) settles against the measured TCP's
    distance to the original requested xyz, for at most eight extra actions. Approximate IK
    may still miss that tolerance: ``reached`` then remains false. None keeps legacy settling.
    """

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    try:
        xyz = [float(v) for v in xyz]
    except (TypeError, ValueError):
        return {"error": "xyz must be three numbers"}
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        return {"error": "xyz must be three finite numbers"}
    tolerance = ARRIVE_M
    if position_tolerance_m is not None:
        try:
            tolerance = float(position_tolerance_m)
        except (TypeError, ValueError, OverflowError):
            return {"error": "position_tolerance_m must be a finite number in [0.0001, 0.01]"}
        if (
            isinstance(position_tolerance_m, bool)
            or not math.isfinite(tolerance)
            or not 0.0001 <= tolerance <= ARRIVE_M
        ):
            return {"error": "position_tolerance_m must be non-boolean and in [0.0001, 0.01]"}
    grip = _command(gripper)
    state = _obs(primitives)["state"]
    q = _joints(state, arm)
    start = _tcp(arm, q)
    target, want = _target(arm, q, xyz, pitch, yaw, roll)
    flipped, _ = _target(arm, q, xyz, want[0], want[1], want[2] + 180.0)
    # The fingers are interchangeable only while they hold nothing: with an object in the hand
    # the half-turned pose would invert the held part's orientation by 180 degrees.
    empty = _opening(state, arm) >= OPEN_FOR_HALF_TURN and grip != 0.0
    options = []
    first_why: str | None = None
    for t in (target, flipped) if empty else (target,):
        ways, taken, why, note = _plan(arm, q, t, path, start_joints)
        if why is None:
            travel = float(np.sum(np.abs(np.asarray(ways[-1]) - np.asarray(q))))
            # an exact solution beats a near miss
            options.append((note is not None, travel, ways, taken, t, note))
        elif first_why is None or first_why.startswith("out of reach"):
            first_why = why
    result: dict[str, Any] = {
        "arm": arm,
        "target_xyz": [round(v, 4) for v in xyz],
        "target_angles": {
            "pitch": round(want[0], 1),
            "yaw": round(want[1], 1),
            "roll": round(want[2], 1),
        },
        "start_xyz": start,
        "steps_used": 0,
        "path": None,
    }
    if position_tolerance_m is not None:
        result["position_tolerance_m"] = tolerance
        result["target_xyz"] = list(xyz)
        result["start_xyz"] = [float(v) for v in kin.tcp(kin.fk(arm, q))]
    if not options:
        if first_why and first_why.startswith("out of reach"):
            alts = _alternatives(arm, q, xyz, want, start_joints)
            first_why += (
                "; reachable instead: " + ", or ".join(alts)
                if alts
                else "; nothing close is reachable either: use the other arm or move the object"
            )
        now = _pose_summary(arm, q)
        result.update(
            final_xyz=now["xyz"],
            final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
            dist_to_target_m=round(float(np.linalg.norm(np.asarray(now["xyz"]) - xyz)), 4),
            orientation_error_deg=round(
                kin.rotation_error(kin.fk(arm, q)[:3, :3], target[:3, :3]), 1
            ),
            reached=False,
            ik_error=first_why,
        )
        if position_tolerance_m is not None:
            result["final_xyz"] = [float(v) for v in kin.tcp(kin.fk(arm, q))]
            result["dist_to_target_m"] = float(
                np.linalg.norm(np.asarray(result["final_xyz"]) - xyz)
            )
        return result
    _near, _travel, ways, taken, goal, note = min(options, key=lambda o: (o[0], o[1]))
    steps = 0
    get_status = getattr(primitives.env, "get_status", None)
    status: dict[str, Any] = get_status() if callable(get_status) else {}
    def ended() -> bool:
        return _ended(primitives, status)

    for way in ways:
        if ended():
            break
        primitives._check_cancelled()
        state, status = _act(primitives, state, {arm: way}, {arm: grip})
        steps += 1
        if ended():
            break
    final_q = ways[-1]
    for _ in range(SETTLE_ACTIONS):
        if ended():
            break
        err = max(abs(a - b) for a, b in zip(_joints(state, arm), final_q, strict=True))
        if position_tolerance_m is None:
            arrived = err < 0.01
        else:
            actual = kin.fk(arm, _joints(state, arm))
            arrived = (
                np.linalg.norm(kin.tcp(actual) - xyz) <= tolerance
                and kin.rotation_error(actual[:3, :3], goal[:3, :3]) <= ARRIVE_DEG
            )
        if arrived:
            break
        primitives._check_cancelled()
        state, status = _act(primitives, state, {arm: final_q}, {arm: grip})
        steps += 1
    q_now = _joints(state, arm)
    now = _pose_summary(arm, q_now)
    actual_xyz = kin.tcp(kin.fk(arm, q_now))
    dist = float(np.linalg.norm(actual_xyz - np.asarray(xyz)))
    turn = kin.rotation_error(kin.fk(arm, q_now)[:3, :3], goal[:3, :3])
    result.update(
        final_xyz=(now["xyz"] if position_tolerance_m is None else [float(v) for v in actual_xyz]),
        final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
        dist_to_target_m=round(dist, 4) if position_tolerance_m is None else dist,
        orientation_error_deg=round(turn, 1),
        reached=bool(dist <= tolerance and turn <= ARRIVE_DEG),
        path=taken,
        note=note,
        steps_used=steps,
        ik_error=None,
    )
    # behind the planned pose by more than a few mm: a joint lag of 0.03 rad is already ~1 cm
    # at the grasp point (a press stalled 1.5 cm short read as no lag at all)
    planned = kin.tcp(kin.fk(arm, final_q))
    lag_m = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - planned))
    if lag_m > 0.005 and not ended():
        result["blocked"] = "the arm stopped short of the planned pose: something is in the way"
    return result


def preview_move(
    primitives: Any,
    start_joints: dict[str, list[float]],
    xyz: Sequence[float],
    arm: str = "right",
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    path: str = "auto",
) -> dict[str, Any]:
    """Kinematic dry-run for ``move_pose`` consuming zero native actions."""

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    try:
        xyz = [float(v) for v in xyz]
    except (TypeError, ValueError):
        return {"error": "xyz must be three numbers"}
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        return {"error": "xyz must be three finite numbers"}
    for name, val in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
        if val is not None:
            try:
                num = float(val)
            except (TypeError, ValueError):
                return {"error": f"{name} must be a finite number"}
            if not math.isfinite(num):
                return {"error": f"{name} must be a finite number"}
    state = _obs(primitives)["state"]
    q = _joints(state, arm)
    target, want = _target(arm, q, xyz, pitch, yaw, roll)
    flipped, _ = _target(arm, q, xyz, want[0], want[1], want[2] + 180.0)
    empty = _opening(state, arm) >= OPEN_FOR_HALF_TURN
    options = []
    first_why: str | None = None
    for t in (target, flipped) if empty else (target,):
        ways, taken, why, note = _plan(arm, q, t, path, start_joints)
        if why is None:
            travel = float(np.sum(np.abs(np.asarray(ways[-1]) - np.asarray(q))))
            options.append((note is not None, travel, ways, taken, note))
        elif first_why is None or first_why.startswith("out of reach"):
            first_why = why
    result: dict[str, Any] = {
        "arm": arm,
        "target_xyz": [round(v, 4) for v in xyz],
        "target_angles": {
            "pitch": round(want[0], 1),
            "yaw": round(want[1], 1),
            "roll": round(want[2], 1),
        },
        "reachable": False,
        "path": None,
        "steps_est": 0,
        "ik_error": None,
        "note": None,
        "alternatives": [],
    }
    if not options:
        alts: list[str] = []
        if first_why and first_why.startswith("out of reach"):
            alts = _alternatives(arm, q, xyz, want, start_joints)
            first_why += (
                "; reachable instead: " + ", or ".join(alts)
                if alts
                else "; nothing close is reachable either: use the other arm or move the object"
            )
        result.update(ik_error=first_why, alternatives=alts)
        return result
    _near, _travel, ways, taken, note = min(options, key=lambda o: (o[0], o[1]))
    result.update(
        reachable=True,
        path=taken,
        steps_est=len(ways),
        ik_error=None,
        note=note,
        alternatives=[],
    )
    return result


def grip(
    primitives: Any, arm: str = "right", gripper: float = 1, opening: float | None = None
) -> dict[str, Any]:
    """Close (1) or open (-1) one gripper: repeat the command until the fingers stop.

    ``opening`` (0..1, with an open command only) opens to that reading instead of all the
    way, e.g. to reach between close neighbours.
    """

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    command = _command(gripper)
    if command is None:
        return {"error": "gripper must be 1 (close) or -1 (open)"}
    if opening is not None:
        try:
            opening = float(opening)
        except (TypeError, ValueError):
            return {"error": "opening must be a number between 0 and 1"}
        if command < 0.5 or not 0.0 < opening <= 1.0:
            return {"error": "opening is for an open command, between 0 (excluded) and 1"}
        command = opening
    state = _obs(primitives)["state"]
    hold = {a: _joints(state, a) for a in ARMS}  # both arms keep the joints they had
    before = _opening(state, arm)
    steps = 0
    status: dict[str, Any] = {}
    last = before
    for _ in range(GRIP_MAX_ACTIONS):
        primitives._check_cancelled()
        state, status = _act(primitives, state, hold, {arm: command})
        steps += 1
        now = _opening(state, arm)
        if steps >= 2 and abs(now - last) < GRIP_STILL:
            break
        last = now
        if _ended(primitives, status):
            break
    measured = _opening(state, arm)
    closing = command == 0.0
    holding = bool(measured > HOLD_MIN_OPENING) if closing else None
    width = GRIP_ZERO_M + GRIP_SPAN_M * measured if holding else 0.0
    return {
        "arm": arm,
        "gripper": "closed" if closing else "open",
        "opening": round(measured, 3),
        "opening_before": round(before, 3),
        "holding": holding,
        "commanded_opening": command,
        "release_state": "not_requested" if closing else "unverified",
        "width_m": round(width, 4) if closing else None,
        "steps_used": steps,
        "status": {k: status[k] for k in ("step",) if k in status},
    }


def home(
    primitives: Any,
    start_joints: dict[str, list[float]],
    arm: str = "both",
    tol: float = HOME_TOL_RAD,
    max_steps: int = HOME_MAX_ACTIONS,
    lift: bool = True,
) -> dict[str, Any]:
    """Drive one arm or both back to ``start_joints``: the tool behind ``robo.home``.

    With ``lift``, an arm away from its start whose grasp point is below HOME_LIFT_BELOW first
    goes straight up by HOME_LIFT_M (or less, where the line ends sooner), orientation kept.

    The same joint action as ``move_pose``, the other arm held where it is and each gripper
    commanded its measured opening, with the joint target given instead of solved for.  Each
    joint moves at most ~0.2 rad per native action; ``HOME_MAX_ACTIONS`` is the inherited
    upstream default swing budget.
    """

    if arm not in (*ARMS, "both"):
        return {"error": "arm must be 'left', 'right' or 'both'"}
    arms = ARMS if arm == "both" else (arm,)

    def error_of(state: dict[str, Any]) -> float:
        gaps = [0.0]
        for name in arms:
            gaps += [
                abs(a - b) for a, b in zip(_joints(state, name), start_joints[name], strict=True)
            ]
        return max(gaps)

    state = _obs(primitives)["state"]
    error = error_of(state)
    steps_used = 0
    status: dict[str, Any] = {}
    lifted: dict[str, float] = {}
    for name in arms if lift and error > tol else ():
        q = _joints(state, name)
        if max(abs(a - b) for a, b in zip(q, start_joints[name], strict=True)) <= tol:
            continue
        pose = _pose_of(name, q)
        if pose[2, 3] >= HOME_LIFT_BELOW:
            continue
        for dz in (HOME_LIFT_M, HOME_LIFT_M * 2 / 3, HOME_LIFT_M / 3):
            up = pose.copy()
            up[2, 3] += dz
            ways, why = kin.line_path(name, q, up)
            if why is None:
                for way in _followable(q, ways):
                    primitives._check_cancelled()
                    state, status = _act(primitives, state, {name: way}, {})
                    steps_used += 1
                    if _ended(primitives, status):
                        break
                lifted[name] = round(dz, 3)
                break
        if _ended(primitives, status):
            break
    error = error_of(state)
    swing = 0
    while error > tol and swing < max_steps and not _ended(primitives, status):
        primitives._check_cancelled()
        state, status = _act(primitives, state, {name: start_joints[name] for name in arms}, {})
        steps_used += 1
        swing += 1
        error = error_of(state)
    out = {
        "arm": arm,
        "reached": error <= tol,
        "max_joint_error_rad": round(error, 4),
        "steps_used": steps_used,
    }
    if lifted:
        out["lifted_m"] = lifted
    return out


# ---------------------------------------------------------------------------
# perception
# ---------------------------------------------------------------------------


def _on_robot(state: dict[str, Any], points: np.ndarray, radius: float = 0.045) -> np.ndarray:
    """Which world points lie on either arm: within ``radius`` of its links (base to the tips),
    on the rail of its gripper or on one of its fingers, wherever those stand open."""

    hit = np.zeros(len(points), dtype=bool)

    def near(a: np.ndarray, b: np.ndarray, within: float) -> np.ndarray:
        ab = b - a
        n = float(ab @ ab)
        t = np.clip(((points - a) @ ab) / n, 0.0, 1.0) if n > 1e-12 else np.zeros(len(points))
        return np.linalg.norm(points - (a + t[:, None] * ab), axis=1) < within

    for arm in ARMS:
        try:
            q = _joints(state, arm)
        except (KeyError, TypeError, ValueError):
            continue
        if len(q) != 6:
            continue
        fr = kin.frames(arm, q)
        chain = [f[:3, 3] for f in fr]
        chain.append(fr[-1][:3, 3] + fr[-1][:3, 0] * kin.TIP_OFFSET)
        for a, b in zip(chain, chain[1:], strict=False):
            hit |= near(a, b, radius)
        origin, forward, side = fr[-1][:3, 3], fr[-1][:3, 0], fr[-1][:3, 1]
        rail = origin + forward * RAIL_AT_M
        hit |= near(rail - side * RAIL_HALF_M, rail + side * RAIL_HALF_M, RAIL_RADIUS_M)
        opening = min(max(_opening(state, arm), 0.0), 1.0)
        for sign in (1.0, -1.0):
            off = side * sign * (FINGER_CLOSED_M + FINGER_TRAVEL_M * opening)
            hit |= near(
                origin + forward * FINGER_FROM_M + off,
                origin + forward * kin.TIP_OFFSET + off,
                FINGER_RADIUS_M,
            )
    return hit


def _camera(obs: dict[str, Any], camera: str) -> dict[str, Any] | None:
    return (obs.get("vision") or {}).get(camera)


def extrinsic_of(cam: dict[str, Any]) -> Any:
    """A camera's pose in the world (4 x 4): RoboDojo names it ``extrinsic_matrix``,
    XPolicyLab's observation format ``extrinsics_matrix``."""

    pose = cam.get("extrinsic_matrix")
    return cam.get("extrinsics_matrix") if pose is None else pose


def _cells(xy: np.ndarray, cell: float = FOOTPRINT_CELL_M) -> np.ndarray:
    """One point per occupied grid cell (the mean of the points in it): the footprint with
    the same weight everywhere."""

    _, cell_of, count = np.unique(
        np.floor(xy / cell).astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    cell_of = cell_of.reshape(-1)
    sums = np.stack([np.bincount(cell_of, weights=xy[:, i]) for i in (0, 1)], axis=1)
    return sums / count[:, None]


def _footprint(xy: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """A footprint's rectangle: the heading of its long side (degrees from +x, -90 .. 90), its
    length and width, and its centre.

    Every occupied cell counts once, so the answer does not depend on how densely each part
    of the object was seen.  A footprint clearly longer one way lies along its principal
    axes (a T, a hammer, a shoe: their smallest rectangle can sit askew).  A square or a
    circle has no principal axis: there the rectangle of least area over all headings is
    taken, which finds the sides of a square.
    """

    cells = _cells(xy)
    trim = [FOOTPRINT_TRIM, 100.0 - FOOTPRINT_TRIM]

    def extents(deg: float) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray]:
        a = math.radians(deg)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        (ul, uh), (vl, vh) = np.percentile(cells @ u, trim), np.percentile(cells @ v, trim)
        return float((uh - ul) * (vh - vl)), ul, uh, vl, vh, u, v

    spread, axes = np.linalg.eigh(np.cov((cells - cells.mean(axis=0)).T))
    if spread[1] >= LONG_FOOTPRINT * max(float(spread[0]), 1e-12):
        heading = math.degrees(math.atan2(axes[1, 1], axes[0, 1]))
    else:
        coarse = min(np.arange(0.0, 90.0, 2.0), key=lambda d: extents(d)[0])
        heading = min(np.arange(coarse - 2.0, coarse + 2.01, 0.25), key=lambda d: extents(d)[0])
    _, ul, uh, vl, vh, u, v = extents(heading)
    centre = u * (ul + uh) / 2 + v * (vl + vh) / 2
    length, width = uh - ul, vh - vl
    if width > length:
        length, width, heading = width, length, heading + 90.0
    return (heading + 90.0) % 180.0 - 90.0, float(length), float(width), centre


def _far_side(pts: np.ndarray) -> np.ndarray:
    """Footprint points (N x 2) of what the camera cannot see of a round object.

    An oblique camera sees only the near arc of an upright cylinder, so visible surface points
    terminate at the silhouette horizon and bias the raw 2D bounding box toward the camera by up
    to one radius.  Each horizontal slice whose visible points lie on a circular arc is completed
    to the full circle, provided the slices share a common upright axis.  Flat-sided or
    non-axisymmetric shapes are left unchanged because their slices do not form coaxial arcs.
    """

    circles = []
    for low in np.arange(kin.TABLE_Z + 0.004, float(pts[:, 2].max()), SLICE_M):
        xy = pts[(pts[:, 2] >= low) & (pts[:, 2] < low + SLICE_M), :2]
        if len(xy) < 15:
            continue
        # algebraic circle fit: |p|^2 = 2 c.p + (r^2 - |c|^2)
        sol, *_ = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy**2).sum(axis=1), rcond=None)
        centre = sol[:2]
        radius = math.sqrt(max(float(sol[2] + centre @ centre), 0.0))
        if not ROUND_MIN_RADIUS_M <= radius <= ROUND_MAX_RADIUS_M:
            continue
        rms = float(np.sqrt(((np.linalg.norm(xy - centre, axis=1) - radius) ** 2).mean()))
        angles = np.sort(np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0]))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * math.pi])
        arc = 360.0 - math.degrees(float(gaps.max()))  # what the points cover of the circle
        if rms <= ROUND_FIT * radius and arc >= ROUND_MIN_ARC_DEG:
            circles.append((centre, radius))
    if len(circles) >= 3:
        # The slices of a round object share an axis: an outlier slice off that axis is discarded.
        # Require strictly more than half of the candidate slices to share one upright axis so
        # non-axisymmetric curved bodies do not get spurious circular completion.
        axis = np.median(np.array([c for c, _ in circles]), axis=0)
        alike = [(c, r) for c, r in circles if np.linalg.norm(c - axis) <= ROUND_AXIS_M]
        circles = alike if 2 * len(alike) > len(circles) else []
    turn = np.linspace(0.0, 2 * math.pi, 90, endpoint=False)
    ring = np.c_[np.cos(turn), np.sin(turn)]
    return np.vstack([c + r * ring for c, r in circles]) if circles else np.zeros((0, 2))


def object_geometry(points: np.ndarray) -> dict[str, Any] | None:
    """Extent, heading and heights of an object from its visible surface points (N x 3)."""

    pts = points[points[:, 2] > kin.TABLE_Z + 0.004]  # the table seen through gaps in the mask
    if len(pts) < 12:
        return None
    med = np.median(pts[:, :2], axis=0)
    spread = np.median(np.linalg.norm(pts[:, :2] - med, axis=1))
    keep = np.linalg.norm(pts[:, :2] - med, axis=1) <= max(4.0 * spread, 0.03)
    pts = pts[keep]  # pixels of other things at the mask's edge
    top = float(np.percentile(pts[:, 2], 97))
    low = float(pts[:, 2].min())
    standing = pts[pts[:, 2] > low + FOOT_M] if top - low > FOOT_MIN_HEIGHT_M else pts
    heading, length, width, mid = _footprint(np.vstack([standing[:, :2], _far_side(pts)]))
    across_heading = (heading + 180.0) % 180.0 - 90.0
    return {
        "center_xyz": [
            round(float(mid[0]), 4),
            round(float(mid[1]), 4),
            round((top + kin.TABLE_Z) / 2, 4),
        ],
        "top_z": round(top, 4),
        "bottom_z": round(low, 4),
        "height_m": round(top - kin.TABLE_Z, 4),
        "length_m": round(length, 4),
        "width_m": round(width, 4),
        "long_axis_deg": round(heading, 1),
        # pointing straight down, this yaw closes the fingers across the narrow side
        "grasp_yaw": round(across_heading, 1),
        "points": int(len(pts)),
    }


# ---------------------------------------------------------------------------
# perception without a depth image (RoboDojo's evaluation client sends none by default)
# ---------------------------------------------------------------------------

_WRISTS = {"cam_left_wrist": "left", "cam_right_wrist": "right"}


def colour_only(primitives: Any, cam: dict[str, Any] | None = None) -> bool:
    """Whether perception works from colour images alone.

    Always when the host says so (``primitives.colour_only``, which the host for RoboDojo's
    own evaluation client sets), and whenever the observation simply carries no depth image.
    """

    _ = primitives, cam
    return True


def _shown(obs: dict[str, Any]) -> dict[str, Any]:
    """The robot state an observation's pictures show.

    RoboDojo's evaluation client before its commit 6e3190f hands out each picture one
    observation late: the state is the robot's now, the pictures are of the state before the
    last action (measured in that client: a wrist camera's picture fits the previous
    end-effector pose to a millimetre and the current one not at all while the arm moves).  A
    host that knows this puts the state the pictures belong to under ``image_state``; without
    it they are taken to be current.
    """

    shown = obs.get("image_state")
    return shown if isinstance(shown, dict) and shown else (obs.get("state") or {})


def _view(camera: str, state: dict[str, Any]) -> sight.View | None:
    """A camera's pose from the state alone: the head camera is fixed, a wrist camera rides on
    its arm's end-effector link."""

    if camera == "cam_head":
        return sight.head_view()
    arm = _WRISTS.get(camera)
    pose = state.get(f"{arm}_ee_pose") if arm else None
    if pose is None:
        return None
    return sight.wrist_view([float(v) for v in np.ravel(pose)[:7]])


def _scene(primitives: Any, obs: dict[str, Any]) -> dict[str, Any]:
    """What has been measured in the images of this observation (kept until they change)."""

    marks = []
    for name in sorted(obs.get("vision") or {}):
        color = (obs["vision"][name] or {}).get("color")
        if color is not None:
            marks.append(zlib.crc32(np.ascontiguousarray(np.asarray(color)[::8, ::8]).tobytes()))
    key = tuple(marks)
    scene = getattr(primitives, "_scene", None)
    if not isinstance(scene, dict) or scene.get("key") != key:
        scene = {"key": key, "regions": []}
        try:
            primitives._scene = scene
        except AttributeError:
            pass
    return scene


def _heights(primitives: Any) -> dict[str, tuple[float, str, float | None]]:
    known = getattr(primitives, "_measured_heights", None)
    if known is None:
        known = {}
        try:
            primitives._measured_heights = known
        except AttributeError:
            pass
    return known


def _behind_robot(mask: np.ndarray, outline: np.ndarray) -> bool:
    """Whether the robot's outline runs along the mask's edge: it then hides part of the object."""

    grown = mask.copy()
    for _ in range(RIM_PX):
        wider = grown.copy()
        wider[1:] |= grown[:-1]
        wider[:-1] |= grown[1:]
        wider[:, 1:] |= grown[:, :-1]
        wider[:, :-1] |= grown[:, 1:]
        grown = wider
    rim = grown & ~mask
    return bool(rim.any()) and float(outline[rim].mean()) >= HIDDEN_RIM_SHARE


def _with_vh(geo: dict[str, Any] | None, info: dict[str, Any] | None) -> dict[str, Any] | None:
    """Attach VH uncertainty to an ``object_geometry`` result without changing its keys."""

    if geo is None or info is None:
        return geo
    out = dict(geo)
    out["sigma_m"] = info.get("sigma_m")
    out["quality"] = {"vh": info.get("quality")}
    return out


def _measure_in_colour(
    primitives: Any,
    obs: dict[str, Any],
    camera: str,
    mask: np.ndarray,
    text_prompt: str | None,
    min_score: float,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """An object's geometry from its mask in ``camera`` and whatever the other cameras show of it.

    The other cameras are asked for the object twice: by the same words, and by the pixels
    where points of the first mask's rays fall in their image (:func:`.sight.seeds`);
    :func:`.sight.measure` takes of those masks the one that is the same object.
    Returns the geometry (``object_geometry`` of the surface points) and what was seen.
    """

    state = _shown(obs)
    vision = obs.get("vision") or {}
    seen: dict[str, Any] = {"views": 1}
    view = _view(camera, state)
    if view is None:
        return None, seen
    first = sight.Sight(view, mask)
    sam3 = getattr(primitives, "sam3_client", None)
    others = []
    spots = sight.seeds(first)
    for name in vision:
        if name == camera or sam3 is None:
            continue
        other = _view(name, state)
        color = (vision[name] or {}).get("color")
        if other is None or color is None:
            continue
        robot = sight.robot_pixels(other, state, own=_WRISTS.get(name))
        masks = []
        if text_prompt:
            res = sam3.segment(color, text_prompt=text_prompt, min_score=min_score)
            if res.found:
                masks.append(np.asarray(res.mask, dtype=bool))
        tried: list[tuple[int, int]] = []
        if len(spots):
            r, c, depth = other.project(spots)
            for ri, ci, di in zip(r, c, depth, strict=True):
                at = (int(round(float(ri))), int(round(float(ci))))
                inside = 0 <= at[0] < other.shape[0] and 0 <= at[1] < other.shape[1]
                if di <= 0.02 or not inside or robot[at]:
                    continue
                if any(abs(at[0] - a) + abs(at[1] - b) < SEED_APART_PX for a, b in tried):
                    continue
                if any(m[at] for m in masks):
                    continue  # the mask there is already a candidate
                tried.append(at)
                res = sam3.segment(color, point=[at[0], at[1]], min_score=min_score)
                if res.found:
                    masks.append(np.asarray(res.mask, dtype=bool))
        if masks:
            others.append([sight.Sight(other, m, robot) for m in masks])
    key = " ".join(str(text_prompt or "").lower().split())
    known = _heights(primitives).get(key) if key else None
    res = sight.measure(first, others, known=known)
    if res is None:
        return None, seen
    seen["views"] = int(res["views"])
    vh_info = None
    try:
        vh_views = [view]
        vh_masks = [np.asarray(mask, dtype=bool)]
        for group in others:
            for candidate in group:
                vh_views.append(candidate.view)
                vh_masks.append(candidate.mask)
        vh_info = vh.assess(
            np.asarray(res["points"], dtype=np.float64),
            vh_views,
            vh_masks,
            height_guess=int(res["views"]) < 2,
        )
    except Exception:  # noqa: BLE001 - uncertainty must not break locate
        vh_info = None
    if res["views"] == 1 and not res.get("remembered"):
        # one camera, nothing to check it against: has the robot got in front of the object?
        outline = sight.robot_pixels(view, state, own=_WRISTS.get(camera), scale=1.0, between=False)
        if _behind_robot(np.asarray(mask, dtype=bool), outline):
            if res.get("outgrown"):
                # two cameras measured it taller than what shows now: the rest is behind the arm
                seen["hidden"] = (
                    "the robot's arm hides part of it now (move the arm away and locate again)"
                )
                return None, seen
            seen["guess"] = (
                "one camera sees it and the robot's arm is in front of part of it: its size and "
                "place may be off (move the arm away and locate again)"
            )
            points = np.asarray(res["points"], dtype=np.float64)
            _scene(primitives, obs)["regions"].append(
                {"camera": camera, "rows": res["rows"], "cols": res["cols"], "points": points}
            )
            return _with_vh(object_geometry(points), vh_info), seen
    if res["views"] >= 2:
        rough = res["match"] is not None and res["match"] < ROUGH_MATCH
        if key and not rough:
            # only what the cameras agreed on well is kept: a rough reading (an object in the
            # gripper read as a column down to the table) would spoil every later one
            _heights(primitives)[key] = (float(res["height_m"]), str(res["kind"]), res["match"])
        if rough:
            seen["guess"] = (
                "the cameras agree only roughly: its height may be centimetres off "
                "(locate it again from above before a grasp)"
            )
    elif res.get("remembered"):
        seen["guess"] = "its height as measured before"
    else:
        seen["guess"] = (
            "one camera sees it: its height is a guess (locate it again from above before a grasp)"
        )
    points = np.asarray(res["points"], dtype=np.float64)
    _scene(primitives, obs)["regions"].append(
        {"camera": camera, "rows": res["rows"], "cols": res["cols"], "points": points}
    )
    return _with_vh(object_geometry(points), vh_info), seen


def probe(primitives: Any, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows, without a depth image.

    The object under the pixel is segmented from that pixel and measured as ``locate`` measures
    one; the answer is where the pixel's ray meets it.  A pixel on nothing that stands out
    (the table, or something too flat to measure) is where its ray meets the table.
    """

    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    state = _shown(obs)
    view = _view(camera, state)
    if view is None:
        return {"error": f"no pose for camera {camera!r} in the state"}
    row, col = int(row), int(col)
    if not (0 <= row < view.shape[0] and 0 <= col < view.shape[1]):
        return {
            "error": f"pixel [{row}, {col}] is outside the {view.shape[0]} x {view.shape[1]} image"
        }

    def answer(xyz: np.ndarray, surface: str) -> dict[str, Any]:
        depth = float(-((xyz - view.pos) @ view.rot)[2])
        return {
            "camera": camera,
            "pixel": [row, col],
            "world_xyz": [round(float(v), 4) for v in xyz],
            "depth_m": round(depth, 4),
            "surface": surface,
        }

    def on_table() -> dict[str, Any]:
        xy, ok = view.on_plane(np.array([row]), np.array([col]), kin.TABLE_Z)
        x, y = float(xy[0, 0]), float(xy[0, 1])
        on = kin.TABLE_X[0] - 0.01 <= x <= kin.TABLE_X[1] + 0.01
        on = on and kin.TABLE_Y[0] - 0.01 <= y <= kin.TABLE_Y[1] + 0.01
        if not ok[0] or not on:
            return {"error": "the pixel looks past the table: there is no depth image to say where"}
        return answer(np.array([x, y, kin.TABLE_Z]), "table")

    def in_region(region: dict[str, Any]) -> dict[str, Any] | None:
        if region["camera"] != camera or len(region["rows"]) == 0:
            return None
        gap = (region["rows"] - row) ** 2 + (region["cols"] - col) ** 2
        i = int(np.argmin(gap))
        if gap[i] > PROBE_REACH_PX**2:
            return None
        if gap[i] == 0:
            return answer(region["points"][i], "object")
        # between measured pixels: this pixel's own ray, as far out as its neighbour's point
        d = view.rays(np.array([row]), np.array([col]))[0]
        depth = float(-((region["points"][i] - view.pos) @ view.rot)[2])
        return answer(view.pos + d * depth, "object")

    scene = _scene(primitives, obs)
    for region in scene["regions"]:
        hit = in_region(region)
        if hit is not None:
            return hit
    for flat in scene.get("flat", ()):
        if flat["camera"] == camera and flat["mask"][row, col]:
            return on_table()
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return on_table()
    res = sam3.segment(color, point=[row, col], min_score=0.0)
    mask = np.asarray(res.mask, dtype=bool) if res.found else None
    if mask is None or not mask[row, col] or mask.sum() > PROBE_TABLE_SHARE * mask.size:
        if mask is not None and mask[row, col]:
            scene.setdefault("flat", []).append({"camera": camera, "mask": mask})
        return on_table()
    geo, _seen = _measure_in_colour(primitives, obs, camera, mask, None, 0.0)
    if geo is not None:
        hit = in_region(scene["regions"][-1])
        if hit is not None:
            return hit
    scene.setdefault("flat", []).append({"camera": camera, "mask": mask})
    return on_table()


def _with_cov(payload: dict[str, Any], matrix: Any) -> dict[str, Any]:
    """Attach a 3x3 covariance and its scalar sigma to a point result."""

    if matrix is None:
        return payload
    try:
        cov_arr = np.asarray(matrix, dtype=np.float64)
        if cov_arr.shape != (3, 3):
            return payload
        out = dict(payload)
        out["covariance_m2"] = [[round(float(v), 9) for v in row] for row in cov_arr]
        out["sigma_m"] = round(float(cov.sigma_scalar(cov_arr)), 6)
        return out
    except Exception:  # noqa: BLE001 - uncertainty is optional
        return payload


def back_project(primitives: Any, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows: through the depth image where there is one."""

    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    if colour_only(primitives, cam):
        result = probe(primitives, row, col, camera)
        view = _view(camera, _shown(obs))
        if view is not None and not result.get("error"):
            if result.get("surface") == "table":
                try:
                    result = _with_cov(
                        result,
                        cov.plane_point_sigma(view, int(row), int(col), kin.TABLE_Z),
                    )
                except Exception:  # noqa: BLE001
                    pass
        return result


def locate(
    primitives: Any,
    text_prompt: str,
    camera: str = "cam_head",
    min_score: float = 0.2,
) -> dict[str, Any]:
    """Segment an object by text and measure it in 3D from the depth image."""

    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return {"error": "text_prompt must be a non-empty string"}
    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return {"error": "sam3_client not configured"}
    res = sam3.segment(color, text_prompt=text_prompt, min_score=float(min_score))
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    out: dict[str, Any] = {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3),
        "area_px": int(mask.sum()),
        "centroid_rc": [int(rows.mean()), int(cols.mean())] if len(rows) else None,
    }
    if colour_only(primitives, cam):
        view = _view(camera, _shown(obs))
        if view is not None:
            outline = sight.robot_pixels(
                view, _shown(obs), own=_WRISTS.get(camera), scale=1.0, between=False
            )
            share = float(outline[mask].mean()) if mask.any() else 0.0
            if share > 0:
                out["robot_px_fraction"] = round(share, 3)
            if share >= ROBOT_MASK_SHARE and float(res.score) < ROBOT_MASK_SCORE:
                out["views"] = 1
                out["geometry_error"] = "the mask lies on the robot's own arm or gripper"
                return out
        geo, seen = _measure_in_colour(primitives, obs, camera, mask, text_prompt, float(min_score))
        out["views"] = seen["views"]
        if seen.get("guess"):
            out["height_guess"] = seen["guess"]
        if geo is None:
            out["geometry_error"] = (
                seen.get("hidden") or "too little of it above the table (flat, far or hidden)"
            )
            return out
        x, y = float(geo["center_xyz"][0]), float(geo["center_xyz"][1])
        if not (
            kin.TABLE_X[0] - OFF_TABLE_M <= x <= kin.TABLE_X[1] + OFF_TABLE_M
            and kin.TABLE_Y[0] - OFF_TABLE_M <= y <= kin.TABLE_Y[1] + OFF_TABLE_M
        ):
            out["geometry_error"] = "what the mask shows is not on the table"
            return out
        out.update(geo)
        return out


def _step(primitives: Any) -> int:
    try:
        return int(primitives.env.get_status().get("step", 0))
    except (AttributeError, TypeError, ValueError):
        return 0


def _pose_ledger(primitives: Any) -> dict[str, dict[str, Any]]:
    """Per-episode last measured pose per prompt: the memory ``verify`` compares against."""

    ledger = getattr(primitives, "_pose_ledger", None)
    if ledger is None:
        ledger = {}
        try:
            primitives._pose_ledger = ledger
        except AttributeError:
            pass
    return ledger


def _measure_center(result: dict[str, Any]) -> list[float] | None:
    if result.get("fused_center_xyz") is not None:
        return [float(v) for v in result["fused_center_xyz"]]
    primary = result.get("primary") or {}
    center = primary.get("center_xyz")
    return None if center is None else [float(v) for v in center]


# ---------------------------------------------------------------------------
# small features: the triangulated centroid first, one wrist view on the surface plane second
# ---------------------------------------------------------------------------
#
# The visual hull's centre is biased in z by half the measured object's height, while a
# mask-centroid triangulation of a feature a few pixels wide is sub-millimetre on the visible
# surface (P4-a: rms 0.5 mm over head + three wrist sightings).  So when a feature is small the
# triangulated centroid is the measurement's primary, with its own covariance; the wrist-plane
# back-projection (one wrist ray intersected with the measured surface ``top_z``) stands in
# only when the triangulation is not available (fewer than two sightings, or rays whose RMS
# perpendicular distance exceeds :data:`TRI_USABLE_M`).  The path is off unless the episode's
# ``small_feature_mm`` boot option says how large the features are that it should be used for;
# it adds no tool and no argument (see :func:`measure`).

#: A mask-centroid triangulation is usable when its rays' RMS perpendicular distance is at
#: most this (metres): the same floor ``measure`` applies to its own triangulation.
TRI_USABLE_M = 0.020


def _small_feature_mm(primitives: Any) -> float | None:
    """The episode's ``small_feature_mm`` option (millimetres), or None when it is off."""

    value = getattr(primitives, "_small_feature_mm", None)
    if value is None:
        return None
    try:
        millimetres = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(millimetres) or millimetres <= 0.0:
        return None
    return millimetres


def _mask_spans(mask: np.ndarray) -> tuple[float, float]:
    """A mask's row and column spans in pixels (inclusive; 0 for an empty mask)."""

    rows, cols = np.nonzero(np.asarray(mask, dtype=bool))
    if not len(rows):
        return 0.0, 0.0
    return float(rows.max() - rows.min() + 1), float(cols.max() - cols.min() + 1)


def _robot_share(view: Any, mask: np.ndarray, obs: dict[str, Any], name: str) -> float | None:
    """The share of a wrist mask that lies on that arm's own gripper, or None if unknown."""

    try:
        robot = sight.robot_pixels(view, _shown(obs), own=_WRISTS.get(name))
        return float(robot[mask].mean()) if np.asarray(mask, dtype=bool).any() else None
    except Exception:  # noqa: BLE001 - the outline is a guard, not the measurement
        return None


def _wrist_entry(
    view: Any, mask: np.ndarray, obs: dict[str, Any], name: str, score: Any = None
) -> dict[str, Any]:
    """What one wrist camera saw of the feature: its view, mask and robot overlap."""

    entry: dict[str, Any] = {
        "view": view,
        "mask": np.asarray(mask, dtype=bool),
        "score": None if score is None else float(score),
    }
    entry["robot_share"] = _robot_share(view, entry["mask"], obs, name)
    return entry


def _wrist_sighting(
    obs: dict[str, Any], sam3: Any, name: str, text_prompt: str, min_score: float
) -> dict[str, Any] | None:
    """Segment the feature in one wrist photograph that the measurement did not name."""

    cam = _camera(obs, name)
    view = _view(name, _shown(obs))
    if cam is None or view is None or cam.get("color") is None:
        return None
    try:
        res = sam3.segment(cam["color"], text_prompt=text_prompt, min_score=float(min_score))
    except Exception:  # noqa: BLE001 - an unasked camera is optional, never fatal
        return None
    if not getattr(res, "found", False):
        return None
    mask = np.asarray(res.mask, dtype=bool)
    if not mask.any():
        return None
    return _wrist_entry(view, mask, obs, name, getattr(res, "score", None))


def _extra_wrist_sightings(
    obs: dict[str, Any],
    sam3: Any,
    seen: set[str],
    text_prompt: str,
    min_score: float,
) -> dict[str, dict[str, Any]]:
    """The wrist cameras the observation has and the measurement did not ask for.

    ``measure``'s long-standing default camera list names the wrists ``wrist_right`` /
    ``wrist_left`` while the observation calls them ``cam_right_wrist`` / ``cam_left_wrist``,
    so a default ``measure`` reads the head alone.  The small-feature path may read the very
    photographs the observation already carries: it segments them only after the size gate
    has fired, and only when the caller did not name its cameras (an explicit list stands).
    """

    out: dict[str, dict[str, Any]] = {}
    for name in _WRISTS:
        if name in seen:
            continue
        entry = _wrist_sighting(obs, sam3, name, text_prompt, min_score)
        if entry is not None:
            out[name] = entry
    return out


def _mm_per_px(view: Any, point: Sequence[float], focal: float | None = None) -> float | None:
    """How many millimetres one pixel spans at a world point seen by ``view``.

    The projection is ``f / depth`` pixels per metre, so a pixel is ``depth / f`` metres: the
    optical-axis depth of the point over the focal length (``fx`` across, ``fy`` down).  A
    point behind the camera, a missing rotation or a non-positive focal length returns None.
    """

    try:
        pos = np.asarray(view.pos, dtype=np.float64).reshape(3)
        rot = getattr(view, "rot", None)
        if rot is None:
            rot = np.asarray(view.pose, dtype=np.float64)[:3, :3]
        local = (np.asarray(point, dtype=np.float64).reshape(3) - pos) @ np.asarray(
            rot, dtype=np.float64
        )
        depth = float(-local[2])
        focal = float(view.fx if focal is None else focal)
    except (AttributeError, IndexError, TypeError, ValueError):
        return None
    if not math.isfinite(depth) or depth <= 0.0 or not math.isfinite(focal) or focal <= 0.0:
        return None
    return 1000.0 * depth / focal


def _centroid_triangulation(found: dict[str, dict[str, Any]], cameras: Sequence[str]) -> Any | None:
    """The triangulated point of several mask centroids, with its covariance.

    Method A of the small-feature path: every sighting of the feature contributes one ray
    through the centroid of its mask, and the point is the least-squares intersection of all
    of them (each ray with its own range, as :func:`robodojo_measure.triangulate_rays` does).
    The sigma is the same first-order covariance ``measure`` uses for its triangulation
    (``robodojo_covariance.triangulation_sigma`` on the ray bundle).  Unusable when fewer than
    two sightings contribute or the rays' RMS perpendicular distance exceeds
    :data:`TRI_USABLE_M` (the same 20 mm floor ``measure`` applies to its own tri).
    """

    from . import covariance as cov
    from .measure import Candidate, triangulate_rays

    names = list(dict.fromkeys(str(name) for name in cameras if name))
    origins: list[Any] = []
    directions: list[Any] = []
    used: list[str] = []
    for name in names:
        entry = found.get(name)
        if entry is None or entry.get("view") is None or entry.get("mask") is None:
            continue
        rows, cols = np.nonzero(np.asarray(entry["mask"], dtype=bool))
        if not len(rows):
            continue
        row, col = float(rows.mean()), float(cols.mean())
        origins.append(np.asarray(entry["view"].pos, dtype=np.float64))
        directions.append(
            np.asarray(entry["view"].rays(np.array([row]), np.array([col]))[0], dtype=np.float64)
        )
        used.append(name)
    if len(origins) < 2:
        return None
    point, rms, views = triangulate_rays(origins, directions)
    if point is None:
        return None
    try:
        sigma = float(
            cov.sigma_scalar(cov.triangulation_sigma(origins, directions, point, rms=rms))
        )
        sigma_source = "triangulation_covariance"
    except (TypeError, ValueError):
        sigma = None if rms is None else float(rms)
        sigma_source = "midpoint_rms"
    usable = rms is not None and float(rms) <= TRI_USABLE_M
    return Candidate(
        "tri",
        np.asarray(point, dtype=np.float64),
        bool(usable),
        residual=rms,
        views=int(views),
        sigma_m=sigma,
        quality={
            "residual_m": rms,
            "rays": int(views),
            "sigma_source": sigma_source,
            "cameras": used,
            "reason": "" if usable else "centroid-ray residual too large for a correspondence",
        },
    )


def _small_feature_candidate(
    primary_raw: dict[str, Any],
    found: dict[str, dict[str, Any]],
    surface_points: Any = None,
) -> tuple[Any | None, dict[str, Any]]:
    """The wrist-view point on the measured surface plane, and how it was obtained.

    ``primary_raw`` is the measurement's ``locate`` result (it carries the surface height as
    ``top_z``); ``found`` maps every measured camera that saw the feature to its view and mask;
    ``surface_points`` is the visual-hull cloud the same measurement produced, whose vertical
    spread about its own median is the plane-fit residual.  Returns ``(candidate, detail)``;
    ``candidate`` is None with a reason in ``detail`` when the plane point cannot be formed.
    """

    from . import covariance as cov
    from .measure import Candidate, plane_point

    detail: dict[str, Any] = {"used": False, "camera": None, "reason": ""}
    try:
        z_plane = float(primary_raw.get("top_z"))
    except (TypeError, ValueError):
        detail["reason"] = "no measured surface height (top_z)"
        return None, detail
    if not math.isfinite(z_plane) or z_plane <= float(kin.TABLE_Z):
        detail["reason"] = "the measured surface height is not above the table"
        return None, detail
    # The plane-fit residual: the measured surface cloud's vertical spread about its own
    # median.  A flat feature on a surface is coplanar (residual ~0); a sloped or thick one is
    # not, and its plane is then less certain.  The height itself is read on the sight model's
    # level grid, where the neighbouring level cannot be excluded, so one level is added in
    # quadrature (a model resolution, not a measurement of this scene).
    fit = 0.0
    if surface_points is not None:
        cloud = np.asarray(surface_points, dtype=np.float64)
        if cloud.ndim == 2 and cloud.shape[1] == 3 and len(cloud) >= 3 and np.isfinite(cloud).all():
            fit = float(np.sqrt(np.mean((cloud[:, 2] - float(np.median(cloud[:, 2]))) ** 2)))
    sigma_z = math.hypot(fit, float(sight.LEVEL_M))
    # The wrist sighting with the finest pixel: the same feature is a few pixels in the camera
    # that measured it and a hundred in the wrist that comes close to it.
    best = None
    for name, entry in found.items():
        if name not in _WRISTS:
            continue
        view, mask = entry.get("view"), entry.get("mask")
        if view is None or mask is None:
            continue
        share = entry.get("robot_share")
        if share is not None and float(share) >= ROBOT_MASK_SHARE:
            continue  # the wrist is looking at its own fingers, not at the feature
        rows, cols = np.nonzero(np.asarray(mask, dtype=bool))
        if not len(rows):
            continue
        row, col = float(rows.mean()), float(cols.mean())
        hit = plane_point(view, row, col, z_plane)
        if hit is None:
            continue
        scale = _mm_per_px(view, hit)
        if scale is None:
            continue
        key = (scale, -int(len(rows)), str(name))
        if best is None or key < best[0]:
            best = (key, str(name), view, row, col, float(scale))
    if best is None:
        detail["reason"] = "no wrist camera measured the feature"
        return None, detail
    _, name, view, row, col, scale = best
    hit = plane_point(view, row, col, z_plane)
    if hit is None:
        detail["reason"] = "the wrist ray does not meet the measured surface plane"
        return None, detail
    try:
        matrix = cov.plane_point_sigma(
            view,
            row,
            col,
            z_plane,
            sigma_px=cov.DEFAULT_PIXEL_SIGMA_PX,
            sigma_z=sigma_z,
        )
        sigma = float(cov.sigma_scalar(matrix))
    except (TypeError, ValueError):
        detail["reason"] = "the plane point has no covariance"
        return None, detail
    quality = {
        "mode": "wrist_plane",
        "camera": name,
        "plane_z": round(z_plane, 6),
        "plane_sigma_m": round(sigma_z, 6),
        "surface_fit_rms_m": round(fit, 6),
        "mm_px": round(scale, 4),
        "pixel_rc": [round(row, 3), round(col, 3)],
        "sigma_px": cov.DEFAULT_PIXEL_SIGMA_PX,
        "sigma_source": "plane_point_covariance",
    }
    detail.update(
        {
            "used": True,
            "camera": name,
            "plane_z": z_plane,
            "plane_sigma_m": sigma_z,
            "fit_rms_m": fit,
            "mm_px": scale,
            "center": np.asarray(hit, dtype=np.float64),
            "sigma_m": sigma,
        }
    )
    return (
        Candidate(
            "plane",
            np.asarray(hit, dtype=np.float64),
            True,
            residual=None,
            views=1,
            sigma_m=sigma,
            quality=quality,
        ),
        detail,
    )


def _px_extent(
    primary_raw: dict[str, Any],
    primary_camera: str | None,
    found: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """The primary mask's pixel size and its millimetres per pixel (diagnostics and gate).

    ``short_px`` is the shorter side of the mask's bounding box (the direction a small feature
    is resolved worst in), ``mm_px`` the projected scale at the feature's measured surface
    (``depth / focal`` of the axis the short side runs along) and ``size_mm`` their product:
    how large the feature is, in millimetres, as this measurement sees it.
    """

    from .measure import plane_point

    out: dict[str, Any] = {
        "camera": primary_camera,
        "short_px": None,
        "long_px": None,
        "mm_px": None,
        "size_mm": None,
    }
    entry = found.get(primary_camera) if primary_camera else None
    if entry is None and found:
        # The caller may have named a camera whose segmentation came back empty (or no
        # camera at all): fall back to the sighting with the largest mask, which is the
        # clearest view of the feature this measurement actually has.
        primary_camera, entry = max(
            found.items(),
            key=lambda item: float(np.count_nonzero(item[1].get("mask"))),
        )
        out["camera"] = primary_camera
    if entry is None:
        return out
    view, mask = entry.get("view"), entry.get("mask")
    if view is None or mask is None:
        return out
    row_span, col_span = _mask_spans(mask)
    if row_span <= 0.0 or col_span <= 0.0:
        return out
    short_row = row_span <= col_span
    rows, cols = np.nonzero(np.asarray(mask, dtype=bool))
    row, col = float(rows.mean()), float(cols.mean())
    point = None
    try:
        z = float(primary_raw.get("top_z"))
    except (TypeError, ValueError):
        z = None
    if z is not None and math.isfinite(z):
        point = plane_point(view, row, col, z)
    if point is None:
        center = primary_raw.get("center_xyz")
        point = None if center is None else np.asarray(center, dtype=np.float64)
    if point is None:
        return out
    focal = float(getattr(view, "fy" if short_row else "fx", 0.0))
    scale = _mm_per_px(view, point, focal=focal)
    short, long = (row_span, col_span) if short_row else (col_span, row_span)
    out.update(
        {
            "short_px": round(short, 3),
            "long_px": round(long, 3),
            "mm_px": None if scale is None else round(scale, 4),
            "size_mm": None if scale is None else round(short * scale, 3),
        }
    )
    return out


def _plane_detail(detail: dict[str, Any]) -> dict[str, Any]:
    """The small-feature plane attempt as JSON-ready diagnostics (neutral field names)."""

    def number(value: Any, digits: int) -> float | None:
        try:
            out = float(value)
        except (TypeError, ValueError):
            return None
        return round(out, digits) if math.isfinite(out) else None

    center = detail.get("center")
    xyz = None
    if center is not None:
        try:
            xyz = [round(float(v), 6) for v in np.asarray(center, dtype=np.float64).reshape(3)]
        except (TypeError, ValueError):
            xyz = None
    return {
        "used": bool(detail.get("used")),
        "checked": bool(detail.get("checked")),
        "camera": detail.get("camera"),
        "reason": str(detail.get("reason") or ""),
        "plane_z": number(detail.get("plane_z"), 6),
        "plane_sigma_m": number(detail.get("plane_sigma_m"), 6),
        "fit_rms_m": number(detail.get("fit_rms_m"), 6),
        "sigma_m": number(detail.get("sigma_m"), 6),
        "center_xyz": xyz,
    }


def measure(
    primitives: Any,
    text_prompt: str,
    cameras: list[str] | None = None,
    min_score: float = 0.2,
) -> dict[str, Any]:
    """Multi-view measurement: visual-hull ``locate`` plus mask-ray triangulation.

    Returns independent candidates and an S/M/L/invalid confidence.  It does not
    move the robot and does not substitute a mask centroid for a pose: the
    triangulated point is a cross-check, not the primary output.

    When the episode enables the ``small_feature_mm`` boot option and the feature's mask is
    that small in the camera that measured it, the mask-centroid triangulation of every
    sighting becomes the primary (its covariance is the measurement's sigma); only if that
    triangulation is not available (fewer than two sightings or ray rms above
    :data:`TRI_USABLE_M`) does a wrist camera's mask centroid back-projected onto the
    measurement's own measured surface plane (``top_z``) stand in, with the plane's
    uncertainty propagated to the point.  The result then also carries ``measurement_mode``
    (``triangulated`` / ``plane`` / ``fused``: where the returned centre came from) and
    ``px_extent`` (the mask's pixel size, its millimetres per pixel, and which of the two
    methods was used); with the option off the answer is exactly what it always was.
    """

    from . import kinematics as kin
    from .measure import Candidate, confidence, fuse, plane_point, triangulate_rays

    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return {"error": "text_prompt must be a non-empty string"}
    obs = _obs(primitives)
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return {"error": "sam3_client not configured"}
    small_mm = _small_feature_mm(primitives)
    vision = obs.get("vision") or {}
    names = (
        list(cameras)
        if cameras
        else [n for n in ("cam_head", "cam_right_wrist", "cam_left_wrist") if n in vision]
    )
    if not names:
        names = list(vision)[:3]
    origins: list[Any] = []
    directions: list[Any] = []
    plane_centers: list[Any] = []
    per_view: list[dict[str, Any]] = []
    vh_views: list[Any] = []
    vh_masks: list[Any] = []
    found: dict[str, dict[str, Any]] = {}
    for name in names:
        cam = _camera(obs, name)
        view = _view(name, _shown(obs))
        if cam is None or view is None or cam.get("color") is None:
            per_view.append({"camera": name, "found": False, "reason": "camera/view missing"})
            continue
        res = sam3.segment(cam["color"], text_prompt=text_prompt, min_score=float(min_score))
        if not res.found:
            per_view.append({"camera": name, "found": False})
            continue
        mask = np.asarray(res.mask, dtype=bool)
        if small_mm is not None:
            found[name] = {"view": view, "mask": mask}
        rows, cols = np.nonzero(mask)
        if not len(rows):
            per_view.append({"camera": name, "found": True, "area_px": 0})
            continue
        row, col = float(rows.mean()), float(cols.mean())
        origins.append(np.asarray(view.pos, dtype=np.float64))
        directions.append(
            np.asarray(view.rays(np.array([row]), np.array([col]))[0], dtype=np.float64)
        )
        vh_views.append(view)
        vh_masks.append(mask)
        pp = plane_point(view, row, col, kin.TABLE_Z)
        if pp is not None:
            plane_centers.append(pp)
        per_view.append(
            {
                "camera": name,
                "found": True,
                "area_px": int(mask.sum()),
                "centroid_rc": [int(round(row)), int(round(col))],
                "score": round(float(res.score), 3),
            }
        )

    # The small-feature path reuses the surface cloud ``locate`` is about to measure: the
    # scene keeps what was measured in this observation's images (see :func:`_scene`), so the
    # regions this call appends are the ones that belong to this measurement.
    surface_before = len(_scene(primitives, obs)["regions"]) if small_mm is not None else 0
    primary_raw = locate(
        primitives,
        text_prompt,
        camera=names[0] if names else "cam_head",
        min_score=float(min_score),
    )
    surface_points = None
    if small_mm is not None and names:
        for region in reversed(_scene(primitives, obs)["regions"][surface_before:]):
            if region.get("camera") == names[0]:
                surface_points = region.get("points")
                break
    primary = None
    if primary_raw.get("found") and primary_raw.get("center_xyz") is not None:
        views = int(primary_raw.get("views") or 0)
        guess = bool(primary_raw.get("height_guess"))
        sigma_vh = primary_raw.get("sigma_m")
        quality = dict(primary_raw.get("quality") or {})
        quality.setdefault("sigma_source", "vh_unavailable")
        quality.update(
            {
                "views": views,
                "height_guess": guess,
                "mask_score": primary_raw.get("score"),
                "area_px": primary_raw.get("area_px"),
                "robot_px_fraction": primary_raw.get("robot_px_fraction"),
            }
        )
        primary = Candidate(
            "vh",
            np.asarray(primary_raw["center_xyz"], dtype=np.float64),
            True,
            residual=None,
            views=views,
            sigma_m=sigma_vh,
            quality=quality,
        )
    tri_raw = None
    if len(origins) >= 2:
        tri_raw, rms, n = triangulate_rays(origins, directions)
    triangulated = None
    if tri_raw is not None:
        try:
            tri_cov = cov.triangulation_sigma(origins, directions, np.asarray(tri_raw), rms=rms)
            sigma_tri = cov.sigma_scalar(tri_cov)
            tri_source = "triangulation_covariance"
        except Exception:  # noqa: BLE001 - fall back to the midpoint residual
            sigma_tri = float(rms) if rms is not None else None
            tri_source = "midpoint_rms"
        # Mask-centroid rays are not a true cross-view correspondence: for a
        # silhouette centroid the residual can be tens of mm even when the
        # object is measured well.  Keep the candidate as diagnostics, but do
        # not let it drive needs_view/confidence when its residual is large.
        tri_usable = rms is not None and float(rms) <= TRI_USABLE_M
        triangulated = Candidate(
            "tri",
            np.asarray(tri_raw),
            tri_usable,
            residual=rms,
            views=n,
            sigma_m=sigma_tri,
            quality={
                "residual_m": rms,
                "rays": n,
                "sigma_source": tri_source,
                "reason": ""
                if tri_usable
                else "centroid-ray residual too large for a correspondence",
            },
        )
    plane = None
    if plane_centers:
        plane_quality: dict[str, Any] = {"sigma_source": "none", "note": "soft table prior"}
        plane_sigma = None
        try:
            info = plane_unc.assess_plane(
                vh_views,
                vh_masks,
                kin.TABLE_Z,
                object_center=primary.center if primary is not None else None,
            )
            plane_sigma = info.get("sigma_m")
            plane_quality = dict(info.get("quality") or {})
        except Exception:  # noqa: BLE001 - plane is a soft prior
            pass
        plane = Candidate(
            "plane",
            np.mean(np.asarray(plane_centers), axis=0),
            True,
            reason="table-plane centroid",
            views=len(plane_centers),
            sigma_m=plane_sigma,
            quality=plane_quality,
        )
    # ---- small features: the triangulated centroid first, the wrist plane as fallback -------
    # The gate is the feature's own physical size as this measurement sees it: the shorter
    # side of the primary mask's bounding box times the millimetres per pixel at the measured
    # surface.  When it fires, the mask-centroid rays of every sighting the measurement can
    # get (the cameras it was asked for, plus the observation's wrist photographs when the
    # caller named no cameras) are intersected: on a feature this small those rays are a
    # sub-millimetre measurement, while the visual hull's centre is biased in z by half the
    # object's height.  Only when the triangulation is not available (fewer than two sightings
    # or ray rms above TRI_USABLE_M) does the wrist-plane back-projection stand in.
    a_primary = False
    b_primary = False
    checked_plane = None
    tri_detail: dict[str, Any] = {
        "used": False,
        "cameras": [],
        "views": 0,
        "rms_m": None,
        "sigma_m": None,
        "reason": "",
    }
    plane_detail: dict[str, Any] = {"used": False, "checked": False, "reason": ""}
    px_extent: dict[str, Any] | None = None
    if small_mm is not None:
        primary_camera = names[0] if names else None
        px_extent = _px_extent(primary_raw, primary_camera, found)
        size_mm = px_extent.get("size_mm")
        if size_mm is None:
            reason = "no pixel extent for the primary measurement"
            tri_detail["reason"] = reason
            plane_detail["reason"] = reason
        elif float(size_mm) > small_mm:
            reason = "the feature is larger than small_feature_mm"
            tri_detail["reason"] = reason
            plane_detail["reason"] = reason
        else:
            if not cameras:
                # the observation's wrist photographs, read only now that the gate fired
                found.update(
                    _extra_wrist_sightings(obs, sam3, set(names), text_prompt, float(min_score))
                )
            for name, entry in found.items():
                if name in _WRISTS and "robot_share" not in entry:
                    # the wrist outline is only worth drawing once the gate has fired
                    entry["robot_share"] = _robot_share(entry["view"], entry["mask"], obs, name)
            # A: the measurement's own triangulation, or one built on every sighting it has
            a_cameras = [str(name) for name in names if str(name) in found]
            candidate_a = triangulated
            if (candidate_a is None or not candidate_a.valid) and any(
                str(name) not in names for name in found
            ):
                candidate_a = _centroid_triangulation(found, list(found))
                if candidate_a is not None:
                    a_cameras = [
                        str(name) for name in ((candidate_a.quality or {}).get("cameras") or found)
                    ]
            if candidate_a is not None:
                tri_detail.update(
                    {
                        "cameras": a_cameras,
                        "views": int(candidate_a.views),
                        "rms_m": candidate_a.residual,
                        "sigma_m": candidate_a.sigma_m,
                        "reason": (
                            ""
                            if candidate_a.valid
                            else str((candidate_a.quality or {}).get("reason") or "")
                        ),
                    }
                )
            else:
                tri_detail["reason"] = (
                    "fewer than two cameras saw the feature"
                    if len(found) < 2
                    else "the centroid rays do not intersect"
                )
            if candidate_a is not None and candidate_a.valid:
                # A is the primary; its covariance is the measurement's uncertainty
                quality = dict(candidate_a.quality or {})
                quality["mode"] = "triangulated_primary"
                quality["vh_center_xyz"] = (
                    None if primary is None else [round(float(v), 6) for v in primary.center]
                )
                quality["vh_sigma_m"] = None if primary is None else primary.sigma_m
                primary = Candidate(
                    "tri",
                    np.asarray(candidate_a.center),
                    True,
                    residual=candidate_a.residual,
                    views=candidate_a.views,
                    sigma_m=candidate_a.sigma_m,
                    quality=quality,
                )
                triangulated = primary
                a_primary = True
                tri_detail["used"] = True
                # the wrist plane point is the independent cross-check (and the fallback)
                checked_plane, plane_detail = _small_feature_candidate(
                    primary_raw, found, surface_points
                )
                plane_detail["used"] = False
                plane_detail["checked"] = checked_plane is not None
            else:
                # A is unavailable.  The wrist-plane point is a *diagnostic* only: on a
                # non-planar small object its plane prior is off by several millimetres
                # (measured cross-task: 3.6 mm), so it must never become the primary
                # measurement.  The old fused result stands, with A's failure recorded.
                checked_plane, plane_detail = _small_feature_candidate(
                    primary_raw, found, surface_points
                )
                plane_detail["used"] = False
                plane_detail["checked"] = checked_plane is not None
                plane_detail["reason"] = (
                    "the triangulated centroid is unavailable; the plane point is a "
                    "diagnostic, not a primary measurement"
                )
            # cameras the small-feature path read that the measurement did not list
            involved: list[str] = []
            if a_primary:
                involved = [str(name) for name in (tri_detail.get("cameras") or [])]
            elif b_primary and primary is not None:
                used_camera = str((primary.quality or {}).get("camera") or "")
                involved = [used_camera] if used_camera else []
            for camera in involved:
                if not camera or camera in names:
                    continue
                names.append(camera)
                sighting = found.get(camera) or {}
                mask = sighting.get("mask")
                if mask is None:
                    continue
                rows, cols = np.nonzero(np.asarray(mask, dtype=bool))
                score = sighting.get("score")
                per_view.append(
                    {
                        "camera": camera,
                        "found": True,
                        "area_px": int(len(rows)),
                        "centroid_rc": [int(round(rows.mean())), int(round(cols.mean()))],
                        "score": None if score is None else round(float(score), 3),
                    }
                )
    checking = checked_plane if a_primary else triangulated
    conf = confidence(primary, checking, plane)
    if a_primary and checked_plane is not None:
        # the second candidate is the wrist plane point (not the table-plane candidate the
        # ``plane`` field carries): say so instead of the generic "plane"
        conf = dict(conf)
        conf["reason"] = str(conf.get("reason") or "").replace("plane", "the wrist plane point")

    fused = (
        fuse([c for c in (primary, triangulated) if c is not None])
        if conf["level"] in ("S", "M")
        else None
    )
    sigma_primary = primary.sigma_m if primary is not None else None
    sigma_tri = triangulated.sigma_m if triangulated is not None else None
    plane_iou = (plane.quality or {}).get("mean_iou") if plane is not None else None
    needs_view = bool(
        conf["level"] in ("L", "invalid")
        or (sigma_primary is not None and sigma_primary > 0.012)
        or (plane_iou is not None and float(plane_iou) < 0.20)
    )
    ledger = _pose_ledger(primitives)
    previous = ledger.get(text_prompt)
    current = (
        fused
        if fused is not None
        else (None if primary is None or not primary.valid else np.asarray(primary.center))
    )
    delta = None
    stale = None
    if previous is not None and current is not None:
        delta = float(np.linalg.norm(np.asarray(current) - np.asarray(previous["center"])))
        stale = bool(delta > max(3.0 * float(sigma_primary or 0.0), 0.005))
    if current is not None:
        ledger[text_prompt] = {
            "center": [float(v) for v in current],
            "sigma_m": sigma_primary,
            "step": _step(primitives),
        }
    note = "triangulation is a cross-check, not a pose; never replace locate with a mask centroid"
    if a_primary:
        note = (
            "the triangulated mask-centroid point is the primary (small-feature path); the "
            "visual-hull centre is biased in z by half the object's height and is kept only "
            "as provenance"
        )
    elif b_primary:
        note = (
            "the wrist plane back-projection is the primary (small-feature path); the "
            "triangulated centroid was not available"
        )
    result = {
        "text_prompt": text_prompt,
        "cameras": names,
        "views": per_view,
        "primary": primary.as_dict() if primary else None,
        "triangulation": triangulated.as_dict() if triangulated else None,
        "plane": plane.as_dict() if plane else None,
        "confidence": conf,
        "needs_view": needs_view,
        "uncertainty": {
            "primary_sigma_m": sigma_primary,
            "triangulation_sigma_m": sigma_tri,
            "plane_warp_overlap": (
                (plane.quality or {}).get("mean_iou") if plane is not None else None
            ),
            "note": "VH sigma is vh_sigma; tri sigma is covariance; plane sigma is plane warp",
        },
        "fused_center_xyz": None if fused is None else [round(float(v), 6) for v in fused],
        "delta_since_last_m": None if delta is None else round(delta, 6),
        "stale_since_last": stale,
        "note": note,
    }
    if small_mm is not None and px_extent is not None:
        px_extent["triangulated"] = {
            "used": a_primary,
            "cameras": list(tri_detail.get("cameras") or []),
            "views": int(tri_detail.get("views") or 0),
            "rms_m": (
                None if tri_detail.get("rms_m") is None else round(float(tri_detail["rms_m"]), 6)
            ),
            "sigma_m": (
                None
                if tri_detail.get("sigma_m") is None
                else round(float(tri_detail["sigma_m"]), 6)
            ),
            "reason": str(tri_detail.get("reason") or ""),
        }
        px_extent["plane"] = _plane_detail(plane_detail)
        result["measurement_mode"] = (
            "triangulated" if a_primary else ("plane" if b_primary else "fused")
        )
        result["px_extent"] = px_extent
    return result


def verify(
    primitives: Any,
    text_prompt: str,
    expected_xyz: Sequence[float] | None = None,
    cameras: list[str] | None = None,
    tol_m: float | None = None,
    min_score: float = 0.2,
) -> dict[str, Any]:
    """Re-measure an object and compare it with its last measured pose (or ``expected_xyz``).

    Generic action-effect check: after a reorient, release, transport or place, the caller
    re-measures and gets the displacement from the last accepted pose.  ``stale`` is true when
    the displacement exceeds the measurement uncertainty (three sigma) or ``tol_m``; it is a
    geometry result, not a task instruction.  The comparison updates the per-episode ledger.
    """

    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return {"error": "text_prompt must be a non-empty string"}
    ledger = _pose_ledger(primitives)
    previous = ledger.get(text_prompt)
    result = measure(primitives, text_prompt, cameras=cameras, min_score=min_score)
    if "error" in result:
        return {"error": result["error"], "text_prompt": text_prompt, "found": False}
    current = _measure_center(result)
    expected = (
        [float(v) for v in expected_xyz]
        if expected_xyz is not None
        else (None if previous is None else [float(v) for v in previous["center"]])
    )
    sigma = (result.get("uncertainty") or {}).get("primary_sigma_m")
    if current is not None:
        ledger[text_prompt] = {"center": current, "sigma_m": sigma, "step": _step(primitives)}
    delta = None
    consistent = None
    stale = None
    if current is not None and expected is not None:
        delta = float(np.linalg.norm(np.asarray(current) - np.asarray(expected)))
        threshold = max(3.0 * float(sigma or 0.0), float(tol_m) if tol_m is not None else 0.01)
        consistent = bool(delta <= threshold)
        stale = not consistent
    return {
        "text_prompt": text_prompt,
        "found": current is not None,
        "center_xyz": None if current is None else [round(float(v), 6) for v in current],
        "expected_xyz": None if expected is None else [round(float(v), 6) for v in expected],
        "delta_m": None if delta is None else round(delta, 6),
        "sigma_m": None if sigma is None else round(float(sigma), 6),
        "consistent": consistent,
        "stale": stale,
        "confidence": result.get("confidence"),
        "needs_view": result.get("needs_view"),
        "reason": (
            "no previous measurement"
            if expected is None
            else "no current measurement"
            if current is None
            else "pose within uncertainty"
            if consistent
            else "pose changed beyond uncertainty"
        ),
    }


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------


def look_from(
    primitives: Any,
    start_joints: dict[str, list[float]],
    target_xyz: Sequence[float],
    view: int = 0,
    arm: str = "right",
    radius_m: float = 0.16,
) -> dict[str, Any]:
    """Move one wrist camera to a new viewpoint around a measured target.

    This is the active-perception primitive: a disagreement between independent
    measurements cannot be resolved from one robot pose, so move the wrist and
    measure again.  The offset is generic (above / back-up / side); collision
    and reach checks stay in ``move_pose``; nothing is grasped.
    """

    try:
        target = np.asarray([float(v) for v in target_xyz], dtype=np.float64)
    except (TypeError, ValueError):
        return {"error": "target_xyz must be three numbers"}
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        return {"error": "target_xyz must be three finite numbers"}
    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    if not isinstance(view, int) or view not in (0, 1, 2, 3):
        return {"error": "view must be an integer in 0..3"}
    try:
        radius = float(radius_m)
    except (TypeError, ValueError, OverflowError):
        return {"error": "radius_m must be a finite number"}
    if not math.isfinite(radius) or not 0.08 <= radius <= 0.30:
        return {"error": "radius_m must be in [0.08, 0.30]"}
    offsets = (
        (0.0, 0.0, radius),
        (-radius, 0.0, 0.6 * radius),
        (0.0, -radius, 0.6 * radius),
        (0.0, radius, 0.6 * radius),
    )
    dx, dy, dz = offsets[view]
    xyz = target + np.asarray([dx, dy, dz], dtype=np.float64)
    xyz[2] = max(float(xyz[2]), float(kin.TABLE_Z) + 0.06)
    res = move_pose(primitives, start_joints, xyz.tolist(), arm=arm, path="auto")
    out = {
        "view": int(view),
        "arm": arm,
        "target_xyz": [round(float(v), 6) for v in xyz],
        "moved": bool(res.get("reached", False)),
    }
    if res.get("error"):
        out["error"] = res["error"]
    out["move"] = res
    return out
