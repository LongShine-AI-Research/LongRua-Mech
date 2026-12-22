# Portions adapted from PyRUA-Lean (Copyright 2026 PyRUA-Lean Contributors, licensed
# under Apache-2.0); substantially refactored and extended by LongRua-Mech Contributors (2026).

"""Typed robot API used by the clean RGB profile and mechanism spine."""

from __future__ import annotations

import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from ...runtime.custody import HostCustodyLedger
from ..backend import Backend, EpisodeFinished, ToolError
from ..types import CAMERAS
from . import sight, tools
from .servo import PULL_ACTIONS, validate_serve

TCP_OFFSET = 0.145
MOVE_TOL_M = 0.01
MOVE_TOL_DEG = 5.0


@dataclass(frozen=True)
class ArmState:
    """One arm at a recorded step.

    tcp_pos: the grasp point [x, y, z] in the world frame, metres: the middle of
        the finger pads, 0.145 m out along the pointing direction from the
        end-effector link.  ``move_to`` drives this point.
    pitch / yaw / roll: the gripper's orientation, degrees (see the class
        docstring): ``pitch`` 0 points level and 90 straight down, ``yaw`` is
        the heading of the pointing direction on the table (0 away from the
        robot, +90 towards the robot's left), ``roll`` the turn of the fingers
        about the pointing direction (0 as at the start).  Pointing straight
        down, ``yaw`` alone says how the fingers lie and ``roll`` reads 0.
    eef_pos: position of the end-effector link (the wrist flange), metres.
    eef_quat: end-effector orientation as a unit quaternion [w, x, y, z].
    jaw_heading_deg: heading of the directed finger axis (-link y) projected
        onto the table, from world +x; None when that projection is too small.
        Stable near pitch=90, where it equals yaw minus roll. This is the
        gripper's heading, not an object's orientation.
    gripper: measured gripper opening, normalised: 1.0 = open, 0.0 = closed on
        nothing; closed on an object 0.002 + 0.109 x this reading is the
        object's width in metres.
        (Gripper COMMANDS use the opposite sign convention: see ``set_gripper``.)
    joints: the six arm joint angles, radians (the last turns the fingers about
        the pointing direction).
    """

    tcp_pos: tuple[float, float, float]
    pitch: float
    yaw: float
    roll: float
    eef_pos: tuple[float, float, float]
    eef_quat: tuple[float, float, float, float]
    gripper: float
    joints: tuple[float, ...]

    @property
    def jaw_heading_deg(self) -> float | None:
        rotation = _rotation(self.eef_quat)
        return _projected_heading(-rotation[0][1], -rotation[1][1])


@dataclass(frozen=True)
class State:
    """Snapshot of both arms at one recorded step.

    step: index of the recorded step (0 = initial scene).  A new step is
        recorded after every motion call.
    task: the task instruction given by the benchmark (authoritative).
    left / right: the two arms (``state.arm("left")`` picks one by name).
    truncated: the action port has ended and further motion is unavailable.
    """

    step: int
    task: str
    left: ArmState
    right: ArmState
    truncated: bool

    def arm(self, name: str) -> ArmState:
        if name == "left":
            return self.left
        if name == "right":
            return self.right
        raise ValueError("arm must be 'left' or 'right'")


@dataclass(frozen=True)
class Move:
    """Outcome of ``move_to``.

    target_xyz: the requested grasp-point position.
    start_xyz / final_xyz: where the grasp point was before and after.
    dist_to_target_m: distance from ``final_xyz`` to ``target_xyz``.
    orientation_error_deg: how far the final orientation is from the one asked
        (the angles passed, the others as they were).
    pitch / yaw / roll: the orientation the gripper ended with, degrees.
    target_angles: resolved requested pitch/yaw/roll, including inherited
        values for omitted angles; None if an older host did not report it.
    target_jaw_heading_deg / jaw_heading_deg: requested and final directed
        finger headings projected onto the table, from world +x. None if
        unavailable or the projection is too small. Near straight down the
        heading is yaw minus roll; the empty gripper may turn 180 degrees.
    orientation_warning: explains when an omitted inherited roll changes the
        top-down finger heading from an explicitly requested yaw. Does not
        change the motion or mean the IK missed its resolved rotation.
    reached: within position_tolerance_m and 5 degrees of the target.
    position_tolerance_m: requested position accuracy; defaults to 0.01 m.
    path: ``"line"`` (the grasp point moved along a straight line),
        ``"joint"`` (the joints swung straight to the solution) or None
        (nothing moved).
    ik_error: why nothing moved (the pose is out of reach, or every way there
        goes through the table), or None.  An out-of-reach target names the
        nearby poses that ARE reachable (a less steep pitch here, or this
        orientation higher or lower).
    note: set when the exact pose was out of reach but one within 2 cm and
        8 degrees was not: the arm went there instead (``dist_to_target_m``
        and ``orientation_error_deg`` say how far off it is).
    blocked: the arm stopped short of a planned pose it could reach: something
        is in the way, or a held object is pushing against something.
    steps_used: native actions consumed.
    truncated: the native-action budget ran out.
    """

    arm: str
    target_xyz: tuple[float, float, float]
    start_xyz: tuple[float, float, float]
    final_xyz: tuple[float, float, float]
    dist_to_target_m: float
    orientation_error_deg: float
    pitch: float
    yaw: float
    roll: float
    reached: bool
    path: str | None
    ik_error: str | None
    note: str | None
    blocked: bool
    steps_used: int
    truncated: bool
    target_angles: dict[str, float] | None = None
    target_jaw_heading_deg: float | None = None
    jaw_heading_deg: float | None = None
    orientation_warning: str | None = None
    position_tolerance_m: float = MOVE_TOL_M


@dataclass(frozen=True)
class MovePreview:
    """Outcome of ``preview_move``: zero-step kinematic dry-run for a candidate pose.

    arm: ``"left"`` or ``"right"``.
    target_xyz: requested grasp-point position [x, y, z], metres.
    reachable: True when IK and table-clearance checks succeed for the requested path.
    path: planned trajectory mode (``"line"`` or ``"joint"``), or None if unreachable.
    steps_est: estimated native waypoint actions before settling (0 when unreachable).
    target_angles: resolved requested pitch/yaw/roll, including inherited angles.
    target_jaw_heading_deg: projected top-down finger heading of target_angles, or None.
    ik_error: why the pose or path was rejected, or None.
    note: set when the exact pose was out of reach and a nearby pose within 2 cm and
        8 degrees was substituted.
    alternatives: nearby reachable pitch or height adjustments when out of reach.
    """

    arm: str
    target_xyz: tuple[float, float, float]
    reachable: bool
    path: str | None
    steps_est: int
    target_angles: dict[str, float] | None = None
    target_jaw_heading_deg: float | None = None
    ik_error: str | None = None
    note: str | None = None
    alternatives: tuple[str, ...] = ()


@dataclass(frozen=True)
class Gripper:
    """Outcome of ``set_gripper``.

    commanded: ``"closed"`` or ``"open"``.
    opening: the opening once the fingers stopped (1.0 = open, 0.0 = closed on
        nothing).
    holding: after a close, the fingers stopped apart (an opening above 0.01,
        about 3 mm): something is between them.  It does not say what: check
        that the intended object moves with the arm. After any OPEN it is
        None: jaw opening cannot establish whether an object detached.
    width_m: after a close, the width of what is held, across the fingers
        (0.0 when nothing is), else None.
    steps_used: native actions consumed.
    step: native actions executed so far (None if the runtime did not report it).
    truncated: the action port ended.
    commanded_opening: requested jaw opening (0 = close, 1 = full OPEN).
    release_state: ``"unverified"`` after any OPEN, including a full OPEN;
        ``"not_requested"`` after a close. Inspect withdrawal RGB for detachment.
    """

    arm: str
    commanded: str
    opening: float
    holding: bool | None
    width_m: float | None
    steps_used: int
    step: int | None
    truncated: bool
    commanded_opening: float | None = None
    release_state: str = "not_requested"


@dataclass(frozen=True)
class Home:
    """Outcome of ``home``.

    This reports where the swing ended.  It is a description of the arm, not a
    judgement of the episode: whether the scene satisfies the instruction is
    decided after the episode ends, from the scene, and no field here changes
    that.

    arm: ``"left"``, ``"right"`` or ``"both"``, as requested.
    reached: every joint of the returned arm(s) ended within 0.01 rad of the
        angle it had when the episode started.  False means the swing stopped
        short of those angles within its action budget; it does not mean the
        task failed, and True does not mean the task succeeded.
    max_joint_error_rad: the largest difference that remains.
    steps_used: native actions consumed.
    truncated: the native-action budget ran out.
    """

    arm: str
    reached: bool
    max_joint_error_rad: float
    steps_used: int
    truncated: bool


@dataclass(frozen=True)
class ObjectPose:
    """Outcome of ``locate``: an object measured from its mask and the depth image.

    found: SAM3 produced a mask scoring at least ``min_score``.
    center_xyz: [x, y, z] of the middle of the smallest rectangle around the
        object's footprint, at half its height above the table, metres.  A
        handle, a spout or a tail is part of the footprint and moves the
        middle away from the body's.  None when no 3D measurement was
        possible (see ``note``).
    top_z: height of the object's top surface (the highest points seen).
    height_m: ``top_z`` above the table surface (0.765 m).
    length_m / width_m: the long and the short side of the smallest rectangle
        around the footprint.
    long_axis_deg: direction of the long side on the table, degrees from +x
        (-90 .. 90); of a square, one of its sides.
    grasp_yaw: the ``yaw`` for ``move_to(..., pitch=90, yaw=grasp_yaw)``:
        pointing straight down, the fingers then close across the short side
        (a cube's: across two faces).
    score: SAM3 confidence.
    centroid: (row, col) of the mask in the image, as ``Segment.centroid``.
    area_px: mask pixels.
    camera: the camera measured from.
    note: why there is no 3D measurement (a flat object, no depth), else None.

    The camera sees the top and the near side.  The far side of an object that
    is round about an upright axis (a bottle, a cup) is filled in from the arc
    that is seen; the far side of anything else, and what other things or the
    robot's own gripper hide, is not measured, so such a footprint can be
    shorter than the object.  A held object is usually not found from the head
    camera.
    """

    found: bool
    center_xyz: tuple[float, float, float] | None
    top_z: float | None
    height_m: float | None
    length_m: float | None
    width_m: float | None
    long_axis_deg: float | None
    grasp_yaw: float | None
    score: float | None
    centroid: tuple[int, int] | None
    area_px: int
    camera: str
    note: str | None


@dataclass(frozen=True)
class Segment:
    """Outcome of ``segment``.

    found: SAM3 produced a mask scoring at least ``min_score``.
    centroid: (row, col) of the mask centroid (mean of the mask pixels, floored),
        or None.  Pass exactly this pixel, with the same camera, to
        ``back_project``.
    area_px: number of mask pixels (0 when not found).
    score: SAM3 confidence in [0, 1], None when not found.
    box: mask bounding box as reported by SAM3, or None.
    """

    found: bool
    centroid: tuple[int, int] | None
    area_px: int
    score: float | None
    box: Any
    camera: str


@dataclass(frozen=True)
class WorldPoint:
    """Outcome of ``back_project``: the surface point seen at one pixel.

    xyz: world [x, y, z], metres.  It is a visible SURFACE point (the top of
        an object as the camera sees it), not the object's centre.
    depth_m: distance of that point along the camera's optical axis.
    """

    pixel: tuple[int, int]
    xyz: tuple[float, float, float]
    depth_m: float
    camera: str


def _camera(name: Any, cameras: tuple[str, ...]) -> str:
    if name not in cameras:
        raise ValueError(f"camera must be one of {cameras}, got {name!r}")
    return str(name)


def _sequence(value: Any) -> tuple[float, ...]:
    """A list or numpy array as a tuple of floats; ``()`` when it is neither."""
    if value is None:
        return ()
    try:
        return tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return ()


def _scalar(value: Any, default: float = 0.0) -> float:
    """First element of a possibly nested one-value sequence (``[0.97]``, a numpy array)."""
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
        return default


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _rotation(quat: Sequence[float]) -> list[list[float]]:
    """[w, x, y, z] to a 3x3 rotation (rows)."""
    w, x, y, z = (float(v) for v in quat)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def _projected_heading(x: float, y: float) -> float | None:
    if not math.isfinite(x) or not math.isfinite(y) or math.hypot(x, y) < 1e-6:
        return None
    return _wrap(math.degrees(math.atan2(y, x)))


def gripper_angles(quat: Sequence[float]) -> tuple[float, float, float]:
    """(pitch, yaw, roll) in degrees of an end-effector quaternion [w, x, y, z].

    The end-effector link's x axis is the pointing direction and its y axis the
    line the fingers close along; the orientation is ``Rz(90 + yaw) Ry(pitch)
    Rx(roll)`` (the starting pose is 0, 0, 0: pointing away from the robot,
    level, fingers side by side).  Within a degree of straight down, yaw and
    roll turn about the same axis: yaw carries their difference, roll reads 0.
    """
    r = _rotation(quat)
    point = (r[0][0], r[1][0], r[2][0])
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -point[2]))))
    if math.hypot(point[0], point[1]) < math.sin(math.radians(1.0)):  # within 1 degree
        jaw = (r[0][1], r[1][1])
        return pitch, _wrap(math.degrees(math.atan2(-jaw[1], -jaw[0]))), 0.0
    yaw = math.degrees(math.atan2(point[1], point[0])) - 90.0
    a, p = math.radians(90.0 + yaw), math.radians(pitch)
    ca, sa, cp, sp = math.cos(a), math.sin(a), math.cos(p), math.sin(p)
    base = [[ca * cp, -sa, ca * sp], [sa * cp, ca, sa * sp], [-sp, 0.0, cp]]  # Rz(a) Ry(p)
    # rest = base^T r is a rotation about x by roll: read it off its (2,1) and (1,1) entries
    r21 = sum(base[k][2] * r[k][1] for k in range(3))
    r11 = sum(base[k][1] * r[k][1] for k in range(3))
    return pitch, _wrap(yaw), _wrap(math.degrees(math.atan2(r21, r11)))


def _arm_state(raw: dict[str, Any], name: str) -> ArmState:
    pose = _sequence(raw.get(f"{name}_ee_pose"))
    if len(pose) != 7:
        pose = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    r = _rotation(pose[3:])
    tcp = tuple(pose[i] + r[i][0] * TCP_OFFSET for i in range(3))
    pitch, yaw, roll = gripper_angles(pose[3:])
    return ArmState(
        tcp_pos=tcp,  # type: ignore[arg-type]
        pitch=round(pitch, 2),
        yaw=round(yaw, 2),
        roll=round(roll, 2),
        eef_pos=pose[:3],  # type: ignore[arg-type]
        eef_quat=pose[3:],  # type: ignore[arg-type]
        gripper=_scalar(raw.get(f"{name}_ee_joint_state")),
        joints=_sequence(raw.get(f"{name}_arm_joint_state")),
    )


def _angle(value: Any, name: str) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number of degrees or None, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


@dataclass(frozen=True)
class ObjectSight(ObjectPose):
    """Outcome of ``locate``: an object measured from its masks in the colour cameras.

    found: SAM3 produced a mask scoring at least ``min_score``.
    center_xyz: [x, y, z] of the middle of the smallest rectangle around the
        object's footprint, at half its height above the table, metres.  A
        handle, a spout or a tail is part of the footprint and moves the
        middle away from the body's.  None when no 3D measurement was
        possible (see ``note``).
    top_z: height of the object's top surface.
    height_m: ``top_z`` above the table surface (0.765 m).
    length_m / width_m: the long and the short side of the smallest rectangle
        around the footprint.
    long_axis_deg: direction of the long side on the table, degrees from +x
        (-90 .. 90); of a square, one of its sides.
    grasp_yaw: the ``yaw`` for ``move_to(..., pitch=90, yaw=grasp_yaw)``:
        pointing straight down, the fingers then close across the short side
        (a cube's: across two faces).
    views: how many cameras agreed on the measurement.  1: nothing but the
        camera asked saw the object, and its height is a guess (see
        ``locate``); ``note`` says which guess.
    score: SAM3 confidence.
    centroid: (row, col) of the mask in the image, as ``Segment.centroid``.
    area_px: mask pixels.
    camera: the camera measured from.
    note: what limits the measurement (one camera only; two that agree only
        roughly; the mask is the robot's own arm, or not on the table; too
        flat or too far to measure), else None.
    same_centroid_queries: distinct recent text queries selecting exactly the
        same integer centroid in this observation and camera, including this
        query when there is a conflict. Empty does not certify identity.

    The object is taken to stand on the table.  What other things or the
    robot's own arm hide of it is not measured, so a partly hidden object
    comes out smaller and off-centre.  A held object is usually not found from
    the head camera.
    """

    views: int = 1
    same_centroid_queries: tuple[str, ...] = ()


@dataclass(frozen=True)
class SeenPoint(WorldPoint):
    """Outcome of ``back_project``: the point seen at one pixel.

    xyz: world [x, y, z], metres: where the pixel's ray meets the object under
        the pixel, or the table.
    depth_m: distance of that point along the camera's optical axis.
    surface: ``"object"`` when the pixel lies on something that could be
        measured, ``"table"`` when the point is on the table top (z = 0.765):
        the pixel shows the table, or something too flat or too far to measure.
    """

    surface: str = "table"


def _floats(value: Any, n: int, name: str) -> tuple[float, ...]:
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be {n} numbers, got {value!r}") from exc
    if len(vals) != n or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} must be {n} finite numbers, got {value!r}")
    return vals


def _tuple3(value: Any) -> tuple[float, float, float]:
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        vals = ()
    if len(vals) != 3:
        return (math.nan, math.nan, math.nan)
    return vals


def _arm(name: Any) -> str:
    if name not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {name!r}")
    return str(name)


def _command(value: Any, *, allow_keep: bool) -> int:
    """A gripper command: 1 closes, -1 opens, 0 keeps (``move_to`` only)."""
    allowed = (-1, 0, 1) if allow_keep else (-1, 1)
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if number not in allowed:
        words = "1 (close), -1 (open) or 0 (keep)" if allow_keep else "1 (close) or -1 (open)"
        raise ValueError(f"gripper must be {words}, got {value!r}")
    return int(number)


def _target_jaw_heading(angles: dict[str, float]) -> float | None:
    if not all(k in angles for k in ("pitch", "yaw", "roll")):
        return None
    pitch, yaw, roll = (math.radians(angles[k]) for k in ("pitch", "yaw", "roll"))
    # Project -R[:, 1], with R = Rz(90 + yaw) Ry(pitch) Rx(roll).
    x = math.cos(yaw) * math.cos(roll) + math.sin(yaw) * math.sin(pitch) * math.sin(roll)
    y = math.sin(yaw) * math.cos(roll) - math.cos(yaw) * math.sin(pitch) * math.sin(roll)
    return _projected_heading(x, y)


class RoboDojoRobot:
    """ARX-X5 dual-arm RGB station. World axes are x across, y away, and z up.

    Motion targets the grasp point in world metres, with angles in degrees.
    Pitch is zero when level and 90 when pointing straight down. At level,
    yaw rotates from world +y toward -x. Roll turns the jaws around the tool axis.
    RGB and proprioception report the scene at recorded observations. Use the
    signed gripper commands for actions and measured opening to assess contact.
    The official Detail Description specifies the requested scene and end state.
    """

    ARMS = ("left", "right")
    LEFT, RIGHT = ARMS
    CLOSE = 1
    OPEN = -1
    KEEP = 0
    CAMERAS = CAMERAS
    RESULT_TYPES: ClassVar[tuple[type, ...]] = (
        State,
        ArmState,
        Move,
        MovePreview,
        Gripper,
        Home,
        ObjectSight,
        Segment,
        SeenPoint,
    )
    RGB_PRIMITIVES = (
        "task",
        "state",
        "image",
        "camera_meta",
        "show",
        "artifact",
        "segment",
        "back_project",
        "locate",
        "preview_move",
        "move_to",
        "set_gripper",
        "home",
    )
    POLICY_MEMBERS = (
        "ARMS", "LEFT", "RIGHT", "OPEN", "CLOSE", "KEEP", "CAMERAS", *RGB_PRIMITIVES,
    )
    SERVO_MEMBERS = ("measure", "look_from", "verify", "serve")

    def __init__(
        self, backend: Backend, *, enable_servo_tools: bool = False,
        custody: HostCustodyLedger | None = None,
    ) -> None:
        self._backend = backend
        self._show_requests: list[bytes] = []
        self._locate_query_history: tuple[int | None, list] = (None, [])
        self._custody = custody if custody is not None else HostCustodyLedger()
        self._custody.update_budget(backend.env_steps())
        if enable_servo_tools:
            self.POLICY_MEMBERS = (*self.POLICY_MEMBERS, *self.SERVO_MEMBERS)

    def custody_summary(self) -> dict[str, Any]:
        return self._custody.custody_summary()

    def take_images(self) -> list[bytes]:
        images, self._show_requests = self._show_requests, []
        return images

    def _guard(self) -> None:
        if self._backend.episode_over():
            raise EpisodeFinished("the episode has ended")

    def require_tools(self, *names: str) -> None:
        missing = [name for name in names if not self._backend.has_tool(name)]
        if missing:
            raise ToolError(f"missing device capabilities: {missing}")

    def _readonly(self, tool: str, kwargs: dict, build=None):
        self.require_tools(tool)
        payload = self._backend.execute_tool(tool, kwargs)
        if payload.get("error"):
            raise ToolError(payload["error"])
        return payload if build is None else build(payload)

    def _stateful(self, tool: str, kwargs: dict, build):
        self._guard()
        command = kwargs.get("gripper")
        if tool == "grip":
            phase = "grasp" if command == self.CLOSE else "release"
            reserve = tools.GRIP_MAX_ACTIONS
        elif tool == "move_pose":
            if command == self.CLOSE:
                phase, reserve = "carry", tools.GRIP_MAX_ACTIONS  # reserve a release stroke
            elif command == self.OPEN:
                phase, reserve = "release", tools.GRIP_MAX_ACTIONS
            else:
                phase, reserve = "move", 1
        elif tool == "serve":
            phase = kwargs["mode"]
            reserve = {
                "grasp": tools.GRIP_MAX_ACTIONS + 1,  # close and lift
                "place": tools.GRIP_MAX_ACTIONS + 1,  # open and withdraw
                "insert": PULL_ACTIONS if kwargs["verify"] == "pull" else 1,
            }.get(phase, 1)
        elif tool == "home":
            phase, reserve = "home", tools.HOME_MAX_ACTIONS
        else:
            phase, reserve = tool, 1
        before = self._backend.env_steps()
        self._custody.update_budget(before)
        budget = self._custody.begin_phase(phase, kwargs["arm"], reserve_steps=reserve)
        payload: dict[str, Any] = {}
        try:
            envelope = self._readonly(tool, kwargs)
            payload = envelope["payload"]
            if payload.get("error"):
                raise ToolError(payload["error"])
            return build(
                {**payload, "truncated": bool(payload.get("truncated") or envelope["truncated"])}
            )
        finally:
            after = self._backend.env_steps()
            self._custody.update_budget(after)
            delta = 0 if after is None or before is None else after - before
            steps = max(delta, int(payload.get("steps_used") or 0))
            holding = payload.get("holding") if tool == "grip" else payload.get("held")
            self._custody.end_phase(
                budget, steps_used=steps, holding=holding,
                contact=bool(payload.get("contact") or payload.get("blocked") or holding is True),
            )

    @property
    def task(self) -> str:
        """The official Detail Description."""
        return self.state().task

    def state(self, step: int = -1) -> State:
        """Measured proprioception and the recorded observation index."""
        record = self._readonly("view_env_state", {"step": step})
        raw = record["state"]
        return State(
            record["step"],
            record["instruction"],
            _arm_state(raw, "left"),
            _arm_state(raw, "right"),
            record["truncated"],
        )

    def _current_state(self) -> State:
        return self.state()

    def _latest_state(self) -> State:
        return self.state()

    def image(self, camera: str = "cam_head", *, resolution: str = "high", step: int = -1) -> Any:
        """Return the RGB pixel array for a recorded camera frame."""
        import numpy as np
        from PIL import Image

        if resolution != "high":
            raise ValueError("only original RGB resolution is available")
        return np.asarray(Image.open(io.BytesIO(self.artifact(f"{camera}.png", step=step)))).copy()

    def artifact(self, name: str, *, step: int = -1) -> bytes:
        """Return a previously observed camera PNG."""
        return self._backend.artifact(name, step)

    def show(self, camera: str = "cam_head") -> None:
        """Attach the latest RGB frame to the current cell result."""
        self._show_requests.append(self.artifact(f"{camera}.png"))

    def camera_meta(self, camera: str = "cam_head", *, step: int = -1) -> dict[str, Any]:
        """Return RGB intrinsics and camera-to-world calibration for one recorded step."""
        camera = _camera(camera, self.CAMERAS)
        record = self._readonly("view_env_state", {"step": step})
        meta = dict(record["cameras"].get(camera, {}))
        side = camera.removeprefix("cam_").removesuffix("_wrist")
        wrist_pose = record["image_state"].get(f"{side}_ee_pose")
        pose = (
            sight.head_view()
            if camera == "cam_head"
            else (sight.wrist_view(wrist_pose) if wrist_pose is not None else None)
        )
        if "extrinsics_matrix" in meta:
            meta.setdefault("extrinsic_matrix", meta["extrinsics_matrix"])
        if pose is not None:
            meta.setdefault(
                "intrinsic_matrix",
                [
                    [pose.fx, 0.0, pose.cx],
                    [0.0, pose.fy, pose.cy],
                    [0.0, 0.0, 1.0],
                ],
            )
            meta.setdefault("extrinsic_matrix", pose.pose.tolist())
        return meta

    def segment(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> Segment:
        """Segment an object in the current image of ``camera`` by a text prompt (SAM3).

        Args:
            text_prompt: identify one object by its visible properties.
            camera: ``"cam_head"`` (default), ``"cam_left_wrist"`` or
                ``"cam_right_wrist"``.
            min_score: masks scoring below this are reported as not found.
        Returns:
            Segment; when ``found``, pass ``centroid`` (row, col) to
            ``back_project`` with the same camera to get a world point.  The
            mask is the best match for the text, not a guarantee of identity:
            check where it is against the image.
        Raises:
            ToolError: the camera image or the SAM3 service is unavailable.
        """
        camera = _camera(camera, self.CAMERAS)
        prompt = str(text_prompt)
        if not prompt.strip():
            raise ValueError("text_prompt must not be empty")
        kwargs: dict[str, Any] = {
            "text_prompt": prompt,
            "camera": camera,
            "min_score": float(min_score),
        }
        p = self._readonly("segment", kwargs)
        if not p.get("found"):
            return Segment(False, None, 0, None, None, str(p.get("camera", camera)))
        centroid = p.get("centroid_rc") or ()
        moments = p.get("mask_moments") or ()
        return Segment(
            found=True,
            centroid=(int(centroid[0]), int(centroid[1])) if len(centroid) == 2 else None,
            area_px=int(moments[0]) if moments else 0,
            score=float(p["score"]) if p.get("score") is not None else None,
            box=p.get("box_px"),
            camera=str(p.get("camera", camera)),
        )

    def measure(
        self,
        text_prompt: str,
        cameras: Sequence[str] | None = None,
        min_score: float = 0.2,
    ) -> dict[str, Any]:
        """Multi-view measurement with independent candidates and uncertainty.

        Wraps the host's ``measure`` tool: visual-hull ``locate`` plus mask-ray
        triangulation and table-plane agreement.  The result is a plain dict with
        ``primary``/``triangulation``/``plane`` candidates, ``confidence``,
        ``uncertainty``, ``needs_view`` and ``fused_center_xyz``.  Nothing moves.

        Args:
            text_prompt: one object by its visible properties.
            cameras: cameras to use; None means the host's default three.
            min_score: masks scoring below this are reported as not found.
        """
        prompt = str(text_prompt)
        if not prompt.strip():
            raise ValueError("text_prompt must not be empty")
        kwargs: dict[str, Any] = {"text_prompt": prompt, "min_score": float(min_score)}
        if cameras is not None:
            kwargs["cameras"] = [str(c) for c in cameras]
        result = self._readonly("measure", kwargs)
        self._custody.sighting(
            "measure", found=any(view.get("found") for view in result.get("views", ())),
        )
        return result

    def look_from(
        self,
        target_xyz: Sequence[float],
        view: int = 0,
        arm: str = "right",
        radius_m: float = 0.16,
    ) -> dict[str, Any]:
        """Move a wrist camera to a new viewpoint around a measured target.

        Active-perception primitive: use when ``measure`` reports L/invalid or
        ``needs_view``; then call ``measure`` again.  ``radius_m`` must be in
        ``[0.08, 0.30]`` (default 0.16); ``view`` is 0..3 (above/back/side/other
        side).  The host checks reach and collision; this method does not grasp
        or move the object.
        """
        xyz = [float(v) for v in target_xyz]
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise ValueError("target_xyz must be three finite numbers")
        if arm not in self.ARMS:
            raise ValueError(f"arm must be one of {self.ARMS}")
        if not isinstance(view, int) or not 0 <= view <= 3:
            raise ValueError("view must be an integer in 0..3")
        kwargs = {
            "target_xyz": xyz,
            "view": int(view),
            "arm": arm,
            "radius_m": float(radius_m),
        }
        return self._stateful("look_from", kwargs, build=lambda p: p)

    def preview_move(
        self,
        xyz: Sequence[float],
        arm: str = "right",
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        path: str = "auto",
    ) -> MovePreview:
        """Read-only kinematic dry-run for ``move_to`` at zero native actions.

        Checks IK reachability, table clearance, planned trajectory mode, and
        estimated waypoint action count without moving the arm or consuming
        episode steps. Use when checking an uncertain pose or comparing
        ``path="line"`` vs ``path="joint"`` action cost; skip for routine moves.

        Args:
            xyz: candidate grasp-point position [x, y, z], metres.
            arm: ``"left"`` or ``"right"``.
            pitch / yaw / roll: optional orientation in degrees (None inherits current).
            path: ``"auto"`` (default), ``"line"`` or ``"joint"``.
        Returns:
            MovePreview with ``reachable``, ``path``, ``steps_est``, ``target_angles``,
            ``target_jaw_heading_deg``, ``ik_error``, ``note``, and ``alternatives``.
        Raises:
            ValueError: a malformed argument.
        """
        arm = _arm(arm)
        target = _floats(xyz, 3, "xyz")
        if path not in ("auto", "line", "joint"):
            raise ValueError(f"path must be 'auto', 'line' or 'joint', got {path!r}")
        kwargs: dict[str, Any] = {"xyz": list(target), "arm": arm, "path": path}
        for name, value in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
            angle = _angle(value, name)
            if angle is not None:
                kwargs[name] = angle
        p = self._readonly("preview_move", kwargs)
        target_angles = (
            {k: float(v) for k, v in p["target_angles"].items()} if p.get("target_angles") else None
        )
        return MovePreview(
            arm=str(p.get("arm", arm)),
            target_xyz=_tuple3(p.get("target_xyz") if p.get("target_xyz") is not None else target),
            reachable=bool(p.get("reachable")),
            path=str(p["path"]) if p.get("path") else None,
            steps_est=int(p.get("steps_est", 0)),
            target_angles=target_angles,
            target_jaw_heading_deg=_target_jaw_heading(target_angles or {}),
            ik_error=str(p["ik_error"]) if p.get("ik_error") else None,
            note=str(p["note"]) if p.get("note") else None,
            alternatives=tuple(str(item) for item in (p.get("alternatives") or ())),
        )

    def move_to(
        self,
        xyz: Sequence[float],
        arm: str = "right",
        gripper: int = 0,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        path: str = "auto",
        position_tolerance_m: float | None = None,
    ) -> Move:
        """Move one arm's grasp point to a world position, with an orientation.

        The grasp point is the middle of the finger pads (``tcp_pos``).  The
        library solves the arm's inverse kinematics for the full pose and,
        with ``path="auto"``, moves the grasp point along a straight line to
        it, about 2.5 cm or 8 degrees per native action; when the line leaves
        the arm's reach it swings the joints straight to the solution instead.
        Nothing moves when the pose is out of reach or every way there takes
        the arm into the table: ``ik_error`` says why.

        Args:
            xyz: target grasp-point position [x, y, z], metres.
            arm: ``"left"`` or ``"right"``.  The other arm holds its joints.
            gripper: ``robo.CLOSE`` (1) or ``robo.OPEN`` (-1) to command the
                moving arm's gripper on every action of the motion,
                ``robo.KEEP`` (0) to keep commanding what it was last told (a
                held object stays squeezed).  Keep it closed (1) while
                carrying an object.
            pitch / yaw / roll: the orientation to arrive with, degrees (the
                class docstring defines them).  An angle left None keeps its
                current value, so a plain position move does not turn the
                gripper. Near pitch=90, the finger heading is yaw minus roll:
                set roll=0 explicitly when yaw should set the top-down finger
                heading. Inspect target_angles and target_jaw_heading_deg;
                orientation_warning flags an inherited-roll ambiguity.
                With an EMPTY open gripper the fingers are
                interchangeable, so the pose turned half a turn about the
                pointing direction may be taken when it needs less joint
                travel (``note`` says so; yaw / roll then read 180 off);
                holding something, the pose is taken exactly as asked.
            path: ``"auto"`` (default: straight line with joint fallback),
                ``"line"`` (straight line only; use for close approach, descent,
                grasp, low carry, and lift near objects), or ``"joint"``
                (table-clearance-checked joint-space swing, typically 2-3x
                fewer native actions; recommended for clear high-altitude
                free-space transit and withdrawal well above obstacles).
            position_tolerance_m: optional grasp-point accuracy, 0.0001..0.01
                metres. The host repeats the final joint target for at most
                eight settling actions until the measured TCP is this close
                to the requested xyz. None retains the default 0.01 m and
                legacy settling behavior. IK or contact may prevent arrival;
                check reached and the actual final_xyz before releasing.
        Returns:
            Move; test ``reached`` (within the requested accuracy and 5 degrees). ``blocked``
            means the arm was stopped by something on the way.
        Raises:
            ValueError: a malformed argument (nothing is sent).
        """
        arm = _arm(arm)
        target = _floats(xyz, 3, "xyz")
        command = _command(gripper, allow_keep=True)
        if path not in ("auto", "line", "joint"):
            raise ValueError(f"path must be 'auto', 'line' or 'joint', got {path!r}")
        kwargs: dict[str, Any] = {"xyz": list(target), "arm": arm, "gripper": command, "path": path}
        for name, value in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
            angle = _angle(value, name)
            if angle is not None:
                kwargs[name] = angle
        if position_tolerance_m is not None:
            try:
                tolerance = float(position_tolerance_m)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "position_tolerance_m must be a finite number in [0.0001, 0.01]"
                ) from exc
            if (
                isinstance(position_tolerance_m, bool)
                or not math.isfinite(tolerance)
                or not 0.0001 <= tolerance <= MOVE_TOL_M
            ):
                raise ValueError("position_tolerance_m must be non-boolean and in [0.0001, 0.01]")
            kwargs["position_tolerance_m"] = tolerance
        return self._stateful("move_pose", kwargs, lambda p: self._move(arm, target, p, kwargs))

    def prepare_release(
        self,
        arm: str,
        object_prompt: str,
        support_prompt: str,
        floor_prompt: str | None = None,
        mode: str = "auto",
    ) -> dict[str, Any]:
        """Name the held item, support, and optional geometry family for the next opening check.

        Use distinct visual descriptions for the held item and its support surface.
        For a container, give the aperture rim as support_prompt and its interior floor
        as floor_prompt (``mode="container"`` or implied by ``floor_prompt``). Use
        ``mode="hanging"`` or ``mode="seated_insertion"`` for non-planar support
        geometries. The host measures these parts again at the actual opening.
        This registers visual queries and takes no action. It does not certify a release.
        """
        return self._readonly("prepare_release", {
            "arm": _arm(arm), "object_prompt": object_prompt, "support_prompt": support_prompt,
            "floor_prompt": floor_prompt, "mode": mode,
        })

    def set_gripper(self, arm: str, gripper: int, opening: float | None = None) -> Gripper:
        """Close or open one gripper, without moving the arms.

        The command is repeated until the fingers stop (2 to 10 native
        actions).  After a close, ``holding`` tells whether something stopped
        the fingers apart and ``width_m`` how wide it is.  Later motions with
        ``robo.KEEP`` keep commanding what was commanded last, so a held
        object stays squeezed and a partial opening stays as it is.

        Args:
            arm: ``"left"`` or ``"right"``.
            gripper: ``robo.CLOSE`` (1) or ``robo.OPEN`` (-1).
            opening: with ``robo.OPEN`` only: open to this reading
                (0 < opening <= 1) instead of all the way, e.g. to reach
                between close neighbours.  Something 0.002 + 0.109 x opening
                metres wide then just fits between the fingers.
        Returns:
            Gripper.  ``holding`` is not proof that the INTENDED object is
            held: confirm it moves with the arm (wrist camera, or ``locate``
            it again after a lift). Any OPEN returns ``holding=None`` and
            ``release_state='unverified'``; a partial or full opening does not
            prove detachment. Withdraw vertically and inspect the object and
            empty fingers before treating the release as complete.
        """
        arm = _arm(arm)
        command = _command(gripper, allow_keep=False)
        kwargs: dict[str, Any] = {"arm": arm, "gripper": command}
        if opening is not None:
            try:
                fraction = float(opening)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"opening must be a number in (0, 1], got {opening!r}") from exc
            if command != -1 or not 0.0 < fraction <= 1.0:
                raise ValueError("opening goes with robo.OPEN and must be in (0, 1]")
            kwargs["opening"] = fraction

        def build(p: dict[str, Any]) -> Gripper:
            status = p.get("status") or {}
            state = self._latest_state()
            width = p.get("width_m")
            # Normalise legacy host responses too: OPEN's old holding=False
            # meant only that the close-aperture heuristic was not evaluated.
            p["holding"] = bool(p.get("holding")) if command > 0 else None
            p["commanded_opening"] = 0.0 if command > 0 else kwargs.get("opening", 1.0)
            p["release_state"] = "not_requested" if command > 0 else "unverified"
            return Gripper(
                arm=arm,
                commanded=str(p.get("gripper") or ("closed" if command > 0 else "open")),
                opening=float(p.get("opening", state.arm(arm).gripper)),
                holding=p["holding"],
                width_m=float(width) if width is not None else None,
                steps_used=int(p.get("steps_used", 0)),
                step=int(status["step"]) if status.get("step") is not None else None,
                truncated=state.truncated,
                commanded_opening=p["commanded_opening"],
                release_state=p["release_state"],
            )

        return self._stateful("grip", kwargs, build)

    def home(self, arm: str = "both") -> Home:
        """Return an arm to the joint angles it had when the episode started.

        A grasp point lower than 1.0 m first goes straight up by up to 6 cm;
        then each native action commands the starting angles directly, so the
        arm swings straight back: no IK and no path planning beyond that lift
        (clear tall things yourself).  The call returns when every joint is
        within 0.01 rad or after 25 actions of the swing.  The gripper keeps
        the opening it has; an arm that is not named holds its joints.  Some
        instructions ask for the arm to be reset; follow the instruction, and
        inspect the returned joints and `reached` to see where the arm ended.

        Args:
            arm: ``"left"``, ``"right"`` or ``"both"`` (default).
        Returns:
            Home; test ``reached`` and call again when it is False.
        """
        if arm not in (*self.ARMS, "both"):
            raise ValueError(f"arm must be 'left', 'right' or 'both', got {arm!r}")
        which = str(arm)

        def build(p: dict[str, Any]) -> Home:
            return Home(
                arm=str(p.get("arm", which)),
                reached=bool(p.get("reached")),
                max_joint_error_rad=float(p.get("max_joint_error_rad", math.inf)),
                steps_used=int(p.get("steps_used", 0)),
                truncated=self._latest_state().truncated,
            )

        return self._stateful("home", {"arm": which}, build)

    def _move(
        self,
        arm: str,
        target: tuple[float, ...],
        p: dict[str, Any],
        requested: dict[str, Any],
    ) -> Move:
        commanded = p.get("target_xyz")
        angles = p.get("final_angles") or {}
        target_angles = (
            {k: float(v) for k, v in p["target_angles"].items()} if p.get("target_angles") else None
        )
        target_heading = _target_jaw_heading(target_angles or {})
        state = self._latest_state()
        warning = None
        if (
            target_heading is not None
            and target_angles is not None
            and abs(target_angles.get("pitch", 0.0) - 90.0) < 1.0
            and "yaw" in requested
            and "roll" not in requested
            and abs(_wrap(target_heading - requested["yaw"])) > MOVE_TOL_DEG
        ):
            warning = (
                f"The omitted roll was inherited as {target_angles['roll']:.1f} deg; "
                f"the resolved top-down finger heading is {target_heading:.1f} deg. "
                "Set roll=0 explicitly if yaw should set the top-down finger heading."
            )
        return Move(
            arm=str(p.get("arm", arm)),
            target_xyz=_tuple3(commanded if commanded is not None else target),
            start_xyz=_tuple3(p.get("start_xyz")),
            final_xyz=_tuple3(p.get("final_xyz")),
            dist_to_target_m=float(p.get("dist_to_target_m", math.inf)),
            orientation_error_deg=float(p.get("orientation_error_deg", math.nan)),
            pitch=float(angles.get("pitch", math.nan)),
            yaw=float(angles.get("yaw", math.nan)),
            roll=float(angles.get("roll", math.nan)),
            reached=bool(p.get("reached")),
            path=str(p["path"]) if p.get("path") else None,
            ik_error=str(p["ik_error"]) if p.get("ik_error") else None,
            note=str(p["note"]) if p.get("note") else None,
            blocked=bool(p.get("blocked")),
            steps_used=int(p.get("steps_used", 0)),
            truncated=state.truncated,
            target_angles=target_angles,
            target_jaw_heading_deg=target_heading,
            jaw_heading_deg=state.arm(arm).jaw_heading_deg,
            orientation_warning=warning,
            position_tolerance_m=float(p.get("position_tolerance_m", MOVE_TOL_M)),
        )

    def back_project(self, row: int, col: int, camera: str = "cam_head") -> SeenPoint:
        """Return the world point seen at one pixel of the current image of ``camera``.

        There is no depth image, so a pixel alone is only a ray.  The object
        under the pixel is segmented from that pixel (SAM3) and measured as
        ``locate`` measures one, and the answer is where the pixel's ray
        meets it.  A pixel on the table top itself gives the point of the
        table it shows, exactly.

        Args:
            row / col: pixel, row 0 at the top, col 0 at the left (images are
                480 rows x 640 cols).
            camera: the camera the pixel was read from (default ``"cam_head"``).
        Returns:
            SeenPoint; check ``surface``.  ``"object"``: ``xyz`` is on the
            object under the pixel, as well as ``locate`` would measure that
            object from this camera and the others that see it.
            ``"table"``: ``xyz`` is on the table top; a pixel that shows
            something too flat or too far to measure also answers so.  A thin
            part in mid-air (a peg, a handle, a cable) is not measured
            reliably: reason from the image and from ``locate`` of the whole
            object instead.
        Raises:
            ToolError: pixel out of range, or it looks past the table.
        """
        camera = _camera(camera, self.CAMERAS)
        kwargs: dict[str, Any] = {"row": int(row), "col": int(col), "camera": camera}
        p = self._readonly("back_project", kwargs)
        pixel = p.get("pixel") or (int(row), int(col))
        return SeenPoint(
            pixel=(int(pixel[0]), int(pixel[1])),
            xyz=_tuple3(p.get("world_xyz")),
            depth_m=float(p.get("depth_m", math.nan)),
            camera=str(p.get("camera", camera)),
            surface=str(p.get("surface") or "table"),
        )

    def locate(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> ObjectSight:
        """Find an object by a text prompt and measure it in 3D from the colour cameras.

        SAM3 segments the current image of ``camera`` (as ``segment``); the
        same object is then looked for in the other two cameras, and its
        height and footprint are those that fit every camera that shows it.
        One camera cannot measure a height: a low deep thing and a tall
        shallow one look alike from it.  ``views`` says how many cameras
        agreed.  Nothing moves.

        Args:
            text_prompt: identify one object by its visible properties.
            camera: ``"cam_head"`` (default; the whole table),
                ``"cam_left_wrist"`` or ``"cam_right_wrist"`` (close up, from
                the gripper).
            min_score: masks scoring below this are reported as not found.
        Returns:
            ObjectSight.  For a top grasp: ``move_to([x, y, top_z + 0.09],
            pitch=90)`` above it, ``locate`` it again from there (the wrist
            camera then looks down on it and the reading is good to 1-2 mm),
            turn to ``yaw=grasp_yaw`` and go down to the height to hold it
            at.  With ``views >= 2`` and no ``note`` a block, a can, a bowl
            or the body of a bottle is measured to 1-3 mm; a ``note`` that
            the cameras agree only roughly leaves the height uncertain.  With
            ``views == 1`` the height is a guess, the tallest upright shape
            that fits the one image: close for a box or a can, wrong for a
            bowl, a cup or anything wider above than below, and for a tall
            thing that tapers; ``center_xyz`` is then off, along the line
            away from the robot, by about half of what the height is wrong
            by.  An object once measured with ``views >= 2`` keeps that height
            in later calls with the same prompt.  No position comes back
            (``center_xyz`` None, ``note`` says why) for a mask on the robot's
            own arm or on something that is not on the table.  The mask is
            the best match for the text, not proof of identity: check it
            against the image.
        Raises:
            ToolError: the camera image or the SAM3 service is unavailable.
        """
        camera = _camera(camera, self.CAMERAS)
        prompt = str(text_prompt)
        if not prompt.strip():
            raise ValueError("text_prompt must not be empty")
        kwargs: dict[str, Any] = {
            "text_prompt": prompt,
            "camera": camera,
            "min_score": float(min_score),
        }
        p = self._readonly("locate", kwargs)
        centroid = p.get("centroid_rc") or ()

        def num(key: str) -> float | None:
            return float(p[key]) if p.get(key) is not None else None

        center = p.get("center_xyz")
        note = p.get("geometry_error") or p.get("height_guess")
        result_camera = str(p.get("camera", camera))
        same_queries, identity_note = self._locate_query_feedback(
            prompt,
            result_camera,
            centroid,
            bool(p.get("found")),
        )
        if identity_note:
            note = f"{note}; {identity_note}" if note else identity_note
        result = ObjectSight(
            found=bool(p.get("found")),
            center_xyz=_tuple3(center) if center is not None else None,
            top_z=num("top_z"),
            height_m=num("height_m"),
            length_m=num("length_m"),
            width_m=num("width_m"),
            long_axis_deg=num("long_axis_deg"),
            grasp_yaw=num("grasp_yaw"),
            score=num("score"),
            centroid=(int(centroid[0]), int(centroid[1])) if len(centroid) == 2 else None,
            area_px=int(p.get("area_px") or 0),
            camera=result_camera,
            note=str(note) if note else None,
            views=int(p.get("views") or 1),
            same_centroid_queries=same_queries,
        )
        self._custody.sighting("locate", found=result.found)
        return result

    def _locate_query_feedback(
        self,
        prompt: str,
        camera: str,
        centroid: Any,
        found: bool,
    ) -> tuple[tuple[str, ...], str | None]:
        """Report repeated integer centers, not mask equality or semantic identity."""
        if not found or len(centroid) != 2 or any(type(v) is not int for v in centroid):
            return (), None
        try:
            observation = self._current_state().step
        except Exception:  # optional feedback must not invalidate a locate measurement
            self._locate_query_history = (None, [])
            return (), None
        if type(observation) is not int or observation < 0:
            self._locate_query_history = (None, [])
            return (), None
        previous_observation, history = self._locate_query_history
        if previous_observation != observation:
            history = []
        pixel = tuple(centroid)
        record = (camera, pixel, prompt)
        if record not in history:
            history.append(record)
            del history[:-32]
        self._locate_query_history = (observation, history)
        queries = tuple(q for cam, rc, q in history if cam == camera and rc == pixel)
        if len(queries) < 2:
            return (), None
        note = (
            f"Queries {queries!r} selected the same integer centroid {pixel!r} in "
            f"observation {observation}, camera {camera!r}. This is not independent evidence "
            "for different identities and does not prove identical masks. Check visible RGB "
            "features; this comparison covers only the last 32 distinct query results."
        )
        return queries, note

    def verify(
        self,
        text_prompt: str,
        expected_xyz: Sequence[float] | None = None,
        cameras: list[str] | None = None,
        tol_m: float | None = None,
        min_score: float = 0.2,
    ) -> dict[str, Any]:
        """Re-measure an object and compare it with its last measured pose (or ``expected_xyz``).

        Use it after a reorient, release, transport or place: ``delta_m`` is the displacement
        from the last accepted pose, ``consistent`` is true when it is within the measurement
        uncertainty (three sigma) or ``tol_m``, and ``stale`` is its negation.  The comparison
        is geometry, not a task verdict, and it updates this episode's pose ledger.
        """

        kwargs: dict[str, Any] = {"text_prompt": str(text_prompt)}
        if expected_xyz is not None:
            kwargs["expected_xyz"] = [float(v) for v in expected_xyz]
        if cameras:
            kwargs["cameras"] = [str(v) for v in cameras]
        if tol_m is not None:
            kwargs["tol_m"] = float(tol_m)
        kwargs["min_score"] = float(min_score)
        result = self._readonly("verify", kwargs)
        self._custody.sighting("verify", found=bool(result.get("found")))
        return result

    def serve(
        self,
        mode: str,
        target_xyz: Sequence[float],
        axis: Sequence[float] = (0, 0, -1),
        depth_m: float | None = None,
        tol_m: float | None = None,
        sigma_m: float = 0.0,
        arm: str = "right",
        search: str = "auto",
        verify: str = "pull",
        max_steps: int | None = None,
        turn_deg: float = 0.0,
        verdict_schema: str | None = "auto",
    ) -> dict[str, Any]:
        """Run one contact phase with residual feedback and return its typed evidence.

        Definition (the reference renders it as ``robo.serve(...)``; keyword
        arguments may also be passed positionally)::

            def serve(mode, target_xyz, axis=(0, 0, -1), depth_m=None, tol_m=None,
                      sigma_m=0.0, arm="right", search="auto", verify="pull",
                      max_steps=None, turn_deg=0.0, verdict_schema="auto") -> dict

        The servo closes the loop the position interface leaves open.  RoboDojo
        commands joint targets and reports the joint positions it reached, so
        the host reads the tracking residual ``e = q_cmd - q_meas`` every native
        action and maps it to the grasp point with the arm's Jacobian.  In free
        space ``e`` is the controller's lag; when something blocks the arm it
        grows along the blocked direction, which is a direction-and-relative-
        size proxy for the contact force.  One call does the whole phase:
        approach, probe for contact, search laterally if the measured point is
        empty, drive to depth, verify, and report, at native action rate.

        Args:
            mode: one of five contracts.
                ``"insert"``: push a held object along ``axis`` into a hole/slot,
                ``depth_m`` deep, searching the measured plane when the point is
                empty, then pull back to verify; sets ``seated``.
                ``"grasp"``: descend along ``axis`` until the fingers touch
                something (or ``depth_m`` is reached), close, lift 3 mm and
                report ``held`` from the measured width.
                ``"place"``: lower a held object to the target, open, withdraw
                1 cm and report ``placed``.
                ``"press"``: push along ``axis`` to ``depth_m`` or until the
                residual plateaus (a button/catch bottoming out); sets ``ok``.
                ``"turn"``: rotate about ``axis`` in steps of at most 5 degrees,
                backing off 2 degrees when the residual says it is wedged, and
                report ``turned_deg`` measured from the arm's own forward
                kinematics.
            target_xyz: the measured contact point in the world, [x, y, z] in
                metres, in the same grasp-point frame ``move_to`` drives.
            axis: unit direction of motion into the material; ``[0, 0, -1]``
                is straight down.  ``insert``/``press`` travel along +axis;
                ``turn`` rotates about it.
            depth_m: travel past ``target_xyz`` along +axis, metres, 0.001-0.08
                (default ``None`` derives ``0.02`` for place/insert, ``0.08`` for
                grasp/press).
            tol_m: the hole/slot lateral clearance, metres, 0.0005-0.01 (default
                ``None`` derives ``0.003``); it bounds the search pitch and lateral
                alignment tolerance.
            sigma_m: the measured point's 1-sigma uncertainty from ``measure``,
                metres, 0-0.05; 0 means unknown.  It only widens the search; it
                never relaxes the depth threshold.
            arm: ``"left"`` or ``"right"``; the other arm holds its joints.
            search: ``"auto"`` (default; Archimedean spiral sized by
                ``sigma_m``/``tol_m``), ``"spiral"``, ``"line"`` (one transverse
                scan) or ``"none"`` (a single point: the measured point is
                trusted).
            verify: how the phase is verified: ``"pull"`` (insert/knob),
                ``"lift"`` (grasp), ``"settle"`` (place) or ``"none"``.
            max_steps: native-action budget for this call, 4-120 (default ``None``
                derives approach + probe + contact + verification steps from
                measured standoff and parameters, capped at 60 automatic
                local-stage actions). When it runs out the call returns
                ``truncated=True`` instead of raising.
            turn_deg: target rotation in degrees for ``mode="turn"`` only
                (0-180; other modes ignore it).
            verdict_schema: schema alias/name for verdict evaluation (default
                ``"auto"``).

        Returns:
            dict with ``arm``, ``mode``, ``ok``, ``seated``, ``held``,
            ``placed``, ``depth_mm`` (measured along axis by FK, not
            commanded), ``resistance`` (mean residual of the pull probe, metres
            - a force proxy, not newtons), ``turned_deg``, ``attempts``,
            ``steps_used``, ``truncated``, ``confidence`` (S/M/L/invalid:
            completeness of the evidence chain), ``reason`` and ``suggest``,
            plus ``contact`` events (``phase`` touch|stall|slip|seat,
            ``action``, ``dir``, ``magnitude_mm``) and the online diagnostics
            ``baseline_mm`` / ``touch_mm``.  ``reason`` is
            ``seated``/``held``/``placed``/``turned`` for success; otherwise
            ``no_contact``, ``stalled``, ``slipped``, ``not_seated``,
            ``budget`` or ``unreachable``.  None of these flags is task
            success, and ``ok`` must not replace the benchmark's verdict.

        Raises:
            ValueError: a malformed argument (nothing is sent).
            EpisodeFinished: the episode is over; return.
        """

        params = validate_serve(
            mode=mode,
            target_xyz=target_xyz,
            axis=axis,
            depth_m=depth_m,
            tol_m=tol_m,
            sigma_m=sigma_m,
            arm=arm,
            search=search,
            verify=verify,
            max_steps=max_steps,
            turn_deg=turn_deg,
            verdict_schema=verdict_schema,
        )
        kwargs: dict[str, Any] = {
            "mode": params["mode"],
            "target_xyz": [float(v) for v in params["target_xyz"]],
            "axis": [float(v) for v in params["axis"]],
            "depth_m": params["depth_m"],
            "tol_m": params["tol_m"],
            "sigma_m": params["sigma_m"],
            "arm": params["arm"],
            "search": params["search"],
            "verify": params["verify"],
            "max_steps": params["max_steps"],
            "turn_deg": params["turn_deg"],
            "verdict_schema": params["verdict_schema"],
        }
        return self._stateful("serve", kwargs, build=lambda p: p)
