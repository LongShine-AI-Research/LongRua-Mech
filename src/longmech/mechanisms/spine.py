"""Built-in observe, acquire, transfer, verify, and recover mechanisms."""

from __future__ import annotations

import math
from typing import Any

from ..evidence import (
    Calibration,
    Detection,
    EpisodeMemory,
    MoveResult,
    Outcome,
    Rollout,
    Verdict,
    as_detection,
    as_move_result,
    budget_left,
    fit_plane,
    locate_any,
    measure_extent,
    require,
    spent,
    survey,
    verify_grasp,
    verify_move,
    verify_placement,
)
from ..evidence.read import read_field
from .geometry import (
    PROBE_POSITION_TOL_M,
    TOP_TCP_CLEARANCE_M,
    _contact_grasp_poses,
    approach_pose,
    choose_arm,
    grasp_choice,
    grasp_pose,
    hypot3,
    locate_with_relook,
    manhattan,
    observe_height,
    orient,
    project,
    ray_plane,
    reaches,
    release_pose,
    side_grasp_pose,
    top_graspable,
    wrap_pi,
)

HOME_TRIES = 3
FINGERS_APART = 0.01


def move_to(
    robo,
    xyz,
    arm,
    gripper=None,
    pitch=None,
    yaw=None,
    roll=None,
    path="auto",
    *,
    position_tolerance_m=None,
):
    """Move the TCP and normalize the device's motion result."""

    kwargs = {"arm": arm, "pitch": pitch, "yaw": yaw, "path": path}
    if gripper is not None:
        kwargs["gripper"] = gripper
    if roll is not None:
        kwargs["roll"] = roll
    if position_tolerance_m is not None:
        kwargs["position_tolerance_m"] = position_tolerance_m
    return as_move_result(robo.move_to(list(map(float, xyz)), **kwargs))


def grip(robo, arm, cmd, opening=None):
    """Command the gripper, optionally supplying an explicit aperture."""

    if opening is None:
        return robo.set_gripper(arm, cmd)
    return robo.set_gripper(arm, cmd, opening=float(opening))


def home(robo, arm="both", tries=HOME_TRIES):
    """Retry homing a bounded number of times and return the last native result."""

    if int(tries) < 1:
        raise ValueError("tries must be >= 1")
    for _ in range(int(tries)):
        result = robo.home(arm)
        if read_field(result, "reached") or read_field(result, "truncated"):
            break
    return result


def still_holding(robo, arm, threshold=FINGERS_APART):
    """Read fresh aperture evidence, returning None when the channel is absent."""

    state_reader = getattr(robo, "state", None)
    if not callable(state_reader):
        return None
    state = state_reader()
    arm_reader = getattr(state, "arm", None)
    side = arm_reader(arm) if callable(arm_reader) else read_field(state, arm)
    opening = read_field(side, "gripper")
    if opening is None:
        opening = read_field(state, f"{arm}_opening")
    if opening is None:
        opening = read_field(read_field(state, f"{arm}_gripper"), "opening")
    try:
        opening = float(opening)
    except (TypeError, ValueError, OverflowError):
        return None
    return opening > float(threshold) if math.isfinite(opening) else None


def recover(robo, cause, budget_left, min_budget=12, reobserve_camera="cam_head") -> Outcome:
    """Recommend one bounded recovery from a diagnosed cause."""

    if budget_left is not None and budget_left < min_budget:
        return Outcome(
            False, "abandon", f"budget {budget_left} below reserve {min_budget}", budget_left
        )
    text = str(cause)
    if text == "blocked" or text.startswith("ik_error"):
        action = "retreat_and_retry"
        detail = "back off along the approach, re-observe, then re-plan from the new sighting"
    elif text in ("not_holding", "width_mismatch", "width_unchanged_after_close"):
        action = "regrasp"
        detail = "re-locate the object and approach with a corrected grasp point"
    elif text in ("misplaced", "xy_dist", "axis_err"):
        action = "pick_and_replace"
        detail = "re-grasp and re-place against the fresh observation"
    else:
        action = "reobserve"
        detail = f"take a fresh {reobserve_camera or 'camera'} observation before choosing"
    if budget_left is None:
        detail += " (budget_unknown)"
    return Outcome(False, action, detail, budget_left)


def _record(memory, stage, action, verdict=None, note=""):
    if memory is not None:
        memory.record(stage, action, verdict=verdict, note=note)


class _Stage:
    """Apply the same budget and episode-end checks throughout a motion stage."""

    def __init__(self, robo, name, state, memory, action_budget):
        self.robo = robo
        self.name = name
        self.state = state
        self.memory = memory
        self.action_budget = action_budget

    def record(self, action, verdict=None, note=""):
        _record(self.memory, self.name, action, verdict=verdict, note=note)

    def remaining(self):
        remaining = budget_left(self.robo, self.action_budget, self.state["grip"])
        self.state["budget_unknown"] = remaining is None
        return remaining

    def stop(self):
        ended = getattr(self.robo, "ended", None)
        if read_field(self.state["grip"], "truncated") or (callable(ended) and ended()):
            return Verdict(truncated=True, reason="episode_over")
        if self.remaining() == 0:
            return Verdict(reason="budget_exhausted")
        return None

    def move(self, action, pose, arm, pitch, yaw, path, gripper=None, **kwargs):
        verdict = self.stop()
        if verdict is None:
            result = move_to(self.robo, pose, arm, gripper, pitch, yaw, path=path, **kwargs)
            verdict = verify_move(result)
            verdict.evidence["final_xyz"] = result.final_xyz
        self.record(action, verdict, note=f"arm={arm} pitch={pitch:g} xyz={pose}")
        return verdict


def _failed(stage, verdict):
    return Verdict(
        reason=f"{stage}:{verdict.reason or 'episode_over'}",
        evidence=verdict.evidence,
        truncated=verdict.truncated,
    )


def _motion_failed(verdict):
    return not verdict.reached or verdict.truncated


def _table_collision(verdict):
    text = verdict.reason.lower()
    return any(f"{preposition} the table" in text for preposition in ("into", "under", "through"))


def _retryable(verdict):
    return (
        not verdict.truncated
        and not verdict.evidence.get("blocked")
        and verdict.reason != "budget_exhausted"
    )


def _top_descend(stage, det, cal, arms, pitch, yaw, path, hover, fraction, retries):
    last = Verdict(reason="no_candidate_pose")
    for arm in arms:
        for candidate_pitch in dict.fromkeys((pitch, 80.0, 70.0, 55.0, 30.0)):
            # A table collision changes the angle. Other IK refusals first try a shallower close.
            for retry in range(max(0, int(retries)) + 1):
                depth = max(float(fraction) * (1.0 - 0.34 * retry), 0.0)
                pose = grasp_pose(det, cal, depth_fraction=depth)
                if abs(pose[2] - hover[2]) < 1e-6:
                    continue
                last = stage.move("descend", pose, arm, candidate_pitch, yaw, path)
                if last.reached or not _retryable(last):
                    return last, pose, arm, candidate_pitch
                if _table_collision(last):
                    break
            if not _table_collision(last):
                break
    return last, None, arms[0], pitch


def _side_descend(stage, det, cal, arms, pitch, yaw, path):
    x, y, mid = side_grasp_pose(det, cal)
    top = float(det.top_z)
    heights = sorted({mid, (mid + top) / 2.0, max(mid, top - 0.002)})
    pitches = sorted({pitch, 0.0, 30.0, 55.0, 70.0, 80.0, 90.0})
    theta = math.radians(yaw)
    offset = min(max(float(det.width_m or 0.0), 0.01), 0.03)
    offsets = ((0.0, 0.0), (math.cos(theta) * offset, math.sin(theta) * offset))
    last = Verdict(reason="no_candidate_pose")
    for arm in arms:
        for candidate_pitch in pitches:
            for z in heights:
                for dx, dy in offsets:
                    pose = (x - dx, y - dy, z)
                    last = stage.move("side_descend", pose, arm, candidate_pitch, yaw, path)
                    if (
                        not last.reached
                        and _retryable(last)
                        and path != "auto"
                        and any(
                            hint in last.reason
                            for hint in ("singular", "leaves the arm's reach", "path='auto'")
                        )
                    ):
                        last = stage.move("side_descend", pose, arm, candidate_pitch, yaw, "auto")
                    if last.reached or not _retryable(last):
                        return last, pose, arm, candidate_pitch
                    if _table_collision(last):
                        break
                if _table_collision(last):
                    break
    return last, None, arms[0], pitch


def _empty_close(verdict):
    width = verdict.evidence.get("width_m")
    return (
        not verdict.held
        and isinstance(width, float)
        and width == 0.0
        and verdict.reason.split(";", 1)[0] == "not_holding"
    )


def _close_grasp(stage, arm, close, expected, tolerance, action):
    closed = grip(stage.robo, arm, close)
    stage.state.update(grip=closed, width_m=read_field(closed, "width_m"))
    held = verify_grasp(stage.robo, expected, tolerance, arm, grip_result=closed)
    stage.record(action, verdict=held, note=f"expected_width_m={expected}")
    return held


def _native_probe_backend(robo):
    from ..protocol.robodojo.native import NativeBackend
    from ..protocol.robodojo.robot import RoboDojoRobot

    if isinstance(robo, RoboDojoRobot) and isinstance(robo._backend, NativeBackend):
        return robo._backend
    return None


def _native_line_actions(robo, pose, arm, pitch, yaw):
    # Preview the bundled line planner from its current joints and home seed.
    # Include either jaw heading if the open gripper can take the half-turned pose.
    from ..protocol.robodojo import tools

    current = robo.state().arm(arm)
    home_joints = {arm: robo.state(0).arm(arm).joints}
    target, angles = tools._target(arm, current.joints, pose, pitch, yaw, roll=None)
    targets = [target]
    if current.gripper >= tools.OPEN_FOR_HALF_TURN:
        flipped, _ = tools._target(
            arm, current.joints, pose, angles[0], angles[1], angles[2] + 180.0
        )
        targets.append(flipped)
    actions = 0
    for goal in targets:
        ways, _, error, _ = tools._plan(arm, current.joints, goal, "line", home_joints)
        if error is None:
            actions = max(actions, len(ways) + tools.SETTLE_ACTIONS)
    return actions


def _probe_grasp(stage, held, det, cal, yaw, close, keep, expected, tolerance, min_budget, lift_m):
    """Search after an empty close, returning the close verdict and any lift verdict."""

    from ..protocol.backend import ReleaseRefused

    if not math.isfinite(min_budget) or min_budget < 0:
        raise ValueError("min_budget must be finite and non-negative")
    stop = stage.stop()
    if stop is not None:
        return stop, None

    robo = stage.robo
    native = _native_probe_backend(robo)
    limit = stage.action_budget

    def remaining():
        nonlocal limit
        for key in ("max_actions", "limit"):
            reported = read_field(stage.state["grip"], key)
            if reported is not None:
                limit = reported if limit is None else min(limit, reported)
        if native is not None:
            return None if limit is None else max(0, int(limit) - native.env_steps())
        # A grip receipt may predate the last line move. Require a current counter.
        return budget_left(robo, limit)

    def fits(cost):
        left = remaining()
        if left is None:
            return native is not None
        return left >= min_budget + cost

    left = remaining()
    if (left is None and native is None) or (left is not None and left <= min_budget + 8):
        return held, None

    caps = getattr(robo, "grasp_probe_action_bounds", None)
    if native is not None:
        from ..protocol.robodojo.tools import GRIP_MAX_ACTIONS

        move_cap, grip_cap = 0, GRIP_MAX_ACTIONS
    elif isinstance(caps, tuple) and len(caps) == 2 and all(
        type(cap) is int and cap > 0 for cap in caps
    ):
        move_cap, grip_cap = caps
    else:
        stage.record("probe_skipped", note="device did not declare native action bounds")
        return held, None

    arm = stage.state["arm"]
    opening = getattr(robo, "OPEN", -1)

    def line_cost(pose, pitch):
        return _native_line_actions(robo, pose, arm, pitch, yaw) if native is not None else move_cap

    poses = _contact_grasp_poses(det, cal, stage.state["grasp_xyz"], stage.state["pitch"])
    needs_open = True
    for attempt, (pose, pitch) in enumerate(poses, start=1):
        # The native adapter can preview each line from fresh joints. Declared
        # bounds cover the complete probe, including lifting on a held close.
        open_cost = grip_cap if needs_open else 0
        if not fits(open_cost + grip_cap + 2 * move_cap):
            stage.record("probe_skipped", note=f"attempt={attempt} release reserve required")
            break
        stop = stage.stop()
        if stop is not None:
            return stop, None
        if needs_open:
            try:
                opened = grip(robo, arm, opening)
            except ReleaseRefused as exc:
                refusal = Verdict(reason="release_guard", evidence=exc.evidence)
                stage.record("probe_open", refusal, note=f"attempt={attempt}")
                return refusal, None
            stage.state.update(grip=opened, width_m=read_field(opened, "width_m"))
            stage.record("probe_open", note=f"attempt={attempt}")
            if read_field(opened, "holding"):
                return Verdict(reason="probe_open:still_holding"), None
            needs_open = False
        if not fits(line_cost(pose, pitch) + grip_cap):
            stage.record("probe_skipped", note=f"attempt={attempt} descent exceeds reserve")
            continue
        accuracy = {"position_tolerance_m": PROBE_POSITION_TOL_M} if native is not None else {}
        moved = stage.move("probe_descend", pose, arm, pitch, yaw, "line", **accuracy)
        if _motion_failed(moved):
            if not _retryable(moved):
                return _failed("probe_descend", moved), None
            continue
        actual = moved.evidence["final_xyz"]
        if actual is None or len(actual) != 3 or not all(math.isfinite(v) for v in actual):
            refusal = Verdict(reason="probe_tcp_unknown", evidence=moved.evidence)
            stage.record("probe_skipped", refusal, note=f"attempt={attempt}")
            return refusal, None
        if actual[2] < cal.table_z + TOP_TCP_CLEARANCE_M:
            refusal = Verdict(reason="probe_tcp_below_clearance", evidence=moved.evidence)
            stage.record("probe_skipped", refusal, note=f"attempt={attempt}")
            return refusal, None
        if math.dist(actual, pose) > PROBE_POSITION_TOL_M:
            stage.record("probe_skipped", moved, note=f"attempt={attempt} TCP outside probe bounds")
            continue
        lift = (pose[0], pose[1], pose[2] + float(lift_m))
        if not fits(grip_cap + line_cost(lift, pitch)):
            stage.record("probe_skipped", note=f"attempt={attempt} close plus lift exceeds reserve")
            break
        stop = stage.stop()
        if stop is not None:
            return stop, None
        held = _close_grasp(stage, arm, close, expected, tolerance, "probe_close")
        if read_field(stage.state["grip"], "truncated"):
            return Verdict(truncated=True, reason="episode_over", evidence=held.evidence), None
        if held.held:
            stage.state.update(grasp_xyz=pose, pitch=pitch)
            if not fits(line_cost(lift, pitch)):
                refused = Verdict(reason="release_reserve_required", evidence=held.evidence)
                stage.record("lift", refused)
                return held, refused
            return held, stage.move("lift", lift, arm, pitch, yaw, "line", keep)
        if not _empty_close(held):
            break
        needs_open = True
    return held, None


def acquire(
    robo,
    prompts,
    cal,
    arm=None,
    hover_m=0.08,
    depth_fraction=0.5,
    cameras=("cam_head",),
    min_views=2,
    min_score=0.2,
    expect_width_m=None,
    width_tolerance_m=0.01,
    lift_m=0.06,
    path="auto",
    approach_pitch=90.0,
    memory=None,
    action_budget=None,
    close_cmd=None,
    keep_cmd=None,
    top_grasp_options=None,
    descend_retries=2,
    locate_attempts=2,
    min_budget=12,
):
    """Locate, close across the observed width, lift, and check for slippage.

    Return (verdict, state), where state carries the sighting, actual arm, pose and
    grip report used by the next stage.

    Empty-close retries reserve ``min_budget`` native actions for transfer.
    The bundled adapter previews its line planner. Other devices can declare
    ``grasp_probe_action_bounds`` as the worst-case native actions per line
    move and gripper command, including settling, and expose a live native
    action counter through ``budget_left``.
    """

    close = getattr(robo, "CLOSE", 1) if close_cmd is None else close_cmd
    keep = getattr(robo, "KEEP", 0) if keep_cmd is None else keep_cmd
    if close != getattr(robo, "CLOSE", 1) or keep != getattr(robo, "KEEP", 0):
        from ..runtime.guards import placement_guard_for

        guard = placement_guard_for(robo)
        if guard is not None and guard.enforce:
            raise ValueError("guarded devices require the device's close and keep commands")

    state = {"arm": arm, "det": None, "grip": None, "width_m": None, "budget_unknown": False}
    stage = _Stage(robo, "acquire", state, memory, action_budget)
    stop = stage.stop()
    if stop is not None:
        return _failed("acquire_stopped", stop), state

    need = ("center_xyz", "top_z", "long_axis_deg", "width_m")
    det = locate_with_relook(robo, prompts, cameras, min_score, min_views, need, locate_attempts)
    state["det"] = det
    ok, reason = det.accept(need_across=need, min_views=min_views)
    stage.record("locate", note=f"located={det.located} views={det.views} {reason}")
    if not ok:
        return Verdict(reason=f"acquire_no_detection:{reason}"), state
    if arm is None:
        if not cal.arm_x:
            return Verdict(reason="acquire_no_arm: pass arm= or supply calibrated arm_x"), state
        arm = choose_arm(cal, det.center_xyz[0])
    state["arm"] = arm

    kind, _, reason = grasp_choice(det, cal, **(top_grasp_options or {}))
    stage.record("grasp_choice", note=f"{kind} {reason}")
    if kind == "none":
        return Verdict(reason=f"acquire_no_grasp:{reason}"), state
    state["grasp_kind"] = kind
    yaw = float(det.long_axis_deg)
    approach_pitch = float(approach_pitch)
    arms = [arm, *(name for name in sorted(cal.arm_x) if name != arm)][:2]
    if kind == "top":
        hover = approach_pose(det, cal, hover_m)
        moved = stage.move("approach", hover, arm, approach_pitch, yaw, path)
        if _motion_failed(moved):
            return _failed("acquire_hover_failed", moved), state
        moved, pose, arm, pitch = _top_descend(
            stage,
            det,
            cal,
            arms,
            approach_pitch,
            yaw,
            path,
            hover,
            depth_fraction,
            descend_retries,
        )
    else:
        moved, pose, arm, pitch = _side_descend(stage, det, cal, arms, approach_pitch, yaw, path)
    if _motion_failed(moved):
        return _failed("acquire_descend_failed", moved), state
    state.update(arm=arm, grasp_xyz=pose, pitch=pitch)

    stop = stage.stop()
    if stop is not None:
        return _failed("acquire_close_stopped", stop), state
    expected = float(expect_width_m) if expect_width_m is not None else float(det.width_m)
    held = _close_grasp(stage, arm, close, expected, width_tolerance_m, "close")
    lifted = None
    if _empty_close(held):
        state["empty_close"] = True
        held, lifted = _probe_grasp(
            stage, held, det, cal, yaw, close, keep, expected,
            width_tolerance_m, min_budget, lift_m,
        )
    if not held.held:
        return _failed("acquire_grasp_failed", held), state

    if lifted is None:
        lift = (pose[0], pose[1], pose[2] + float(lift_m))
        lifted = stage.move("lift", lift, arm, pitch, yaw, path, keep)
    moved = lifted
    if _motion_failed(moved):
        return _failed("acquire_lift_failed", moved), state
    apart = still_holding(robo, arm)
    held = Verdict(
        held=apart is not False,
        reason="" if apart is not False else "slipped_after_lift",
        evidence={
            "grasp_width_m": state["width_m"],
            "expected_width_m": expected,
            "arm": arm,
            "width_verified": True,
            "fingers_apart": apart,
        },
    )
    stage.record("carry_check", verdict=held)
    if not held.held:
        return _failed("acquire_slipped", held), state
    return held, state


def transfer(
    robo,
    det,
    cal,
    arm,
    target_xy,
    carry_z=None,
    hover_m=0.08,
    clearance_m=0.0,
    path="auto",
    approach_pitch=90.0,
    memory=None,
    action_budget=None,
    grip_result=None,
    keep_cmd=None,
    open_cmd=None,
    *,
    object_prompt=None,
    support_prompt=None,
    floor_prompt=None,
    release_mode="auto",
):
    """Carry to the target, lower, release under host policy, and withdraw."""

    from ..runtime.guards import guard_evidence, placement_guard_for

    state = {"arm": arm, "grip": grip_result, "budget_unknown": False}
    stage = _Stage(robo, "transfer", state, memory, action_budget)
    guard = placement_guard_for(robo)
    device_keep, device_open = getattr(robo, "KEEP", 0), getattr(robo, "OPEN", -1)
    keep = device_keep if keep_cmd is None else keep_cmd
    opening = device_open if open_cmd is None else open_cmd
    if guard is not None and guard.enforce and (keep != device_keep or opening != device_open):
        raise ValueError("guarded transfer requires the device's keep and open commands")

    stop = stage.stop()
    if stop is not None:
        return _failed("transfer_stopped", stop), state
    yaw = float(det.long_axis_deg or 0.0)
    pitch = float(approach_pitch)
    release = release_pose(det, cal, target_xy, carry_z, clearance_m)
    hover = (release[0], release[1], release[2] + float(hover_m))
    decisions = []

    if guard is not None and callable(getattr(robo, "prepare_release", None)):
        backend = getattr(robo, "_backend", None)
        refs = getattr(backend, "_release_references", None)
        consumed = getattr(backend, "_release_consumed", set())
        cur_ref = refs.get(arm) if isinstance(refs, dict) else None
        target_obj = (object_prompt or "held object").strip()
        same_fresh_ref = (
            cur_ref is not None
            and arm not in consumed
            and (
                object_prompt is None
                or cur_ref[0].casefold() == object_prompt.strip().casefold()
            )
        )
        if (
            support_prompt is not None
            or floor_prompt is not None
            or release_mode != "auto"
            or not same_fresh_ref
        ):
            robo.prepare_release(
                arm,
                target_obj,
                support_prompt or "__auto_planar_support__",
                floor_prompt=floor_prompt,
                mode=release_mode,
            )

    if guard is not None and not getattr(robo, "placement_guard_at_port", False):
        decision = guard.check_release("preflight", arm, release)
        decisions.append(decision)
        stage.record("release_guard_preflight", note=decision["status"])
        if guard.enforce and decision["status"] != "pass":
            return Verdict(
                reason="release_guard",
                evidence=guard_evidence(
                    decisions,
                    released=False,
                ),
            ), state
    elif guard is not None and getattr(robo, "placement_guard_at_port", False):
        obs_fn = getattr(getattr(robo, "_backend", None), "observe_release", None)
        if callable(obs_fn):
            obs_fn("preflight", arm, release)
    for action, xyz in (("carry", hover), ("lower", release)):
        moved = stage.move(action, xyz, arm, pitch, yaw, path, keep)
        if _motion_failed(moved):
            verdict = _failed(f"transfer_{action}_failed", moved)
            verdict.evidence.update(guard_evidence(decisions, released=False))
            return verdict, state
    if guard is not None and not getattr(robo, "placement_guard_at_port", False):
        decision = guard.check_release("pre_release", arm, moved.evidence["final_xyz"])
        decisions.append(decision)
        stage.record("release_guard_pre_release", note=decision["status"])
        if guard.enforce and decision["status"] != "pass":
            return Verdict(
                reason="release_guard",
                evidence=guard_evidence(
                    decisions,
                    released=False,
                ),
            ), state
    stop = stage.stop()
    if stop is not None:
        verdict = _failed("transfer_open_stopped", stop)
        verdict.evidence.update(guard_evidence(decisions, released=False))
        return verdict, state
    from ..protocol.backend import ReleaseRefused

    try:
        opened = grip(robo, arm, opening)
    except ReleaseRefused as exc:
        return Verdict(reason="release_guard", evidence=exc.evidence), state
    if guard is not None and getattr(robo, "placement_guard_at_port", False):
        decision = robo._backend.last_release_decision(arm)
        if decision is not None:
            decisions.append(decision)
    state["grip"] = opened
    release_state = read_field(opened, "release_state")
    stage.record("open", note=f"release_state={release_state}")
    if read_field(opened, "holding"):
        return Verdict(
            reason="transfer_open_failed:still_holding",
            truncated=bool(read_field(opened, "truncated")),
            evidence={"release_state": release_state, **guard_evidence(decisions, released=False)},
        ), state
    moved = stage.move("withdraw", hover, arm, pitch, yaw, path, keep)
    stage.remaining()
    landing = None
    if guard is not None and decisions:
        landing = guard.check_landing(arm, decisions[-1])
        decisions.append(landing)
        if guard.enforce:
            stage.record("release_guard_post_release", note=landing["status"])
    evidence = {"release_xyz": list(release), **guard_evidence(decisions, released=True)}
    if not moved.reached:
        verdict = _failed("transfer_withdraw_failed", moved)
        verdict.evidence.update(evidence)
        return verdict, state
    if guard is not None and guard.enforce and landing is not None and landing["status"] != "pass":
        return Verdict(reason="release_guard", truncated=moved.truncated, evidence=evidence), state
    return Verdict(reached=True, truncated=moved.truncated, evidence=evidence), state


def _cause(reason):
    if any(word in reason for word in ("slipped", "not_holding", "grasp_failed", "width")):
        return "not_holding"
    if any(word in reason for word in ("placement", "misplaced", "xy_dist", "axis_err")):
        return "misplaced"
    if any(word in reason for word in ("blocked", "ik_error", "not_reached")):
        return "blocked"
    return "reobserve"


def pick_and_place(
    robo,
    prompts,
    target_xy,
    cal,
    arm=None,
    memory=None,
    max_attempts=2,
    hover_m=0.08,
    depth_fraction=0.5,
    clearance_m=0.0,
    cameras=("cam_head",),
    min_views=2,
    min_score=0.2,
    width_tolerance_m=0.01,
    place_tol_m=0.012,
    place_tol_deg=8.0,
    target_axis_deg=None,
    carry_z=None,
    verify_cameras=None,
    path="auto",
    approach_pitch=90.0,
    min_budget=12,
    action_budget=None,
    *,
    support_prompt=None,
    floor_prompt=None,
    release_mode="auto",
):
    """Run the spine on one target and judge a fresh sighting after release."""

    mem = memory if memory is not None else EpisodeMemory()
    verify_cams = verify_cameras or cameras
    evidence: dict[str, Any] = {"attempts": [], "budget_unknown": False}
    last = Verdict(reason="not_attempted", evidence=evidence)
    for attempt in range(int(max_attempts)):
        log = {"attempt": attempt}
        evidence["attempts"].append(log)
        failure, state = acquire(
            robo,
            prompts,
            cal,
            arm=arm,
            hover_m=hover_m,
            depth_fraction=depth_fraction,
            cameras=cameras,
            min_views=min_views,
            min_score=min_score,
            width_tolerance_m=width_tolerance_m,
            path=path,
            approach_pitch=approach_pitch,
            memory=mem,
            action_budget=action_budget,
            min_budget=min_budget,
        )
        empty_close = state.get("empty_close", False)
        log["acquire"] = failure.reason or "held"
        evidence["budget_unknown"] |= state["budget_unknown"]
        if failure.held and not failure.truncated:
            used_arm = state["arm"]
            _record(mem, "spine", "held", note=f"arm={used_arm}")
            release_z = carry_z if carry_z is not None else state["grasp_xyz"][2] + clearance_m
            obj_prompt = (
                prompts[0]
                if isinstance(prompts, (list, tuple)) and prompts
                else (prompts if isinstance(prompts, str) else "held object")
            )
            failure, state = transfer(
                robo,
                state["det"],
                cal,
                used_arm,
                target_xy,
                carry_z=release_z,
                hover_m=hover_m,
                path=path,
                approach_pitch=state["pitch"],
                memory=mem,
                action_budget=action_budget,
                grip_result=state["grip"],
                object_prompt=obj_prompt,
                support_prompt=support_prompt,
                floor_prompt=floor_prompt,
                release_mode=release_mode,
            )
            log["transfer"] = failure.reason or "released"
            evidence["budget_unknown"] |= state["budget_unknown"]
            if "release_guard" in failure.evidence:
                evidence.update(failure.evidence)
            if failure.reached:
                fresh = locate_with_relook(robo, prompts, verify_cams, min_score, min_views=0)
                placed = verify_placement(
                    fresh, target_xy, place_tol_m, target_axis_deg, place_tol_deg
                )
                _record(mem, "spine", "verify_placement", verdict=placed)
                log["place"] = placed.reason or "placed"
                evidence["place_evidence"] = placed.evidence
                if placed.placed:
                    return Verdict(placed=True, evidence=evidence, truncated=failure.truncated)
                truncated = failure.truncated
                failure = _failed("placement_unverified", placed)
                failure.truncated = truncated

        last = Verdict(reason=failure.reason, evidence=evidence, truncated=failure.truncated)
        evidence["last_stage_evidence"] = failure.evidence
        if (
            last.truncated
            or "budget_exhausted" in last.reason
            or last.reason == "transfer_open_failed:still_holding"
            or failure.reason == "release_guard"
            # The empty close already triggered a bounded search. A new approach
            # and close would bypass its budget checks.
            or empty_close
        ):
            break
        camera = next(iter(verify_cams if "place" in log else cameras), "cam_head")
        cause = _cause(last.reason)
        outcome = recover(
            robo, cause, budget_left(robo, action_budget, state["grip"]), min_budget, camera
        )
        log["recover"] = outcome.action
        _record(mem, "recover", outcome.action, note=f"cause={cause} {outcome.detail}")
        if outcome.action == "abandon":
            break
    return last


def describe_layers() -> dict[str, list[str]]:
    """Describe the frozen layer vocabulary for planner prompts and auditing."""

    return {
        "layer0_contract": ["Detection", "Verdict", "Outcome", "require"],
        "layer1_perception": [
            "locate_any",
            "survey",
            "as_detection",
            "measure_extent",
            "fit_plane",
            "ray_plane",
            "project",
            "Calibration",
            "wrap_pi",
            "orient",
            "reaches",
            "choose_arm",
        ],
        "layer2_motion": ["move_to", "grip", "home"],
        "layer3_feedback": [
            "verify_move",
            "verify_grasp",
            "verify_placement",
            "recover",
            "budget_left",
        ],
        "layer4_memory": ["EpisodeMemory", "Rollout"],
    }


def spine_bindings() -> dict[str, Any]:
    """Return a fresh mapping with every binding in the frozen spine manifest."""

    bindings = (
        describe_layers,
        Detection,
        Verdict,
        Outcome,
        Calibration,
        MoveResult,
        EpisodeMemory,
        Rollout,
        as_detection,
        require,
        locate_any,
        survey,
        choose_arm,
        reaches,
        wrap_pi,
        orient,
        ray_plane,
        project,
        fit_plane,
        measure_extent,
        move_to,
        grip,
        home,
        verify_move,
        verify_grasp,
        verify_placement,
        recover,
        budget_left,
        spent,
        manhattan,
        hypot3,
        pick_and_place,
        acquire,
        transfer,
        locate_with_relook,
        approach_pose,
        grasp_pose,
        release_pose,
        observe_height,
        grasp_choice,
        side_grasp_pose,
        top_graspable,
        still_holding,
    )
    return {
        "Detection" if binding is Detection else binding.__name__: binding for binding in bindings
    }


__all__ = [
    "acquire",
    "describe_layers",
    "grip",
    "home",
    "move_to",
    "pick_and_place",
    "recover",
    "spine_bindings",
    "still_holding",
    "transfer",
]
