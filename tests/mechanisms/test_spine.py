from types import SimpleNamespace

import pytest

from longmech.evidence import Calibration, Detection, EpisodeMemory
from longmech.mechanisms.spine import pick_and_place, spine_bindings

FROZEN_BINDINGS = """
    describe_layers Detection Verdict Outcome Calibration MoveResult EpisodeMemory Rollout
    as_detection require locate_any survey choose_arm reaches wrap_pi orient ray_plane project
    fit_plane measure_extent move_to grip home verify_move verify_grasp verify_placement recover
    budget_left spent manhattan hypot3 pick_and_place acquire transfer locate_with_relook
    approach_pose grasp_pose release_pose observe_height grasp_choice side_grasp_pose top_graspable
    still_holding
""".split()


def test_runtime_receives_all_frozen_bindings_as_native_callables():
    bindings = spine_bindings()
    assert list(bindings) == FROZEN_BINDINGS
    assert all(callable(binding) for binding in bindings.values())
    assert bindings["Detection"] is Detection
    assert bindings["pick_and_place"] is pick_and_place
    bindings.clear()
    assert list(spine_bindings()) == FROZEN_BINDINGS


class Device:
    KEEP = 0
    OPEN = -1
    CLOSE = 1

    def __init__(
        self,
        height=0.04,
        *,
        confirms=True,
        landing_agreement=True,
        refuse_pitch=None,
        limit=100,
    ):
        self.height = height
        self.confirms = confirms
        self.landing_agreement = landing_agreement
        self.refuse_pitch = refuse_pitch
        self.limit = limit
        self.step = 0
        self.holding = False
        self.opened = False
        self.moves = []
        self.sightings = []

    def locate(self, prompt, *, camera, min_score):
        self.sightings.append((prompt, camera, self.opened))
        xy = (0.1, 0.0) if self.opened and self.confirms else (0.0, 0.0)
        return {
            "found": True,
            "center_xyz": (*xy, 0.75 + self.height / 2),
            "top_z": 0.75 + self.height,
            "long_axis_deg": 0.0,
            "length_m": 0.07,
            "width_m": 0.03,
            "views": 2,
            "agree": not self.opened or self.landing_agreement,
        }

    def move_to(self, xyz, *, arm, pitch, yaw, path, gripper=None):
        self.moves.append((tuple(xyz), arm, pitch, yaw, path, gripper))
        if pitch == self.refuse_pitch and xyz[2] < 0.75 + self.height:
            return {"reached": False, "ik_error": "part of the arm goes into the table"}
        self.step += 1
        return {"reached": True, "steps_used": 1, "path": path, "final_xyz": xyz}

    def set_gripper(self, arm, cmd):
        self.step += 1
        self.holding = cmd == self.CLOSE
        self.opened = cmd == self.OPEN
        return SimpleNamespace(
            holding=self.holding,
            width_m=0.03 if self.holding else 0.08,
            opening=0.3 if self.holding else 1.0,
            step_limit=self.limit,
        )

    def state(self):
        return SimpleNamespace(step=self.step, right_opening=0.3 if self.holding else 1.0)


CAL = Calibration(0.75, (-0.4, 0.4, -0.2, 0.2, 1.1), arm_x={"right": 0.2})


@pytest.mark.parametrize("confirmed", [True, False])
def test_pick_and_place_judges_a_new_sighting_after_release(confirmed):
    robo = Device(confirms=confirmed)
    memory = EpisodeMemory()
    verdict = pick_and_place(robo, ["part"], (0.1, 0), CAL, max_attempts=1, memory=memory)
    assert verdict.placed is confirmed
    assert robo.sightings[-1] == ("part", "cam_head", True)
    assert {entry.stage for entry in memory.rollouts} >= {"acquire", "transfer", "spine"}
    assert "place_evidence" in verdict.evidence


def test_pick_and_place_rejects_a_landing_sighting_with_contradictory_positions():
    robo = Device(landing_agreement=False)
    verdict = pick_and_place(robo, ["part"], (0.1, 0), CAL, max_attempts=1)
    assert robo.opened
    assert not verdict.placed
    assert verdict.reason == "placement_unverified:no_fresh_detection"


@pytest.mark.parametrize(("height", "pitch", "kind"), [(0.04, 90, "top"), (0.006, 0, "side")])
def test_collision_retry_uses_a_different_angle(height, pitch, kind):
    robo = Device(height=height, refuse_pitch=pitch)
    verdict, state = spine_bindings()["acquire"](robo, ["part"], CAL)
    assert verdict.held, verdict.reason
    assert state["grasp_kind"] == kind
    descents = [move for move in robo.moves if move[0][2] < 0.75 + height]
    assert descents[0][2] == pitch
    assert descents[1][2] != pitch


def test_pick_and_place_with_an_exhausted_budget_does_not_move():
    robo = Device()
    verdict = pick_and_place(robo, ["part"], (0.1, 0), CAL, step_limit=0)
    assert not verdict.placed
    assert robo.moves == [] and not robo.opened


@pytest.mark.parametrize(
    ("cause", "remaining", "action"),
    [
        ("blocked", 11, "abandon"),
        ("ik_error:outside envelope", 12, "retreat_and_retry"),
        ("width_mismatch", 12, "regrasp"),
        ("misplaced", 12, "pick_and_replace"),
        ("ambiguous", None, "reobserve"),
    ],
)
def test_recover_recommends_one_bounded_action(cause, remaining, action):
    from longmech.mechanisms import recover

    outcome = recover(None, cause, remaining, reobserve_camera="wrist")
    assert (outcome.recovered, outcome.action, outcome.budget_left) == (False, action, remaining)
    if action == "reobserve":
        assert "wrist" in outcome.detail and "budget_unknown" in outcome.detail


def test_recovery_respects_the_reserve_reported_by_the_gripper():
    robo = Device(confirms=False, limit=12)
    memory = EpisodeMemory()
    verdict = pick_and_place(robo, ["part"], (0.1, 0), CAL, memory=memory, max_attempts=3)
    assert not verdict.placed
    assert len(verdict.evidence["attempts"]) == 1
    assert memory.rollouts[-1].stage == "recover"
    assert memory.rollouts[-1].action == "abandon"


def test_registry_exposes_native_bindings_and_an_independent_catalogue():
    from longmech.mechanisms import MechanismRegistry, describe_layers, render_catalogue

    registry = MechanismRegistry()
    assert list(registry) == FROZEN_BINDINGS
    for group in describe_layers().values():
        assert all(name in registry for name in group)
    assert "`pick_and_place`" in render_catalogue(registry)

    def inspect_part():
        """Observe a part from a second view."""

    custom = MechanismRegistry({})
    custom.register("inspect_part", inspect_part)
    assert render_catalogue(custom) == "- `inspect_part` — Observe a part from a second view."
    assert custom.bindings().pop("inspect_part") is custom["inspect_part"]
    with pytest.raises(ValueError, match="already registered"):
        custom.register("inspect_part", inspect_part)
    with pytest.raises(ValueError, match="public identifier"):
        custom.register("_private", inspect_part)


def test_empty_close_recovery_through_the_native_robot_preserves_action_reserve():
    from longmech.mechanisms.spine import acquire
    from longmech.protocol.robodojo import kinematics as kin
    from longmech.protocol.robodojo.native import NativeBackend
    from longmech.protocol.robodojo.robot import RoboDojoRobot

    class JointPlant:
        def __init__(self):
            self.state = {
                f"{arm}_{channel}_joint_state": value
                for arm in ("left", "right")
                for channel, value in (("arm", [0.0] * 6), ("ee", [1.0]))
            }
            self.actions = 0
            self.limit = 100
            self.held = False

        def get_obs(self):
            return {
                "state": self.state,
                "additional_info": {"longmech": {"step": self.actions, "step_limit": self.limit}},
            }

        def step(self, action):
            self.actions += 1
            self.state = dict(action)
            if action["right_ee_joint_state"] == [0.0]:
                flange = kin.fk("right", action["right_arm_joint_state"])
                tcp = kin.tcp(flange)
                pitch, _, _ = kin.angles(flange[:3, :3])
                self.held |= 50.0 < pitch < 60.0 and abs(tcp[2] - kin.TABLE_Z - 0.0155) < 0.001
                self.state["right_ee_joint_state"] = [0.25 if self.held else 0.0]
            else:
                self.held = False
            return self.get_obs(), 0.0, self.actions >= self.limit, {}

    class Robot(RoboDojoRobot):
        def locate(self, prompt, *, camera, min_score):
            return {
                "found": True,
                "center_xyz": (0.29, -0.12, kin.TABLE_Z + 0.006),
                "top_z": kin.TABLE_Z + 0.016,
                "width_m": 0.03,
                "long_axis_deg": 0.0,
                "views": 2,
            }

    plant = JointPlant()
    robot = Robot(NativeBackend(plant))
    memory = EpisodeMemory()
    cal = Calibration(kin.TABLE_Z, arm_x={"right": 0.3})
    verdict, _ = acquire(
        robot, ["flat part"], cal, approach_pitch=30.0, depth_fraction=0.1,
        min_budget=24, memory=memory,
    )
    closes = [
        entry.verdict for entry in memory.rollouts if entry.action in {"close", "probe_close"}
    ]
    assert not closes[0].held and closes[0].evidence["width_m"] == 0.0
    assert verdict.held and plant.held, verdict
    assert robot.state().step < plant.actions <= plant.limit - 24


def test_transfer_surfaces_advisory_guard_decisions_when_enforce_false():
    from longmech.mechanisms.spine import transfer
    from longmech.protocol.robodojo import kinematics as kin
    from longmech.protocol.robodojo.native import NativeBackend
    from longmech.protocol.robodojo.robot import RoboDojoRobot
    from longmech.runtime.guards import HostGuardPolicy, PlacementGuard, guard_evidence

    class OpenPlant:
        def __init__(self):
            self.state = {
                f"{arm}_{channel}_joint_state": value
                for arm in ("left", "right")
                for channel, value in (("arm", [0.0] * 6), ("ee", [0.35]))
            }
            self.actions = 0

        def get_obs(self):
            return {
                "state": self.state,
                "additional_info": {"longmech": {"step": self.actions, "step_limit": 80}},
            }

        def step(self, action):
            self.actions += 1
            self.state = dict(action)
            return self.get_obs(), 0.0, False, {}

    backend = NativeBackend(OpenPlant())
    guard = PlacementGuard(
        HostGuardPolicy(release_guard=True), observe=backend.observe_release, enforce=False,
    )
    backend.pin_placement_guard(guard, guard_evidence)
    robot = RoboDojoRobot(backend)
    robot.placement_guard = guard
    robot.placement_guard_at_port = True
    det = Detection(
        found=True,
        center_xyz=(0.28, -0.10, kin.TABLE_Z + 0.02),
        top_z=kin.TABLE_Z + 0.04,
        long_axis_deg=0.0,
        width_m=0.04,
        length_m=0.04,
    )
    verdict, _ = transfer(
        robot, det, Calibration(kin.TABLE_Z, arm_x={"right": 0.3}),
        "right", (0.28, -0.10), None, 0.08, 0.0, "auto", 90.0,
    )
    assert verdict.reached is True
    assert verdict.evidence["guard_decisions"]


def test_pick_and_place_bare_tabletop_and_advisory_retries_under_host_guards(monkeypatch):
    from longmech.evidence import MoveResult
    from longmech.protocol.robodojo import kinematics as kin
    from longmech.protocol.robodojo import tools as rd_tools
    from longmech.protocol.robodojo.native import NativeBackend
    from longmech.protocol.robodojo.robot import RoboDojoRobot
    from longmech.runtime.guards import HostGuardPolicy, PlacementGuard, guard_evidence

    # Tall 8 cm cup: grasp at TABLE_Z + 0.04, place on bare tabletop vs. mid-air (TABLE_Z + 0.18).
    pick_q = list(kin.best_solution("right", kin.np.vstack([
        kin.np.hstack([kin.orientation(90.0, 0.0, 0.0), [[0.28], [-0.15], [kin.TABLE_Z + 0.04]]]),
        [[0.0, 0.0, 0.0, 1.0]],
    ]), [0.0] * 6).q)

    class TablePlant:
        def __init__(self, *, allow_midair=False):
            self.state = {
                "left_arm_joint_state": [0.0] * 6, "left_ee_joint_state": [1.0],
                "right_arm_joint_state": list(pick_q), "right_ee_joint_state": [1.0],
            }
            self.actions = 0
            self.allow_midair = allow_midair
            self.held = False

        def get_obs(self):
            return {
                "state": self.state,
                "vision": {"cam_head": {"color": kin.np.zeros((4, 4, 3), dtype=kin.np.uint8)}},
                "additional_info": {"longmech": {"step": self.actions, "step_limit": 120}},
            }

        def step(self, action):
            self.actions += 1
            ee = float(action["right_ee_joint_state"][0])
            if ee <= 0.05:
                self.held = True
            elif ee >= 0.8:
                self.held = False
            self.state = dict(action)
            if self.held and ee < 0.25:
                self.state["right_ee_joint_state"] = [0.25]
            return self.get_obs(), 0.0, False, {}

    plant = TablePlant()
    backend = NativeBackend(plant)
    guard = PlacementGuard(
        HostGuardPolicy(release_guard=True), observe=backend.observe_release, enforce=True,
    )
    backend.pin_placement_guard(guard, guard_evidence)
    robot = RoboDojoRobot(backend)
    robot.placement_guard = guard
    robot.placement_guard_at_port = True

    active_plant = [plant]
    monkeypatch.setattr(
        rd_tools,
        "locate",
        lambda *_a, **_kw: (
            {"found": False, "views": 0}
            if active_plant[0].held
            else {
                "found": True,
                "views": 2,
                "center_xyz": [0.28, -0.15, kin.TABLE_Z + 0.04],
                "top_z": kin.TABLE_Z + 0.08,
                "length_m": 0.03,
                "width_m": 0.03,
                "long_axis_deg": 0.0,
                "score": 0.9,
            }
        ),
    )
    monkeypatch.setattr(robot, "locate", lambda prompt, **_kw: Detection(
        found=True, center_xyz=(0.28, -0.15, kin.TABLE_Z + 0.04),
        top_z=kin.TABLE_Z + 0.08, long_axis_deg=0.0, width_m=0.03, length_m=0.03,
        quality={"views": 2, "score": 0.9},
    ))
    def _step_move(b_end, xyz, arm="right"):
        cur = b_end._env.get_obs()["state"]
        q = list(kin.best_solution(arm, kin.np.vstack([
            kin.np.hstack([kin.orientation(90.0, 0.0, 0.0), [[xyz[0]], [xyz[1]], [xyz[2]]]]),
            [[0.0, 0.0, 0.0, 1.0]],
        ]), cur[f"{arm}_arm_joint_state"]).q)
        ee_keep = b_end._env._opening_targets.get(arm, cur[f"{arm}_ee_joint_state"][0])
        b_end._env.step({
            **cur,
            f"{arm}_arm_joint_state": q,
            f"{arm}_ee_joint_state": [float(ee_keep)],
        })
        return MoveResult(reached=True, final_xyz=list(xyz), steps_used=1)

    monkeypatch.setattr(
        robot, "move_to", lambda xyz, arm="right", **_kw: _step_move(backend, xyz, arm),
    )

    ok_verdict = pick_and_place(
        robot, ["cup"], (0.28, -0.15), Calibration(kin.TABLE_Z, arm_x={"right": 0.3}),
        max_attempts=1,
    )
    assert ok_verdict.placed is True

    # Mid-air release without elevated support under bare tabletop must be refused.
    midair_verdict = pick_and_place(
        robot, ["cup"], (0.28, -0.15), Calibration(kin.TABLE_Z, arm_x={"right": 0.3}),
        carry_z=kin.TABLE_Z + 0.18, max_attempts=1,
    )
    assert midair_verdict.placed is False
    assert midair_verdict.reason == "release_guard"

    # Advisory mode (enforce=False) must NOT break retries when attempt 0 withdraw fails.
    adv_plant = TablePlant()
    active_plant[0] = adv_plant
    adv_backend = NativeBackend(adv_plant)
    adv_guard = PlacementGuard(
        HostGuardPolicy(release_guard=True), observe=adv_backend.observe_release, enforce=False,
    )
    adv_backend.pin_placement_guard(adv_guard, guard_evidence)
    adv_robot = RoboDojoRobot(adv_backend)
    adv_robot.placement_guard = adv_guard
    adv_robot.placement_guard_at_port = True
    monkeypatch.setattr(adv_robot, "locate", lambda prompt, **_kw: Detection(
        found=True, center_xyz=(0.28, -0.15, kin.TABLE_Z + 0.02),
        top_z=kin.TABLE_Z + 0.04, long_axis_deg=0.0, width_m=0.03, length_m=0.03,
        quality={"views": 2, "score": 0.9},
    ))
    move_calls = []

    def adv_move(xyz, arm="right", **_kw):
        move_calls.append(tuple(xyz))
        # Fail withdraw on first attempt (hover height after release) to trigger retry loop.
        if len(move_calls) == 5:
            return MoveResult(reached=False, final_xyz=list(xyz), ik_error="blocked")
        return _step_move(adv_backend, xyz, arm)

    monkeypatch.setattr(adv_robot, "move_to", adv_move)
    adv_verdict = pick_and_place(
        adv_robot, ["cup"], (0.28, -0.15), Calibration(kin.TABLE_Z, arm_x={"right": 0.3}),
        max_attempts=2,
    )
    assert len(adv_verdict.evidence["attempts"]) == 2
    assert adv_verdict.placed is True


def test_elevated_sam3_stacking_multi_object_refs_unstack_and_tall_bottle(monkeypatch):
    """Cover Round 2 Probes A, B, C1, and C2 without mocking out view.project / view.on_plane."""
    from types import SimpleNamespace

    import numpy as np

    from longmech.evidence import MoveResult
    from longmech.protocol.robodojo import kinematics as kin
    from longmech.protocol.robodojo import sight
    from longmech.protocol.robodojo import tools as rd_tools
    from longmech.protocol.robodojo.native import NativeBackend
    from longmech.protocol.robodojo.robot import RoboDojoRobot
    from longmech.runtime.guards import HostGuardPolicy, PlacementGuard, guard_evidence

    head_view = sight.head_view()
    rows, cols = np.mgrid[0:480, 0:640]

    def _mask_for_rect(cx, cy, z_plane, half=0.05):
        xy, ok = head_view.on_plane(rows, cols, float(z_plane))
        return (
            ok
            & (np.abs(xy[..., 0] - cx) <= half)
            & (np.abs(xy[..., 1] - cy) <= half)
        )

    class FakeSam3:
        def __init__(self, mode="small"):
            self.mode = mode

        def segment(self, _img, *, text_prompt=None, point=None, min_score=0.2):
            if self.mode == "raise" and point is not None:
                raise RuntimeError("sam3 point service temporary failure")
            if self.mode == "table":
                m = np.zeros((480, 640), dtype=bool)
                m[100:420, 100:540] = True
                return SimpleNamespace(found=True, score=0.9, box=[100, 100, 540, 420], mask=m)
            m = _mask_for_rect(0.28, -0.15, kin.TABLE_Z + 0.06, half=0.045)
            return SimpleNamespace(found=True, score=0.9, box=[0, 0, 10, 10], mask=m)

    class StackPlant:
        def __init__(self):
            q0 = list(kin.best_solution("right", kin.np.vstack([
                kin.np.hstack([
                    kin.orientation(90.0, 0.0, 0.0), [[0.20], [-0.20], [kin.TABLE_Z + 0.018]],
                ]),
                [[0.0, 0.0, 0.0, 1.0]],
            ]), [0.0] * 6).q)
            self.state = {
                "left_arm_joint_state": [0.0] * 6, "left_ee_joint_state": [1.0],
                "right_arm_joint_state": q0, "right_ee_joint_state": [1.0],
            }
            self.actions = 0
            self.held = False
            self.obj_xyz = [0.20, -0.20, kin.TABLE_Z + 0.025]
            self.obj_top_z = kin.TABLE_Z + 0.05
            self.obj_bot_z = kin.TABLE_Z

        def get_obs(self):
            return {
                "state": self.state,
                "vision": {"cam_head": {"color": kin.np.zeros((480, 640, 3), dtype=kin.np.uint8)}},
                "additional_info": {"longmech": {"step": self.actions, "step_limit": 240}},
            }

        def step(self, action):
            self.actions += 1
            ee = float(action["right_ee_joint_state"][0])
            was_held = self.held
            if ee <= 0.05:
                self.held = True
            elif ee >= 0.8:
                self.held = False
                if was_held:
                    tcp_rel = kin.tcp(kin.fk("right", action["right_arm_joint_state"]))
                    self.obj_xyz = [float(tcp_rel[0]), float(tcp_rel[1]), float(tcp_rel[2])]
                    self.obj_top_z = float(tcp_rel[2]) + 0.025
                    self.obj_bot_z = float(tcp_rel[2]) - 0.025
            self.state = dict(action)
            if self.held and ee < 0.25:
                self.state["right_ee_joint_state"] = [0.25]
            return self.get_obs(), 0.0, False, {}

    sam3 = FakeSam3("small")
    plant = StackPlant()
    backend = NativeBackend(plant, segmenter=sam3, enable_refinement=False)
    guard = PlacementGuard(
        HostGuardPolicy(release_guard=True), observe=backend.observe_release, enforce=True,
    )
    backend.pin_placement_guard(guard, guard_evidence)
    robot = RoboDojoRobot(backend)
    robot.placement_guard = guard
    robot.placement_guard_at_port = True

    def _step_move(xyz, arm="right"):
        cur = backend._env.get_obs()["state"]
        q = list(kin.best_solution(arm, kin.np.vstack([
            kin.np.hstack([kin.orientation(90.0, 0.0, 0.0), [[xyz[0]], [xyz[1]], [xyz[2]]]]),
            [[0.0, 0.0, 0.0, 1.0]],
        ]), cur[f"{arm}_arm_joint_state"]).q)
        ee_keep = backend._env._opening_targets.get(arm, cur[f"{arm}_ee_joint_state"][0])
        backend._env.step({
            **cur,
            f"{arm}_arm_joint_state": q,
            f"{arm}_ee_joint_state": [float(ee_keep)],
        })
        return MoveResult(reached=True, final_xyz=list(xyz), steps_used=1)

    monkeypatch.setattr(robot, "move_to", lambda xyz, arm="right", **_kw: _step_move(xyz, arm))

    def fake_rd_locate(_p, prompt, **_kw):
        if prompt == "red tray":
            return {
                "found": True, "views": 2,
                "center_xyz": [0.28, -0.15, kin.TABLE_Z + 0.005],
                "top_z": kin.TABLE_Z + 0.01, "bottom_z": kin.TABLE_Z,
                "length_m": 0.14, "width_m": 0.14, "long_axis_deg": 0.0, "score": 0.9,
            }
        return (
            {"found": False, "views": 0}
            if plant.held
            else {
                "found": True, "views": 2,
                "center_xyz": list(plant.obj_xyz),
                "top_z": plant.obj_top_z, "bottom_z": plant.obj_bot_z,
                "length_m": 0.03, "width_m": 0.03, "long_axis_deg": 0.0, "score": 0.9,
            }
        )

    monkeypatch.setattr(rd_tools, "locate", fake_rd_locate)
    monkeypatch.setattr(robot, "locate", lambda *_a, **_kw: Detection(
        found=True,
        center_xyz=tuple(plant.obj_xyz),
        top_z=plant.obj_top_z,
        long_axis_deg=0.0, width_m=0.03, length_m=0.03,
        quality={"views": 2, "score": 0.9},
    ))

    # [Probe A] Elevated stacking with sam3_client != None and 2-view base witness must succeed,
    # while un-witnessed 1-view mid-air plane projection (background plate or self-mask) is refused.
    unwitnessed_midair = pick_and_place(
        robot, ["cube"], (0.28, -0.15), Calibration(kin.TABLE_Z, arm_x={"right": 0.3}),
        carry_z=kin.TABLE_Z + 0.18, max_attempts=1,
    )
    assert unwitnessed_midair.placed is False
    assert unwitnessed_midair.reason == "release_guard"
    _step_move((0.20, -0.20, kin.TABLE_Z + 0.018))
    robot._backend._release_references["right"] = ("cube", "__auto_planar_support__", None, "auto")
    robot.set_gripper("right", robot.OPEN)

    backend._elevated_sightings.append(((0.28, -0.15), kin.TABLE_Z + 0.06))
    elev_verdict = pick_and_place(
        robot, ["cube"], (0.28, -0.15), Calibration(kin.TABLE_Z, arm_x={"right": 0.3}),
        carry_z=kin.TABLE_Z + 0.085, max_attempts=1,
    )
    assert elev_verdict.placed is True

    # [Probe A] Mid-air (table mask or point segment crash) keeps holding/upright, never "grasp".
    for bad_mode in ("table", "raise"):
        sam3.mode = bad_mode
        _step_move((0.15, -0.25, kin.TABLE_Z + 0.018))
        robot.set_gripper("right", robot.CLOSE)
        robot.prepare_release("right", "cube", "__auto_planar_support__")
        _step_move((0.15, -0.25, kin.TABLE_Z + 0.18))
        dec = guard.check_release("pre_release", "right", [0.15, -0.25, kin.TABLE_Z + 0.18])
        assert dec["status"] != "pass"
        assert dec["needs"] not in ("grasp", "locate_object")
        # Force clean reopen via tabletop lower for next probe.
        _step_move((0.15, -0.25, kin.TABLE_Z + 0.018))
        robot.set_gripper("right", robot.OPEN)

    # [Probe B] Consecutive multi-object pick_and_place updates _release_references on switch.
    sam3.mode = "small"
    plant.obj_xyz = [0.20, -0.20, kin.TABLE_Z + 0.015]
    plant.obj_top_z = kin.TABLE_Z + 0.03
    plant.obj_bot_z = kin.TABLE_Z
    first_v = pick_and_place(
        robot, ["red block"], (0.28, -0.15), Calibration(kin.TABLE_Z, arm_x={"right": 0.3}),
        support_prompt="red tray", carry_z=kin.TABLE_Z + 0.025, max_attempts=1,
    )
    assert first_v.placed is True
    plant.obj_xyz = [0.28, -0.15, kin.TABLE_Z + 0.025]
    plant.obj_top_z = kin.TABLE_Z + 0.04
    plant.obj_bot_z = kin.TABLE_Z + 0.01
    second_v = pick_and_place(
        robot, ["green block"], (0.35, -0.15), Calibration(kin.TABLE_Z, arm_x={"right": 0.3}),
        max_attempts=1,
    )
    assert second_v.placed is True
    assert backend._release_references["right"][0] == "green block"

    # [Probe C1] Unstack 3 cm cube from +7.5 cm stack down onto bare tabletop (+1.8 cm).
    _step_move((0.28, -0.15, kin.TABLE_Z + 0.075))
    backend._recent_sightings.append(((0.28, -0.15), kin.TABLE_Z + 0.09, kin.TABLE_Z + 0.06))
    robot.set_gripper("right", robot.CLOSE)
    robot.prepare_release("right", "cube", "__auto_planar_support__")
    _step_move((0.35, -0.15, kin.TABLE_Z + 0.018))
    c1_dec = guard.check_release("pre_release", "right", [0.35, -0.15, kin.TABLE_Z + 0.018])
    assert c1_dec["status"] == "pass", c1_dec
    robot.set_gripper("right", robot.OPEN)

    # [Probe C2] Tall 22 cm cylinder grasped at +11 cm placed on bare tabletop (+11 cm) vs mid-air.
    _step_move((0.28, -0.15, kin.TABLE_Z + 0.11))
    backend._recent_sightings.append(((0.28, -0.15), kin.TABLE_Z + 0.22, kin.TABLE_Z))
    robot.set_gripper("right", robot.CLOSE)
    robot.prepare_release("right", "tall cylinder", "__auto_planar_support__")
    c2_ok = guard.check_release("pre_release", "right", [0.35, -0.15, kin.TABLE_Z + 0.11])
    assert c2_ok["status"] == "pass", c2_ok
    sam3.mode = "table"
    _step_move((0.35, -0.15, kin.TABLE_Z + 0.20))
    c2_bad = guard.check_release("pre_release", "right", [0.35, -0.15, kin.TABLE_Z + 0.20])
    assert c2_bad["status"] != "pass"
    _step_move((0.35, -0.15, kin.TABLE_Z + 0.11))
    robot.set_gripper("right", robot.OPEN)

    # [Probe B2] Explicit prepare_release(mode="hanging") preserved on transfer().
    from longmech.mechanisms.spine import transfer

    _step_move((0.20, -0.20, kin.TABLE_Z + 0.04))
    robot.set_gripper("right", robot.CLOSE)
    robot.prepare_release("right", "ring part", "support rod", mode="hanging")
    monkeypatch.setattr(
        robot,
        "move_to",
        lambda xyz, **_kw: MoveResult(reached=False, final_xyz=list(xyz), ik_error="stop_early"),
    )
    transfer(
        robot,
        Detection(
            found=True, center_xyz=(0.20, -0.20, kin.TABLE_Z + 0.04),
            top_z=kin.TABLE_Z + 0.08, long_axis_deg=0.0, width_m=0.05, length_m=0.05,
        ),
        Calibration(kin.TABLE_Z, arm_x={"right": 0.3}),
        "right",
        (0.28, -0.15),
    )
    assert backend._release_references["right"] == ("ring part", "support rod", None, "hanging")
    monkeypatch.setattr(robot, "move_to", lambda xyz, arm="right", **_kw: _step_move(xyz, arm))
    robot._backend._release_references["right"] = (
        "ring part", "__auto_planar_support__", None, "auto",
    )
    _step_move((0.20, -0.20, kin.TABLE_Z + 0.018))
    robot.set_gripper("right", robot.OPEN)

    # [Probe D1] 2-view stereo height disproof (tabletop tray at +1.5 cm along mid-air ray)
    # must NEVER fall through to single-camera cam_head_plane at +18 cm.
    mid_air = [0.28, -0.15, kin.TABLE_Z + 0.18]
    sam3.mode = "mid_air_bg"

    def _seg_with_modes(img, *, text_prompt=None, point=None, min_score=0.2):
        if sam3.mode == "attr_bug":
            raise AttributeError("synthetic programming bug inside segmenter")
        if sam3.mode == "mid_air_bg":
            m = _mask_for_rect(0.28, -0.15, mid_air[2] - 0.015, half=0.045)
            return SimpleNamespace(found=True, score=0.9, box=[0, 0, 10, 10], mask=m)
        return FakeSam3.segment(
            sam3, img, text_prompt=text_prompt, point=point, min_score=min_score,
        )

    monkeypatch.setattr(sam3, "segment", _seg_with_modes)
    orig_measure_colour = rd_tools._measure_in_colour
    monkeypatch.setattr(
        rd_tools,
        "_measure_in_colour",
        lambda *_a, **_kw: (
            {
                "center_xyz": [0.28, -0.25, kin.TABLE_Z + 0.0075],
                "top_z": kin.TABLE_Z + 0.015,
                "bottom_z": kin.TABLE_Z,
                "height_m": 0.015,
                "length_m": 0.10,
                "width_m": 0.10,
                "long_axis_deg": 0.0,
                "grasp_yaw": 0.0,
                "points": 50,
            },
            {"views": 2},
        ),
    )
    _step_move((0.20, -0.20, kin.TABLE_Z + 0.018))
    robot.set_gripper("right", robot.CLOSE)
    robot.prepare_release("right", "cube", "__auto_planar_support__")
    _step_move(tuple(mid_air))
    d1_obs = backend.observe_release("pre_release", "right", mid_air)
    assert d1_obs.receptacle_payload is None
    d1_dec = guard.check_release("pre_release", "right", mid_air)
    assert d1_dec["status"] != "pass"

    # [Probe D2] Multi-camera deployment without 2nd-view confirmation or elevated witness
    # rejects unverified 1-view mid-air plane projection, then admits when witness exists.
    monkeypatch.setattr(rd_tools, "_measure_in_colour", orig_measure_colour)
    left_pose = kin.fk("left", [0.0] * 6)
    left_ee = [[
        float(left_pose[0, 3]), float(left_pose[1, 3]), float(left_pose[2, 3]),
        1.0, 0.0, 0.0, 0.0,
    ]]
    orig_get_obs = plant.get_obs
    plant.get_obs = lambda: {
        **orig_get_obs(),
        "state": {**orig_get_obs()["state"], "left_ee_pose": left_ee[0]},
        "vision": {
            "cam_head": {"color": kin.np.zeros((480, 640, 3), dtype=kin.np.uint8)},
            "cam_left_wrist": {"color": kin.np.zeros((480, 640, 3), dtype=kin.np.uint8)},
        },
    }
    sam3.mode = "mid_air_only_head"
    head_bg_mask = _mask_for_rect(0.28, -0.15, mid_air[2] - 0.015, half=0.045)
    calls = {"n": 0}

    def _seg_head_only(_img, *, text_prompt=None, point=None, min_score=0.2):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(found=True, score=0.9, box=[0, 0, 10, 10], mask=head_bg_mask)
        return SimpleNamespace(found=False, score=0.0, box=None, mask=None)

    monkeypatch.setattr(sam3, "segment", _seg_head_only)
    _step_move(tuple(mid_air))
    d2_bad = guard.check_release("pre_release", "right", mid_air)
    assert d2_bad["status"] != "pass"

    backend._elevated_sightings.append(((0.28, -0.15), mid_air[2] - 0.015))
    calls["n"] = 0
    # Point left wrist away so no unoccluded 2nd view disproves, testing occluded witness admission.
    left_ee[0] = [-0.40, 0.30, 1.10, 1.0, 0.0, 0.0, 0.0]
    backend._env._replace(plant.get_obs())
    d2_witness = guard.check_release("pre_release", "right", mid_air)
    assert d2_witness["status"] == "pass"

    # [Probe D3] Programming errors inside observe_release / segmenter surface loudly.
    monkeypatch.setattr(sam3, "segment", _seg_with_modes)
    sam3.mode = "attr_bug"
    try:
        raised_attr = False
        guard.check_release("pre_release", "right", mid_air)
    except AttributeError:
        raised_attr = True
    assert raised_attr is True

    # [Probe D4] Unwitnessed 2-camera tabletop rays at preflight and held-bowl self-segmentation
    # above fingertips at pre_release are both strictly rejected.
    def _probe4_move(xyz, arm="right"):
        cur = backend._env.get_obs()["state"]
        q = list(kin.best_solution(arm, kin.np.vstack([
            kin.np.hstack([kin.orientation(90.0, 0.0, 0.0), [[xyz[0]], [xyz[1]], [xyz[2]]]]),
            [[0.0, 0.0, 0.0, 1.0]],
        ]), cur[f"{arm}_arm_joint_state"]).q)
        ee_keep = backend._env._opening_targets.get(arm, cur[f"{arm}_ee_joint_state"][0])
        backend._env.step({
            "left_arm_joint_state": list(cur["left_arm_joint_state"]),
            "left_ee_joint_state": list(cur["left_ee_joint_state"]),
            "right_arm_joint_state": list(cur["right_arm_joint_state"]),
            "right_ee_joint_state": list(cur["right_ee_joint_state"]),
            f"{arm}_arm_joint_state": q,
            f"{arm}_ee_joint_state": [float(ee_keep)],
        })

    robot._backend._release_references["right"] = (
        "cube", "__auto_planar_support__", None, "auto",
    )
    _probe4_move((0.20, -0.20, kin.TABLE_Z + 0.018))
    robot.set_gripper("right", robot.OPEN)

    backend._elevated_sightings.clear()
    backend._preflight_support.pop("right", None)
    left_ee[0] = [
        float(left_pose[0, 3]), float(left_pose[1, 3]), float(left_pose[2, 3]),
        1.0, 0.0, 0.0, 0.0,
    ]
    backend._env._replace(plant.get_obs())
    sam3.mode = "mid_air_both_bg"
    monkeypatch.setattr(
        sam3,
        "segment",
        lambda *_a, **_kw: SimpleNamespace(
            found=True, score=0.9, box=[0, 0, 10, 10], mask=head_bg_mask,
        ),
    )
    monkeypatch.setattr(rd_tools, "_measure_in_colour", lambda *_a, **_kw: (None, {"views": 1}))
    _probe4_move((0.20, -0.20, kin.TABLE_Z + 0.018))
    robot.set_gripper("right", robot.CLOSE)
    robot.prepare_release("right", "cube", "__auto_planar_support__")
    d4_preflight = backend.observe_release("preflight", "right", mid_air)
    assert d4_preflight.receptacle_payload is None
    d4_preflight_dec = guard.check_release("preflight", "right", mid_air)
    assert d4_preflight_dec["status"] != "pass"

    backend._elevated_sightings.append(((0.28, -0.15), mid_air[2] - 0.015))
    monkeypatch.setattr(
        rd_tools,
        "_measure_in_colour",
        lambda *_a, **_kw: (
            {
                "center_xyz": [0.28, -0.15, mid_air[2] - 0.03],
                "top_z": mid_air[2] + 0.01,
                "bottom_z": mid_air[2] - 0.07,
                "height_m": 0.08,
                "length_m": 0.14,
                "width_m": 0.14,
                "long_axis_deg": 0.0,
                "grasp_yaw": 0.0,
                "points": 50,
            },
            {"views": 2},
        ),
    )
    _probe4_move(tuple(mid_air))
    d4_bowl = backend.observe_release("pre_release", "right", mid_air)
    assert d4_bowl.receptacle_payload is None
    d4_bowl_dec = guard.check_release("pre_release", "right", mid_air)
    assert d4_bowl_dec["status"] != "pass"
