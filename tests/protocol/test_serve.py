"""Contact loop tests over the official joint-action boundary."""

import numpy as np
import pytest

from longmech.agent import AgentConfig
from longmech.mechanisms.contact import geometry as contact_geo
from longmech.protocol.backend import ReleaseRefused
from longmech.protocol.robodojo import kinematics as kin
from longmech.protocol.robodojo import servo as robodojo_servo
from longmech.protocol.robodojo.native import NativeBackend
from longmech.protocol.robodojo.robot import RoboDojoRobot
from longmech.runtime.engine import EpisodeEngine


class JointDevice:
    def __init__(self, *, stop_after=100, blocked=False):
        self.actions = []
        self.stop_after = stop_after
        self.blocked = blocked
        self.state = {
            f"{arm}_{channel}_joint_state": value
            for arm in ("left", "right")
            for channel, value in (("arm", [0.0] * 6), ("ee", [0.35]))
        }

    def get_obs(self):
        return {
            "extra_info": {"detailed_instruction": "Inspect the workspace."},
            "state": self.state,
        }

    def step(self, action):
        self.actions.append(action)
        if not self.blocked:
            self.state = dict(action)
        return self.get_obs(), 0.0, len(self.actions) >= self.stop_after, {}


def target():
    return (kin.tcp(kin.fk("right", [0] * 6)) + [0.0, 0.08, 0.0]).tolist()


def test_unified_servo_parameters_share_single_source_of_truth():
    assert robodojo_servo.SERVO_POS_TOL_M == contact_geo.SERVO_POS_TOL_M == 0.0002
    assert robodojo_servo.PROBE_STEP_M == contact_geo.PROBE_STEP_M == 0.0005
    assert robodojo_servo.ADVANCE_STEP_M == contact_geo.ADVANCE_STEP_M == 0.0025
    assert robodojo_servo.TOUCH_FLOOR_M == contact_geo.TOUCH_FLOOR_M == pytest.approx(0.0006)
    assert robodojo_servo.TOUCH_FLOOR_M == pytest.approx(3.0 * contact_geo.SERVO_POS_TOL_M)
    assert robodojo_servo.search_radius is contact_geo.search_radius
    assert robodojo_servo.touch_threshold is contact_geo.touch_threshold


def test_agent_config_defaults_and_ablation_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("LONGMECH_RESULT_DIR", str(tmp_path))
    default = AgentConfig()
    assert default.budget_s == 5400.0
    assert default.spine_policy == "preconditioned"
    assert default.enable_refinement is True
    assert default.builtin_spine is True
    assert default.host_guards is False
    assert default.enable_servo_tools is False

    # Top-level freeze metadata is ignored while agent keys remain strictly validated.
    loaded = AgentConfig.from_deployment(
        {
            "freeze": {"model_snapshot": "gpt-6.2-sol-2026-12-05"},
            "agent": {
                "spine_policy": "none",
                "enable_refinement": False,
                "enable_servo_tools": True,
                "host_guards": True,
            },
        }
    )
    assert loaded.spine_policy == "none"
    assert loaded.enable_refinement is False
    assert loaded.enable_servo_tools is True
    assert loaded.host_guards is True

    with pytest.raises(
        ValueError, match="spine_policy must be one of none, strict, preconditioned"
    ):
        AgentConfig(spine_policy="invalid")  # type: ignore[arg-type]

    class PromptCaptureProvider:
        def __init__(self):
            self.prompt = ""

        def complete(self, messages, *, timeout_s):
            self.prompt = messages[0].text
            return '{"finish":"Observed."}'

    provider = PromptCaptureProvider()
    backend = NativeBackend(JointDevice())
    cfg = AgentConfig(
        runtime="openai",
        spine_policy="none",
        enable_refinement=False,
        images="none",
    )
    res = EpisodeEngine(cfg, provider).run(backend)
    assert res.reason == "finished"
    assert res.spine_active is False
    assert "## What to do first" not in provider.prompt
    assert backend._primitives.refine_target is None


def test_serve_truncates_on_an_official_stop():
    device = JointDevice(stop_after=2)
    robot = RoboDojoRobot(NativeBackend(device))
    result = robot.serve("insert", target(), axis=(0, 1, 0), max_steps=40)
    assert len(device.actions) == 2
    assert result["truncated"] is True
    assert result["episode_over"] is True
    assert result["ok"] is False
    assert result["reason"] == "episode_over"
    assert result["residual_source"] == "joint_jacobian"
    # Live multi-view refiner runs on insert and cleanly falls back without cameras.
    assert result["target_refined"] is False
    assert result["refinement_delta_mm"] == 0.0
    assert result["refinement_telemetry"]["status"] == "fallback_insufficient_views"

    # Disabling refinement removes refinement keys cleanly.
    device_no_ref = JointDevice(stop_after=2)
    robot_no_ref = RoboDojoRobot(NativeBackend(device_no_ref, enable_refinement=False))
    no_ref = robot_no_ref.serve("insert", target(), axis=(0, 1, 0), max_steps=40)
    assert "target_refined" not in no_ref
    assert "refinement_delta_mm" not in no_ref


@pytest.mark.parametrize("mode", ["insert", "press"])
@pytest.mark.parametrize(("shift_m", "sigma_m", "delta_mm"), [
    (0.004, 0.0, 4.0),
    (0.026, 0.001, None),
    (0.046875, 0.015625, 46.875),
    (float("nan"), 0.001, None),
])
def test_serve_uses_bounded_refinement_before_approach(mode, shift_m, sigma_m, delta_mm):
    coarse = target()
    candidate = [coarse[0] + shift_m, *coarse[1:]]
    device = JointDevice(stop_after=2)
    backend = NativeBackend(device)
    calls = []

    def refine_target(xyz, axis, tol_m):
        calls.append((xyz.tolist(), axis.tolist(), tol_m, len(device.actions)))
        return candidate

    backend._primitives.refine_target = refine_target
    kwargs = {"axis": (0, 3, 0), "tol_m": 0.002, "sigma_m": sigma_m, "max_steps": 40}
    result = RoboDojoRobot(backend).serve(mode, coarse, **kwargs)

    assert calls == [(coarse, [0.0, 1.0, 0.0], 0.002, 0)]
    assert result.pop("target_refined") is (delta_mm is not None)
    assert result.pop("refinement_delta_mm") == pytest.approx(delta_mm or 0.0)
    assert result.pop("refined_target_xyz") == (candidate if delta_mm is not None else None)
    expected_device = JointDevice(stop_after=2)
    expected_point = candidate if delta_mm is not None else coarse
    expected = RoboDojoRobot(
        NativeBackend(expected_device, enable_refinement=False)
    ).serve(mode, expected_point, **kwargs)
    assert result == expected
    assert device.actions and device.actions == expected_device.actions


def test_serve_place_holds_the_grasp_if_it_cannot_reach_depth():
    device = JointDevice(blocked=True)
    robot = RoboDojoRobot(NativeBackend(device))
    result = robot.serve("place", target(), axis=(0, 1, 0), max_steps=16)
    assert device.actions
    assert result["ok"] is False
    assert all(action["right_ee_joint_state"] == [0.35] for action in device.actions)


class MissingEvidenceGuard:
    enforce = True

    def check_release(self, stage, arm, xyz):
        assert stage in {"preflight", "pre_release"}
        assert arm == "right"
        assert len(xyz) == 3
        return {
            "status": "needs_evidence", "clear_with": "observe support", "evidence_gap": True,
        }


def guard_evidence(decisions, *, released):
    return {**decisions[-1], "released": released, "guard_decisions": list(decisions)}


def test_joint_opening_and_place_both_require_pinned_release_evidence():
    device = JointDevice()
    backend = NativeBackend(device)
    backend.pin_placement_guard(MissingEvidenceGuard(), guard_evidence)
    robot = RoboDojoRobot(backend)
    with pytest.raises(ReleaseRefused) as refusal:
        robot.set_gripper("right", robot.OPEN)
    assert refusal.value.evidence["released"] is False
    result = robot.serve("place", target(), axis=(0, 1, 0))
    assert result["reason"] == "release_guard"
    assert result["released"] is False
    assert device.actions == []


def test_serve_passes_none_defaults_to_auto_params_and_forwards_verdict_schema(
    monkeypatch, tmp_path,
):
    import json

    monkeypatch.setenv("LONGMECH_RESULT_DIR", str(tmp_path))
    device = JointDevice(stop_after=2)
    robot = RoboDojoRobot(NativeBackend(device, enable_refinement=False))
    result = robot.serve(
        "insert", target(), axis=(0, 1, 0), sigma_m=0.015, verdict_schema="insert-tight",
    )
    assert result["verdict_schema"] == "insert-tight"
    assert result["target_depth_mm"] == pytest.approx(20.0)
    record = json.loads((tmp_path / "serve.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert record["params"]["tol_m"] == pytest.approx(0.003)
    assert record["param_sources"] == {"depth": "auto", "tol": "auto", "steps": "auto"}


def test_real_insert_to_open_standoff_budget_empty_prenarrow_and_hanging(monkeypatch):
    from longmech.mechanisms.contact import geometry as cgeo
    from longmech.protocol.robodojo import tools as rd_tools
    from longmech.runtime.guards import HostGuardPolicy, PlacementGuard, guard_evidence

    pose0 = np.eye(4)
    pose0[:3, :3] = kin.orientation(0.0, 45.0, 0.0)
    pose0[:3, 3] = [0.28, -0.15, 0.88]
    sol0 = kin.best_solution("right", pose0, [0.0] * 6)
    assert sol0.ok
    start_q = list(sol0.q)
    start_tcp = kin.tcp(kin.fk("right", start_q))
    hole_xyz = (start_tcp + [0.0, 0.03, 0.0]).tolist()  # +y is 30 mm ahead (at standoff!)

    class InsertContactDevice(JointDevice):
        def __init__(self, stop_after=200):
            super().__init__(stop_after=stop_after)
            self.state["right_arm_joint_state"] = list(start_q)
            self.state["right_ee_joint_state"] = [1.0]
            self.contact_y = float(hole_xyz[1]) + 0.015
            self.held = False

        def get_obs(self):
            obs = super().get_obs()
            obs["vision"] = {"cam_head": {"color": np.zeros((4, 4, 3), dtype=np.uint8)}}
            return obs

        def step(self, action):
            self.actions.append(action)
            ee_cmd = float(action["right_ee_joint_state"][0])
            if ee_cmd <= 0.05:
                self.held = True
            elif ee_cmd >= 0.8:
                self.held = False
            cmd = list(action["right_arm_joint_state"])
            fk_cmd = kin.fk("right", cmd)
            tcp_cmd = kin.tcp(fk_cmd)
            self.state = dict(action)
            if self.held and ee_cmd < 0.25:
                self.state["right_ee_joint_state"] = [0.25]
            if float(tcp_cmd[1]) > self.contact_y:
                # Apply pure axial compliance lag (~0.8 mm) along -y to trigger seated contact.
                lag_pose = np.eye(4)
                lag_pose[:3, :3] = fk_cmd[:3, :3]
                lag_pose[:3, 3] = tcp_cmd - np.array([0.0, 0.0008, 0.0])
                sol_lag = kin.solve("right", lag_pose, cmd)
                if sol_lag.ok:
                    self.state["right_arm_joint_state"] = list(sol_lag.q)
            return self.get_obs(), 0.0, len(self.actions) >= self.stop_after, {}

    device = InsertContactDevice()
    backend = NativeBackend(device, enable_refinement=False)
    guard = PlacementGuard(
        HostGuardPolicy(release_guard=True), observe=backend.observe_release, enforce=True,
    )
    backend.pin_placement_guard(guard, guard_evidence)
    robot = RoboDojoRobot(backend)

    # Start from full open (1.0), test empty pre-narrowing to 0.4, then back to 1.0 -> allowed.
    res_narrow = robot.set_gripper("right", robot.OPEN, opening=0.4)
    assert res_narrow.opening == pytest.approx(0.4, abs=0.01)
    assert "right" in backend._env._empty_grip and "right" not in backend._env._closing_grip
    res_reopen = robot.set_gripper("right", robot.OPEN)
    assert res_reopen.opening == pytest.approx(1.0, abs=0.01)

    # Close gripper on held key, then run REAL serve("insert") at standoff omitting max_steps.
    res_close = robot.set_gripper("right", robot.CLOSE)
    assert res_close.opening == pytest.approx(0.25, abs=0.01)
    assert "right" in backend._env._closing_grip

    ins = robot.serve(
        "insert", hole_xyz, axis=(0, 1, 0), depth_m=0.02, sigma_m=0.005,
        search="none", verify="none",
    )
    assert ins["steps_used"] > 1 and ins["reason"] != "budget"
    assert ins["seated"] is True
    assert any(ev.get("phase") in {"touch", "seat"} for ev in ins["contact"])
    assert backend._last_insert["right"]["contact_engaged"] is True
    assert ins["verdict"]["status"] == "true"

    # Real open after insert sees live seated_insertion evidence and succeeds without deadlock.
    opened = robot.set_gripper("right", robot.OPEN)
    assert opened.opening == pytest.approx(1.0, abs=0.01)
    assert backend.last_release_decision("right")["support_geometry"] == "seated_insertion"
    assert backend.last_release_decision("right")["status"] == "pass"

    # Verify hanging mode with 7 cm body TCP offset: overlapping envelope passes, mid-air fails.
    robot.set_gripper("right", robot.CLOSE)
    tcp_now = rd_tools._tcp("right", rd_tools._joints(backend._env.get_obs()["state"], "right"))
    robot.prepare_release("right", "ring part", "support rod", mode="hanging")
    fake_prompts = {
        "ring part": {
            "found": True, "views": 2,
            "center_xyz": [float(tcp_now[0]) + 0.03, float(tcp_now[1]), float(tcp_now[2])],
            "length_m": 0.08, "width_m": 0.08, "long_axis_deg": 0.0,
            "top_z": float(tcp_now[2]) + 0.03,
        },
        "support rod": {
            "found": True, "views": 2,
            "center_xyz": [float(tcp_now[0]) + 0.07, float(tcp_now[1]), float(tcp_now[2])],
            "length_m": 0.04, "width_m": 0.04, "long_axis_deg": 0.0,
            "top_z": float(tcp_now[2]) + 0.03,
        },
    }
    monkeypatch.setattr(rd_tools, "locate", lambda _p, prompt, **_kw: fake_prompts[prompt])
    # Without contact evidence, hanging must remain provisional (never fabricated from envelope).
    prov_hang = guard.check_release("pre_release", "right", tcp_now)
    assert prov_hang["support_geometry"] == "hanging"
    assert prov_hang["status"] == "provisional"

    # Once contact is engaged, hanging passes both with visible part and with occluded views=1.
    backend._last_contact["right"] = {"tcp": list(tcp_now), "engaged": True}
    passed_hang = guard.check_release("pre_release", "right", tcp_now)
    assert passed_hang["support_geometry"] == "hanging"
    assert passed_hang["status"] == "pass"

    fake_prompts["ring part"]["views"] = 1
    occluded_hang = guard.check_release("pre_release", "right", tcp_now)
    assert occluded_hang["support_geometry"] == "hanging"
    assert occluded_hang["status"] == "pass"

    # 18 cm mid-air near a 20 cm stand with no contact (c_fresh=False) must be refused, not pass.
    backend._last_contact.pop("right", None)
    fake_prompts["ring part"]["views"] = 2
    fake_prompts["support rod"] = {
        "found": True, "views": 2,
        "center_xyz": [float(tcp_now[0]) + 0.18, float(tcp_now[1]), float(tcp_now[2])],
        "length_m": 0.20, "width_m": 0.20, "long_axis_deg": 0.0,
        "top_z": float(tcp_now[2]) + 0.03,
    }
    refused_hang = guard.check_release("pre_release", "right", tcp_now)
    assert refused_hang["support_geometry"] == "hanging"
    assert refused_hang["status"] == "refused"
    _ = cgeo.MAX_SERVO_TRAVEL_M


def test_multistep_empty_prenarrowing_and_wide_object_stop():
    from longmech.runtime.guards import HostGuardPolicy, PlacementGuard, guard_evidence

    class GradualGripDevice(JointDevice):
        def __init__(self, *, object_opening=None):
            super().__init__(stop_after=100)
            self.state["right_ee_joint_state"] = [1.0]
            self.object_opening = object_opening

        def step(self, action):
            self.actions.append(action)
            target = float(action["right_ee_joint_state"][0])
            now = float(self.state["right_ee_joint_state"][0])
            step = 0.15
            if abs(target - now) <= step:
                nxt = target
            else:
                nxt = now + step if target > now else now - step
            if self.object_opening is not None and target < now:
                nxt = max(self.object_opening, nxt)
            self.state = dict(action)
            self.state["right_ee_joint_state"] = [nxt]
            return self.get_obs(), 0.0, len(self.actions) >= self.stop_after, {}

    dev = GradualGripDevice()
    backend = NativeBackend(dev, enable_refinement=False)
    guard = PlacementGuard(
        HostGuardPolicy(release_guard=True), observe=backend.observe_release, enforce=True,
    )
    backend.pin_placement_guard(guard, guard_evidence)
    robot = RoboDojoRobot(backend)

    # Multi-step 25 Hz closing to 0.4 keeps empty state and reopens without ReleaseRefused.
    narrowed = robot.set_gripper("right", robot.OPEN, opening=0.4)
    assert narrowed.opening == pytest.approx(0.4, abs=0.01)
    assert "right" in backend._env._empty_grip and "right" not in backend._env._closing_grip
    reopened = robot.set_gripper("right", robot.OPEN)
    assert reopened.opening == pytest.approx(1.0, abs=0.01)

    # Stopping above partial target (wide object at 0.65) transitions out of _empty_grip.
    blocked_dev = GradualGripDevice(object_opening=0.65)
    blocked_backend = NativeBackend(blocked_dev, enable_refinement=False)
    blocked_robot = RoboDojoRobot(blocked_backend)
    blocked_res = blocked_robot.set_gripper("right", blocked_robot.OPEN, opening=0.4)
    assert blocked_res.opening == pytest.approx(0.65, abs=0.01)
    assert "right" in blocked_backend._env._closing_grip
    assert "right" not in blocked_backend._env._empty_grip


@pytest.mark.parametrize("geom", ["container", "hanging", "seated_insertion"])
def test_place_single_pre_release_check_and_nonplanar_verdicts(monkeypatch, geom):
    from longmech.protocol.robodojo import tools as rd_tools
    from longmech.runtime.guards import (
        GuardObservation,
        HostGuardPolicy,
        PlacementGuard,
        guard_evidence,
    )

    pose0 = np.eye(4)
    pose0[:3, :3] = kin.orientation(0.0, 45.0, 0.0)
    pose0[:3, 3] = [0.28, -0.15, 0.88]
    start_q = list(kin.best_solution("right", pose0, [0.0] * 6).q)
    start_tcp = kin.tcp(kin.fk("right", start_q))
    dest_xyz = (start_tcp + [0.0, 0.02, 0.0]).tolist()

    class PlaceDevice(JointDevice):
        def __init__(self):
            super().__init__(stop_after=150)
            self.state["right_arm_joint_state"] = list(start_q)
            self.state["right_ee_joint_state"] = [0.25]

        def step(self, action):
            self.actions.append(action)
            self.state = dict(action)
            return self.get_obs(), 0.0, len(self.actions) >= self.stop_after, {}

    dev = PlaceDevice()
    backend = NativeBackend(dev, enable_refinement=False)
    pre_stages = []
    fake_loc = {
        "found": True, "views": 2,
        "center_xyz": [float(dest_xyz[0]), float(dest_xyz[1]), float(dest_xyz[2])],
        "length_m": 0.12, "width_m": 0.12, "long_axis_deg": 0.0,
        "top_z": float(dest_xyz[2]) + 0.03,
    }

    def observe(stage, arm, xyz):
        pre_stages.append(stage)
        return GuardObservation(
            rotation=kin.fk("right", rd_tools._joints(dev.state, arm))[:3, :3],
            opening=rd_tools._opening(dev.state, arm),
            release_xyz=dest_xyz,
            support_geometry=geom,
            object_payload=fake_loc,
            receptacle_payload=fake_loc,
            object_prompt="part",
            receptacle_prompt="support",
            cavity_rim_z=float(dest_xyz[2]) + 0.04,
            cavity_depth_m=0.06,
            support_anchor_xyz=dest_xyz,
            engagement_distance_m=0.005,
            insertion_depth_m=0.02,
            target_depth_m=0.02,
            contact_engaged=True,
        )

    guard = PlacementGuard(HostGuardPolicy(release_guard=True), observe=observe, enforce=True)
    backend.pin_placement_guard(guard, guard_evidence)
    robot = RoboDojoRobot(backend)
    monkeypatch.setattr(rd_tools, "locate", lambda _p, _prompt, **_kw: fake_loc)
    res = robot.serve(
        "place", dest_xyz, axis=(0, 1, 0), depth_m=0.02, max_steps=60,
    )
    assert res["placed"] is True
    assert pre_stages.count("pre_release") == 1
    assert res["verdict_schema"] == {
        "container": "place-container",
        "hanging": "place-hanging",
        "seated_insertion": "place-seated",
    }[geom]
    assert res["verdict"]["status"] == "true"


def test_serve_records_episode_id_on_robodojo_backend(monkeypatch, tmp_path):
    import json

    monkeypatch.setenv("LONGMECH_RESULT_DIR", str(tmp_path))
    device = JointDevice(stop_after=2)
    backend = NativeBackend(device, enable_refinement=False, episode_id="ep-uuid-0001")
    robot = RoboDojoRobot(backend)
    robot.serve("press", target(), axis=(0, 1, 0), depth_m=0.01, max_steps=10)
    record = json.loads((tmp_path / "serve.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert record["episode_id"] == "ep-uuid-0001"


def test_native_move_pose_clears_height_cache_on_unblocked_motion_and_refinement_summary():
    device = JointDevice(stop_after=10)
    backend = NativeBackend(device, enable_refinement=False, episode_id="ep-ref-0002")
    backend._primitives._measured_heights[("block", 0.75)] = 0.78
    res = backend.execute_tool(
        "move_pose",
        {
            "arm": "right",
            "xyz": target(),
        },
    )
    assert not res["payload"].get("blocked")
    assert res["payload"]["steps_used"] > 0
    assert backend._primitives._measured_heights == {}

    backend._record_serve_evidence(
        "right",
        {"mode": "insert"},
        {
            "mode": "insert",
            "ok": True,
            "target_refined": True,
            "refinement_delta_mm": 4.25,
            "refinement_telemetry": {"status": "refined"},
        },
    )
    backend._record_serve_evidence(
        "right",
        {"mode": "press"},
        {
            "mode": "press",
            "ok": True,
            "target_refined": False,
            "refinement_delta_mm": 0.0,
            "refinement_telemetry": {"status": "fallback_low_zncc"},
        },
    )
    assert backend.refinement_summary() == {
        "insert_press_calls": 2,
        "invoked_calls": 2,
        "accepted_calls": 1,
        "accepted_deltas_mm": [4.25],
    }


def test_route_a_support_witness_flat_pad_container_and_wrist_rotation(monkeypatch):
    from types import SimpleNamespace

    from longmech.protocol.robodojo import sight
    from longmech.protocol.robodojo import tools as rd_tools
    from longmech.runtime.guards import HostGuardPolicy, PlacementGuard, guard_evidence

    head_view = sight.head_view()
    rows, cols = np.mgrid[0:480, 0:640]

    def _pad_mask(cx, cy, z_plane, half=0.05):
        xy, ok = head_view.on_plane(rows, cols, float(z_plane))
        return ok & (np.abs(xy[..., 0] - cx) <= half) & (np.abs(xy[..., 1] - cy) <= half)

    class FakeSam3:
        def segment(self, _img, *, text_prompt=None, point=None, min_score=0.2):
            m = _pad_mask(0.0, -0.12, kin.TABLE_Z, half=0.05)
            return SimpleNamespace(found=True, score=0.92, box=[0, 0, 10, 10], mask=m)

    def _ik(xyz, *, pitch=90.0, roll=0.0, yaw=0.0):
        return list(kin.best_solution("right", np.vstack([
            np.hstack([kin.orientation(pitch, roll, yaw), [[xyz[0]], [xyz[1]], [xyz[2]]]]),
            [[0.0, 0.0, 0.0, 1.0]],
        ]), [0.0] * 6).q)

    class RouteADevice:
        def __init__(self):
            self.actions = []
            self.occluded = False
            self.state = {
                "left_arm_joint_state": [0.0] * 6,
                "left_ee_joint_state": [1.0],
                "right_arm_joint_state": [0.0] * 6,
                "right_ee_joint_state": [1.0],
            }

        def get_obs(self):
            return {
                "extra_info": {"detailed_instruction": "Test workspace."},
                "state": self.state,
                "vision": {"cam_head": {"color": np.zeros((480, 640, 3), dtype=np.uint8)}},
                "additional_info": {"longmech": {"step": len(self.actions)}},
            }

        def step(self, action):
            self.actions.append(action)
            ee = float(action["right_ee_joint_state"][0])
            self.state = dict(action)
            if ee <= 0.05:
                self.state["right_ee_joint_state"] = [0.30]
            return self.get_obs(), 0.0, False, {}

    dev = RouteADevice()
    backend = NativeBackend(dev, segmenter=FakeSam3(), enable_refinement=False)
    guard = PlacementGuard(
        HostGuardPolicy(release_guard=True), observe=backend.observe_release, enforce=True,
    )
    backend.pin_placement_guard(guard, guard_evidence)
    robot = RoboDojoRobot(backend, enable_servo_tools=True)

    prompts = {
        "wooden pad": {
            "found": True, "views": 2, "score": 0.9, "robot_px_fraction": 0.0,
            "center_xyz": [0.28, -0.15, kin.TABLE_Z], "top_z": kin.TABLE_Z, "bottom_z": kin.TABLE_Z,
            "length_m": 0.12, "width_m": 0.12, "long_axis_deg": 0.0,
        },
        "flat orange pad": {
            "found": True, "views": 1, "score": 0.9, "robot_px_fraction": 0.0,
            "geometry_error": "too little of it above the table (flat, far or hidden)",
        },
        "white plastic basket": {
            "found": True, "views": 2, "score": 0.9, "robot_px_fraction": 0.0,
            "center_xyz": [0.28, -0.15, kin.TABLE_Z + 0.07],
            "top_z": kin.TABLE_Z + 0.14, "bottom_z": kin.TABLE_Z,
            "length_m": 0.18, "width_m": 0.18, "long_axis_deg": 0.0,
        },
        "tall inverted cup": {
            "found": True, "views": 2, "score": 0.9, "robot_px_fraction": 0.0,
            "center_xyz": [0.20, -0.20, kin.TABLE_Z + 0.045],
            "top_z": kin.TABLE_Z + 0.09, "bottom_z": kin.TABLE_Z,
            "length_m": 0.07, "width_m": 0.07, "long_axis_deg": 0.0,
        },
    }

    def fake_locate(_p, text_prompt=None, **_kw):
        if dev.occluded:
            return {"found": False, "views": 1}
        return prompts.get(text_prompt, {"found": False, "views": 0})

    monkeypatch.setattr(rd_tools, "locate", fake_locate)
    monkeypatch.setattr(
        rd_tools,
        "measure",
        lambda _p, text_prompt=None, **_kw: {
            "text_prompt": text_prompt,
            "cameras": ["cam_head", "cam_right_wrist"],
            "confidence": {"level": "S"},
            "needs_view": False,
            "fused_center_xyz": [0.28, -0.15, kin.TABLE_Z + 0.22],
        },
    )

    def _set_tcp(xyz):
        dev.state["right_arm_joint_state"] = _ik(xyz)
        backend._env._replace(dev.get_obs())

    # 1. Named planar witness persists across occlusion, while flat <4mm pad resolves on TABLE_Z.
    assert robot.locate("wooden pad").found
    assert robot.locate("flat orange pad").found
    assert robot.locate("white plastic basket").found
    _set_tcp((0.20, -0.20, kin.TABLE_Z + 0.015))
    robot.set_gripper("right", robot.CLOSE)
    _set_tcp((0.28, -0.15, kin.TABLE_Z + 0.015))
    dev.occluded = True
    robot.prepare_release("right", "tile", "wooden pad", mode="planar")
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.0, abs=0.01)
    assert backend.last_release_decision("right")["status"] == "pass"

    _set_tcp((0.0, -0.12, kin.TABLE_Z + 0.015))
    robot.set_gripper("right", robot.CLOSE)
    robot.prepare_release("right", "tile", "flat orange pad", mode="planar")
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.0, abs=0.01)
    assert backend.last_release_decision("right")["status"] == "pass"

    # Mid-air release over flat orange pad must still be refused.
    _set_tcp((0.0, -0.12, kin.TABLE_Z + 0.015))
    robot.set_gripper("right", robot.CLOSE)
    robot.prepare_release("right", "tile", "flat orange pad", mode="planar")
    _set_tcp((0.0, -0.12, kin.TABLE_Z + 0.18))
    with pytest.raises(ReleaseRefused):
        robot.set_gripper("right", robot.OPEN)

    # 2. Container witness + bottom_z fallback works when wording shifts and floor is occluded.
    _set_tcp((0.28, -0.15, kin.TABLE_Z + 0.12))
    robot.prepare_release(
        "right", "toy", "white plastic bin", "inside bottom of bin", mode="container",
    )
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.0, abs=0.01)
    assert backend.last_release_decision("right")["status"] == "pass"

    _set_tcp((0.20, -0.20, kin.TABLE_Z + 0.015))
    robot.set_gripper("right", robot.CLOSE)
    robot.prepare_release(
        "right", "toy", "white plastic bin", "inside bottom of bin", mode="container",
    )
    _set_tcp((0.05, -0.15, kin.TABLE_Z + 0.12))
    with pytest.raises(ReleaseRefused):
        robot.set_gripper("right", robot.OPEN)
    _set_tcp((0.28, -0.15, kin.TABLE_Z + 0.29))
    with pytest.raises(ReleaseRefused):
        robot.set_gripper("right", robot.OPEN)

    # 3. Descriptive tabletop prompt + move_pose(..., gripper=1) clearance + wrist rotation.
    dev.occluded = False
    _set_tcp((0.20, -0.20, kin.TABLE_Z + 0.015))
    assert robot.locate("tall inverted cup").found
    dev.occluded = True
    backend.execute_tool("move_pose", {
        "arm": "right", "xyz": [0.20, -0.20, kin.TABLE_Z + 0.075], "gripper": 1,
    })
    assert backend._grasp_clearance["right"] > 0.04
    robot.prepare_release("right", "tall cup", "brown wooden tabletop", mode="planar")
    backend.execute_tool("move_pose", {
        "arm": "right", "xyz": [0.32, -0.15, kin.TABLE_Z + 0.075],
    })
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.0, abs=0.01)
    assert backend.last_release_decision("right")["status"] == "pass"

    # In-place wrist rotation preserves seated_insertion + hanging measure() anchor fallback.
    robot.set_gripper("right", robot.CLOSE)
    _set_tcp((0.28, -0.15, kin.TABLE_Z + 0.10))
    tcp_ins = rd_tools._tcp("right", dev.state["right_arm_joint_state"])
    backend._last_insert["right"] = {
        "tcp_xyz": list(tcp_ins), "target_xyz": list(tcp_ins),
        "insertion_depth_m": 0.01, "target_depth_m": 0.01,
        "contact_engaged": True, "lateral_error_m": 0.001, "axis_error_deg": 0.5,
    }
    backend.execute_tool("move_pose", {
        "arm": "right", "xyz": list(tcp_ins), "yaw": 30.0,
    })
    assert "right" in backend._last_insert
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.0, abs=0.01)

    robot.measure("wooden peg")
    assert "wooden peg" in backend._support_witnesses
    assert backend._support_witnesses["wooden peg"]["anchor_only"] is True
    robot.set_gripper("right", robot.CLOSE)
    _set_tcp((0.28, -0.15, kin.TABLE_Z + 0.22))
    tcp_hang = rd_tools._tcp("right", dev.state["right_arm_joint_state"])
    backend._last_contact["right"] = {"tcp": list(tcp_hang), "engaged": True}
    robot.prepare_release("right", "mug", "wooden peg", mode="hanging")
    assert robot.set_gripper("right", robot.OPEN).opening == pytest.approx(1.0, abs=0.01)
    assert backend.last_release_decision("right")["status"] == "pass"

    assert NativeBackend._is_tabletop_prompt("table")
    assert NativeBackend._is_tabletop_prompt("brown wooden tabletop")
    assert NativeBackend._is_tabletop_prompt("bare work surface")
    assert not NativeBackend._is_tabletop_prompt("object on wooden table")
    assert not NativeBackend._is_tabletop_prompt("wooden pad on tabletop")
    assert not NativeBackend._is_tabletop_prompt("support fixture table")


def test_serve_uses_contract_budget_without_reading_episode_step_limit(monkeypatch, tmp_path):
    import json

    monkeypatch.setenv("LONGMECH_RESULT_DIR", str(tmp_path))

    class LimitedStatusDevice(JointDevice):
        def __init__(self, step: int, horizon: int) -> None:
            super().__init__(stop_after=horizon, blocked=False)
            self.step_count = step
            self.horizon = horizon

        def get_obs(self):
            obs = super().get_obs()
            obs["additional_info"] = {
                "longmech": {"step": self.step_count, "step_limit": self.horizon}
            }
            return obs

        def step(self, action):
            obs, reward, done, info = super().step(action)
            self.step_count += 1
            obs["additional_info"] = {
                "longmech": {"step": self.step_count, "step_limit": self.horizon}
            }
            return obs, reward, done, info

    dev = LimitedStatusDevice(step=370, horizon=400)
    robot = RoboDojoRobot(NativeBackend(dev, enable_refinement=False))
    res = robot.serve(
        "insert",
        target(),
        axis=(0, 1, 0),
        depth_m=0.04,
        tol_m=0.002,
        sigma_m=0.004,
        arm="right",
        search="spiral",
        verify="pull",
        max_steps=16,
    )
    logged = json.loads((tmp_path / "serve.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert logged["params"]["max_steps"] == 16
    assert 3 <= res["steps_used"] <= 16


def test_serve_logs_axial_shadow_to_jsonl_without_exposing_to_policy(monkeypatch, tmp_path):
    import json

    from longmech.mechanisms.contact.backend import RefinementResult

    monkeypatch.setenv("LONGMECH_RESULT_DIR", str(tmp_path))
    backend = NativeBackend(JointDevice(stop_after=10, blocked=False), enable_refinement=False)
    backend._primitives.refine_target = lambda target_xyz, axis, tol_m: RefinementResult(
        xyz=None,
        status="fallback_insufficient_views",
        axial_shadow={"candidate_xyz": [0.1, 0.2, 0.8], "confidence": 0.91},
    )
    res = RoboDojoRobot(backend).serve(
        "insert",
        target(),
        axis=(0, 1, 0),
        depth_m=0.04,
        tol_m=0.002,
        sigma_m=0.004,
        arm="right",
        search="spiral",
        verify="pull",
        max_steps=8,
    )
    assert "axial_shadow" not in (res.get("refinement_telemetry") or {})
    assert "axial_shadow" not in repr(res)
    logged = json.loads((tmp_path / "serve.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert logged["result"]["refinement_telemetry"]["axial_shadow"] == {
        "candidate_xyz": [0.1, 0.2, 0.8],
        "confidence": 0.91,
    }


def test_preview_move_is_zero_step_and_path_joint_saves_actions():
    from longmech.agent.prompt import build_prompt
    from longmech.protocol.robodojo.robot import MovePreview

    # Two independent devices starting at the same pose to compare line vs joint cost.
    dev_line = JointDevice(stop_after=100, blocked=False)
    dev_joint = JointDevice(stop_after=100, blocked=False)
    be_line = NativeBackend(dev_line, enable_refinement=False)
    be_joint = NativeBackend(dev_joint, enable_refinement=False)
    robot_line = RoboDojoRobot(be_line)
    robot_joint = RoboDojoRobot(be_joint)

    # Pick a high-altitude far target well above the table where both line & joint succeed.
    goal = (0.12, -0.08, 0.98)
    be_line._primitives._measured_heights[("block", 0.75)] = 0.78

    prev_line = robot_line.preview_move(
        goal, arm="right", pitch=45.0, yaw=20.0, roll=0.0, path="line"
    )
    prev_joint = robot_line.preview_move(
        goal, arm="right", pitch=45.0, yaw=20.0, roll=0.0, path="joint"
    )
    assert isinstance(prev_line, MovePreview)
    assert isinstance(prev_joint, MovePreview)
    assert prev_line.reachable is True and prev_line.path == "line"
    assert prev_joint.reachable is True and prev_joint.path == "joint"
    assert prev_joint.steps_est > 0 and prev_line.steps_est > prev_joint.steps_est
    assert prev_joint.target_angles == {"pitch": 45.0, "yaw": 20.0, "roll": 0.0}
    assert prev_joint.ik_error is None
    # Strictly zero env steps and read-only (height cache preserved).
    assert be_line.env_steps() == 0
    assert be_line._primitives._measured_heights == {("block", 0.75): 0.78}

    # Unreachable pose returns reachable=False, steps_est=0, ik_error populated, still 0 steps.
    bad = robot_line.preview_move((0.30, 1.50, 1.80), arm="right", pitch=90.0)
    assert bad.reachable is False
    assert bad.steps_est == 0
    assert bad.path is None
    assert bad.ik_error is not None and "out of reach" in bad.ik_error
    assert be_line.env_steps() == 0

    # Execute actual moves and verify Move.path is populated and path="joint" uses fewer steps.
    mv_line = robot_line.move_to(goal, arm="right", pitch=45.0, yaw=20.0, roll=0.0, path="line")
    mv_joint = robot_joint.move_to(goal, arm="right", pitch=45.0, yaw=20.0, roll=0.0, path="joint")
    assert mv_line.reached is True and mv_line.path == "line"
    assert mv_joint.reached is True and mv_joint.path == "joint"
    assert mv_joint.steps_used < mv_line.steps_used

    # Verify prompt exposes preview_move and path="joint" guidance without leaking step_limit.
    prompt = build_prompt(be_line.observation().spec, robot_line, robot_line.POLICY_MEMBERS)
    assert "robo.preview_move" in prompt
    assert 'path="joint"' in prompt
    assert "step_limit" not in prompt
