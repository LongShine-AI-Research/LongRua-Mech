import numpy as np
import pytest

from longmech.protocol.robodojo.native import NativeBackend
from longmech.protocol.robodojo.robot import RoboDojoRobot


class Station:
    def __init__(self):
        self.count = 0

    def get_obs(self):
        pose = np.eye(4)
        pose[0, 3] = self.count
        pose[2, 3] = 1.2
        return {
            "extra_info": {"detailed_instruction": "Observe the work surface."},
            "state": {
                key: values
                for arm in ("left", "right")
                for key, values in (
                    (f"{arm}_arm_joint_state", [0.0] * 6),
                    (f"{arm}_ee_joint_state", [1.0]),
                    (f"{arm}_ee_pose", [0, 0, 1, 1, 0, 0, 0]),
                )
            },
            "vision": {
                "cam_left_wrist": {
                    "color": np.zeros((8, 8, 3), dtype=np.uint8),
                    "extrinsics_matrix": pose,
                }
            },
            "additional_info": {"longmech": {"step": self.count, "pictures_behind": 1}},
        }

    def step(self, action):
        self.count += 1
        return self.get_obs(), 0.0, False, {"hidden": 123}


def test_consecutive_delayed_frames_keep_the_matching_extrinsics():
    robot = RoboDojoRobot(NativeBackend(Station()))
    robot.set_gripper("left", robot.OPEN)
    robot.set_gripper("left", robot.OPEN)
    assert robot.camera_meta("cam_left_wrist")["extrinsics_matrix"][0][3] == 3.0
    assert robot.camera_meta("cam_left_wrist", step=1)["extrinsics_matrix"][0][3] == 1.0


def test_servo_exposure_is_an_episode_local_host_option():
    baseline = RoboDojoRobot(NativeBackend(Station()))
    extended = RoboDojoRobot(NativeBackend(Station()), enable_servo_tools=True)
    assert set(extended.POLICY_MEMBERS) - set(baseline.POLICY_MEMBERS) == {
        "measure", "look_from", "verify", "serve",
    }
    assert baseline.POLICY_MEMBERS == RoboDojoRobot.POLICY_MEMBERS
    assert "custody_summary" not in extended.POLICY_MEMBERS
    assert all(hasattr(extended, name) for name in extended.POLICY_MEMBERS)
    assert baseline.image("cam_left_wrist").shape == (8, 8, 3)


def test_host_guard_stops_joint_action_before_device():
    station = Station()
    backend = NativeBackend(station)

    def denied(obs, action):
        assert obs.spec.detailed_instruction == "Observe the work surface."
        raise ValueError("held by host guard")

    backend.pin_action_guard(denied)
    robot = RoboDojoRobot(backend)
    with pytest.raises(ValueError, match="held by host guard"):
        robot.set_gripper("left", robot.CLOSE)
    assert station.count == 0
    with pytest.raises(RuntimeError, match="already pinned"):
        backend.pin_action_guard(lambda *_: None)


def test_robot_custody_tracks_motion_contact_missed_grasps_and_reserves(monkeypatch):
    class LimitedStation(Station):
        opening = 1.0

        def get_obs(self):
            obs = super().get_obs()
            obs["state"]["left_ee_joint_state"] = [self.opening]
            obs["additional_info"]["longmech"]["step_limit"] = 12
            return obs

        def step(self, action):
            self.opening = action["left_ee_joint_state"][0]
            return super().step(action)

    station = LimitedStation()
    backend = NativeBackend(station)
    robot = RoboDojoRobot(backend, enable_servo_tools=True)
    monkeypatch.setitem(backend._tools, "locate", lambda **_: {"found": True})
    monkeypatch.setitem(backend._tools, "measure", lambda **_: {"views": [{"found": True}]})
    robot.locate("part")
    robot.measure("part")

    monkeypatch.setitem(backend._tools, "move_pose", lambda **_: {"steps_used": 0, "contact": True})
    robot.move_to((0.0, 0.0, 0.9), arm="left")
    assert station.count == 0
    assert [(item["tool"], item["step_version"], item["stale_at_version"])
            for item in robot.custody_summary()["sightings"]] == [
        ("locate", 0, 1), ("measure", 0, 1),
    ]

    robot.locate("part")
    close = robot.set_gripper("left", robot.CLOSE)
    assert close.holding is False and close.steps_used == 2
    robot.measure("part")

    monkeypatch.setitem(backend._tools, "move_pose", lambda **_: {"steps_used": 0})
    robot.move_to((0.0, 0.0, 0.9), arm="left", gripper=robot.CLOSE)
    assert robot.custody_summary()["sightings"][-1]["stale"] is False

    def move(**_):
        joints = {key: value for key, value in station.get_obs()["state"].items()
                  if key.endswith("_joint_state")}
        for _ in range(3):
            backend._env.step(joints)
        return {"steps_used": 3}

    monkeypatch.setitem(backend._tools, "move_pose", move)
    robot.move_to((0.0, 0.0, 0.9), arm="left", gripper=robot.CLOSE)
    robot.locate("part")
    summary = robot.custody_summary()
    assert summary["step_version"] == 6  # Five actions and the initial zero-step contact.
    assert summary["missed_grasps"] == [{"arm": "left", "step_version": 3}]
    assert summary["unverified_carry_attempts"] == [
        {"arm": "left", "step_version": 3, "missed_grasp_version": 3, "steps_used": 0},
        {"arm": "left", "step_version": 6, "missed_grasp_version": 3, "steps_used": 3},
    ]
    assert [(item["step_version"], item["stale"], item["stale_at_version"])
            for item in summary["sightings"]] == [
        (0, True, 1), (0, True, 1), (1, True, 3), (3, True, 6), (6, False, None),
    ]
    budget = summary["step_budget"]
    assert (budget["env_steps"], budget["limit"], budget["remaining"]) == (5, 12, 7)
    carry = budget["phases"][-1]
    assert carry["phase"] == "carry" and carry["reserve_steps"] == 10
    assert (carry["remaining_before"], carry["below_reserve"]) == (10, False)
    assert (carry["remaining_after"], carry["below_reserve_after"]) == (7, True)
    summary["sightings"].clear()
    assert robot.custody_summary()["sightings"]
