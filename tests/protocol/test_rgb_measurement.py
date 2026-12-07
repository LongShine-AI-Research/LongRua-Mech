"""Calibrated RGB measurements without a simulator or a segmentation model."""

from types import SimpleNamespace

import numpy as np

from longmech.protocol.robodojo import sight
from longmech.protocol.robodojo.native import NativeBackend
from longmech.protocol.robodojo.robot import RoboDojoRobot

CENTER = np.array([0.102, -0.186, 0.819])


def surface_mask(view, center, size):
    rows, cols = np.indices(view.shape)
    rays = view.rays(rows, cols)
    points = view.pos + rays * ((center[2] - view.pos[2]) / rays[..., 2])[..., None]
    return (np.abs(points[..., :2] - center[:2]) <= np.asarray(size) / 2).all(axis=-1)


class RGBFixture:
    def __init__(self, *, skewed=False):
        self.state = {
            f"{arm}_{channel}_joint_state": values
            for arm in ("left", "right")
            for channel, values in (("arm", [0.0] * 6), ("ee", [1.0]))
        }
        self.vision = {}
        self.masks = {}
        head_pixel_size = (0.020, 0.007) if not skewed else (0.05, 0.04)
        self.add_view("cam_head", sight.head_view(), CENTER, head_pixel_size)
        camera_pose = np.eye(4)
        camera_pose[:3, 3] = CENTER + [0.0, 0.0, 0.16]
        wrist_ee = camera_pose @ np.linalg.inv(sight.WRIST_MOUNT)
        # Quaternion of the inverse wrist mount, [w, x, y, z].
        q = [np.sqrt(3.0 / 8), -np.sqrt(1.0 / 8), np.sqrt(1.0 / 8), np.sqrt(3.0 / 8)]
        self.state["right_ee_pose"] = pose = [*wrist_ee[:3, 3], *q]
        center = CENTER + [0.12, 0.0, 0.0] if skewed else CENTER
        self.add_view("cam_right_wrist", sight.wrist_view(pose), center, head_pixel_size)

    def add_view(self, name, view, center, size):
        index = len(self.vision)
        self.vision[name] = {"color": np.full((*view.shape, 3), index, dtype=np.uint8)}
        self.masks[index] = surface_mask(view, center, size)

    def get_obs(self):
        return {"vision": self.vision, "state": self.state}

    def step(self, action):
        raise AssertionError("measuring an observation must not move the robot")

    def segment(self, color, text_prompt=None, point=None, min_score=0.0):
        if point is not None:
            return SimpleNamespace(found=False)
        return SimpleNamespace(
            found=True, mask=self.masks[int(color[0, 0, 0])], score=0.9, box=None,
        )


def test_small_feature_triangulates_to_sub_mm_with_unequal_camera_ranges():
    fixture = RGBFixture()
    robot = RoboDojoRobot(NativeBackend(fixture, fixture, small_feature_mm=15.0))
    result = robot.measure("visible feature")
    assert result["measurement_mode"] == "triangulated"
    assert result["primary"]["source"] == "tri"
    assert result["primary"]["views"] == 2
    assert np.linalg.norm(np.asarray(result["primary"]["center_xyz"]) - CENTER) < 0.001
    assert 0 < result["primary"]["sigma_m"] < 0.010
    assert result["confidence"]["level"] == "S"


def test_inconsistent_mask_centroids_remain_diagnostics():
    fixture = RGBFixture(skewed=True)
    robot = RoboDojoRobot(NativeBackend(fixture, fixture))
    result = robot.measure("visible region", cameras=["cam_head", "cam_right_wrist"])
    tri = result["triangulation"]
    assert tri["valid"] is False
    assert tri["residual_m"] > 0.02
    assert "correspondence" in tri["quality"]["reason"]
    assert result["primary"]["source"] == "vh"
    assert result["confidence"]["reason"] == "only vh is valid"
    assert result["fused_center_xyz"] == result["primary"]["center_xyz"]
