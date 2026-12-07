"""Paired vision/contact trials in a pinhole rig with a compliant aperture sleeve."""

import itertools

import numpy as np
import pytest

from longmech.mechanisms.contact import ContactBackend, Residual, run_contract
from longmech.mechanisms.geometry import project, ray_plane

AXIS = np.array([0.0, 0.0, -1.0])
FOCAL_PX = 1400.0
INTRINSICS = ((FOCAL_PX, 0, 640), (0, FOCAL_PX, 480), (0, 0, 1))
CAMERAS = []
for origin in [(-0.02, -0.12, 1.19), (0.32, -0.12, 1.23), (0.14, 0.18, 1.26)]:
    extrinsic = np.eye(4)
    extrinsic[:3, 3] = origin
    CAMERAS.append((INTRINSICS, extrinsic))


def triangulate(pixels):
    """Minimize summed squared distances to the three bearing rays."""
    lhs = np.zeros((3, 3))
    rhs = np.zeros(3)
    for camera, (row, col) in zip(CAMERAS, pixels, strict=True):
        origin = camera[1][:3, 3]
        bearing = ray_plane(camera, row, col, origin[2] - 1.0) - origin
        bearing /= np.linalg.norm(bearing)
        transverse = np.eye(3) - np.outer(bearing, bearing)
        lhs += transverse
        rhs += transverse @ origin
    return np.linalg.solve(lhs, rhs)


class PinholeRig:
    def __init__(self, center, radius, box_offset, jitter_px, rng):
        rim = center + radius * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
        self.rim_pixels = []
        self.box_pixels = []
        for camera in CAMERAS:
            bearings = rng.uniform(0.0, 2.0 * np.pi, size=len(rim))
            noise = jitter_px * np.column_stack((np.cos(bearings), np.sin(bearings)))
            self.rim_pixels.append(np.asarray(project(camera, rim)) + noise)
            # The midpoint of a coarse detector box observes the enclosing part off center.
            box_pixels = project(camera, rim + box_offset)
            self.box_pixels.append((np.min(box_pixels, axis=0) + np.max(box_pixels, axis=0)) / 2)

    def feature_center(self, coarse):
        centroids = []
        for camera, pixels in zip(CAMERAS, self.rim_pixels, strict=True):
            (predicted,) = project(camera, [coarse])
            crop_px = FOCAL_PX * 0.025 / (camera[1][2, 3] - coarse[2])
            local = pixels[np.linalg.norm(pixels - predicted, axis=1) <= crop_px]
            if len(local) != 4:
                return None
            centroids.append(np.mean(local, axis=0))
        return triangulate(centroids)


class SleeveArm(ContactBackend):
    arm = "right"

    def __init__(self, center, radius):
        self.center, self.radius = center, radius
        self.pose = np.eye(4)
        self.pose[:3, 3] = center + (0, 0, 0.035)
        self.lag = np.zeros(3)
        self.actions = []

    def tcp_pose(self):
        return self.pose.copy()

    def residual(self):
        return Residual.from_vector(self.lag, AXIS)

    def solve_pose(self, pose):
        return pose

    def act(self, command, grip=None):
        self.actions.append(command.copy())
        wanted = command[:3, 3]
        radial = np.linalg.norm(wanted[:2] - self.center[:2])
        depth = self.center[2] - wanted[2]
        prior_z = self.pose[2, 3]
        self.pose = command.copy()
        # A 2 mm diameter pin fits inside the rim. The sleeve resists inward travel in its
        # first few mm, then clears into the bore. The space outside the collar is empty.
        if depth > 0 and self.radius - 0.001 < radial < self.radius + 0.002:
            self.pose[2, 3] = self.center[2]
        elif radial <= self.radius - 0.001 and 0.002 <= depth <= 0.008:
            self.pose[2, 3] += min(0.001, 0.45 * max(0.0, prior_z - wanted[2]))
        self.lag = wanted - self.pose[:3, 3]

    def opening(self):
        return 0.2

    def width_m(self):
        return 0.024

    def ended(self):
        return False


class VisionSleeveArm(SleeveArm):
    def __init__(self, center, radius, rig):
        super().__init__(center, radius)
        self.rig = rig
        self.refinement_calls = []

    def refine_target(self, target_xyz, axis, tol_m):
        self.refinement_calls.append((len(self.actions), target_xyz, axis, tol_m))
        return self.rig.feature_center(target_xyz)


@pytest.mark.parametrize("mode", ["insert", "press"])
def test_local_vision_recovers_seating_from_biased_boxes(mode):
    rng = np.random.default_rng(370)
    errors_mm = []
    samples = itertools.product((4.0, 7.0, 10.0), (8.0, 11.5, 15.0), (0.5, 1.0, 1.5))
    for diameter_mm, offset_mm, jitter_px in samples:
        center = np.array([0.14, 0.02, 0.775]) + rng.uniform(-0.008, 0.008, size=3)
        theta = rng.uniform(0.0, 2.0 * np.pi)
        box_offset = offset_mm / 1000 * np.array([np.cos(theta), np.sin(theta), 0.0])
        radius = diameter_mm / 2000
        rig = PinholeRig(center, radius, box_offset, jitter_px, rng)
        coarse = triangulate(rig.box_pixels)
        assert np.linalg.norm(center - coarse) * 1000 == pytest.approx(offset_mm)
        params = {
            "mode": mode, "target_xyz": coarse, "depth_m": 0.012, "tol_m": 0.001,
            "sigma_m": 0.001, "verify": "none", "max_steps": 60,
        }
        bare = run_contract(SleeveArm(center, radius), params, log=False)
        assert not bare["seated"] and not bare["ok"]
        assert bare["reason"] in {"no_contact", "not_seated"}
        assert "target_refined" not in bare

        arm = VisionSleeveArm(center, radius, rig)
        result = run_contract(arm, params, log=False)
        case = (diameter_mm, offset_mm, jitter_px, result)
        assert result.get("target_refined") is True, case
        assert result["seated"] and result["ok"] and not result["truncated"], case
        [(actions_before, measured, axis, tol)] = arm.refinement_calls
        assert actions_before == 0 and tol == 0.001
        np.testing.assert_array_equal(measured, coarse)
        np.testing.assert_array_equal(axis, AXIS)
        refined = np.asarray(result["refined_target_xyz"])
        np.testing.assert_allclose(arm.actions[0][:2, 3], refined[:2])
        delta_mm = np.linalg.norm(refined - coarse) * 1000
        assert result["refinement_delta_mm"] == pytest.approx(delta_mm)
        error_mm = float(np.linalg.norm(refined - center) * 1000)
        assert error_mm < 1.0, case
        errors_mm.append(error_mm)
    print(f"{mode}: {len(errors_mm)}/27 seated vs 0/27 coarse, "
          f"max 3D error {max(errors_mm):.3f} mm")
