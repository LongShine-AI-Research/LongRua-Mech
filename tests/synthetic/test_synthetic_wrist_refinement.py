"""Clean-room synthetic tests for generic multi-view wrist local feature refinement."""

from __future__ import annotations

import math

import numpy as np
import pytest

from longmech.protocol.robodojo import kinematics as kin
from longmech.protocol.robodojo import sight
from longmech.protocol.robodojo.native import NativeBackend
from longmech.protocol.robodojo.refine import (
    REFINEMENT_CAMERAS,
    refine_target_from_observation,
)
from longmech.protocol.robodojo.robot import RoboDojoRobot


def _look_at(pos: np.ndarray, target: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """Build a 4x4 camera-to-world pose looking down -z with +y approximately up_hint."""
    forward = target - pos
    forward = forward / float(np.linalg.norm(forward))
    z_axis = -forward
    x_axis = np.cross(up_hint, z_axis)
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm < 1e-9:
        x_axis = np.cross(np.array([1.0, 0.0, 0.0]), z_axis)
        x_norm = float(np.linalg.norm(x_axis))
    x_axis = x_axis / x_norm
    y_axis = np.cross(z_axis, x_axis)
    pose = np.eye(4)
    pose[:3, 0] = x_axis
    pose[:3, 1] = y_axis
    pose[:3, 2] = z_axis
    pose[:3, 3] = pos
    return pose


def _make_camera(
    pos: tuple[float, float, float],
    look_at: tuple[float, float, float],
    focal_px: float,
    *,
    shape: tuple[int, int] = (240, 320),
    roll_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, sight.View]:
    pose = _look_at(
        np.asarray(pos, dtype=np.float64),
        np.asarray(look_at, dtype=np.float64),
        np.array([0.0, 0.0, 1.0]),
    )
    if abs(roll_deg) > 1e-9:
        rad = math.radians(roll_deg)
        c, s = math.cos(rad), math.sin(rad)
        rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        pose[:3, :3] = pose[:3, :3] @ rot_z
    h, w = shape
    k = np.array(
        [[focal_px, 0.0, w / 2.0], [0.0, focal_px, h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return k, pose, sight.View(k, pose, shape=shape)


def _render_plane_feature(
    view: sight.View,
    true_xyz: np.ndarray,
    *,
    pattern: str = "aperture",
    radius_m: float = 0.0055,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
    occluder_center_rc: tuple[float, float] | None = None,
    occluder_radius_px: float = 0.0,
    include_depth: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Render a synthetic planar surface at z = true_xyz[2] with a geometric feature."""
    h, w = view.shape
    rows, cols = np.mgrid[0:h, 0:w]
    xy, ok = view.on_plane(rows, cols, float(true_xyz[2]))
    img = np.full((h, w), 0.78, dtype=np.float64)
    dx = xy[..., 0] - float(true_xyz[0])
    dy = xy[..., 1] - float(true_xyz[1])
    dist = np.hypot(dx, dy)

    if pattern == "aperture":
        # Smooth anti-aliased dark circular opening with a bright bevel collar.
        rim_width = 0.0009
        collar = ok & (dist >= radius_m) & (dist <= radius_m + 0.003)
        img = np.where(collar, 0.92, img)
        inside = np.clip((radius_m - dist) / rim_width + 0.5, 0.0, 1.0)
        img = np.where(ok, img * (1.0 - 0.85 * inside), img)
    elif pattern == "crosshair":
        # High-contrast quadrant/crosshair corner centered exactly at true_xyz.
        in_patch = ok & (np.abs(dx) <= radius_m * 1.6) & (np.abs(dy) <= radius_m * 1.6)
        quad = (dx * dy) >= 0.0
        img = np.where(in_patch & quad, 0.12, np.where(in_patch, 0.94, img))
    elif pattern == "blank":
        pass
    else:
        raise ValueError(f"unknown synthetic pattern {pattern!r}")

    if occluder_center_rc is not None and occluder_radius_px > 0.0:
        occ = ((rows - occluder_center_rc[0]) ** 2 + (cols - occluder_center_rc[1]) ** 2) <= (
            occluder_radius_px**2
        )
        img = np.where(occ, 0.35, img)

    if noise_std > 0.0 and rng is not None:
        img = np.clip(img + rng.normal(0.0, noise_std, size=img.shape), 0.0, 1.0)

    rgb = np.repeat((img * 255.0).round().astype(np.uint8)[..., None], 3, axis=2)

    depth_map = None
    if include_depth:
        ray_dirs = view.rays(rows, cols)
        down = ray_dirs[..., 2]
        valid = down < -1e-6
        dz = float(true_xyz[2]) - float(view.pos[2])
        t = np.where(valid, dz / np.where(valid, down, -1.0), 0.0)
        depth_map = np.where(valid & (t > 0.0), t, 0.0).astype(np.float64)

    return rgb, depth_map


def _build_tri_camera_obs(
    true_xyz: np.ndarray,
    *,
    pattern: str = "aperture",
    noise_std: float = 0.01,
    rng: np.random.Generator | None = None,
    cameras: tuple[str, ...] = REFINEMENT_CAMERAS,
    include_depth: bool = False,
    depth_bias_m: float = 0.0,
) -> dict:
    offsets = {
        "cam_left_wrist": (np.array([-0.15, -0.11, 0.175]), 397.0413 * 0.5, 22.0),
        "cam_right_wrist": (np.array([0.15, -0.09, 0.155]), 397.0413 * 0.5, -35.0),
        "cam_head": (np.array([0.0, -0.36, 0.465]), 288.1325 * 0.5, 0.0),
    }
    vision = {}
    for name in cameras:
        rel, focal, roll = offsets[name]
        pos = tuple((true_xyz + rel).tolist())
        k, pose, view = _make_camera(pos, tuple(true_xyz.tolist()), focal, roll_deg=roll)
        rgb, depth = _render_plane_feature(
            view,
            true_xyz,
            pattern=pattern,
            noise_std=noise_std,
            rng=rng,
            include_depth=include_depth,
        )
        entry = {
            "color": rgb,
            "intrinsic_matrix": k.tolist(),
            "extrinsic_matrix": pose.tolist(),
        }
        if depth is not None:
            entry["distance_to_image_plane"] = np.maximum(0.0, depth + depth_bias_m)
        vision[name] = entry
    return {"vision": vision, "state": {}}


@pytest.mark.parametrize("pattern", ["aperture", "crosshair"])
def test_multiview_wrist_refinement_recovers_submm_precision_under_noisy_target(pattern):
    rng = np.random.default_rng(2026 if pattern == "aperture" else 2027)
    errors_mm = []
    for _ in range(12):
        true_xyz = np.array([0.12, 0.02, 0.775]) + rng.uniform(-0.015, 0.015, size=3)
        # Inject realistic coarse detection error (6..16 mm lateral + 2..5 mm axial).
        angle = rng.uniform(0.0, 2.0 * math.pi)
        lat_err = rng.uniform(0.006, 0.016)
        ax_err = rng.uniform(-0.005, 0.005)
        coarse = true_xyz + np.array([lat_err * math.cos(angle), lat_err * math.sin(angle), ax_err])
        obs = _build_tri_camera_obs(true_xyz, pattern=pattern, noise_std=0.012, rng=rng)

        res = refine_target_from_observation(obs, coarse, (0.0, 0.0, -1.0), tol_m=0.003)
        assert res.status == "refined", res
        assert res.xyz is not None
        assert res.views_used >= 2
        assert set(res.cameras_used).issubset(set(REFINEMENT_CAMERAS))
        assert res.confidence >= 0.50
        assert res.triangulation_rms_mm is not None and res.triangulation_rms_mm < 2.0
        assert res.reproj_error_px is not None and res.reproj_error_px < 2.0

        err_mm = float(np.linalg.norm(np.asarray(res.xyz) - true_xyz)) * 1000.0
        assert err_mm < 1.2, f"{pattern} recovery error {err_mm:.3f} mm too high: {res}"
        errors_mm.append(err_mm)

    assert float(np.median(errors_mm)) < 0.75


def test_depth_payload_is_ignored_by_rgb_only_refiner():
    true_xyz = np.array([0.12, 0.02, 0.775])
    coarse = true_xyz + np.array([0.010, -0.008, 0.003])

    obs_rgb = _build_tri_camera_obs(
        true_xyz, include_depth=False, rng=np.random.default_rng(7),
    )
    obs_good = _build_tri_camera_obs(
        true_xyz, include_depth=True, depth_bias_m=0.0, rng=np.random.default_rng(7),
    )
    obs_bad = _build_tri_camera_obs(
        true_xyz, include_depth=True, depth_bias_m=0.04, rng=np.random.default_rng(7),
    )
    res_rgb = refine_target_from_observation(obs_rgb, coarse, (0.0, 0.0, -1.0), tol_m=0.003)
    res_good = refine_target_from_observation(obs_good, coarse, (0.0, 0.0, -1.0), tol_m=0.003)
    res_bad = refine_target_from_observation(obs_bad, coarse, (0.0, 0.0, -1.0), tol_m=0.003)
    assert res_rgb.status == "refined"
    assert res_rgb.xyz is not None
    assert float(np.linalg.norm(np.asarray(res_rgb.xyz) - true_xyz)) * 1000.0 < 1.0
    assert res_good == res_rgb
    assert res_bad == res_rgb


def test_refinement_fallbacks_never_crash_on_degenerate_or_occluded_inputs():
    rng = np.random.default_rng(11)
    true_xyz = np.array([0.12, 0.02, 0.775])
    coarse = true_xyz + np.array([0.008, -0.006, 0.002])

    # 1) Single view only -> insufficient views fallback.
    single = _build_tri_camera_obs(true_xyz, cameras=("cam_head",), rng=rng)
    res_single = refine_target_from_observation(single, coarse, (0.0, 0.0, -1.0), tol_m=0.003)
    assert res_single.xyz is None
    assert res_single.status == "fallback_insufficient_views"
    assert res_single.views_used == 1

    # 2) Blank / textureless images -> low contrast fallback.
    blank = _build_tri_camera_obs(true_xyz, pattern="blank", noise_std=0.0, rng=rng)
    res_blank = refine_target_from_observation(blank, coarse, (0.0, 0.0, -1.0), tol_m=0.003)
    assert res_blank.xyz is None
    assert res_blank.status == "fallback_low_contrast"

    # 3) Collinear / degenerate camera baseline (< 5 deg ray angle).
    k1, p1, v1 = _make_camera((0.12, -0.20, 1.15), tuple(true_xyz), 200.0)
    k2, p2, v2 = _make_camera((0.125, -0.20, 1.15), tuple(true_xyz), 200.0)
    rgb1, _ = _render_plane_feature(v1, true_xyz)
    rgb2, _ = _render_plane_feature(v2, true_xyz)
    degen = {
        "vision": {
            "cam_left_wrist": {
                "color": rgb1, "intrinsic_matrix": k1.tolist(), "extrinsic_matrix": p1.tolist(),
            },
            "cam_right_wrist": {
                "color": rgb2, "intrinsic_matrix": k2.tolist(), "extrinsic_matrix": p2.tolist(),
            },
        },
        "state": {},
    }
    res_degen = refine_target_from_observation(degen, coarse, (0.0, 0.0, -1.0), tol_m=0.003)
    assert res_degen.xyz is None
    assert res_degen.status == "fallback_degenerate_geometry"

    # 4) Inconsistent/occluded second view -> low confidence fallback.
    k_l, p_l, v_l = _make_camera((-0.03, -0.09, 0.95), tuple(true_xyz), 200.0)
    k_r, p_r, v_r = _make_camera((0.27, -0.07, 0.93), tuple(true_xyz), 200.0)
    rgb_l, _ = _render_plane_feature(v_l, true_xyz)
    # Render a completely different shifted dark blob in the right view so views disagree.
    r_occ, c_occ, _ = v_r.project(true_xyz[None, :])
    rgb_r, _ = _render_plane_feature(
        v_r, true_xyz + np.array([0.05, 0.05, 0.0]),
        occluder_center_rc=(float(r_occ[0]), float(c_occ[0])), occluder_radius_px=10.0,
    )
    inconsistent = {
        "vision": {
            "cam_left_wrist": {
                "color": rgb_l, "intrinsic_matrix": k_l.tolist(), "extrinsic_matrix": p_l.tolist(),
            },
            "cam_right_wrist": {
                "color": rgb_r, "intrinsic_matrix": k_r.tolist(), "extrinsic_matrix": p_r.tolist(),
            },
        },
        "state": {},
    }
    res_occ = refine_target_from_observation(inconsistent, coarse, (0.0, 0.0, -1.0), tol_m=0.003)
    assert res_occ.xyz is None
    assert res_occ.status in {"fallback_low_confidence", "fallback_low_contrast"}

    # 5) Non-whitelisted cameras are strictly ignored.
    non_wl = {
        "vision": {
            "privileged_cam": {
                "color": rgb_l, "intrinsic_matrix": k_l.tolist(), "extrinsic_matrix": p_l.tolist(),
            },
            "overhead_cam": {
                "color": rgb_r, "intrinsic_matrix": k_r.tolist(), "extrinsic_matrix": p_r.tolist(),
            },
        },
        "state": {},
    }
    res_non_wl = refine_target_from_observation(non_wl, coarse, (0.0, 0.0, -1.0), tol_m=0.003)
    assert res_non_wl.xyz is None
    assert res_non_wl.cameras_considered == ()
    assert res_non_wl.status == "fallback_insufficient_views"

    # 6) Malformed / NaN / empty inputs never crash.
    for bad_obs, bad_xyz, bad_axis in [
        ({}, coarse, (0, 0, -1)),
        ({"vision": {"cam_head": {"color": b"not-a-png"}}}, coarse, (0, 0, -1)),
        (single, (float("nan"), 0.0, 0.8), (0, 0, -1)),
        (single, coarse, (0, 0, 0)),
    ]:
        res_bad = refine_target_from_observation(bad_obs, bad_xyz, bad_axis, tol_m=0.003)
        assert res_bad.xyz is None
        assert res_bad.status.startswith("fallback_")


class MultiViewJointDevice:
    """Minimal RoboDojo-like Device exposing whitelisted RGB views + non-whitelisted decoy."""

    def __init__(self, true_xyz: np.ndarray, *, stop_after: int = 2):
        self.true_xyz = np.asarray(true_xyz, dtype=np.float64)
        self.stop_after = stop_after
        self.actions: list[dict] = []
        self.state = {
            f"{arm}_{channel}_joint_state": value
            for arm in ("left", "right")
            for channel, value in (("arm", [0.0] * 6), ("ee", [0.35]))
        }
        obs = _build_tri_camera_obs(
            self.true_xyz, pattern="aperture", noise_std=0.005, rng=np.random.default_rng(42)
        )
        self.vision = dict(obs["vision"])
        # Add a non-whitelisted decoy camera that must never be consumed.
        self.vision["privileged_cam"] = dict(self.vision["cam_head"])

    def get_obs(self):
        return {
            "extra_info": {"detailed_instruction": "Perform contact alignment."},
            "state": self.state,
            "vision": self.vision,
        }

    def step(self, action):
        self.actions.append(action)
        self.state = dict(action)
        return self.get_obs(), 0.0, len(self.actions) >= self.stop_after, {}


@pytest.mark.parametrize("mode", ["insert", "press"])
def test_native_backend_wires_live_multiview_refiner_for_insert_and_press(mode):
    # Target positioned within right-arm reachable workspace without arm blocking cameras.
    tcp0 = np.asarray(kin.tcp(kin.fk("right", [0.0] * 6)), dtype=np.float64)
    true_xyz = tcp0 + np.array([-0.10, 0.14, -0.08])
    coarse = true_xyz + np.array([0.011, -0.007, 0.002])

    device = MultiViewJointDevice(true_xyz, stop_after=2)
    backend = NativeBackend(device, enable_refinement=True)
    result = RoboDojoRobot(backend).serve(
        mode, coarse.tolist(), axis=(0.0, 0.0, -1.0), tol_m=0.003, max_steps=40
    )

    assert result["target_refined"] is True
    assert result["refinement_telemetry"]["status"] == "refined"
    assert "privileged_cam" not in result["refinement_telemetry"]["cameras_considered"]
    assert set(result["refinement_telemetry"]["cameras_used"]).issubset(set(REFINEMENT_CAMERAS))
    refined_xyz = np.asarray(result["refined_target_xyz"], dtype=np.float64)
    err_mm = float(np.linalg.norm(refined_xyz - true_xyz)) * 1000.0
    assert err_mm < 1.2
    assert result["refinement_delta_mm"] == pytest.approx(
        float(np.linalg.norm(refined_xyz - coarse)) * 1000.0
    )

    # Non-refining modes (grasp) must NOT invoke refinement.
    grasp_dev = MultiViewJointDevice(true_xyz, stop_after=2)
    grasp_res = RoboDojoRobot(NativeBackend(grasp_dev, enable_refinement=True)).serve(
        "grasp", coarse.tolist(), axis=(0.0, 0.0, -1.0), max_steps=40
    )
    assert "target_refined" not in grasp_res
    assert "refinement_telemetry" not in grasp_res


def test_rgb_only_hand_eye_refinement_without_camera_matrices():
    """Verify live refinement using ONLY RoboDojo's fixed head + FK-derived wrist poses."""
    rng = np.random.default_rng(99)
    true_xyz = np.array([0.08, 0.02, 0.770])
    coarse = true_xyz + np.array([0.009, -0.008, 0.002])

    # Place right arm above and slightly back so its wrist camera looks down at true_xyz.
    target_pose = np.eye(4)
    target_pose[:3, :3] = kin.orientation(65.0, 0.0, 0.0)
    target_pose[:3, 3] = true_xyz + np.array([0.02, -0.10, 0.18])
    sol = kin.solve("right", target_pose, [0.0] * 6, offset=kin.TCP_OFFSET)
    assert sol.ok
    q_right = list(sol.q)
    q_left = [0.0] * 6

    head_v = sight.head_view()
    fk_r = kin.fk("right", q_right)
    wrist_pose = fk_r @ np.asarray(sight.WRIST_MOUNT, dtype=np.float64)
    wrist_k = np.array(
        [
            [sight.WRIST_FOCAL_PX, 0.0, sight.IMAGE_SHAPE[1] / 2.0],
            [0.0, sight.WRIST_FOCAL_PX, sight.IMAGE_SHAPE[0] / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    wrist_v = sight.View(wrist_k, wrist_pose, shape=sight.IMAGE_SHAPE)

    rgb_head, _ = _render_plane_feature(
        head_v, true_xyz, pattern="aperture", noise_std=0.008, rng=rng
    )
    rgb_wrist, _ = _render_plane_feature(
        wrist_v, true_xyz, pattern="aperture", noise_std=0.008, rng=rng
    )

    # Notice: NO intrinsic_matrix or extrinsic_matrix passed in vision (pure RoboDojo RGB mode).
    obs = {
        "vision": {
            "cam_head": {"color": rgb_head},
            "cam_right_wrist": {"color": rgb_wrist},
        },
        "state": {
            "left_arm_joint_state": q_left,
            "right_arm_joint_state": q_right,
            "left_ee_joint_state": [1.0],
            "right_ee_joint_state": [0.3],
        },
    }
    res = refine_target_from_observation(obs, coarse, (0.0, 0.0, -1.0), tol_m=0.003)
    assert res.status == "refined", res
    assert res.xyz is not None
    assert set(res.cameras_used) == {"cam_right_wrist", "cam_head"}
    err_mm = float(np.linalg.norm(np.asarray(res.xyz) - true_xyz)) * 1000.0
    assert err_mm < 1.5


def test_axial_projection_runs_in_shadow_mode_without_mutating_target():
    rng = np.random.default_rng(123)
    hole_xyz = np.array([0.26, -0.10, 0.770])
    # Gripper holds a 9.5 cm part vertically above the aperture; caller passes coarse TCP pose.
    tcp_target = np.eye(4)
    tcp_target[:3, :3] = kin.orientation(90.0, 0.0, 0.0)
    tcp_target[:3, 3] = hole_xyz + np.array([0.0, 0.0, 0.095])
    sol = kin.solve("right", tcp_target, [0.0] * 6, offset=kin.TCP_OFFSET)
    assert sol.ok
    q_right = list(sol.q)
    live_tcp = kin.tcp(kin.fk("right", q_right))
    coarse = live_tcp + np.array([0.008, -0.006, 0.0])

    # Render an oblique cam_head + cam_left_wrist pair looking at the aperture below the gripper.
    k1, p1, v1 = _make_camera((0.02, -0.22, 0.96), tuple(hole_xyz), 220.0)
    k2, p2, v2 = _make_camera((0.18, -0.36, 1.02), tuple(hole_xyz), 220.0)
    rgb1, _ = _render_plane_feature(v1, hole_xyz, pattern="aperture", noise_std=0.005, rng=rng)
    rgb2, _ = _render_plane_feature(v2, hole_xyz, pattern="aperture", noise_std=0.005, rng=rng)
    obs = {
        "vision": {
            "cam_left_wrist": {
                "color": rgb1, "intrinsic_matrix": k1.tolist(), "extrinsic_matrix": p1.tolist(),
            },
            "cam_head": {
                "color": rgb2, "intrinsic_matrix": k2.tolist(), "extrinsic_matrix": p2.tolist(),
            },
        },
        "state": {
            "left_arm_joint_state": [0.0] * 6,
            "right_arm_joint_state": q_right,
            "left_ee_joint_state": [1.0],
            "right_ee_joint_state": [0.2],
        },
    }
    res = refine_target_from_observation(obs, coarse, (0.0, 0.0, -1.0), tol_m=0.003)
    assert res.xyz is None
    assert res.status != "refined"
    shadow = res.telemetry().get("axial_shadow")
    assert isinstance(shadow, dict)
    assert shadow["probe_offset_m"] == pytest.approx(0.095, abs=0.005)
    cand_xyz = np.asarray(shadow["candidate_xyz"], dtype=np.float64)
    assert cand_xyz[2] == pytest.approx(float(coarse[2]), abs=1e-4)
    assert float(np.hypot(cand_xyz[0] - hole_xyz[0], cand_xyz[1] - hole_xyz[1])) * 1000.0 < 2.0

