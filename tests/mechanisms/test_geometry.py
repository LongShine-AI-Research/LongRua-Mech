import pytest

from longmech.evidence import Calibration, Sighting
from longmech.mechanisms.geometry import (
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

CAL = Calibration(
    table_z=0.75,
    reach_envelope=(-0.4, 0.4, -0.1, 0.2, 1.1),
    arm_x={"east": 0.25, "west": -0.25},
)


def test_arm_selection_envelope_and_orientation_use_the_calibration():
    assert choose_arm(CAL, -0.1) == "west"
    assert choose_arm(CAL, 0.1) == "east"
    assert choose_arm(CAL, 0.0) == "east"
    assert reaches(CAL, -0.4, 0.2, 270)
    assert not reaches(CAL, 0.41, 0.2)
    assert not reaches(CAL, 0.4, 0.2, 91)
    assert orient(370, -180, -181) == (180, 10, 179)
    assert wrap_pi(181) == -179
    assert manhattan((1, 2, 3), (1, 5, 7)) == 7
    assert hypot3((1, 2, 3), (1, 5, 7)) == 5


def test_camera_geometry_uses_rows_and_columns_with_a_rotated_camera():
    intrinsic = [[200, 0, 100], [0, 100, 60], [0, 0, 1]]
    extrinsic = [[0, -1, 0, 0.2], [1, 0, 0, -0.1], [0, 0, 1, 1.5], [0, 0, 0, 1]]
    cal = Calibration(0.5, camera_intrinsic=intrinsic, camera_extrinsic=extrinsic)
    ke = cal.as_ke()
    point = (0.3, -0.3, 0.5)
    assert project(ke, [point])[0] == pytest.approx((50, 140))
    assert ray_plane(ke, 50, 140, 0.5) == pytest.approx(point)
    with pytest.raises(ValueError, match="camera plane"):
        project(ke, [(0.3, -0.3, 1.5)])
    horizontal = [[0, 0, 1, 0.2], [0, 1, 0, -0.1], [-1, 0, 0, 1.5], [0, 0, 0, 1]]
    with pytest.raises(ValueError, match="parallel"):
        ray_plane((intrinsic, horizontal), 60, 100, 0.5)


def test_poses_use_the_observed_height_and_bearing():
    det = Sighting(True, (0.1, -0.05, 0.77), 90, width_m=0.03, top_z=0.79)
    assert observe_height(det, CAL) == pytest.approx(0.04)
    assert approach_pose(det, CAL) == pytest.approx((0.1, -0.05, 0.87))
    assert grasp_pose(det, CAL) == pytest.approx((0.1, -0.05, 0.77))
    assert side_grasp_pose(det, CAL, standoff_m=0.02) == pytest.approx((0.1, -0.07, 0.77))
    assert release_pose(det, CAL, (0.18, 0.1), clearance_m=0.005) == pytest.approx(
        (0.18, 0.1, 0.775)
    )
    assert release_pose(det, CAL, (0.18, 0.1), carry_z=0.82) == (0.18, 0.1, 0.82)
    kind, pose, _ = grasp_choice(det, CAL)
    assert kind == "top"
    assert pose == pytest.approx((0.1, -0.05, 0.77))


@pytest.mark.parametrize("height", [0.004, 0.006])
def test_wrist_clearance_routes_a_flat_object_to_a_side_grasp(height):
    det = Sighting(True, (0.1, 0.0, 0.75 + height / 2), 0, width_m=0.03, top_z=0.75 + height)
    ok, reason = top_graspable(det, CAL)
    assert not ok and "wrist clearance" in reason
    kind, pose, _ = grasp_choice(det, CAL)
    assert kind == "side"
    assert pose == pytest.approx((0.1, 0.0, 0.75 + height / 2))


def test_grasp_choice_refuses_missing_geometry_and_an_unreachable_jaw_span():
    assert grasp_choice(Sighting(True), CAL)[:2] == ("none", None)
    wide = Sighting(True, (0.1, 0.0, 0.77), 0, width_m=0.10, top_z=0.79)
    assert grasp_choice(wide, CAL)[:2] == ("none", None)


def test_relook_retries_thin_evidence_and_rotates_descriptions():
    class CameraRig:
        def __init__(self):
            self.looks = []

        def locate(self, prompt, *, camera, min_score):
            self.looks.append((camera, prompt, min_score))
            return {
                "found": True,
                "center_xyz": (0.1, 0, 0.77),
                "top_z": 0.79,
                "long_axis_deg": 90,
                "views": 2 if len(self.looks) == 7 else 1,
                "width_m": 0.03 if camera == "wrist" else None,
            }

    robo = CameraRig()
    det = locate_with_relook(
        robo,
        ["part", "round part"],
        cameras=("head", "wrist"),
        min_score=0.4,
        min_views=2,
        need_across=("width_m",),
        attempts=2,
    )
    assert det.accept(min_views=2, need_across=("width_m",)) == (True, "")
    assert robo.looks == [
        ("head", "part", 0.4),
        ("head", "round part", 0.4),
        ("wrist", "part", 0.4),
        ("wrist", "round part", 0.4),
        ("head", "round part", 0.4),
        ("head", "part", 0.4),
        ("wrist", "round part", 0.4),
    ]

    thin = locate_with_relook(
        CameraRig(),
        ["part"],
        cameras=("wrist", "head"),
        need_across=("width_m",),
        attempts=1,
    )
    assert thin.width_m == 0.03
    assert thin.accept(min_views=2, need_across=("width_m",))[0] is False
