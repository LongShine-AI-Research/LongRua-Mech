import json

import numpy as np
import pytest

from longmech.mechanisms.contact import (
    ContactBackend,
    Residual,
    ResidualProxy,
    run_contract,
    validate_serve,
)


class Arm(ContactBackend):
    arm = "right"
    residual_source = "tracking"

    def __init__(self, *, barrier=None, channel=True, limit=None, lift_scale=1.0, opening=1.0):
        self.pose = np.eye(4)
        self.pose[:3, 3] = (0.2, 0.0, 0.80)
        self.barrier = barrier
        self.channel = channel
        self.limit = limit
        self.lift_scale = lift_scale
        self.aperture = opening
        self.actions = []
        self.cancel_checks = 0
        self.lag = np.zeros(3)

    def tcp_pose(self):
        return self.pose.copy()

    def residual(self):
        if self.channel:
            return Residual.from_vector(self.lag, np.array([0, 0, -1]))
        return None

    def solve_pose(self, pose):
        return pose

    def act(self, command, grip=None):
        assert not self.ended()
        self.actions.append((command[:3, 3].copy(), grip))
        previous = self.pose[2, 3]
        self.pose = command.copy()
        if self.barrier is not None:
            self.pose[2, 3] = max(self.barrier, self.pose[2, 3])
        if grip is not None:
            self.aperture = 0.4 if grip == 0 else 1.0
        elif self.aperture == 0.4 and self.lift_scale != 1.0:
            self.pose[2, 3] = previous + self.lift_scale * (self.pose[2, 3] - previous)
        self.lag = command[:3, 3] - self.pose[:3, 3]

    def opening(self):
        return self.aperture

    def width_m(self):
        return 0.08 * self.aperture

    def ended(self):
        return self.limit is not None and len(self.actions) >= self.limit

    def cancel(self):
        self.cancel_checks += 1


class ProxyArm(ResidualProxy, Arm):
    def act(self, command, grip=None):
        self.note_command(command)
        super().act(command, grip)
        self.note_achieved(self.tcp_pose())

    def residual(self):
        vector = self.proxy_vector()
        return None if vector is None else Residual.from_vector(vector, np.array([0, 0, -1]))


@pytest.mark.parametrize("arm_type", [Arm, ProxyArm])
def test_press_detects_contact_with_either_residual_channel(arm_type):
    arm = arm_type(barrier=0.795)
    params = validate_serve(
        mode="press",
        target_xyz=[0.20, 0.0, 0.770],
        depth_m=0.03,
        max_steps=40,
    )
    result = run_contract(arm, params, log=False)
    assert result["ok"]
    assert result["residual_source"] == arm.residual_source
    assert [event["phase"] for event in result["contact"]] == ["touch", "stall", "seat"]
    assert result["steps_used"] == len(arm.actions) == arm.cancel_checks


@pytest.mark.parametrize(("candidate", "sigma", "accepted"), [
    ((0.20, 0.0, 0.770), 0.001, True),
    ((0.226, 0.0, 0.770), 0.001, False),
    ((0.226, 0.0, 0.770), 0.009, True),
    ((float("nan"), 0.0, 0.770), 0.001, False),
    (None, 0.001, False),
    (RuntimeError("camera unavailable"), 0.001, False),
])
def test_refinement_accepts_only_finite_estimates_in_the_observation_envelope(
    candidate, sigma, accepted
):
    class VisionArm(Arm):
        def refine_target(self, target_xyz, axis, tol_m):
            if isinstance(candidate, Exception):
                raise candidate
            return candidate

    params = {
        "mode": "press", "target_xyz": (0.20, 0.0, 0.770), "sigma_m": sigma,
        "depth_m": 0.03, "max_steps": 40,
    }
    arm = VisionArm(barrier=0.795)
    result = run_contract(arm, params, log=False)
    assert result["target_refined"] is accepted
    if accepted:
        assert result["refined_target_xyz"] == list(candidate)
        assert arm.actions[0][0][0] == candidate[0]
    else:
        assert result.pop("refined_target_xyz") is None
        assert result.pop("refinement_delta_mm") == 0.0
        del result["target_refined"]
        legacy = Arm(barrier=0.795)
        assert result == run_contract(legacy, params, log=False)
        for (xyz, grip), (expected, legacy_grip) in zip(arm.actions, legacy.actions, strict=True):
            np.testing.assert_array_equal(xyz, expected)
            assert grip == legacy_grip


def test_place_requires_guard_observations_when_enabled_by_host(monkeypatch):
    monkeypatch.setenv("LONGMECH_RELEASE_GUARD", "1")
    arm = Arm(opening=0.4)
    params = validate_serve(mode="place", target_xyz=[0.20, 0.0, 0.77], max_steps=40)

    result = run_contract(arm, params, log=False)

    assert not result["ok"]
    assert result["reason"] == "provisional_evidence"
    assert result["release_guard"]["status"] == "provisional"
    assert not result["released"]
    assert not arm.actions


@pytest.mark.parametrize(("channel", "status"), [(True, "false"), (False, "provisional")])
def test_press_distinguishes_below_threshold_from_missing_contact(channel, status):
    # Reach requested depth with zero contact: depth passes, so missing contact channel yields
    # provisional under strong Kleene while measured non-contact yields false.
    arm = Arm(barrier=None, channel=channel)
    result = run_contract(
        arm,
        {
            "mode": "press",
            "target_xyz": (0.2, 0.0, 0.770),
            "depth_m": 0.03,
            "sigma_m": 0.002,
            "max_steps": 40,
        },
        log=False,
    )

    assert not result["ok"] and result["contact"] == []
    assert result["verdict"]["status"] == status
    assert result["verdict"]["evidence_gap"] == ([] if channel else ["contact"])
    assert result["residual_source"] == ("tracking" if channel else "none")


def test_press_surface_probe_below_touch_floor_is_false():
    # Genuine sub-floor tracking noise (0.5 mm < 0.6 mm TOUCH_FLOOR_M) stays uncontacted
    # without spurious touch events, whereas a rigid probe-zone barrier accumulates to touch.
    class SubFloorLagArm(Arm):
        def act(self, command, grip=None):
            super().act(command, grip)
            if self.pose[2, 3] <= 0.775:
                self.lag[2] = 0.0005

    result = run_contract(
        SubFloorLagArm(),
        {
            "mode": "press",
            "target_xyz": (0.2, 0.0, 0.770),
            "depth_m": 0.03,
            "sigma_m": 0.002,
            "max_steps": 40,
        },
        log=False,
    )

    assert not result["ok"] and result["contact"] == []
    assert result["verdict"]["status"] == "false"
    assert result["verdict"]["evidence_gap"] == []
    assert result["residual_source"] == "tracking"

    rigid = run_contract(
        Arm(barrier=0.775, channel=True),
        {
            "mode": "press",
            "target_xyz": (0.2, 0.0, 0.770),
            "depth_m": 0.03,
            "sigma_m": 0.002,
            "max_steps": 40,
        },
        log=False,
    )
    assert rigid["ok"] and rigid["reason"] == "seated"
    assert any(ev["phase"] == "touch" for ev in rigid["contact"])


def test_insert_search_checks_cancellation_before_each_native_action():
    arm = Arm()
    result = run_contract(
        arm,
        {
            "mode": "insert",
            "target_xyz": (0.2, 0.0, 0.79),
            "depth_m": 0.02,
            "max_steps": 40,
            "search": "line",
        },
        log=False,
    )

    assert not result["seated"]  # An empty path has no contact or pull evidence.
    assert result["attempts"] > 1
    assert result["steps_used"] == len(arm.actions) == arm.cancel_checks


@pytest.mark.parametrize("pull_channel", [True, False])
def test_insert_uses_measured_pull_resistance(pull_channel):
    class FixtureArm(Arm):
        def act(self, command, grip=None):
            prev_z = self.pose[2, 3]
            super().act(command, grip)
            z = self.pose[2, 3]
            pulling = z > prev_z and z < 0.78
            self.channel = not pulling or pull_channel
            self.lag[2] = 0.0012 if pulling else -0.001 if z < 0.785 else 0.0

    arm = FixtureArm()
    result = run_contract(
        arm,
        {
            "mode": "insert",
            "target_xyz": (0.2, 0.0, 0.79),
            "depth_m": 0.02,
            "max_steps": 55,
            "search": "none",
            "schema": "tight",
        },
        log=False,
    )

    assert result["verdict_schema"] == "insert-tight"
    assert result["seated"] is pull_channel
    assert result["resistance"] == (0.0012 if pull_channel else 0.0)
    assert ("pull" in result["verdict"]["evidence_gap"]) is not pull_channel
    assert result["steps_used"] == len(arm.actions) == arm.cancel_checks


@pytest.mark.parametrize(
    ("pin", "lift_mm", "status"),
    [
        (None, 3.0, "true"),
        (None, 0.445, "false"),
        ("0.2", 0.445, "true"),
        ("0.2", 0.1465, "false"),
    ],
)
def test_grasp_verdict_uses_measured_lift_and_host_bar(monkeypatch, pin, lift_mm, status):
    monkeypatch.delenv("LONGMECH_CALIB_LIFT_BAR_MM", raising=False)
    if pin is not None:
        monkeypatch.setenv("LONGMECH_CALIB_LIFT_BAR_MM", pin)
    arm = Arm(barrier=0.795, lift_scale=lift_mm / 3.0)
    result = run_contract(
        arm,
        {
            "mode": "grasp",
            "target_xyz": (0.2, 0.0, 0.770),
            "depth_m": 0.03,
            "max_steps": 40,
        },
        log=False,
    )

    assert result["held"]  # Legacy aperture and lift-action evidence remains available.
    assert result["lift_mm"] == pytest.approx(lift_mm)
    assert result["verdict"]["status"] == status
    assert result["verdict"]["evidence_gap"] == []
    assert f"lift_mm >= {pin or 3}" in result["verdict"]["predicate"]


def test_grasp_verdict_rejects_empty_aperture_after_lift():
    class SlippingArm(Arm):
        def act(self, command, grip=None):
            lifting = command[2, 3] > self.pose[2, 3] and self.aperture == 0.4
            super().act(command, grip)
            if lifting:
                self.aperture = 0.0

    arm = SlippingArm(barrier=0.795)
    result = run_contract(
        arm,
        {"mode": "grasp", "target_xyz": (0.2, 0.0, 0.770), "depth_m": 0.03, "max_steps": 40},
        log=False,
    )
    assert result["opening_after"] == 0.4
    assert result["opening_lift"] == 0.0
    assert result["lift_mm"] == pytest.approx(3.0)
    assert not result["held"]
    assert result["verdict"]["status"] == "false"


@pytest.mark.parametrize(("angle", "actions"), [(12, 3), (180, 36)])
def test_turn_measures_rotation_without_translation(angle, actions):
    arm = Arm(channel=False)
    start = arm.tcp_pose()[:3, 3]
    result = run_contract(
        arm,
        {
            "mode": "turn",
            "target_xyz": (0.22, 0.03, 0.79),
            "turn_deg": angle,
        },
        log=False,
    )

    assert result["ok"] and result["turned_deg"] == angle
    assert result["verdict"]["status"] == "true"
    assert result["steps_used"] == len(arm.actions) == arm.cancel_checks == actions
    assert all(np.array_equal(xyz, start) for xyz, _ in arm.actions)


@pytest.mark.parametrize(("limit", "reason"), [(None, "budget"), (1, "episode_over")])
def test_action_budget_and_episode_end_stop_motion(limit, reason):
    arm = Arm(limit=limit)
    result = run_contract(
        arm,
        {
            "mode": "press",
            "target_xyz": (0.2, 0.0, 0.77),
            "max_steps": 4,
        },
        log=False,
    )

    assert not result["ok"] and result["truncated"] and result["reason"] == reason
    assert result["steps_used"] == len(arm.actions) == arm.cancel_checks == (limit or 4)
    assert result["budget_exhausted"] is (limit is None)
    assert result["episode_over"] is (limit is not None)


def test_unreadable_pose_after_an_action_returns_partial_evidence():
    class BrokenArm(Arm):
        def tcp_pose(self):
            if self.actions:
                raise RuntimeError("pose stream disconnected")
            return super().tcp_pose()

    arm = BrokenArm()
    result = run_contract(arm, {"mode": "press", "target_xyz": (0.2, 0.0, 0.77)}, log=False)

    assert not result["ok"] and result["reason"] == "stalled"
    assert result["depth_mm"] is None
    assert result["steps_used"] == len(arm.actions) == 1
    assert "pose stream disconnected" in result["suggest"]


def test_log_discloses_parameter_sources_and_the_calibrated_result(monkeypatch, tmp_path):
    monkeypatch.delenv("LONGMECH_SERVE_LOG", raising=False)
    monkeypatch.setenv("LONGMECH_RESULT_DIR", str(tmp_path))
    result = run_contract(
        Arm(),
        {
            "mode": "turn",
            "target_xyz": (0.2, 0.0, 0.80),
            "turn_deg": 5,
        },
        step0=12,
    )

    record = json.loads((tmp_path / "serve.jsonl").read_text())
    assert record["result"] == result and record["contact"] == result["contact"]
    assert record["step0"] == 12 and record["mode"] == "turn"
    assert record["param_sources"] == {"depth": "auto", "tol": "auto", "steps": "auto"}


@pytest.mark.parametrize(("lateral_shift_m", "expected_status"), [(0.0, "true"), (0.006, "false")])
def test_insert_verdict_populates_lateral_and_axis_channels(lateral_shift_m, expected_status):
    class LateralArm(Arm):
        def act(self, command, grip=None):
            super().act(command, grip)
            if self.pose[2, 3] < 0.785:
                self.pose[0, 3] += lateral_shift_m
                self.lag[2] = -0.001

    arm = LateralArm()
    result = run_contract(
        arm,
        {
            "mode": "insert",
            "target_xyz": (0.2, 0.0, 0.79),
            "depth_m": 0.02,
            "tol_m": 0.003,
            "max_steps": 55,
            "search": "none",
            "verify": "none",
            "verdict_schema": "insert-loose",
        },
        log=False,
    )
    assert result["verdict_schema"] == "insert-loose"
    assert result["lateral_mm"] == pytest.approx(lateral_shift_m * 1000.0, abs=0.05)
    assert result["axis_deg"] == pytest.approx(0.0, abs=0.05)
    assert result["verdict"]["evidence_gap"] == []
    assert result["verdict"]["status"] == expected_status


def test_insert_search_commits_offset_target_and_axis_deg_ignores_roll():
    class HoleArm(Arm):
        def act(self, command, grip=None):
            super().act(command, grip)
            # True rigid rim barrier at z=0.790 everywhere outside the hole at y=0.0032, plus
            # rigid hole bottom at z=0.771 to verify probe-zone stall -> search -> commit -> seat.
            if abs(self.pose[1, 3] - 0.0032) >= 0.0006 and self.pose[2, 3] < 0.790:
                self.pose[2, 3] = 0.790
                self.lag = command[:3, 3] - self.pose[:3, 3]
            elif abs(self.pose[1, 3] - 0.0032) < 0.0006 and self.pose[2, 3] < 0.771:
                self.pose[2, 3] = 0.771
                self.lag = command[:3, 3] - self.pose[:3, 3]

    arm = HoleArm()
    result = run_contract(
        arm,
        {
            "mode": "insert",
            "target_xyz": (0.2, 0.0, 0.79),
            "depth_m": 0.02,
            "tol_m": 0.005,
            "max_steps": 80,
            "search": "line",
            "verify": "none",
        },
        log=False,
    )
    assert result["attempts"] > 2
    assert result["seated"] is True
    assert arm.pose[1, 3] == pytest.approx(0.0032, abs=0.0006)
    assert result["lateral_mm"] == pytest.approx(0.0, abs=0.2)

    # Pure roll about insertion axis (0,0,-1) produces axis_deg == 0.0; orthogonal tilt > 0.
    class RollArm(Arm):
        def __init__(self, angle_deg: float, roll_only: bool):
            super().__init__()
            self.angle_rad = np.deg2rad(angle_deg)
            self.roll_only = roll_only

        def act(self, command, grip=None):
            super().act(command, grip)
            rot = np.eye(3)
            c, s = float(np.cos(self.angle_rad)), float(np.sin(self.angle_rad))
            if self.roll_only:
                rot[:2, :2] = [[c, -s], [s, c]]
            else:
                rot[1:, 1:] = [[c, -s], [s, c]]
            self.pose[:3, :3] = rot
            if self.pose[2, 3] < 0.785:
                self.lag[2] = -0.001

    roll_res = run_contract(
        RollArm(25.0, roll_only=True),
        {"mode": "insert", "target_xyz": (0.2, 0.0, 0.79), "search": "none", "verify": "none"},
        log=False,
    )
    assert roll_res["axis_deg"] == pytest.approx(0.0, abs=0.05)

    tilt_res = run_contract(
        RollArm(5.0, roll_only=False),
        {"mode": "insert", "target_xyz": (0.2, 0.0, 0.79), "search": "none", "verify": "none"},
        log=False,
    )
    assert tilt_res["axis_deg"] == pytest.approx(5.0, abs=0.1)


def test_advisory_guard_records_decisions_without_halting_place():
    class AdvisoryGuard:
        enforce = False

        def check_release(self, stage, arm, xyz):
            return {
                "stage": stage, "status": "refused", "code": "release_guard",
                "needs": "support_height", "clear_with": "adjust support",
                "evidence_gap": [], "checks": [],
            }

        def check_landing(self, arm, pre_decision):
            return self.check_release("post_release", arm, (0.0, 0.0, 0.0))

    arm = Arm(opening=0.35)
    arm._custom_placement_guard = AdvisoryGuard()
    result = run_contract(
        arm, {"mode": "place", "target_xyz": (0.2, 0.0, 0.79), "verify": "none"}, log=False,
    )
    assert result["placed"] is True
    assert len(result["guard_decisions"]) >= 2


def test_probe_d1_d2_search_step_pull_budget_and_press_plateau_exit():
    """Cover Round 2 Probes D1 and D2: clearance-bounded search step, pull schema, press exit."""
    from longmech.mechanisms.contact import auto_serve_params
    from longmech.mechanisms.contact import geometry as cgeo

    assert cgeo.search_step(0.015, 0.002) == pytest.approx(0.0015)
    derived = auto_serve_params(
        validate_serve(mode="insert", target_xyz=(0.2, 0.0, 0.79), sigma_m=0.015),
        (0.2, 0.0, 0.82),
    )
    assert derived["tol_m"] == pytest.approx(0.003)
    assert derived["depth_m"] == pytest.approx(0.02)
    assert cgeo.search_step(0.015, derived["tol_m"]) == pytest.approx(0.00225)

    # Probe D1: sigma=0.005, omitted max_steps, verify="pull" with & without pull resistance.
    class RimHoleArm(Arm):
        def __init__(self, *, with_pull: bool):
            super().__init__()
            self.with_pull = with_pull

        def act(self, command, grip=None):
            prev_z = self.pose[2, 3]
            super().act(command, grip)
            y = self.pose[1, 3]
            z = self.pose[2, 3]
            pulling = z > prev_z and z < 0.785
            if pulling and self.with_pull:
                self.lag[2] = 0.0012
            elif abs(y - 0.003) >= 0.0008 and z < 0.790:
                self.pose[2, 3] = 0.790
                self.lag = command[:3, 3] - self.pose[:3, 3]
            elif abs(y - 0.003) < 0.0008 and z < 0.771:
                self.pose[2, 3] = 0.771
                self.lag = command[:3, 3] - self.pose[:3, 3]

    ok_ins = run_contract(
        RimHoleArm(with_pull=True),
        {"mode": "insert", "target_xyz": (0.2, 0.0, 0.79), "depth_m": 0.02,
         "tol_m": 0.004, "sigma_m": 0.005, "search": "spiral", "verify": "pull"},
        log=False,
    )
    assert ok_ins["ok"] is True
    assert ok_ins["seated"] is True
    assert ok_ins["truncated"] is False
    assert ok_ins["verdict_schema"] == "insert-tight"
    assert ok_ins["verdict"]["status"] == "true"

    no_pull = run_contract(
        RimHoleArm(with_pull=False),
        {"mode": "insert", "target_xyz": (0.2, 0.0, 0.79), "depth_m": 0.02,
         "tol_m": 0.004, "sigma_m": 0.005, "search": "spiral", "verify": "pull"},
        log=False,
    )
    assert no_pull["ok"] is False
    assert no_pull["seated"] is False
    assert no_pull["verdict_schema"] == "insert-tight"
    assert no_pull["verdict"]["status"] != "true"

    # Probe D2: compliant/rigid button in auto-depth press exits early on 3-sample plateau.
    class ButtonArm(Arm):
        def act(self, command, grip=None):
            super().act(command, grip)
            if self.pose[2, 3] < 0.768:
                self.pose[2, 3] = 0.768
                self.lag = np.array([0.0, 0.0, -0.0011])

    pressed = run_contract(
        ButtonArm(),
        {"mode": "press", "target_xyz": (0.2, 0.0, 0.770)},
        log=False,
    )
    assert pressed["ok"] is True
    assert pressed["truncated"] is False
    assert pressed["budget_exhausted"] is False
    assert pressed["steps_used"] <= 25
    assert pressed["verdict"]["status"] == "true"

    # Proud rigid surface (-1.0 mm before noisy RGB target) still yields verdict == "true".
    class ProudRigidArm(Arm):
        def act(self, command, grip=None):
            super().act(command, grip)
            if self.pose[2, 3] < 0.771:
                self.pose[2, 3] = 0.771
                self.lag = np.array([0.0, 0.0, -0.0011])

    proud = run_contract(
        ProudRigidArm(),
        {"mode": "press", "target_xyz": (0.2, 0.0, 0.770)},
        log=False,
    )
    assert proud["ok"] is True
    assert proud["depth_mm"] == pytest.approx(-1.0, abs=0.2)
    assert proud["verdict"]["status"] == "true"

    # Compliant 6 mm spring button depresses all the way to its hard stop before plateau exit.
    class SpringButtonArm(Arm):
        def act(self, command, grip=None):
            super().act(command, grip)
            if self.pose[2, 3] < 0.764:
                self.pose[2, 3] = 0.764
                self.lag = np.array([0.0, 0.0, -0.0011])
            elif self.pose[2, 3] < 0.770:
                self.pose[2, 3] = min(0.770, self.pose[2, 3] + 0.0008)
                self.lag = np.array([0.0, 0.0, -0.0008])

    spring = run_contract(
        SpringButtonArm(),
        {"mode": "press", "target_xyz": (0.2, 0.0, 0.770)},
        log=False,
    )
    assert spring["ok"] is True
    assert spring["depth_mm"] >= 5.5
    assert spring["steps_used"] < 30
    assert spring["verdict"]["status"] == "true"

    # Spring button exhausting budget mid-travel must NOT falsely pass as a stationary plateau.
    spring_budget = run_contract(
        SpringButtonArm(),
        {"mode": "press", "target_xyz": (0.2, 0.0, 0.770), "max_steps": 10},
        log=False,
    )
    assert spring_budget["ok"] is False
    assert spring_budget["reason"] == "budget"
    assert spring_budget["verdict"]["status"] != "true"

    # Explicit depth_m on a rigid button plateau aligns depth_bar_mm and keeps verdict=="true".
    explicit_pressed = run_contract(
        ButtonArm(),
        {"mode": "press", "target_xyz": (0.2, 0.0, 0.770), "depth_m": 0.015},
        log=False,
    )
    assert explicit_pressed["ok"] is True
    assert explicit_pressed["verdict"]["status"] == "true"

    # Shallow blind socket (22 mm floor vs 30 mm requested depth) seats on pull verification.
    class BlindSocketArm(Arm):
        def __init__(self, *, with_pull: bool):
            super().__init__()
            self.with_pull = with_pull

        def act(self, command, grip=None):
            prev_z = self.pose[2, 3]
            super().act(command, grip)
            z = self.pose[2, 3]
            if z > prev_z and self.with_pull and z < 0.785:
                self.lag[2] = 0.0012
            elif z < 0.768:
                self.pose[2, 3] = 0.768
                self.lag = command[:3, 3] - self.pose[:3, 3]

    blind_ok = run_contract(
        BlindSocketArm(with_pull=True),
        {"mode": "insert", "target_xyz": (0.2, 0.0, 0.79), "depth_m": 0.03,
         "search": "none", "verify": "pull"},
        log=False,
    )
    assert blind_ok["ok"] is True
    assert blind_ok["seated"] is True
    assert blind_ok["verdict"]["status"] == "true"

    blind_fail = run_contract(
        BlindSocketArm(with_pull=False),
        {"mode": "insert", "target_xyz": (0.2, 0.0, 0.79), "depth_m": 0.03,
         "search": "none", "verify": "pull"},
        log=False,
    )
    assert blind_fail["ok"] is False
    assert blind_fail["seated"] is False
    assert blind_fail["reason"] == "stalled"
    assert blind_fail["verdict"]["status"] != "true"


def test_auto_serve_params_caps_auto_stage_budget_but_preserves_explicit_max_steps():
    from longmech.mechanisms.contact.servo import AUTO_MAX_SERVO_STEPS, auto_serve_params

    assert AUTO_MAX_SERVO_STEPS == 60
    # Large standoff + spiral search would exceed 60 without the local stage cap.
    derived = auto_serve_params(
        validate_serve(
            mode="insert",
            target_xyz=(0.2, 0.0, 0.79),
            depth_m=0.04,
            tol_m=0.002,
            sigma_m=0.015,
            search="spiral",
        ),
        (0.2, 0.0, 0.98),
    )
    assert derived["max_steps"] == AUTO_MAX_SERVO_STEPS
    assert derived["_param_sources"]["steps"] == "auto"

    # Explicit caller max_steps in [4, 120] remains honored verbatim.
    explicit = auto_serve_params(
        validate_serve(
            mode="insert",
            target_xyz=(0.2, 0.0, 0.79),
            max_steps=105,
        ),
        (0.2, 0.0, 0.85),
    )
    assert explicit["max_steps"] == 105
    assert explicit["_param_sources"]["steps"] == "explicit"
