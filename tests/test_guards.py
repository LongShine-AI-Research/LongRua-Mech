import json
from types import SimpleNamespace

import numpy as np
import pytest

from longmech.evidence import Calibration, MoveResult, Sighting
from longmech.mechanisms.contact import ContactBackend, run_contract
from longmech.mechanisms.spine import transfer
from longmech.runtime.guards import (
    CONTAINER_DROP_CLEARANCE_M,
    HANGING_ENGAGE_TOL_M,
    INSERTION_DEPTH_SLACK_M,
    GuardObservation,
    HostGuardPolicy,
    PlacementGuard,
    SupportGeometry,
    cavity_containment,
    containment,
    evaluate_landing_guard,
    evaluate_release_guard,
    footprint_of,
    normalize_support_geometry,
    release_point,
    resolve_support_geometry,
    upright_axis_deg,
)

DOWN = ((0, 0, 1), (0, 1, 0), (-1, 0, 0))
LEVEL = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
TARGET = (0.1, 0.0, 0.75)
CAL = Calibration(0.75)
CONTACT_ARGS = {"mode": "place", "target_xyz": (0.1, 0.0, 0.756), "depth_m": 0.006, "max_steps": 40}


def _object(*, x=TARGET[0], width=0.015, top=0.80):
    return Sighting(True, (x, 0.0, 0.77), 0.0, width, 0.07, top, {"views": 2})


def _seat():
    return Sighting(True, TARGET, 20.0, 0.06, 0.1, TARGET[2], {"views": 2})


class Device:
    KEEP, CLOSE, OPEN = 0, 1, -1

    def __init__(self, *, fault=None, policy=None):
        self.fault = fault
        self.calls = []
        self.observed_stages = []
        if policy is not None:
            self.placement_guard = PlacementGuard(policy, self.observe_guard)

    def observe_guard(self, stage, arm, xyz):
        self.observed_stages.append(stage)
        after = stage == "post_release"
        assert arm == "right"
        assert self.opened is after
        return GuardObservation(
            rotation=LEVEL if self.fault == stage else DOWN,
            opening=0.4,
            object_payload=None
            if after and self.fault == "missing_landing"
            else _object(
                width=0.055 if after and self.fault == "fallen" else 0.015,
                top=TARGET[2] if after and self.fault == "at_seat" else 0.80,
            ),
            receptacle_payload=None if self.fault == "missing_seat" else _seat(),
            object_prompt="part",
            receptacle_prompt="seat",
            release_xyz=(0.1, 0.0, 0.78)
            if stage == "pre_release" and self.fault == "shifted_release"
            else None,
        )

    def move_to(self, xyz, *, arm, gripper, pitch, yaw, path):
        self.calls.append(("move", gripper))
        return MoveResult(reached=True, final_xyz=xyz, steps_used=1)

    def set_gripper(self, arm, cmd):
        self.calls.append(("grip", cmd))
        return SimpleNamespace(release_state="released")

    @property
    def opened(self):
        return ("grip", self.OPEN) in self.calls

    def place(self):
        verdict, _ = transfer(self, _object(), CAL, "right", TARGET[:2], carry_z=TARGET[2])
        return verdict.reached, verdict.evidence


class ContactDevice(Device, ContactBackend):
    arm = "right"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pose = np.eye(4)
        self.pose[:3, :3] = DOWN
        self.pose[:3, 3] = (0.1, 0.0, 0.773)
        self.aperture = 0.4

    def tcp_pose(self):
        return self.pose.copy()

    def residual(self):
        return None

    def solve_pose(self, pose):
        return pose

    def act(self, command, grip=None):
        self.pose = command.copy()
        if grip is None:
            self.calls.append(("move", self.KEEP))
        else:
            self.aperture = grip
            self.calls.append(("grip", self.OPEN if grip == 1.0 else self.CLOSE))

    def opening(self):
        return self.aperture

    def width_m(self):
        return self.aperture * 0.08

    def ended(self):
        return False

    def place(self):
        result = run_contract(self, CONTACT_ARGS, log=False)
        return result["placed"], result


@pytest.mark.parametrize(
    ("fault", "status", "needs"),
    [("preflight", "refused", "upright"), ("missing_seat", "provisional", "locate_receptacle")],
)
@pytest.mark.parametrize("device_type", [Device, ContactDevice])
def test_guard_preflight_rejects_without_motion(device_type, fault, status, needs):
    device = device_type(fault=fault, policy=HostGuardPolicy(release_guard=True))
    placed, evidence = device.place()

    assert not placed
    assert evidence["code"] == "release_guard"
    assert evidence["release_guard"]["status"] == status
    assert evidence["needs"] == needs
    assert evidence["clear_with"]
    if status == "provisional":
        assert "receptacle_footprint" in evidence["evidence_gap"]
    assert device.calls == []
    assert device.observed_stages == ["preflight"]


@pytest.mark.parametrize("device_type", [Device, ContactDevice])
@pytest.mark.parametrize(
    ("fault", "needs"),
    [
        ("pre_release", "upright"),
        ("shifted_release", "support_height"),
    ],
)
def test_guard_checks_fresh_evidence_before_opening(device_type, fault, needs):
    device = device_type(fault=fault, policy=HostGuardPolicy(release_guard=True))
    placed, evidence = device.place()

    assert not placed and not device.opened and not evidence["released"]
    assert device.calls and all(action == "move" for action, _ in device.calls)
    assert device.observed_stages == ["preflight", "pre_release"]
    assert [d["status"] for d in evidence["guard_decisions"]] == ["pass", "refused"]
    assert evidence["needs"] == needs


@pytest.mark.parametrize("device_type", [Device, ContactDevice])
@pytest.mark.parametrize(
    ("fault", "status", "calibrated"),
    [
        (None, "pass", "true"),
        ("fallen", "refused", "false"),
        ("at_seat", "refused", "false"),
        ("missing_landing", "provisional", "provisional"),
    ],
)
def test_guard_reobserves_landing_after_release(device_type, fault, status, calibrated):
    device = device_type(fault=fault, policy=HostGuardPolicy(release_guard=True))
    placed, evidence = device.place()

    assert placed is (status == "pass")
    assert device.opened and evidence["released"] and device.calls[-1][0] == "move"
    assert device.observed_stages == ["preflight", "pre_release", "post_release"]
    assert [d["status"] for d in evidence["guard_decisions"]] == ["pass", "pass", status]
    assert all(not k.startswith("_") for d in evidence["guard_decisions"] for k in d)
    if isinstance(device, ContactDevice):
        assert evidence["verdict"]["status"] == calibrated


@pytest.mark.parametrize("device_type", [Device, ContactDevice])
def test_host_env_pin_requires_observations_even_without_a_binding(monkeypatch, device_type):
    monkeypatch.setenv("LONGMECH_RELEASE_GUARD", "on")
    device = device_type()
    placed, evidence = device.place()

    assert not placed and device.calls == []
    assert evidence["provisional"] and not evidence["released"]
    assert evidence["release_guard"]["stage"] == "preflight"


@pytest.mark.parametrize("device_type", [Device, ContactDevice])
def test_explicit_host_policy_takes_precedence_over_the_environment(monkeypatch, device_type):
    monkeypatch.setenv("LONGMECH_RELEASE_GUARD", "1")
    device = device_type(fault="preflight", policy=HostGuardPolicy(release_guard=False))
    placed, evidence = device.place()

    assert placed and device.opened and not device.observed_stages
    assert "release_guard" not in evidence


@pytest.mark.parametrize("name", ["release_guard", "upright_tol_deg", "policy"])
def test_agent_arguments_cannot_override_the_guard(name):
    policy = HostGuardPolicy(release_guard=True)
    device = ContactDevice(policy=policy)
    result = run_contract(device, {**CONTACT_ARGS, name: False}, log=False)

    assert not result["ok"] and name in result["error"] and device.calls == []
    with pytest.raises(TypeError, match=name):
        transfer(device, _object(), CAL, "right", TARGET[:2], **{name: False})


def test_transfer_stops_when_the_gripper_reports_the_object_is_still_held():
    class StuckGripperDevice(Device):
        def set_gripper(self, arm, cmd):
            self.calls.append(("grip", cmd))
            return SimpleNamespace(holding=True)

    device = StuckGripperDevice(policy=HostGuardPolicy(release_guard=True))
    placed, evidence = device.place()

    assert not placed and not evidence["released"]
    assert device.calls == [("move", device.KEEP), ("move", device.KEEP), ("grip", device.OPEN)]
    assert device.observed_stages == ["preflight", "pre_release"]


def test_guard_cannot_be_redirected_to_an_arm_other_than_the_bound_arm():
    device = ContactDevice(policy=HostGuardPolicy(release_guard=True))
    result = run_contract(device, {**CONTACT_ARGS, "arm": "left"}, log=False)

    assert not result["ok"] and "bound arm" in result["error"] and device.calls == []


def test_guard_decisions_are_in_the_contact_log(monkeypatch, tmp_path):
    path = tmp_path / "guard.jsonl"
    monkeypatch.setenv("LONGMECH_SERVE_LOG", str(path))
    device = ContactDevice(policy=HostGuardPolicy(release_guard=True))
    result = run_contract(device, CONTACT_ARGS)

    record = json.loads(path.read_text())
    assert result["placed"] and record["result"]["placed"]
    assert record["guard_decisions"] == result["guard_decisions"]
    assert record["release_guard"] == result["release_guard"]
    assert "release_guard" not in record["params"]


def test_guard_geometry_uses_wrist_axis_and_rotated_footprints():
    assert upright_axis_deg(DOWN) == 0
    assert upright_axis_deg(LEVEL) == 90
    assert upright_axis_deg(np.zeros((3, 3))) is None
    assert release_point((0.1, 0.2, 0.76), (0.0, 0.0, -2.0), 0.01) == pytest.approx(
        (0.1, 0.2, 0.75)
    )
    part = footprint_of(_object(x=0.14))
    seat = footprint_of(Sighting(True, TARGET, 0, 0.03, 0.12, 0.75))
    assert containment(part, seat)["inside"]
    assert not containment(part, seat, margin_m=0.025)["inside"]
    assert not containment(part, {**seat, "heading_deg": 90})["inside"]


@pytest.mark.parametrize(
    ("overrides", "status", "check_name"),
    [
        ({"opening": 0.0}, "refused", "holding"),
        ({"object_payload": _object(x=0.30)}, "refused", "in_footprint"),
        (
            {"receptacle_payload": Sighting(True, TARGET, 0, 0.01, 0.01, 0.75)},
            "provisional",
            "receptacle_footprint",
        ),
        (
            {"object_payload": {"measure": {"primary": {"valid": True}}}},
            "provisional",
            "object_footprint",
        ),
    ],
)
def test_release_predicates_do_not_infer_missing_geometry(overrides, status, check_name):
    decision = evaluate_release_guard(
        **(
            {
                "rotation": DOWN,
                "opening": 0.4,
                "release_xyz": TARGET,
                "object_payload": _object(),
                "receptacle_payload": _seat(),
                "object_prompt": "part",
                "receptacle_prompt": "seat",
            }
            | overrides
        )
    )

    assert decision["status"] == status
    checks = {check["name"]: check["status"] for check in decision["checks"]}
    assert checks[check_name] == ("fail" if status == "refused" else "unknown")


def test_release_and_landing_guards_obey_strong_kleene_order():
    # Observed physical violation (empty gripper) MUST return "refused" even when
    # object/receptacle perception and release pose are all missing ("unknown").
    release = evaluate_release_guard(
        rotation=None,
        opening=0.0,
        release_xyz=None,
        object_payload=None,
        receptacle_payload=None,
        object_prompt=None,
        receptacle_prompt=None,
    )
    assert release["status"] == "refused"
    assert release["needs"] == "grasp"
    assert "upright" in release["evidence_gap"]
    assert "receptacle_footprint" in release["evidence_gap"]

    # Observed tilt violation dominates missing receptacle footprint.
    tilted = evaluate_release_guard(
        rotation=LEVEL,
        opening=0.4,
        release_xyz=TARGET,
        object_payload=_object(),
        receptacle_payload=None,
        object_prompt="part",
        receptacle_prompt="seat",
    )
    assert tilted["status"] == "refused"
    assert tilted["needs"] == "upright"
    assert "receptacle_footprint" in tilted["evidence_gap"]

    # Landing guard: out-of-footprint violation dominates missing seat height.
    landing = evaluate_landing_guard(
        object_payload=_object(x=0.35),
        receptacle_footprint=footprint_of(_seat()),
        previous_footprint=None,
        seat_z=None,
        object_prompt="part",
    )
    assert landing["status"] == "refused"
    assert landing["needs"] == "in_footprint"
    assert "standing_shape" in landing["evidence_gap"]
    assert "above_seat" in landing["evidence_gap"]


def test_support_geometry_normalization_and_generic_inference():
    assert normalize_support_geometry(None) is None
    assert normalize_support_geometry("  CONTAINER ") is SupportGeometry.CONTAINER
    assert normalize_support_geometry(SupportGeometry.HANGING) is SupportGeometry.HANGING
    with pytest.raises(ValueError, match="support_geometry"):
        normalize_support_geometry("unknown_mode")

    assert resolve_support_geometry() is SupportGeometry.PLANAR
    assert resolve_support_geometry(cavity_depth_m=0.0) is SupportGeometry.PLANAR
    assert resolve_support_geometry(cavity_depth_m=0.14) is SupportGeometry.CONTAINER
    assert resolve_support_geometry(cavity_rim_z=0.90) is SupportGeometry.CONTAINER
    assert (
        resolve_support_geometry(receptacle_payload={"cavity_depth_m": 0.12})
        is SupportGeometry.CONTAINER
    )
    assert resolve_support_geometry(support_anchor_xyz=(0.1, 0.0, 0.95)) is SupportGeometry.HANGING
    assert resolve_support_geometry(engagement_distance_m=0.01) is SupportGeometry.HANGING
    assert resolve_support_geometry(contact_engaged=True) is SupportGeometry.HANGING
    assert (
        resolve_support_geometry(insertion_depth_m=0.015, contact_engaged=True)
        is SupportGeometry.SEATED_INSERTION
    )
    assert resolve_support_geometry(target_depth_m=0.02) is SupportGeometry.SEATED_INSERTION
    # Explicit geometry overrides inferred signals.
    assert (
        resolve_support_geometry(
            support_geometry="planar",
            cavity_depth_m=0.15,
            contact_engaged=True,
        )
        is SupportGeometry.PLANAR
    )


def test_cavity_containment_and_geometry_typed_guard_decisions():
    rim_z = 0.90
    cavity_depth = 0.15
    bin_sighting = Sighting(True, (0.1, 0.0, 0.825), 0.0, 0.14, 0.18, rim_z, {"views": 2})
    part = _object(x=0.11, width=0.04, top=0.86)
    res_in = cavity_containment(
        footprint_of(part),
        footprint_of(bin_sighting),
        (0.11, 0.0, 0.82),
        cavity_depth_m=cavity_depth,
    )
    assert res_in["inside_3d"] is True
    res_high = cavity_containment(
        footprint_of(part),
        footprint_of(bin_sighting),
        (0.11, 0.0, rim_z + CONTAINER_DROP_CLEARANCE_M + 0.05),
        cavity_depth_m=cavity_depth,
    )
    assert res_high["inside_3d"] is False
    assert res_high["height_ok"] is False

    # Container allows 90 deg tilt and interior cavity height.
    container_pass = evaluate_release_guard(
        rotation=LEVEL,
        opening=0.35,
        release_xyz=(0.11, 0.0, 0.80),
        object_payload=part,
        receptacle_payload=bin_sighting,
        object_prompt="part",
        receptacle_prompt="cavity",
        cavity_depth_m=cavity_depth,
    )
    assert container_pass["support_geometry"] == "container"
    assert container_pass["status"] == "pass"

    # Hanging allows horizontal wrist when near anchor with contact engagement.
    hanging_pass = evaluate_release_guard(
        rotation=LEVEL,
        opening=0.30,
        release_xyz=(0.10, 0.0, 0.95 + HANGING_ENGAGE_TOL_M * 0.5),
        object_payload=None,
        receptacle_payload=None,
        support_anchor_xyz=(0.10, 0.0, 0.95),
        contact_engaged=True,
    )
    assert hanging_pass["support_geometry"] == "hanging"
    assert hanging_pass["status"] == "pass"

    # Seated insertion allows horizontal wrist when depth within slack and contact engaged.
    seated_pass = evaluate_release_guard(
        rotation=LEVEL,
        opening=0.25,
        release_xyz=(0.10, 0.0, 0.82),
        object_payload=None,
        receptacle_payload=None,
        insertion_depth_m=0.020 - INSERTION_DEPTH_SLACK_M,
        target_depth_m=0.020,
        contact_engaged=True,
        lateral_error_m=0.001,
        axis_error_deg=1.0,
    )
    assert seated_pass["support_geometry"] == "seated_insertion"
    assert seated_pass["status"] == "pass"


def test_placement_guard_reraises_programming_errors_in_observer():
    def bad_attr(_stage, _arm, _xyz):
        raise AttributeError("view has no attribute pixel")

    def bad_type(_stage, _arm, _xyz):
        raise TypeError("unexpected operand type")

    def transient_runtime(_stage, _arm, _xyz):
        raise RuntimeError("transient camera frame drop")

    with pytest.raises(AttributeError, match="pixel"):
        PlacementGuard(HostGuardPolicy(release_guard=True), bad_attr).check_release(
            "preflight", "right", TARGET,
        )
    with pytest.raises(TypeError, match="unexpected"):
        PlacementGuard(HostGuardPolicy(release_guard=True), bad_type).check_release(
            "pre_release", "right", TARGET,
        )
    res = PlacementGuard(HostGuardPolicy(release_guard=True), transient_runtime).check_release(
        "preflight", "right", TARGET,
    )
    assert res["status"] == "provisional"


def test_planar_landing_accepts_thin_objects_and_rejects_flush_seat():
    seat_fp = footprint_of(_seat())
    held_fp = footprint_of(_object(top=TARGET[2] + 0.006))
    thin_pass = evaluate_landing_guard(
        object_payload=_object(top=TARGET[2] + 0.006),
        receptacle_footprint=seat_fp,
        previous_footprint=held_fp,
        seat_z=TARGET[2],
        object_prompt="coin",
    )
    assert thin_pass["status"] == "pass"

    flush_fail = evaluate_landing_guard(
        object_payload=_object(top=TARGET[2] + 0.002),
        receptacle_footprint=seat_fp,
        previous_footprint=held_fp,
        seat_z=TARGET[2],
        object_prompt="coin",
    )
    assert flush_fail["status"] == "refused"
    assert flush_fail["needs"] == "support_height"
    assert {c["name"]: c["status"] for c in flush_fail["checks"]}["above_seat"] == "fail"
