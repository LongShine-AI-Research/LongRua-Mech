import itertools

import pytest

from longmech.evidence import (
    KLEENE_ORDER,
    Gate,
    evaluate,
    grasp_lift_bar_mm,
    observed,
    resolve_schema,
)
from longmech.evidence.schema import STATUSES


def test_gate_all_follows_strong_kleene_conjunction():
    assert KLEENE_ORDER == STATUSES == ("false", "provisional", "true")
    gate = Gate.all(Gate(True), Gate(False, "outside"), Gate(None, "unseen", ("support",)))
    assert gate.status == "false"
    assert gate.passed is False
    assert gate.evidence_gap == ("support",)
    assert "outside" in gate.reason
    assert not gate
    assert Gate.all().passed is True
    assert Gate.all(Gate(True), Gate(True)).passed is True
    assert Gate.all(Gate(True), Gate(False)).passed is False
    assert Gate.all(Gate(True), Gate(None, evidence_gap=("support",))).status == "provisional"

    # Full 3x3 strong Kleene truth table (false < provisional < true):
    # commutativity and associativity.
    rank = {False: 0, None: 1, True: 2}
    values = (False, None, True)
    for a, b in itertools.product(values, repeat=2):
        expected = min((a, b), key=rank.__getitem__)
        assert Gate.all(Gate(a), Gate(b)).passed is expected
        assert Gate.all(Gate(b), Gate(a)).passed is expected
    for a, b, c in itertools.product(values, repeat=3):
        lhs = Gate.all(Gate.all(Gate(a), Gate(b)), Gate(c)).passed
        rhs = Gate.all(Gate(a), Gate.all(Gate(b), Gate(c))).passed
        assert lhs is rhs is min((a, b, c), key=rank.__getitem__)


@pytest.mark.parametrize(
    ("pin", "lift_mm", "expected"),
    [(None, 3.0, "true"), ("3", 3.0, "true"), ("0.2", 0.445, "true"),
     ("0.2", 0.1465, "false")],
)
def test_grasp_lift_bar_is_frozen_without_a_host_pin(monkeypatch, pin, lift_mm, expected):
    monkeypatch.delenv("LONGMECH_CALIB_LIFT_BAR_MM", raising=False)
    if pin is not None:
        monkeypatch.setenv("LONGMECH_CALIB_LIFT_BAR_MM", pin)
    verdict = evaluate(
        "grasp",
        {"opening": 0.02, "lift": lift_mm},
        thresholds={"lift_min_mm": grasp_lift_bar_mm()},
    )
    assert verdict["status"] == expected
    assert verdict["evidence_gap"] == []
    assert f"lift_mm >= {pin or '3'}" in verdict["predicate"]


@pytest.mark.parametrize("value", [None, float("nan"), observed(float("inf"))])
def test_observed_contradiction_dominates_missing_channels(value):
    verdict = evaluate("place", {"support": False, "upright": value, "footprint": True})
    assert verdict["status"] == "false"
    assert verdict["evidence_gap"] == ["upright"]
    assert "evidence contradicts" in verdict["reason"]
    assert "missing evidence: upright" in verdict["reason"]


@pytest.mark.parametrize("value", [None, float("nan"), observed(float("inf"))])
def test_missing_channels_yield_provisional_only_without_contradictions(value):
    verdict = evaluate("place", {"support": True, "upright": value, "footprint": True})
    assert verdict["status"] == "provisional"
    assert verdict["evidence_gap"] == ["upright"]
    assert "missing evidence: upright" in verdict["reason"]


@pytest.mark.parametrize(
    ("mode", "schema", "channels", "thresholds"),
    [
        ("insert", "auto", {"depth": 25, "lateral": 2, "axis": 1}, {"depth_bar_mm": 25}),
        (
            "insert",
            "tight",
            {"depth": 25, "lateral": 2, "axis": 1, "contact": True, "pull": True},
            {"depth_bar_mm": 25},
        ),
        ("press", "auto", {"depth": 10, "contact": True}, {"depth_bar_mm": 10}),
        ("turn", "auto", {"turned": 87}, {"requested_deg": 90}),
        ("place", "auto", {"support": True, "upright": True, "footprint": True}, {}),
        ("place", "container", {"footprint": True, "cavity": True}, {}),
        ("place", "hanging", {"engagement": True, "contact": True}, {}),
        ("place", "seated_insertion", {"depth": 18, "contact": True}, {"depth_bar_mm": 18}),
    ],
)
def test_calibrated_schemas_confirm_observed_contracts(mode, schema, channels, thresholds):
    verdict = evaluate(resolve_schema(mode, schema), channels, thresholds=thresholds)
    assert verdict["status"] == "true"
    assert verdict["channels"] == list(channels)
    assert verdict["evidence_gap"] == []


@pytest.mark.parametrize(
    ("opening", "lift", "status", "gaps"),
    [
        (0.0, 3.0, "false", []),
        (0.009, None, "false", ["lift"]),
        (0.01, 3.0, "true", []),
        (0.899, 3.0, "true", []),
        (0.9, 3.0, "false", []),
        (0.4, 2.999, "false", []),
        (None, 3.0, "provisional", ["opening"]),
        (0.4, None, "provisional", ["lift"]),
    ],
)
def test_grasp_requires_observed_aperture_and_lift(opening, lift, status, gaps):
    verdict = evaluate("grasp", {"opening": opening, "lift": lift})
    assert verdict["status"] == status
    assert verdict["evidence_gap"] == gaps


@pytest.mark.parametrize("pin", ["-0.001", "3.001", "nan", "inf"])
def test_invalid_grasp_host_pin_is_rejected(monkeypatch, pin):
    monkeypatch.setenv("LONGMECH_CALIB_LIFT_BAR_MM", pin)
    with pytest.raises(ValueError, match=r"must be in \[0, 3\.0\]"):
        grasp_lift_bar_mm()


def test_mask_and_prompt_agreement_are_different_from_usable_geometry():
    from longmech.evidence import Detection, Sighting, as_detection, require

    assert Detection is Sighting
    sight = as_detection(
        {
            "found": True,
            "center_xyz": [0.1, 0.1, 0.7],
            "top_z": 0.74,
            "grasp_yaw": 90,
            "views": 2,
            "same_centroid_queries": ["part", "item"],
        }
    )
    assert sight.accept(min_views=2) == (True, "")
    with pytest.raises(LookupError, match="ambiguous"):
        require(sight)
    assert require(sight, allow_ambiguous=True) is sight
    with pytest.raises(LookupError, match="geometry"):
        require(as_detection({"found": True}))
    assert not as_detection({"found": True, "center_xyz": [0.1, 0.1]}).located


def test_fit_plane_and_measure_extent_use_the_observed_cloud():
    from longmech.evidence import fit_plane, measure_extent

    points = [(0, 0, 1), (0.02, 0, 1), (0, 0.06, 1), (0.02, 0.06, 1)]
    normal, offset = fit_plane(points)
    assert normal[:2] == pytest.approx((0, 0))
    assert abs(normal[2]) == pytest.approx(1)
    assert offset / normal[2] == pytest.approx(1)
    assert measure_extent(points, 90) == pytest.approx({"length_m": 0.06, "width_m": 0.02})
    with pytest.raises(ValueError, match="degenerate"):
        fit_plane([(0, 0, 0), (1, 1, 1), (2, 2, 2)])


def test_a_motion_near_miss_can_move_and_episode_end_does_not_negate_arrival():
    from longmech.evidence import did_move, verify_move

    miss = {"reached": False, "dist_to_target_m": 0.008, "path": "joint", "steps_used": 3}
    assert did_move(miss)
    assert not verify_move(miss).reached
    arrived = verify_move({"reached": True, "truncated": True})
    assert arrived.reached and arrived.truncated
    assert arrived.reason == ""
    assert not verify_move({"reached": True, "blocked": True}).reached


def test_budget_counts_real_actions_and_never_restores_spent_steps():
    from types import SimpleNamespace

    from longmech.evidence import Budget, budget_left, spent

    robo = SimpleNamespace(state=lambda: {"step": 30, "truncated": True})
    assert budget_left(robo, grip_result={"max_actions": 50}) == 20
    assert budget_left(robo, grip_result={"step_limit": 50}) is None
    assert budget_left(robo, action_budget=29) == 0
    assert budget_left(robo) is None
    budget = Budget(limit=7)
    assert spent(budget, 5) == 5 and budget.remaining == 2
    assert not budget.can_spend(3)
    used = {"used": 1}
    assert spent(used, 2) == 3
    with pytest.raises(ValueError):
        spent(used, -1)
    assert used == {"used": 3}


def test_locate_any_and_survey_preserve_reported_views():
    from longmech.evidence import locate_any, survey

    class Vision:
        def locate(self, prompt, *, camera, min_score):
            if prompt == "missing":
                return {"found": False}
            return {
                "found": True,
                "center_xyz": (0.1, 0.1, 0.77),
                "top_z": 0.79,
                "grasp_yaw": 45,
                "camera": camera,
                "score": min_score,
                "views": 1 if prompt == "part" else 2,
            }

    vision = Vision()
    det = locate_any(vision, ["part", "round part"], "wrist", min_score=0.4, min_views=2)
    assert (det.views, det.quality["camera"], det.score) == (2, "wrist", 0.4)
    assert not locate_any(vision, ["part", "missing"], min_views=2).found
    sightings = survey(vision, ["part", "missing"], cameras=("head", "wrist"))
    assert [s.quality["camera"] for s in sightings] == ["head", "wrist"]
    assert sightings[0].center_xyz == sightings[1].center_xyz


def test_grasp_verification_requires_a_measured_change_in_aperture():
    from longmech.evidence import verify_grasp

    assert not verify_grasp(None, 0.03, grip_result={"holding": True}).held
    result = {"holding": True, "width_m": 0.031}
    stuck = verify_grasp(None, 0.03, was_width_m=0.031, grip_result=result)
    assert not stuck.held and "width_unchanged_after_close" in stuck.reason
    held = verify_grasp(None, 0.03, was_width_m=0.08, grip_result=result)
    assert held.held and held.evidence["width_m"] == 0.031


def test_placement_uses_wrapped_bearing_only_when_measured():
    from longmech.evidence import Sighting, verify_placement

    det = Sighting(True, (0.1, 0, 0.77), -179, top_z=0.79)
    verdict = verify_placement(det, (0.1, 0), target_axis_deg=179)
    assert verdict.placed and verdict.evidence["axis_err"] == 2
    assert not verify_placement(det, (0.1, 0), target_axis_deg=160).placed
    missing_axis = Sighting(True, (0.1, 0, 0.77), top_z=0.79)
    verdict = verify_placement(missing_axis, (0.1, 0), target_axis_deg=179)
    assert not verdict.placed and verdict.reason == "no_placement_axis"
