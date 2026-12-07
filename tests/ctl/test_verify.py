"""Conformance gates: each code must actually fire."""

from __future__ import annotations

import json

import pytest

from longmech.ctl import verify as verify_mod
from longmech.ctl.config import Campaign


def codes(violations) -> set[str]:
    return {v.code for v in violations}


def test_clean_task_has_no_violations(campaign: Campaign, oracle) -> None:
    assert verify_mod.check_task(campaign, "paired_task", oracle) == []


def test_shadowed_task_is_blocked(campaign: Campaign, oracle) -> None:
    found = verify_mod.check_task(campaign, "solo_task", oracle)
    assert {"I3_NOT_UNIQUE", "I3_DIR_MISMATCH", "I2_COUNT_MISMATCH"} <= codes(found)
    assert verify_mod.blocking(found)


def test_missing_result_is_not_a_violation(campaign: Campaign, oracle) -> None:
    assert verify_mod.check_task(campaign, "open_task", oracle) == []


def test_eval_time_mismatch_is_flagged(campaign: Campaign, oracle) -> None:
    ledger_dir = campaign.seed_dir_for("clean_small") / "mech-clean_small-l0-s0-g0-100"
    path = ledger_dir / "_result.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["eval_time"] = 1  # details still has 3
    path.write_text(json.dumps(data), encoding="utf-8")
    found = verify_mod.check_task(campaign, "clean_small", oracle)
    assert "I1_RESULT_EVAL_TIME" in codes(found)


def test_renumbered_details_keys_are_flagged(campaign: Campaign, oracle) -> None:
    ledger_dir = campaign.seed_dir_for("clean_small") / "mech-clean_small-l0-s0-g0-100"
    path = ledger_dir / "_result.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    details = data["details"]
    # drop position 1 -> keys 0,2 ; the summariser would still sort by key
    details.pop("1")
    data["eval_time"] = len(details)
    path.write_text(json.dumps(data), encoding="utf-8")
    found = verify_mod.check_task(campaign, "clean_small", oracle)
    assert "V7_KEYS" in codes(found)


def test_stale_manifest_is_flagged(campaign: Campaign, oracle) -> None:
    from longmech.ctl import ledger

    seed_dir = campaign.seed_dir_for("clean_small")
    ledger.write_manifest(
        seed_dir,
        {
            "run_id": "mech-clean_small-l0-s0-g0-100",
            "success_nums": 1,
            "fail_nums": 0,
            "details": {},
        },
    )
    found = verify_mod.check_task(campaign, "clean_small", oracle)
    assert "V5_MANIFEST" in codes(found)


def test_held_lease_is_a_warning(campaign: Campaign, oracle, tmp_path, monkeypatch) -> None:
    from longmech.ctl import ledger

    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    lease = ledger.Lease.for_task(campaign, "clean_small").acquire()
    try:
        found = verify_mod.check_task(campaign, "clean_small", oracle)
    finally:
        lease.release()
    assert "V6_LEASE_HELD" in codes(found)
    assert not verify_mod.blocking(found)


def test_require_refuses_to_start(campaign: Campaign, oracle) -> None:
    found = verify_mod.check_task(campaign, "solo_task", oracle)
    with pytest.raises(SystemExit):
        verify_mod.require(found, "to run a pass")


def test_render_is_human_readable(campaign: Campaign, oracle) -> None:
    found = verify_mod.check_task(campaign, "solo_task", oracle)
    text = verify_mod.render(found)
    assert "I3_NOT_UNIQUE" in text
