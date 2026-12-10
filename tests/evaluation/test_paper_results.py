"""Regression coverage for the evaluator's on-disk publication inputs."""

import json
import sys
from pathlib import Path
from uuid import UUID

import pytest

LAUNCH = Path(__file__).resolve().parents[2] / "launch/cluster"
sys.path.insert(0, str(LAUNCH))
try:
    from paper_results import _cost, read_ledger
finally:
    sys.path.remove(str(LAUNCH))

RUN_SHA = "1" * 64


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def official_ledger(tmp_path):
    def episode(layout):
        uid = str(UUID(int=layout + 1))
        write_json(tmp_path / "longmech_audit" / f"{layout}.json", {
            "layout_id": layout, "episode_id": uid, "run_sha256": RUN_SHA,
        })
        # Attempt order deliberately disagrees with layout order.
        record = tmp_path / "_policy_runs" / f"attempt-{1 - layout}" / uid / "episode_record.json"
        write_json(record, {
            "status": "completed", "config": {"model": "test"}, "turns": 1,
            "custody_summary": {
                "step_budget": {"phases": [{"phase": "grasp", "holding": False}]},
                "release_checks": [], "unverified_carry_attempts": [],
            },
        })
        return record

    records = [episode(0), episode(1)]
    write_json(tmp_path / "_result.json", {
        "eval_time": 2,
        "details": {
            "0": {"layout_id": 1, "success": False, "score": 0.25},
            "1": {"layout_id": 0, "success": True, "score": 1.0},
        },
    })
    return tmp_path, records


def test_layout_join_keeps_official_results_when_usage_is_missing(official_ledger):
    directory, records = official_ledger
    records[0].with_name("codex_events.jsonl").write_text(json.dumps({
        "type": "turn.completed", "usage": {"input_tokens": 200, "cached_input_tokens": 80,
            "output_tokens": 120, "reasoning_output_tokens": 75},
    }) + "\n", encoding="utf-8")
    records[1].with_name("codex_events.jsonl").write_text(
        '{"type":"turn.started"}\n', encoding="utf-8",
    )
    first, second = read_ledger(directory, 2, {"model": "test"}, RUN_SHA)
    assert (first["layout_id"], first["success"], first["score"]) == (0, True, 1.0)
    assert first["usage"] == {
        "input_tokens": 200, "cached_input_tokens": 80, "output_tokens": 120,
        "visible_output_tokens": 45, "reasoning_output_tokens": 75,
    }
    assert (second["layout_id"], second["success"], second["score"]) == (1, False, 0.25)
    assert second["usage"] is None


def test_duplicate_episode_uuid_rejected(official_ledger):
    directory, _ = official_ledger
    write_json(directory / "longmech_audit/1.json", {
        "layout_id": 1, "episode_id": str(UUID(int=1)), "run_sha256": RUN_SHA,
    })
    with pytest.raises(ValueError, match="episode UUID reused"):
        read_ledger(directory, 2, {"model": "test"}, RUN_SHA)


def test_rejects_official_result_from_another_run(official_ledger):
    directory, _ = official_ledger
    with pytest.raises(ValueError, match="execution receipt differs"):
        read_ledger(directory, 2, {"model": "test"}, "2" * 64)


def test_interrupted_codex_turn_preserves_response_usage_without_claiming_completeness(
    official_ledger,
):
    from longmech.agent.providers.codex_usage import capture_usage

    directory, records = official_ledger
    path = records[0]
    home = path.parent / "codex-home"
    sessions = home / "sessions"
    sessions.mkdir(parents=True)
    event = {"type": "token_usage_record", "payload": {
        "response_id": "resp_first", "usage": {
            "input_tokens": 200, "cached_input_tokens": 80,
            "output_tokens": 120, "reasoning_output_tokens": 75,
        },
        "thread_token_usage": {
            "input_tokens": 200, "cached_input_tokens": 80,
            "output_tokens": 120, "reasoning_output_tokens": 75,
        },
    }}
    legacy = {"type": "event_msg", "payload": {"type": "token_count", "info": {
        "total_token_usage": event["payload"]["thread_token_usage"],
    }}}
    last = {"type": "token_usage_record", "payload": {
        "response_id": "resp_last", "usage": {
            "input_tokens": 100, "cached_input_tokens": 90,
            "output_tokens": 45, "reasoning_output_tokens": 15,
        },
        "thread_token_usage": {
            "input_tokens": 300, "cached_input_tokens": 170,
            "output_tokens": 165, "reasoning_output_tokens": 90,
        },
    }}
    (sessions / "rollout-test.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in (event, legacy, event, last)),
        encoding="utf-8",
    )
    path.with_name("codex_events.jsonl").write_text('{"type":"turn.started"}\n', encoding="utf-8")
    capture_usage(path.parent, home, exited_cleanly=False)
    first, _ = read_ledger(directory, 2, {"model": "test"}, RUN_SHA)
    assert first["usage"] is None
    assert first["usage_receipt"]["response_ids"] == ["resp_first", "resp_last"]
    assert first["usage_receipt"]["totals"] == {
        "input_tokens": 300, "cached_input_tokens": 170, "output_tokens": 165,
        "reasoning_output_tokens": 90, "visible_output_tokens": 75,
    }
    uid = first["episode_id"]
    bill = {uid: 0.25}
    partial = _cost([first], bill, {})
    assert partial["n_with_usage"] == 0 and partial["mean_tokens"] is None

    finalized = {uid: dict(input_tokens=340, cached_input_tokens=200,
                           output_tokens=200, reasoning_output_tokens=100)}
    reconciled = _cost([first], bill, finalized)
    assert reconciled["n_with_usage"] == reconciled["n_with_billing"] == 1
    assert reconciled["mean_tokens"]["visible_output_tokens"] == 100
    assert reconciled["mean_billed_usd"] == 0.25

    with pytest.raises(ValueError, match="omit observed usage"):
        _cost([first], bill, {uid: {**finalized[uid], "input_tokens": 299}})
    first["usage"] = reconciled["mean_tokens"] | {"input_tokens": 360}
    with pytest.raises(ValueError, match="disagree with completed episode"):
        _cost([first], bill, finalized)


def test_campaign_stratified_cohort_and_monotonic_vanilla():
    sys.path.insert(0, str(LAUNCH))
    try:
        from paper_campaign import ARMS, MATCHED_BASE_TASKS, STAGED_ARMS, jobs
    finally:
        sys.path.remove(str(LAUNCH))

    assert ARMS["vanilla"] == {
        "reasoning_effort": "high",
        "spine_policy": "none",
        "builtin_spine": False,
        "host_guards": False,
        "enable_refinement": False,
        "enable_servo_tools": False,
        "stepwise": True,
    }
    assert len(STAGED_ARMS) == 9
    assert "xhigh" not in STAGED_ARMS
    assert "xhigh" in ARMS

    manifest = json.loads((LAUNCH / "paper-layouts.json").read_text(encoding="utf-8"))
    full_jobs = jobs(manifest, "full")
    matched_jobs = jobs(manifest, "matched")
    assert len(full_jobs) == 46 and sum(full_jobs.values()) == 1700
    assert len(matched_jobs) == 24 and sum(matched_jobs.values()) == 240
    for key in (
        "insert_key",
        "build_tower",
        "hang_mugs",
        "hang_mugs_random",
        "fold_clothes",
        "fold_clothes_random",
    ):
        assert matched_jobs[key] == 10
    assert sum(len(v) for v in MATCHED_BASE_TASKS.values()) == 20


def test_summarize_slices_xhigh_from_full_and_supports_hybrid_cost():
    sys.path.insert(0, str(LAUNCH))
    try:
        from paper_campaign import ARMS, STAGED_ARMS, jobs
        from paper_results import summarize
    finally:
        sys.path.remove(str(LAUNCH))

    manifest = json.loads((LAUNCH / "paper-layouts.json").read_text(encoding="utf-8"))
    matched_targets = jobs(manifest, "matched")
    full_targets = jobs(manifest, "full")
    counter = iter(range(10_000, 99_999))

    def make_condition(model: str, snapshot: str, arm: str, targets: dict[str, int]):
        episodes = {}
        for task, count in targets.items():
            for i in range(count):
                uid = str(UUID(int=next(counter)))
                episodes[(task, i)] = {
                    "layout_id": i,
                    "episode_id": uid,
                    "success": i % 2 == 0,
                    "score": 1.0 if i % 2 == 0 else 0.5,
                    "usage": {
                        "input_tokens": 1_000_000,
                        "cached_input_tokens": 500_000,
                        "output_tokens": 100_000,
                        "visible_output_tokens": 20_000,
                        "reasoning_output_tokens": 80_000,
                    },
                    "usage_receipt": None,
                    "custody": {
                        "grasp_attempts": 1,
                        "observed_grasps": 1,
                        "failed_holds": 0,
                        "carry_attempts": 1,
                        "carries_after_failed_hold": 0,
                        "opening_checks": 1,
                        "observed_openings": 1,
                        "applied_openings": 1,
                        "blind_openings": 0,
                        "vetoes": 0,
                        "episode_with_veto": 0,
                        "episode_with_verified_retry": 0,
                    },
                    "refinement": (
                        {
                            "insert_press_calls": 1,
                            "invoked_calls": 1,
                            "accepted_calls": 1 if i % 2 == 0 else 0,
                            "accepted_deltas_mm": [3.5] if i % 2 == 0 else [],
                        }
                        if arm == "high" and task == "insert_key"
                        else {
                            "insert_press_calls": 0,
                            "invoked_calls": 0,
                            "accepted_calls": 0,
                            "accepted_deltas_mm": [],
                        }
                    ),
                    "started_at_utc": "2026-12-06T00:00:00Z",
                    "finished_at_utc": "2026-12-06T00:05:00Z",
                }
        return {
            "model": model,
            "snapshot": snapshot,
            "arm": arm,
            "policy": f"LongMech_{model}_{arm}",
            "sam3_checkpoint_sha256": "3" * 64,
            "sam3_asset_id": "facebook/sam3:sam3.pt",
            "effort": ARMS[arm].get("reasoning_effort", "xhigh"),
            "deployment_sha256": "4" * 64,
            "image_id": "sha256:" + "5" * 64,
            "episodes": episodes,
            "source_sha256": "6" * 64,
            "execution_sha256": "7" * 64,
            "run_sha256": "8" * 64,
        }

    conditions = []
    billing = {}
    for arm in STAGED_ARMS:
        targets = full_targets if arm == "full" else matched_targets
        conditions.append(make_condition("gpt-6.2-sol", "gpt-6.2-sol", arm, targets))

    summary = summarize(conditions, manifest, billing)
    assert summary["exp4_grid_complete"] is True
    assert summary["exp4_token_grid_complete"] is True
    assert summary["exp4_billing_grid_complete"] is False
    assert summary["exp4_cost_grid_complete"] is True

    sol_xhigh = summary["models"]["gpt-6.2-sol"]["exp4"]["arms"]["xhigh"]
    assert sol_xhigh["n"] == 240
    assert sol_xhigh["cost_source"] == "verified_token_tariff"
    assert sol_xhigh["mean_billed_usd"] is None
    assert sol_xhigh["mean_effective_usd"] == pytest.approx(2.05)
    assert summary["models"]["gpt-6.2-sol"]["conditions"]["xhigh"]["sliced_from"] == "full"

    sol_exp2 = summary["models"]["gpt-6.2-sol"]["exp2"]
    assert sol_exp2["strata"]["single_axis_rigid"]["arms"]["high"]["n"] == 110
    assert sol_exp2["strata"]["multi_axis_contact_nonprehensile"]["arms"]["high"]["n"] == 130
    sol_exp3 = summary["models"]["gpt-6.2-sol"]["exp3"]
    expected_exp3_pairs = [("advisory", "guards-only"), ("advisory", "high")]
    assert [
        (pair["reference"], pair["candidate"]) for pair in sol_exp3["paired"]
    ] == expected_exp3_pairs
    assert [
        (pair["reference"], pair["candidate"]) for pair in sol_exp3["precision_stratum"]["paired"]
    ] == expected_exp3_pairs
    assert sol_exp3["precision_stratum"]["arms"]["high"]["n"] == 70
    ref = sol_exp3["precision_stratum"]["arms"]["high"]["refinement_telemetry"]
    assert ref["insert_press_calls"] == 10
    assert ref["invoked_calls"] == 10
    assert ref["accepted_calls"] == 5
    assert ref["acceptance_rate"] == pytest.approx(0.5)
    assert ref["mean_delta_mm"] == pytest.approx(3.5)

    sys.path.insert(0, str(LAUNCH))
    try:
        from paper_campaign import deployment_for
    finally:
        sys.path.remove(str(LAUNCH))

    assert {
        arm: (
            cfg["agent"]["host_guards"],
            cfg["agent"]["enable_refinement"],
            cfg["freeze"]["pinned_env"]["LONGMECH_ADVISORY_GUARDS"],
        )
        for arm in ("full", "advisory", "guards-only", "high")
        for cfg in (deployment_for(arm, "gpt-6.2-sol", "gpt-6.2-sol", "3" * 64),)
    } == {
        "full": (False, True, "0"),
        "advisory": (False, False, "1"),
        "guards-only": (True, False, "0"),
        "high": (False, True, "0"),
    }


def test_stage_arm_copies_episode_loop_and_passes_verify_deployment(tmp_path):
    import argparse
    import hashlib

    import yaml

    sys.path.insert(0, str(LAUNCH))
    try:
        from paper_campaign import ADAPTER, stage_arm, verify_deployment
        from paper_freeze import LOCK_FIELDS
    finally:
        sys.path.remove(str(LAUNCH))

    manifest_path = LAUNCH / "paper-layouts.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    site_profile = yaml.safe_load((LAUNCH / "mech-profile.yml").read_text(encoding="utf-8"))
    profile_path = tmp_path / "site-profile.yml"
    profile_path.write_text(
        (LAUNCH / "mech-profile.yml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    digest = "a" * 64
    lock = {
        "image_id": "sha256:" + "b" * 64,
        "sam3": {"checkpoint_sha256": digest},
        "settings": {key: site_profile[key] for key in LOCK_FIELDS},
    }
    args = argparse.Namespace(
        profile=profile_path,
        manifest=manifest_path,
        prepare=tmp_path / "staged",
        arm="advisory",
        run_id="test01",
        model="gpt-6.2-sol",
        snapshot="gpt-6.2-sol",
        sam3_sha256=digest,
    )
    staged_profile_path = stage_arm(args, manifest, lock, "resp_test_123")
    staged_profile = yaml.safe_load(staged_profile_path.read_text(encoding="utf-8"))
    policy_dir = Path(staged_profile["policy_dir"])
    assert (policy_dir / "episode_loop.py").read_bytes() == (ADAPTER / "deploy.py").read_bytes()
    assert (policy_dir / "deploy.py").read_bytes() == (
        LAUNCH / "evaluator_deploy.py"
    ).read_bytes()
    assert staged_profile["paper_model_probe"] == "resp_test_123"
    assert isinstance(staged_profile["paper_model_probe_at_utc"], str)
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == staged_profile[
        "paper_manifest_sha256"
    ]
    assert staged_profile["only"] == sorted(staged_profile["only"])
    assert list(staged_profile["tasks"]["per_task_layouts"]) == staged_profile["only"]
    verify_deployment(staged_profile, policy_dir, check_host=False)


def test_read_ledger_accepts_port_closed_codex_responses_usage(official_ledger):
    directory, records = official_ledger
    totals = {
        "input_tokens": 300,
        "cached_input_tokens": 180,
        "output_tokens": 120,
        "reasoning_output_tokens": 50,
    }
    for idx, reason in enumerate(("action_port_closed", "finished")):
        rec_path = records[idx]
        rec_data = json.loads(rec_path.read_text(encoding="utf-8"))
        rec_data["reason"] = reason
        rec_path.write_text(json.dumps(rec_data), encoding="utf-8")
        write_json(rec_path.with_name("codex_usage.json"), {
            "schema": "longmech-codex-usage/v1",
            "complete": False,
            "response_ids": ["resp_1", "resp_2"],
            "source": "codex_responses",
            "totals": totals,
        })

    first, second = read_ledger(directory, 2, {"model": "test"}, RUN_SHA)
    assert first["usage"] is not None
    assert first["usage"]["input_tokens"] == 300
    assert second["usage"] is None
    res = _cost([first], {}, {})
    assert res["n_with_usage"] == 1 and res["cost_source"] == "verified_token_tariff"


def test_preregistered_strata_partition_and_refinement_fallback(official_ledger):
    sys.path.insert(0, str(LAUNCH))
    try:
        from paper_campaign import (
            EXP2_GEOMETRY_STRATA,
            EXP3_CONTACT_PRECISION_TASKS,
            MATCHED_BASE_TASKS,
            stratum_ledgers,
        )
    finally:
        sys.path.remove(str(LAUNCH))

    manifest = json.loads((LAUNCH / "paper-layouts.json").read_text(encoding="utf-8"))
    all_base = {task for tasks in MATCHED_BASE_TASKS.values() for task in tasks}
    single = set(EXP2_GEOMETRY_STRATA["single_axis_rigid"])
    multi = set(EXP2_GEOMETRY_STRATA["multi_axis_contact_nonprehensile"])
    assert not (single & multi)
    assert (single | multi) == all_base
    assert len(stratum_ledgers(manifest, EXP2_GEOMETRY_STRATA["single_axis_rigid"])) == 11
    l_multi = stratum_ledgers(
        manifest, EXP2_GEOMETRY_STRATA["multi_axis_contact_nonprehensile"],
    )
    assert len(l_multi) == 13
    assert len(stratum_ledgers(manifest, EXP3_CONTACT_PRECISION_TASKS)) == 7

    directory, records = official_ledger
    rec0 = json.loads(records[0].read_text(encoding="utf-8"))
    rec0["refinement_summary"] = {
        "insert_press_calls": 2,
        "invoked_calls": 2,
        "accepted_calls": 1,
        "accepted_deltas_mm": [2.4],
    }
    records[0].write_text(json.dumps(rec0), encoding="utf-8")

    uid1 = records[1].parent.name
    serve_log = directory / "_policy_runs" / "serve.jsonl"
    serve_log.write_text(
        "".join([
            json.dumps({
                "episode_id": uid1,
                "mode": "insert",
                "result": {
                    "mode": "insert",
                    "target_refined": True,
                    "refinement_delta_mm": 1.6,
                    "refinement_telemetry": {"status": "refined"},
                },
            }) + "\n",
            json.dumps({
                "episode_id": "00000000-0000-0000-0000-000000000099",
                "mode": "press",
                "result": {"mode": "press", "target_refined": True, "refinement_delta_mm": 9.9},
            }) + "\n",
        ]),
        encoding="utf-8",
    )

    first, second = read_ledger(directory, 2, {"model": "test"}, RUN_SHA)
    assert first["refinement"] == {
        "insert_press_calls": 2,
        "invoked_calls": 2,
        "accepted_calls": 1,
        "accepted_deltas_mm": [2.4],
    }
    assert second["refinement"] == {
        "insert_press_calls": 1,
        "invoked_calls": 1,
        "accepted_calls": 1,
        "accepted_deltas_mm": [1.6],
    }
