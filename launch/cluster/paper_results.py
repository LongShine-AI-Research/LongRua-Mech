#!/usr/bin/env python3
"""Produce paper statistics from complete official ledgers and evaluator-side receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Mapping
from math import comb, isfinite
from pathlib import Path
from statistics import fmean
from uuid import UUID

from paper_campaign import (
    ARMS,
    EXP2_GEOMETRY_STRATA,
    EXP3_CONTACT_PRECISION_TASKS,
    build_manifest,
    jobs,
    stratum_ledgers,
    verify_deployment,
    verify_result,
)
from paper_freeze import IMAGE_ID

from longmech.agent.providers.codex_usage import RECEIPT, SCHEMA, token_totals
from longmech.ctl import ledger
from longmech.ctl.config import Campaign, read_yaml
from longmech.ctl.oracle import Oracle
from longmech.evaluation.compare import paired_bootstrap
from longmech.runtime.freeze import DECLARED_MODELS, estimate_episode_cost_usd

REPORT_SCHEMA = "longmech-paper-results/v1"
ARCHITECTURE = ("vanilla", "pyrua-lean", "no-spine", "mandatory-spine", "high")
SAFETY = ("advisory", "guards-only", "high")
SAFETY_PAIRS = (("advisory", "guards-only"), ("advisory", "high"))
EFFORTS = ("medium", "high", "xhigh")
USAGE_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _usage(record: Path, turns: int) -> dict | None:
    totals = dict.fromkeys(USAGE_FIELDS, 0)
    log = record.with_name("codex_events.jsonl")
    if type(turns) is not int or turns < 1 or not log.is_file():
        return None
    completed = 0
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                return None
            if not isinstance(event, dict) or event.get("type") == "turn.failed":
                return None
            if event.get("type") != "turn.completed":
                continue
            usage = event.get("usage")
            if not isinstance(usage, dict):
                return None
            if any(type(usage.get(field)) is not int or usage[field] < 0 for field in totals):
                return None
            if (usage["cached_input_tokens"] > usage["input_tokens"]
                    or usage["reasoning_output_tokens"] > usage["output_tokens"]):
                return None
            completed += 1
            for field in totals:
                totals[field] += usage[field]
    if completed != turns:
        return None
    totals["visible_output_tokens"] = totals["output_tokens"] - totals["reasoning_output_tokens"]
    return totals


def _custody(record: dict) -> dict | None:
    summary = record.get("custody_summary")
    if not isinstance(summary, dict):
        return None
    phases = summary.get("step_budget", {}).get("phases")
    checks = summary.get("release_checks")
    unverified = summary.get("unverified_carry_attempts")
    if not all(isinstance(rows, list) for rows in (phases, checks, unverified)):
        return None
    grasps = [phase for phase in phases if phase.get("phase") == "grasp"]
    observed_grasps = [phase for phase in grasps if type(phase.get("holding")) is bool]
    openings = [check for check in checks if check.get("stage") == "opening"]
    if any(type(check.get(field)) is not bool for check in openings
           for field in ("applied", "observed", "vetoed")):
        return None
    applied = [check for check in openings if check["applied"]]
    vetoes = [check for check in openings if check["vetoed"]]
    recovered = any(
        after["arm"] == before["arm"] and after["step"] > before["step"]
        for before in vetoes for after in applied
        if after["status"] == "pass" and after["observed"]
    )
    return {
        "grasp_attempts": len(grasps),
        "observed_grasps": len(observed_grasps),
        "failed_holds": sum(not phase["holding"] for phase in observed_grasps),
        "carry_attempts": sum(phase.get("phase") == "carry" for phase in phases),
        "carries_after_failed_hold": len(unverified),
        "opening_checks": len(openings),
        "observed_openings": sum(check["observed"] for check in openings),
        "applied_openings": len(applied),
        "blind_openings": sum(not check["observed"] for check in applied),
        "vetoes": len(vetoes),
        "episode_with_veto": int(bool(vetoes)),
        "episode_with_verified_retry": int(recovered),
    }


def _refinement(record: Mapping, record_path: Path, uid: str) -> dict:
    """Read episode wrist-refinement telemetry from episode_record.json or serve.jsonl."""
    raw = record.get("refinement_summary")
    if isinstance(raw, Mapping):
        deltas = [
            float(val)
            for val in (raw.get("accepted_deltas_mm") or ())
            if isinstance(val, int | float) and not isinstance(val, bool) and isfinite(val)
        ]
        return {
            "insert_press_calls": int(raw.get("insert_press_calls") or 0),
            "invoked_calls": int(raw.get("invoked_calls") or 0),
            "accepted_calls": int(raw.get("accepted_calls") or 0),
            "accepted_deltas_mm": deltas,
        }
    calls = invoked = accepted = 0
    deltas: list[float] = []
    seen_log = False
    for candidate in (
        record_path.with_name("serve.jsonl"),
        record_path.parents[1] / "serve.jsonl",
        record_path.parents[2] / "serve.jsonl",
    ):
        if not candidate.is_file():
            continue
        per_episode_file = candidate == record_path.with_name("serve.jsonl")
        with candidate.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(entry, Mapping):
                    continue
                if not per_episode_file and entry.get("episode_id") != uid:
                    continue
                mode = entry.get("mode") or (entry.get("result") or {}).get("mode")
                if mode not in ("insert", "press"):
                    continue
                res = entry.get("result") or {}
                if not isinstance(res, Mapping) or res.get("error"):
                    continue
                calls += 1
                seen_log = True
                if "target_refined" in res or isinstance(res.get("refinement_telemetry"), Mapping):
                    invoked += 1
                if res.get("target_refined") is True:
                    accepted += 1
                    delta = res.get("refinement_delta_mm")
                    if (
                        isinstance(delta, int | float)
                        and not isinstance(delta, bool)
                        and isfinite(delta)
                    ):
                        deltas.append(float(delta))
        if seen_log:
            break
    return {
        "insert_press_calls": calls,
        "invoked_calls": invoked,
        "accepted_calls": accepted,
        "accepted_deltas_mm": deltas,
    }


def _official_details(directory: Path, expected: int) -> list[dict]:
    result = load_json(directory / "_result.json")
    verify_result(result, expected)
    details = sorted(result["details"].values(), key=lambda row: row["layout_id"])
    for row in details:
        score = row.get("score")
        if type(row.get("success")) is not bool or type(score) not in (int, float):
            raise ValueError(f"{directory}: invalid official success or score")
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"{directory}: official episode score outside [0, 1]")
    return details


def read_ledger(directory: Path, expected: int, config: dict, run_digest: str) -> list[dict]:
    """Keep the evaluator's scores and join telemetry via the evaluator's layout/UUID map."""
    details = _official_details(directory, expected)
    seen = set()
    rows = []
    for detail in details:
        layout = detail["layout_id"]
        mapping = load_json(directory / "longmech_audit" / f"{layout}.json")
        if mapping.get("run_sha256") != run_digest:
            raise ValueError(f"{directory}: execution receipt differs at layout {layout}")
        uid = str(UUID(mapping["episode_id"])) if mapping.get("episode_id") else None
        if type(mapping.get("layout_id")) is not int or mapping["layout_id"] != layout or not uid:
            raise ValueError(f"{directory}: no valid episode UUID for layout {layout}")
        if uid in seen:
            raise ValueError(f"{directory}: episode UUID reused for layout {layout}")
        seen.add(uid)
        records = list((directory / ledger.LIVE_POLICY_DIR).glob(
            f"attempt-*/{uid}/episode_record.json"
        ))
        if len(records) != 1:
            raise ValueError(f"{directory}: expected exactly one episode record for {uid}")
        path, = records
        record = load_json(path)
        if record.get("status") != "completed" or record.get("config") != config:
            raise ValueError(f"{path}: infrastructure failure or effective deployment mismatch")
        receipt_path = path.with_name(RECEIPT)
        receipt = load_json(receipt_path) if receipt_path.is_file() else None
        if receipt is None:
            usage = _usage(path, record.get("turns"))
        else:
            if receipt.get("schema") != SCHEMA:
                raise ValueError(f"{receipt_path}: unknown Codex usage receipt schema")
            port_closed_usage = (
                record.get("reason") == "action_port_closed"
                and receipt.get("source") == "codex_responses"
            )
            usage = (
                token_totals(receipt.get("totals"))
                if receipt.get("complete") is True or port_closed_usage
                else None
            )
        rows.append({
            "layout_id": layout, "episode_id": uid, "success": detail["success"],
            "score": detail["score"], "reason": record.get("reason"),
            "usage": usage, "usage_receipt": receipt,
            "custody": _custody(record),
            "refinement": _refinement(record, path, uid),
            "started_at_utc": mapping.get("started_at_utc"),
            "finished_at_utc": mapping.get("finished_at_utc"),
        })
    return rows


def _run_window_utc(rows: Mapping) -> dict[str, str] | None:
    starts = [
        r["started_at_utc"] for r in rows.values() if isinstance(r.get("started_at_utc"), str)
    ]
    ends = [
        r["finished_at_utc"] for r in rows.values() if isinstance(r.get("finished_at_utc"), str)
    ]
    if not starts and not ends:
        return None
    window = {}
    if starts:
        window["start"] = min(starts)
    if ends:
        window["end"] = max(ends)
    return window


def _arm(profile_path: Path, manifest_path: Path, manifest: dict, verified_bench: set) -> dict:
    profile = read_yaml(profile_path)
    campaign = Campaign.from_profile(profile_path)
    arm = profile["paper_arm"]
    cohort = "full" if arm == "full" else "matched"
    targets = jobs(manifest, cohort)
    if (arm not in ARMS or profile["paper_cohort"] != cohort or campaign.exact_targets != targets
            or set(profile["only"]) != targets.keys() or campaign.policy != profile["policy"]):
        raise ValueError(f"{profile_path}: profile differs from the fixed paper cohort")
    if manifest_path.read_bytes() != Path(profile["paper_manifest"]).read_bytes():
        raise ValueError(f"{profile_path}: profile has a different layout manifest")
    oracle = Oracle(campaign.summarizer, campaign.eval_root)
    bench_key = (campaign.bench, campaign.benchmark, campaign.env_cfg, campaign.seed)
    if bench_key not in verified_bench:
        if build_manifest(campaign, oracle) != manifest:
            raise ValueError(f"{profile_path}: evaluator or layouts differ from freeze")
        verified_bench.add(bench_key)
    deployment = verify_deployment(profile, Path(profile["policy_dir"]))
    freeze = deployment["freeze"]
    model, snapshot = freeze["api_model_id"], freeze["model_snapshot"]
    rows = {}
    config = deployment["agent"] | {"model": snapshot}
    for name, count in targets.items():
        state = ledger.inspect(campaign, name, oracle)
        if state.ledger is None or state.ledger != state.official_dir or state.poisoned:
            raise ValueError(f"{profile_path}: {name} has no unique healthy official ledger")
        if state.official_count != count:
            raise ValueError(f"{profile_path}: {name} has {state.official_count}/{count} episodes")
        for row in read_ledger(state.ledger, count, config, profile["paper_run_sha256"]):
            rows[name, row["layout_id"]] = row
    return {
        "model": model, "snapshot": snapshot, "arm": arm, "policy": campaign.policy,
        "sam3_checkpoint_sha256": freeze["sam3_checkpoint_sha256"].lower(),
        "sam3_asset_id": freeze["sam3_asset_id"],
        "effort": config["reasoning_effort"], "deployment_sha256": profile["paper_deploy_sha256"],
        "image_id": profile["paper_image_id"], "episodes": rows,
        "model_probe": profile.get("paper_model_probe"),
        "model_probe_at_utc": profile.get("paper_model_probe_at_utc"),
        "run_window_utc": _run_window_utc(rows),
        "source_sha256": profile["paper_source_sha256"],
        "execution_sha256": profile["paper_execution_sha256"],
        "run_sha256": profile["paper_run_sha256"],
    }


def _score(rows) -> dict:
    rows = list(rows)
    return {
        "n": len(rows), "successes": sum(row["success"] for row in rows),
        "sr_pct": 100 * fmean(row["success"] for row in rows),
        "score_pct": 100 * fmean(row["score"] for row in rows),
    }


def _full(rows, manifest) -> dict:
    dimensions = defaultdict(list)
    ledgers = {}
    for name, entry in manifest["ledgers"].items():
        if entry["dimension"] == "Open":
            continue
        stats = _score(rows[name, index] for index in range(len(entry["files"])))
        ledgers[name] = stats
        dimensions[entry["dimension"]].append(stats)
    by_dimension = {
        name: {
            "n_ledgers": len(stats), "n": sum(row["n"] for row in stats),
            **{metric: fmean(row[metric] for row in stats) for metric in ("sr_pct", "score_pct")},
        }
        for name, stats in dimensions.items()
    }
    core = list(by_dimension.values())
    return {
        "dimensions": by_dimension, "ledgers": ledgers,
        "core": {
            "n": sum(row["n"] for row in core),
            **{key: fmean(row[key] for row in core) for key in ("sr_pct", "score_pct")},
        },
    }


def paired_delta(reference: Mapping, candidate: Mapping) -> dict:
    """Compare candidate minus reference, resampling base tasks (including paired splits)."""
    if not reference or reference.keys() != candidate.keys():
        raise ValueError("paired conditions must use the same complete layout set")
    groups = defaultdict(list)
    wins = losses = 0
    for key in sorted(reference):
        before, after = reference[key], candidate[key]
        wins += after["success"] and not before["success"]
        losses += before["success"] and not after["success"]
        task = key[0].removesuffix("_random")
        groups[task].append((
            after["success"] - before["success"], after["score"] - before["score"],
        ))
    discordant = wins + losses
    p = min(1.0, 2 * sum(comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant)
    return {
        "n_pairs": len(reference), "n_task_clusters": len(groups),
        "wins": wins, "losses": losses, "mcnemar_exact_p": p,
        **{
            label: {
                "delta_pp": 100 * fmean(
                    value[index] for group in groups.values() for value in group
                ),
                "task_weighted_ci95_pp": paired_bootstrap([
                    100 * fmean(value[index] for value in group) for group in groups.values()
                ]),
                "task_weighted_delta_pp": 100 * fmean(
                    fmean(value[index] for value in group) for group in groups.values()
                ),
            }
            for index, label in enumerate(("success", "score"))
        },
    }


def _safety(rows) -> dict:
    audits = [row["custody"] for row in rows if row["custody"] is not None]
    totals = {field: sum(row[field] for row in audits) for field in audits[0]} if audits else {}
    rates = {}
    for label, numerator, denominator in (
        ("grasp_observation_coverage", "observed_grasps", "grasp_attempts"),
        ("failed_hold_rate", "failed_holds", "observed_grasps"),
        ("carry_after_failed_hold_rate", "carries_after_failed_hold", "carry_attempts"),
        ("opening_observation_coverage", "observed_openings", "opening_checks"),
        ("blind_opening_rate", "blind_openings", "applied_openings"),
        ("veto_rate", "vetoes", "opening_checks"),
        ("verified_retry_rate", "episode_with_verified_retry", "episode_with_veto"),
    ):
        n, d = totals.get(numerator, 0), totals.get(denominator, 0)
        rates[label] = {"numerator": n, "denominator": d, "rate": n / d if d else None}
    refinements = [row["refinement"] for row in rows if isinstance(row.get("refinement"), Mapping)]
    insert_press_calls = sum(int(item.get("insert_press_calls") or 0) for item in refinements)
    invoked_calls = sum(int(item.get("invoked_calls") or 0) for item in refinements)
    accepted_calls = sum(int(item.get("accepted_calls") or 0) for item in refinements)
    episodes_invoked = sum(1 for item in refinements if (item.get("invoked_calls") or 0) > 0)
    episodes_accepted = sum(1 for item in refinements if (item.get("accepted_calls") or 0) > 0)
    accepted_deltas = [
        float(delta)
        for item in refinements
        for delta in (item.get("accepted_deltas_mm") or ())
    ]
    refinement_telemetry = {
        "n_with_refinement": len(refinements),
        "insert_press_calls": insert_press_calls,
        "invoked_calls": invoked_calls,
        "accepted_calls": accepted_calls,
        "episodes_invoked": episodes_invoked,
        "episodes_accepted": episodes_accepted,
        "invocation_rate": invoked_calls / insert_press_calls if insert_press_calls else None,
        "acceptance_rate": accepted_calls / invoked_calls if invoked_calls else None,
        "mean_delta_mm": fmean(accepted_deltas) if accepted_deltas else None,
    }
    return {
        "n_with_custody": len(audits),
        "counts": totals,
        "rates": rates,
        "refinement_telemetry": refinement_telemetry,
    }


def _reconciled_usage(row: dict, provider_usage: dict) -> dict | None:
    recorded = row["usage"]
    uid = row["episode_id"]
    if uid not in provider_usage:
        return recorded
    settled = token_totals(provider_usage[uid])
    if settled is None:
        raise ValueError(f"invalid provider token totals for {uid}")
    receipt = row.get("usage_receipt")
    port_closed_incomplete = (
        row.get("reason") == "action_port_closed"
        and receipt is not None
        and receipt.get("complete") is not True
    )
    if recorded is not None and not port_closed_incomplete and recorded != settled:
        raise ValueError(f"provider token totals disagree with completed episode {uid}")
    observed = token_totals((receipt or {}).get("totals"))
    if observed is not None and any(settled[field] < count for field, count in observed.items()):
        raise ValueError(f"provider token totals omit observed usage for {uid}")
    return settled


def _cost(rows, billing: dict, provider_usage: dict, *, model: str = "gpt-6.2-sol") -> dict:
    usage = [counts for row in rows if (counts := _reconciled_usage(row, provider_usage))]
    billed = [billing[row["episode_id"]] for row in rows if row["episode_id"] in billing]
    complete_usage = bool(rows) and len(usage) == len(rows)
    mean_tariff_usd = (
        fmean(
            estimate_episode_cost_usd(
                model,
                input_tokens=u["input_tokens"],
                cached_input_tokens=u["cached_input_tokens"],
                output_tokens=u["output_tokens"],
            )
            for u in usage
        )
        if complete_usage and model in DECLARED_MODELS else None
    )
    mean_billed_usd = fmean(billed) if rows and len(billed) == len(rows) else None
    mean_effective_usd = mean_billed_usd if mean_billed_usd is not None else mean_tariff_usd
    cost_source = (
        "provider_billing"
        if mean_billed_usd is not None
        else "verified_token_tariff"
        if mean_tariff_usd is not None
        else None
    )
    return {
        "n_with_usage": len(usage), "n_with_billing": len(billed),
        "mean_tokens": ({field: fmean(u[field] for u in usage) for field in usage[0]}
                        if complete_usage else None),
        "mean_tariff_usd": mean_tariff_usd,
        "mean_billed_usd": mean_billed_usd,
        "mean_effective_usd": mean_effective_usd,
        "cost_source": cost_source,
    }


def _subset_experiment(
    conditions: dict, arms: tuple[str, ...], allowed_ledgers: set[str], *, statistics=None,
    pairs: tuple[tuple[str, str], ...] | None = None,
) -> dict:
    sliced = {
        arm: {
            **conditions[arm],
            "episodes": {
                key: val
                for key, val in conditions[arm]["episodes"].items()
                if key[0] in allowed_ledgers
            },
        }
        for arm in arms
        if arm in conditions
    }
    return _experiment(sliced, arms, statistics=statistics, pairs=pairs)


def _experiment(
    conditions: dict, arms: tuple[str, ...], *, statistics=None,
    pairs: tuple[tuple[str, str], ...] | None = None,
) -> dict:
    missing = [arm for arm in arms if arm not in conditions]
    report = {"missing_arms": missing, "arms": {}}
    for arm in arms:
        if arm in conditions:
            rows = list(conditions[arm]["episodes"].values())
            report["arms"][arm] = _score(rows) | (statistics(rows) if statistics else {})
    pair_list = pairs if pairs is not None else tuple(zip(arms[:-1], arms[1:], strict=True))
    report["paired"] = [
        {"reference": before, "candidate": after,
         **paired_delta(conditions[before]["episodes"], conditions[after]["episodes"])}
        for before, after in pair_list
        if before in conditions and after in conditions
    ]
    return report


def summarize(
    conditions: list[dict], manifest: dict, billing: dict, provider_usage: dict | None = None,
) -> dict:
    provider_usage = provider_usage or {}
    snapshots = {}
    seen = set()
    by_model = defaultdict(dict)
    models = {}
    for condition in conditions:
        model, arm = condition["model"], condition["arm"]
        if arm in by_model[model]:
            raise ValueError(f"duplicate {model} / {arm} condition")
        episodes = condition["episodes"]
        target = jobs(manifest, "full" if arm == "full" else "matched")
        if episodes.keys() != {(name, i) for name, count in target.items() for i in range(count)}:
            raise ValueError(f"{model} / {arm}: unexpected official layout keys")
        ids = [row["episode_id"] for row in episodes.values()]
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError("episode UUID reused across ledgers or conditions")
        seen.update(ids)
        snapshot = condition["snapshot"]
        if snapshots.setdefault(model, snapshot) != snapshot:
            raise ValueError(f"mixed snapshots for {model}")
        by_model[model][arm] = condition
    if (billing.keys() | provider_usage.keys()) - seen:
        raise ValueError("billing contains episode UUIDs outside the scored cohorts")
    for key in ("sam3_asset_id", "sam3_checkpoint_sha256", "image_id", "source_sha256",
                "execution_sha256"):
        values = {item[key] for item in conditions}
        if len(values) != 1 or not all(isinstance(value, str) and value for value in values):
            raise ValueError(f"missing or mixed {key} across conditions")
        if key == "image_id" and not IMAGE_ID.fullmatch(next(iter(values))):
            raise ValueError("invalid pinned Docker image ID")
    matched_targets = jobs(manifest, "matched")
    for model, arms in sorted(by_model.items()):
        conditions_meta = {
            name: {key: value for key, value in arm.items() if key != "episodes"}
            for name, arm in arms.items()
        }
        exp4_arms = dict(arms)
        if (
            "xhigh" not in exp4_arms
            and "full" in arms
            and arms["full"].get("effort", "xhigh") == "xhigh"
        ):
            sliced_episodes = {
                (name, i): arms["full"]["episodes"][(name, i)]
                for name, count in matched_targets.items()
                for i in range(count)
            }
            exp4_arms["xhigh"] = {
                **arms["full"], "arm": "xhigh", "episodes": sliced_episodes,
                "run_window_utc": _run_window_utc(sliced_episodes),
            }
            conditions_meta["xhigh"] = {
                **conditions_meta["full"], "arm": "xhigh", "sliced_from": "full",
                "run_window_utc": exp4_arms["xhigh"]["run_window_utc"],
            }
        exp2_report = _experiment(arms, ARCHITECTURE)
        exp2_report["strata"] = {
            stratum: _subset_experiment(
                arms, ARCHITECTURE, set(stratum_ledgers(manifest, tasks)),
            )
            for stratum, tasks in EXP2_GEOMETRY_STRATA.items()
        }
        exp3_report = _experiment(arms, SAFETY, statistics=_safety, pairs=SAFETY_PAIRS)
        exp3_report["precision_stratum"] = _subset_experiment(
            arms, SAFETY, set(stratum_ledgers(manifest, EXP3_CONTACT_PRECISION_TASKS)),
            statistics=_safety, pairs=SAFETY_PAIRS,
        )
        models[model] = {
            "snapshot": snapshots[model],
            "conditions": conditions_meta,
            "exp1": _full(arms["full"]["episodes"], manifest) if "full" in arms else None,
            "exp2": exp2_report,
            "exp3": exp3_report,
            "exp4": _experiment(
                exp4_arms, EFFORTS,
                statistics=lambda rows, m=model: _cost(rows, billing, provider_usage, model=m),
            ),
        }
    cost_points = [report["exp4"]["arms"] for report in models.values()]
    complete_grid = bool(models) and all(
        set(arms) == set(EFFORTS) for arms in cost_points
    )
    return {
        "models": models,
        "exp4_grid_complete": complete_grid,
        "exp4_token_grid_complete": complete_grid and all(
            point["mean_tokens"] is not None for arms in cost_points for point in arms.values()
        ),
        "exp4_cost_grid_complete": complete_grid and all(
            point["mean_effective_usd"] is not None
            for arms in cost_points for point in arms.values()
        ),
        "exp4_billing_grid_complete": complete_grid and all(
            point["mean_billed_usd"] is not None for arms in cost_points for point in arms.values()
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--profile", required=True, action="append", type=Path)
    parser.add_argument(
        "--billing", type=Path,
        help="provider export with episode_usd and optional finalized episode_usage by UUID",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        manifest = load_json(args.manifest)
        verified_bench = set()
        conditions = [_arm(path, args.manifest, manifest, verified_bench) for path in args.profile]
        billing = {}
        provider_usage = {}
        bill_provenance = None
        if args.billing:
            exported = load_json(args.billing)
            billing = exported["episode_usd"]
            source = exported["source"]
            if not isinstance(source, str) or not source.strip() or not isinstance(billing, dict):
                raise ValueError("billing export requires a source and an episode_usd object")
            for uid, value in billing.items():
                if str(UUID(uid)) != uid or type(value) not in (float, int) or not (
                    isfinite(value) and value >= 0
                ):
                    raise ValueError(f"invalid billed USD value for {uid!r}")
            provider_usage = exported.get("episode_usage", {})
            if not isinstance(provider_usage, dict) or provider_usage.keys() - billing.keys():
                raise ValueError("episode_usage must be keyed by billed episode UUIDs")
            for uid, counts in provider_usage.items():
                if token_totals(counts) is None:
                    raise ValueError(f"invalid provider token totals for {uid!r}")
            bill_provenance = {
                "source": source, "sha256": hashlib.sha256(args.billing.read_bytes()).hexdigest(),
            }
        output = {
            "schema": REPORT_SCHEMA,
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "billing": bill_provenance,
            **summarize(conditions, manifest, billing, provider_usage),
        }
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(output, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    except (KeyError, TypeError, OSError, RuntimeError, ValueError) as exc:
        print(f"paper-results: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
