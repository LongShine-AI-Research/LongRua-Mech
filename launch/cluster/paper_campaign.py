#!/usr/bin/env python3
"""Plan and verify the paper's seed-0 full and matched RoboDojo evaluations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from paper_freeze import (
    canonical_sha256,
    execution_lock,
    gateway_key,
    probe_model,
    run_sha256,
    verify_execution,
)
from paper_lean_sources import (
    LEAN_DIRNAME,
    read_lean_archive,
    stage_lean_source,
    verify_lean_directory,
)

from longmech.agent.config import AgentConfig
from longmech.ctl import ledger
from longmech.ctl.config import Campaign, read_yaml
from longmech.ctl.oracle import Oracle
from longmech.ctl.target import official_targets, ordered_layout_files
from longmech.runtime.freeze import validate_deployment_freeze

MATCHED_BASE_TASKS = {
    "Precision": (
        "build_tower", "deposit_coin", "fasten_screws", "insert_key",
        "insert_tubes", "play_Xylophone", "plug_in_charger", "pour_balls_into_vase",
    ),
    "Generalization": (
        "fold_clothes", "hang_mugs", "pack_objects_into_box", "push_T",
    ),
    "Long-Horizon": (
        "classify_objects", "fill_pen_holder", "organize_table", "put_bottles_into_dustbin",
    ),
    "Memory": (
        "cover_blocks", "imitate_sorting_sequence", "press_by_number", "swap_blocks",
    ),
}
# POST-EVALUATION STATISTICAL STRATIFICATION ONLY — NEVER IMPORTED OR READ BY POLICY SERVER
# (isolated from src/longmech and integrations/xpolicylab; enforced by check_boundary.py).
# Pre-registered Exp-2 geometry partition (Eq. UseSpine: R vs. ¬R = M ∨ D ∨ N ∨ C).
EXP2_GEOMETRY_STRATA: dict[str, tuple[str, ...]] = {
    "single_axis_rigid": (
        "classify_objects", "cover_blocks", "deposit_coin", "fill_pen_holder",
        "imitate_sorting_sequence", "insert_tubes", "organize_table", "play_Xylophone",
        "press_by_number", "put_bottles_into_dustbin", "swap_blocks",
    ),
    "multi_axis_contact_nonprehensile": (
        "build_tower", "fasten_screws", "fold_clothes", "hang_mugs", "insert_key",
        "pack_objects_into_box", "plug_in_charger", "pour_balls_into_vase", "push_T",
    ),
}
# Pre-registered Exp-3 contact-precision stratum (insert / press / turn tasks).
EXP3_CONTACT_PRECISION_TASKS: tuple[str, ...] = (
    "deposit_coin", "fasten_screws", "insert_key", "insert_tubes",
    "play_Xylophone", "plug_in_charger", "press_by_number",
)
MATCHED_EPISODES = 10
SCHEMA = "longmech-paper-layouts/v1"
REPO = Path(__file__).resolve().parents[2]
ADAPTER = REPO / "integrations/xpolicylab/LongMech"
EVALUATOR_WRAPPER = Path(__file__).with_name("evaluator_deploy.py")
LEAN_MODEL = Path(__file__).with_name("paper_lean_model.py")
MATCHED_EFFORT = {"reasoning_effort": "high"}
ARMS = {
    "full": {},
    "vanilla": MATCHED_EFFORT | {
        "spine_policy": "none", "builtin_spine": False, "host_guards": False,
        "enable_refinement": False, "enable_servo_tools": False, "stepwise": True,
    },
    "pyrua-lean": MATCHED_EFFORT | {
        "spine_policy": "none", "builtin_spine": False, "host_guards": False,
        "enable_refinement": False, "enable_servo_tools": False,
    },
    "no-spine": MATCHED_EFFORT | {
        "spine_policy": "none", "builtin_spine": False, "host_guards": False,
    },
    "mandatory-spine": MATCHED_EFFORT | {"spine_policy": "strict", "host_guards": False},
    "advisory": MATCHED_EFFORT | {"host_guards": False, "enable_refinement": False},
    "guards-only": MATCHED_EFFORT | {"host_guards": True, "enable_refinement": False},
    "medium": {"reasoning_effort": "medium", "host_guards": False},
    "high": MATCHED_EFFORT | {"host_guards": False, "enable_refinement": True},
    "high-full": {"reasoning_effort": "high", "host_guards": False},
    "xhigh": {"reasoning_effort": "xhigh", "host_guards": False},
}
# Stage 9 non-redundant arms; Exp-4 xhigh is sliced on the exact 240 matched layouts from full.
STAGED_ARMS = (
    "full", "vanilla", "pyrua-lean", "no-spine", "mandatory-spine",
    "advisory", "guards-only", "medium", "high",
)
KIT_NDC = " ".join(
    f"--/rtx/dataWindowNDC/{i}={value}" for i, value in enumerate((0.0, 0.0, 1.0, 1.0))
)


def build_manifest(campaign: Campaign, oracle: Oracle) -> dict:
    if (campaign.benchmark, campaign.env_cfg, campaign.seed) != ("RoboDojo", "arx_x5", 0):
        raise ValueError("the paper cohort is fixed to RoboDojo / arx_x5 / seed 0")
    dimensions = oracle.dimensions()
    sizes = {name: len(tasks) for name, tasks in dimensions.items()}
    if sizes != {"Generalization": 12, "Precision": 8, "Long-Horizon": 8, "Memory": 6, "Open": 8}:
        raise ValueError(f"unexpected official dimension sizes: {sizes}")

    targets = {
        target.task: target
        for target in official_targets(campaign.layout_root, campaign.task_yml, oracle)
    }
    expected = {
        "Generalization": 600, "Precision": 400, "Long-Horizon": 400,
        "Memory": 300, "Open": 400,
    }
    rows = {}
    for dimension, tasks in dimensions.items():
        expected_matched = set(MATCHED_BASE_TASKS.get(dimension, ()))
        missing = sorted(expected_matched - set(tasks))
        if missing:
            raise ValueError(f"{dimension}: missing pre-registered matched tasks: {missing}")
        dimension_total = 0
        for task in tasks:
            names = (task, f"{task}_random") if dimension == "Generalization" else (task,)
            for name in names:
                if name not in targets:
                    raise ValueError(f"missing official layouts for {name}")
                target = targets[name]
                if target.target != target.need:
                    raise ValueError(f"{name}: {target.evidence()}")
                files = ordered_layout_files(campaign.layout_root, name)[:target.target]
                dimension_total += len(files)
                digest = hashlib.sha256()
                for file in files:
                    digest.update(file.name.encode("utf-8") + b"\0")
                    digest.update(hashlib.sha256(file.read_bytes()).digest())
                rows[name] = {
                    "dimension": dimension,
                    "files": [file.name for file in files],
                    "files_sha256": digest.hexdigest(),
                    "matched_count": MATCHED_EPISODES if task in expected_matched else 0,
                }
        if dimension_total != expected[dimension]:
            raise ValueError(f"{dimension}: expected {expected[dimension]} episodes")

    matched_ledgers = sum(1 for row in rows.values() if row["matched_count"])
    if (len(rows) != 54 or matched_ledgers != 24
            or sum(row["matched_count"] for row in rows.values()) != 240):
        raise ValueError("unexpected full or matched cohort size")
    inputs = (
        campaign.summarizer,
        campaign.task_yml,
        campaign.bench / "env/seed_manager/seed_manager.py",
        campaign.bench / "src/eval_client/eval_env.py",
    )
    return {
        "schema": SCHEMA,
        "benchmark": campaign.benchmark,
        "embodiment": campaign.env_cfg,
        "seed": campaign.seed,
        "evaluator_sha256": {
            str(path.relative_to(campaign.bench)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in inputs
        },
        "ledgers": rows,
    }


def jobs(manifest: dict, cohort: str) -> dict[str, int]:
    if cohort == "full":
        return {
            task: len(row["files"]) for task, row in manifest["ledgers"].items()
            if row["dimension"] != "Open"
        }
    if cohort != "matched":
        raise ValueError(f"unknown cohort {cohort!r}")
    return {
        task: row["matched_count"] for task, row in manifest["ledgers"].items()
        if row["matched_count"]
    }


def jobs_text(targets: Mapping[str, int]) -> str:
    return "".join(f"{task} {count}\n" for task, count in sorted(targets.items()))


def stratum_ledgers(
    manifest: Mapping[str, Any], base_tasks: tuple[str, ...],
) -> tuple[str, ...]:
    """Return sorted matched ledger names belonging to the declared base-task partition."""
    allowed = frozenset(base_tasks)
    return tuple(
        sorted(
            name
            for name, row in manifest["ledgers"].items()
            if row.get("matched_count") and name.removesuffix("_random") in allowed
        )
    )


def deployment_for(arm: str, model: str, snapshot: str, sam3_sha256: str) -> dict:
    deployment = read_yaml(ADAPTER / "deploy.yml")
    config = AgentConfig(**(deployment["agent"] | ARMS[arm] | {"model": model}))
    deployment["agent"] = asdict(config)
    deployment["freeze"].update(
        profile_role="submission" if arm == "full" else "ablation",
        api_model_id=model,
        model_snapshot=snapshot,
        reasoning_effort=config.reasoning_effort,
        sam3_checkpoint_sha256=sam3_sha256,
    )
    deployment["freeze"]["pinned_env"].update(
        LONGMECH_RELEASE_GUARD="0",
        LONGMECH_ADVISORY_GUARDS="1" if arm == "advisory" else "0",
    )
    validate_deployment_freeze(deployment, require_locked=True, env={
        **deployment["freeze"]["pinned_env"], "OPENAI_API_KEY": "at-launch",
        "LONGMECH_RESULT_DIR": "at-launch",
    })
    return deployment


def source_sha256() -> str:
    digest = hashlib.sha256()
    paths = [REPO / "pyproject.toml", ADAPTER / "deploy.yml"]
    for root in (REPO / "src/longmech", ADAPTER, REPO / "launch/cluster"):
        paths.extend(path for path in root.rglob("*") if path.suffix in {".py", ".sh", ".md"})
    for path in sorted(paths):
        if path.is_file():
            digest.update(str(path.relative_to(REPO)).encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def stage_arm(
    args: argparse.Namespace, manifest: dict, lock: dict, probe: str,
    lean_sources: dict[str, bytes] | None = None,
) -> Path:
    if not all((args.run_id, args.model, args.snapshot, args.sam3_sha256)):
        raise ValueError("--prepare needs --run-id, --model, --snapshot and --sam3-sha256")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", args.run_id):
        raise ValueError("--run-id must be a short alphanumeric identifier")
    cohort = "full" if args.arm in ("full", "high-full") else "matched"
    task_targets = jobs(manifest, cohort)
    deployment = deployment_for(args.arm, args.model, args.snapshot, args.sam3_sha256)
    profile = read_yaml(args.profile)
    model_name = re.sub(r"[^A-Za-z0-9_]+", "_", args.model.removeprefix("gpt-6.2-")).strip("_")
    policy = f"LongMech_{args.run_id}_{model_name}_{args.arm.replace('-', '_')}"
    state = args.prepare.resolve() / policy
    deploy_dir = state / "policy" / policy
    if args.arm == "pyrua-lean" and not lean_sources:
        raise ValueError("--lean-source is required for the PyRUA-Lean condition")
    deployment["policy_name"] = policy
    deployment["freeze"]["policy_name_hygiene"] = "Keep the evaluation ledger name unique."
    profile.pop("model", None)
    profile.update(
        policy=policy, policy_dir=str(deploy_dir), exact_layouts=True, require_freeze=1,
        only=sorted(task_targets), tasks={"per_task_layouts": dict(sorted(task_targets.items()))},
        kit_ndc=KIT_NDC,
        paper_cohort=cohort, paper_manifest=str(args.manifest.resolve()),
        paper_source_sha256=source_sha256(), paper_arm=args.arm,
        paper_execution=lock, paper_image_id=lock["image_id"],
        paper_execution_sha256=canonical_sha256(lock), paper_model_probe=probe,
        paper_model_probe_at_utc=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        paper_manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
    )
    deploy_text = yaml.safe_dump(deployment, sort_keys=False)
    profile["paper_deploy_sha256"] = hashlib.sha256(deploy_text.encode()).hexdigest()
    profile["paper_run_sha256"] = run_sha256(profile)
    # A retry uses the existing prepared directory. A new condition gets a new ledger name.
    state.mkdir(parents=True)
    deploy_dir.mkdir(parents=True)
    for path in ADAPTER.iterdir():
        if path.is_file() and not (path.name.startswith("deploy.") and path.suffix == ".yml"):
            name = "episode_loop.py" if path.name == "deploy.py" else path.name
            source = LEAN_MODEL if name == "model.py" and args.arm == "pyrua-lean" else path
            shutil.copy2(source, deploy_dir / name)
    if args.arm == "pyrua-lean":
        stage_lean_source(deploy_dir / LEAN_DIRNAME, lean_sources)
    shutil.copy2(EVALUATOR_WRAPPER, deploy_dir / "deploy.py")
    (deploy_dir / "deploy.yml").write_text(deploy_text, encoding="utf-8")
    (state / "jobs.txt").write_text(jobs_text(task_targets), encoding="utf-8")
    path = state / "profile.yml"
    path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    return path


def verify_launch(profile_path: Path, manifest: dict, queue: Path) -> None:
    profile = read_yaml(profile_path)
    campaign = Campaign.from_profile(profile_path)
    expected = jobs(manifest, profile["paper_cohort"])
    if campaign.policy != profile["policy"] or not campaign.exact_layouts:
        raise ValueError("paper launch has a different policy or lacks exact layout matching")
    if (campaign.exact_targets != expected
            or queue.read_text(encoding="utf-8") != jobs_text(expected)):
        raise ValueError("paper queue differs from the fixed cohort")
    verify_deployment(profile, Path(profile["policy_dir"]), check_host=True)


def verify_deployment(profile: dict, policy_dir: Path, *, check_host: bool = False) -> dict:
    verify_execution(profile, check_host=check_host)
    if run_sha256(profile) != profile["paper_run_sha256"]:
        raise ValueError("paper run parameters differ from the prepared run")
    manifest_path = Path(profile["paper_manifest"])
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != profile["paper_manifest_sha256"]:
        raise ValueError("layout manifest differs from the prepared paper run")
    if profile["paper_source_sha256"] != source_sha256():
        raise ValueError("LongMech source differs from the prepared paper run")
    if policy_dir.resolve() != Path(profile["policy_dir"]).resolve():
        raise ValueError("policy directory differs from the prepared paper run")
    deploy = policy_dir / "deploy.yml"
    if hashlib.sha256(deploy.read_bytes()).hexdigest() != profile["paper_deploy_sha256"]:
        raise ValueError("deployment differs from the prepared paper run")
    if EVALUATOR_WRAPPER.read_bytes() != (policy_dir / "deploy.py").read_bytes():
        raise ValueError("deployed evaluator wrapper differs from source")
    for source in ADAPTER.iterdir():
        name = "episode_loop.py" if source.name == "deploy.py" else source.name
        if name == "model.py" and profile["paper_arm"] == "pyrua-lean":
            source = LEAN_MODEL
        if source.suffix in {".py", ".sh"} and source.read_bytes() != (
            policy_dir / name
        ).read_bytes():
            raise ValueError(f"deployed adapter differs from source: {source.name}")
    if profile["paper_arm"] == "pyrua-lean":
        verify_lean_directory(policy_dir / LEAN_DIRNAME)
    deployment = read_yaml(deploy)
    freeze = deployment["freeze"]
    if freeze["sam3_checkpoint_sha256"].lower() != profile["paper_execution"]["sam3"][
        "checkpoint_sha256"
    ]:
        raise ValueError("deployment SAM 3 digest differs from the pinned endpoint")
    canonical = deployment_for(
        profile["paper_arm"], freeze["api_model_id"], freeze["model_snapshot"],
        freeze["sam3_checkpoint_sha256"],
    )
    canonical["policy_name"] = profile["policy"]
    canonical["freeze"]["policy_name_hygiene"] = "Keep the evaluation ledger name unique."
    if deployment != canonical:
        raise ValueError("deployment does not match the declared paper condition")
    return deployment


def verify_result(result: Mapping, expected_count: int) -> None:
    """IDs are numeric-sort positions (0..N-1), irrespective of file suffix gaps."""
    if violation := ledger.layout_prefix_violation(dict(result), expected_count):
        raise ValueError(violation)
    if result["eval_time"] != expected_count:
        raise ValueError(f"expected {expected_count} episodes, got {result['eval_time']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--write", action="store_true", help="create manifest and both jobs files")
    parser.add_argument("--verify-results", choices=("full", "matched"))
    parser.add_argument("--prepare", type=Path, help="stage one arm under this output directory")
    arm = parser.add_mutually_exclusive_group()
    arm.add_argument("--arm", choices=ARMS, default="full")
    arm.add_argument("--all-arms", action="store_true", help="stage all 9 non-redundant arms")
    parser.add_argument("--run-id")
    parser.add_argument("--model")
    parser.add_argument("--snapshot")
    parser.add_argument("--sam3-sha256")
    parser.add_argument("--lean-source", type=Path, help="git archive of the pinned Lean source")
    parser.add_argument("--verify-launch", type=Path, metavar="JOBS_FILE")
    args = parser.parse_args()
    try:
        campaign = Campaign.from_profile(args.profile)
        oracle = Oracle(campaign.summarizer, campaign.eval_root)
        manifest = build_manifest(campaign, oracle)
        if args.write and not args.manifest.exists():
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            with args.manifest.open("x", encoding="utf-8") as stream:
                json.dump(manifest, stream, indent=2, sort_keys=True)
                stream.write("\n")
        if json.loads(args.manifest.read_text(encoding="utf-8")) != manifest:
            raise ValueError("official evaluator or layout files differ from the stored manifest")
        for cohort in ("full", "matched"):
            targets = jobs(manifest, cohort)
            if args.write:
                queue = args.manifest.with_name(f"{cohort}.jobs.txt")
                queue.write_text(jobs_text(targets), encoding="utf-8")
            print(f"{cohort}: {len(targets)} ledgers, {sum(targets.values())} episodes")
        if args.prepare:
            if not all((args.run_id, args.model, args.snapshot, args.sam3_sha256)):
                raise ValueError("--prepare needs --run-id, --model, --snapshot and --sam3-sha256")
            profile = read_yaml(args.profile)
            if campaign.bench != Path(profile["bench"]):
                raise ValueError("set the benchmark path in the paper profile")
            names = STAGED_ARMS if args.all_arms else (args.arm,)
            lean_sources = None
            if "pyrua-lean" in names:
                if args.lean_source is None:
                    raise ValueError("--lean-source is required for the PyRUA-Lean condition")
                lean_sources = read_lean_archive(args.lean_source)
            efforts = {
                deployment_for(name, args.model, args.snapshot, args.sam3_sha256)["agent"][
                    "reasoning_effort"
                ]
                for name in names
            }
            lock = execution_lock(profile, args.sam3_sha256.lower())
            key = gateway_key(profile)
            probes = {
                effort: probe_model(profile["base_url"], key, args.snapshot, effort)
                for effort in sorted(efforts)
            }
            for name in names:
                args.arm = name
                effort = deployment_for(name, args.model, args.snapshot, args.sam3_sha256)[
                    "agent"
                ]["reasoning_effort"]
                print(stage_arm(args, manifest, lock, probes[effort], lean_sources))
        if args.verify_launch:
            verify_launch(args.profile, manifest, args.verify_launch)
        if args.verify_results:
            failures = []
            for task, count in jobs(manifest, args.verify_results).items():
                state = ledger.inspect(campaign, task, oracle)
                try:
                    official = state.official_dir
                    if official is None or state.ledger != official or state.poisoned:
                        raise ValueError("no unique healthy official ledger")
                    verify_result(ledger.read_result(official), count)
                except ValueError as exc:
                    failures.append(f"{task}: {exc}")
            if failures:
                raise ValueError("\n".join(failures))
            print(f"{campaign.policy}: verified exact {args.verify_results} cohort")
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        print(f"paper_campaign: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
