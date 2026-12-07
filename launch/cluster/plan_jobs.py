#!/usr/bin/env python3
"""Resolve which tasks a campaign runs, and how many layouts each one gets.

RoboDojo's ``SeedManager`` walks a task's layout files from the first one and
stops once ``eval_num`` episodes have been recorded, so "which layouts" can only
mean *how many of them, counted from the start* — an arbitrary subset is not
expressible without patching the upstream evaluator.

Two independent caps bound that number, and both silently shrink the request:

1. the layout files that exist on disk under
   ``Assets/Eval_Layout/<benchmark>/<env_cfg>/<seed>/<task>_<n>.json``;
2. the per-task ``eval_nums`` in ``task/<benchmark>/config/_task.yml``, which
   ``src/eval_client/main.py`` applies as ``eval_num = min(EVAL_NUM, eval_nums)``.

This module resolves the profile against both caps and prints the number of
episodes that will actually be recorded, so a campaign cannot advertise 50 and
quietly deliver 10.  It writes ``jobs.txt`` in the ``<task> <count>`` form that
``slot_worker.sh`` reads, and exits non-zero when a request cannot be satisfied.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from longmech.ctl import ledger
from longmech.ctl.config import Campaign, read_yaml
from longmech.ctl.oracle import Oracle, OracleError
from longmech.ctl.target import (
    cap_for,
    layout_counts,
    official_targets,
    task_yml_caps,
)


@dataclass(frozen=True)
class Job:
    """One task's worth of work, after every cap has been applied."""

    task: str
    requested: int | None
    episodes: int
    files_on_disk: int
    task_yml_cap: int | None

    @property
    def limiter(self) -> str:
        """Which cap decided ``episodes``; ``none`` means the request was met."""
        if self.requested is not None and self.episodes < self.requested:
            if self.episodes == self.files_on_disk and (
                self.task_yml_cap is None or self.files_on_disk <= self.task_yml_cap
            ):
                return "layout files on disk"
            if self.task_yml_cap is not None and self.episodes == self.task_yml_cap:
                return "_task.yml eval_nums"
        return "none"


def _as_count(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where} must be a whole number of layouts, got {value!r}")
    if value < 1:
        raise ValueError(f"{where} must be at least 1, got {value}")
    return value


def resolve(profile: dict[str, Any], bench: Path) -> list[Job]:
    """Turn the profile's ``tasks`` block into the jobs that will actually run."""
    seed = profile.get("seed", 0)
    benchmark = profile.get("benchmark", "RoboDojo")
    env_cfg = profile.get("env_cfg", "arx_x5")
    layout_dir = Path(bench, "Assets", "Eval_Layout", benchmark, env_cfg, str(seed))
    if not layout_dir.is_dir():
        raise ValueError(f"no layout directory at {layout_dir}")

    available = layout_counts(layout_dir)
    if not available:
        raise ValueError(f"no layout files under {layout_dir}")

    caps = task_yml_caps(Path(bench, "task", benchmark, "config", "_task.yml"))
    block = profile.get("tasks") or {}
    # `only` is accepted at the top level and inside `tasks`; the top level reads
    # best beside `seed`, the nested one keeps everything about selection together.
    only = profile.get("only") or block.get("only") or []
    default_layouts = block.get("layouts", profile.get("layouts"))
    per_task = block.get("per_task_layouts") or {}

    if isinstance(only, str):
        only = [only]
    unknown = [t for t in only if t not in available]
    if unknown:
        raise ValueError(
            f"tasks.only names {unknown}, which have no layout files in {layout_dir}"
        )
    tasks = list(only) if only else sorted(available)

    stray = [t for t in per_task if t not in available]
    if stray:
        raise ValueError(
            f"tasks.per_task_layouts names {stray}, which have no layout files in {layout_dir}"
        )

    jobs: list[Job] = []
    for task in tasks:
        on_disk = available[task]
        requested = per_task.get(task, default_layouts)
        if requested is None:
            raise ValueError(
                f"no layout count for {task}: set tasks.layouts or tasks.per_task_layouts.{task}"
            )
        requested = _as_count(requested, f"layout count for {task}")
        cap = cap_for(caps, task)
        episodes = min(requested, on_disk) if cap is None else min(requested, on_disk, cap)
        jobs.append(
            Job(
                task=task,
                requested=requested,
                episodes=episodes,
                files_on_disk=on_disk,
                task_yml_cap=cap,
            )
        )
    return jobs


def render_table(jobs: list[Job]) -> str:
    width = max([len("task")] + [len(job.task) for job in jobs])
    lines = [
        f"{'task':<{width}}  {'ask':>4}  {'files':>5}  {'cap':>4}  {'runs':>4}  limited by",
        f"{'-' * width}  {'-' * 4}  {'-' * 5}  {'-' * 4}  {'-' * 4}  {'-' * 10}",
    ]
    for job in jobs:
        cap = "-" if job.task_yml_cap is None else str(job.task_yml_cap)
        ask = "-" if job.requested is None else str(job.requested)
        lines.append(
            f"{job.task:<{width}}  {ask:>4}  {job.files_on_disk:>5}  {cap:>4}"
            f"  {job.episodes:>4}  {job.limiter}"
        )
    total = sum(job.episodes for job in jobs)
    lines.append("")
    lines.append(f"{len(jobs)} tasks, {total} episodes")
    return "\n".join(lines)


def write_jobs(jobs: list[Job], destination: Path) -> None:
    """Write ``<task> <episodes>`` lines, the format ``slot_worker.sh`` parses."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "".join(f"{job.task} {job.episodes}\n" for job in jobs), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="write jobs.txt here")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail when a cap shrinks the request instead of only reporting it",
    )
    parser.add_argument(
        "--skip-complete",
        action="store_true",
        help="drop tasks whose recorded episodes already meet the target",
    )
    parser.add_argument(
        "--all-layouts",
        action="store_true",
        help="use all official ledger targets, including Open",
    )
    args = parser.parse_args(argv)

    try:
        campaign = Campaign.from_profile(args.profile)
        profile = read_yaml(args.profile)
        oracle = (
            Oracle(campaign.summarizer, campaign.eval_root)
            if args.all_layouts or args.skip_complete else None
        )
        if args.all_layouts:
            jobs = [
                Job(t.task, t.need, t.target, t.disk, t.yml_cap)
                for t in official_targets(campaign.layout_root, campaign.task_yml, oracle)
            ]
        else:
            jobs = resolve(profile, campaign.bench)
    except (OSError, ValueError, OracleError) as error:
        print(f"plan_jobs: {error}", file=sys.stderr)
        return 2

    print(render_table(jobs))
    shrunk = [job for job in jobs if job.limiter != "none"]
    if shrunk:
        print()
        for job in shrunk:
            print(
                f"plan_jobs: {job.task} asks for {job.requested} layouts but runs"
                f" {job.episodes} — limited by {job.limiter}",
                file=sys.stderr,
            )
        if args.strict:
            return 3
    jobs = [job for job in jobs if job.episodes > 0]

    if args.skip_complete:
        remaining = []
        for job in jobs:
            state = ledger.inspect(campaign, job.task, oracle)
            if state.poisoned:
                print(f"plan_jobs: {job.task}: I9 result in quarantine, run `mechctl adopt`",
                      file=sys.stderr)
                continue
            have = state.progress_count
            if have >= job.episodes:
                print(f"plan_jobs: {job.task} already has {have}/{job.episodes}; skipping")
            else:
                remaining.append(job)
                if have:
                    print(
                        f"plan_jobs: {job.task} has {have}/{job.episodes};"
                        f" {job.episodes - have} to go"
                    )
        jobs = remaining

    if args.out:
        write_jobs(jobs, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
