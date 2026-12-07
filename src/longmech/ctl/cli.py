"""Command line surface.

    mechctl verify                 read-only conformance report (exit 1 on block)
    mechctl plan --out PATH        write the immutable plan.json
    mechctl adopt [--apply --yes]  show (or perform) ledger adoption/archiving
    mechctl report                 per-task target / have / gap table

``verify`` and ``report`` are read-only. ``plan`` writes one JSON file.
``adopt`` requires both ``--apply`` and ``--yes`` to archive runs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import containers as containers_mod
from . import drive, health, journal, ledger
from . import plan as plan_mod
from . import runner as runner_mod
from . import supervise as supervise_mod
from . import verify as verify_mod
from .config import DEFAULT_RUNS_ROOT, Campaign, default_profile
from .oracle import Oracle, OracleError
from .target import build_targets, layout_counts, random_of_from_tasks


def _campaign(args: argparse.Namespace) -> Campaign:
    try:
        campaign = Campaign.from_profile(args.profile)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"mechctl: {exc}") from exc
    problems = campaign.check()
    if problems:
        raise SystemExit("mechctl: " + "; ".join(problems))
    return campaign


def _oracle(campaign: Campaign) -> Oracle:
    try:
        return Oracle(campaign.summarizer, campaign.eval_root)
    except OracleError as exc:
        raise SystemExit(f"mechctl: {exc}") from exc


def _targets(campaign: Campaign, oracle: Oracle):
    # Pairing is resolved from the planned task set, not from eval_result: the
    # bench only pairs tasks whose _random sibling has already run, which would
    # move a base task's target from 50 to 25 mid-campaign.
    counts = layout_counts(campaign.layout_root)
    pairing = random_of_from_tasks(set(counts), oracle.generalization_tasks())
    return build_targets(
        campaign.layout_root,
        campaign.task_yml,
        pairing,
    )


def _states(campaign: Campaign, oracle: Oracle, tasks):
    return {task: ledger.inspect(campaign, task, oracle) for task in tasks}


def _journal_path(campaign: Campaign) -> Path:
    return campaign.state_dir / "journal.jsonl"


def _quarantined(journal_path: Path, task: str) -> list[int]:
    events = [event for event in journal.load(journal_path) if event.task == task]
    return [layout for _, layout in journal.quarantine(events)]


def _render_table(rows, header=("task", "target", "have", "gap", "limiter")) -> str:
    data = [header] + [
        (r.task, str(r.target), str(r.have), str(r.gap), getattr(r, "limiter", ""))
        for r in rows
    ]
    widths = [max(len(str(row[idx])) for row in data) for idx in range(len(header))]
    lines = []
    for index, row in enumerate(data):
        line = "  ".join(str(cell).ljust(widths[idx]) for idx, cell in enumerate(row))
        lines.append(line)
        if index == 0:
            lines.append("  ".join("-" * width for width in widths))
    return "\n".join(lines)


# --------------------------------------------------------------------------
def cmd_verify(args: argparse.Namespace) -> int:
    campaign = _campaign(args)
    oracle = _oracle(campaign)
    targets = _targets(campaign, oracle)
    states = _states(campaign, oracle, [t.task for t in targets])
    violations = verify_mod.check(
        campaign, [t.task for t in targets], oracle, lease=not args.ignore_lease
    )

    rows = [
        type(
            "Row",
            (),
            {
                "task": t.task,
                "target": t.target,
                "have": states[t.task].official_count,
                "gap": max(0, t.target - states[t.task].official_count),
                "limiter": t.limiter,
            },
        )()
        for t in targets
    ]
    if not args.quiet:
        print(_render_table(rows))
        print()
        print(
            f"tasks={len(rows)}  target_total={sum(r.target for r in rows)}"
            f"  official_total={sum(r.have for r in rows)}"
            f"  gap_total={sum(r.gap for r in rows)}"
        )
        # Structured evidence, because it is the only thing a reviewer trusts.
        multi = [
            s for s in states.values() if len(s.candidates) > 1
        ]
        if multi:
            print(f"shadowed_tasks={len(multi)} (more than one candidate dir)")
        for state in sorted(multi, key=lambda s: s.task)[:5]:
            print(
                f"  {state.task}: candidates={len(state.candidates)}"
                f" ledger={getattr(state.ledger, 'name', None)}"
                f" scorer={getattr(state.official_dir, 'name', None)}"
            )
        print()

    print(verify_mod.render(violations))
    return 1 if verify_mod.blocking(violations) else 0


def cmd_report(args: argparse.Namespace) -> int:
    campaign = _campaign(args)
    oracle = _oracle(campaign)
    targets = _targets(campaign, oracle)
    states = _states(campaign, oracle, [t.task for t in targets])
    rows = [
        type(
            "Row",
            (),
            {
                "task": t.task,
                "target": t.target,
                "have": states[t.task].progress_count,
                "gap": max(0, t.target - states[t.task].progress_count),
                "limiter": t.limiter,
            },
        )()
        for t in targets
    ]
    print(_render_table(rows))
    print()
    print(
        f"target_total={sum(r.target for r in rows)}"
        f"  official_total={sum(s.official_count for s in states.values())}"
        f"  gap_total={sum(r.gap for r in rows)}"
    )
    for state in states.values():
        for path, reason in state.poisoned.items():
            print(f"{state.task}: I9 {path.name}: {reason}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    campaign = _campaign(args)
    oracle = _oracle(campaign)
    targets = _targets(campaign, oracle)
    states = _states(campaign, oracle, [t.task for t in targets])
    violations = verify_mod.blocking(
        verify_mod.check(campaign, [t.task for t in targets], oracle, lease=False)
    )
    plan = plan_mod.build(campaign, targets, states)
    out = plan_mod.write(plan, Path(args.out))
    print(
        f"wrote {out}  tasks={len(plan.rows)}"
        f"  target={plan.total_target} have={plan.total_have} gap={plan.total_gap}"
    )
    if violations:
        print(
            f"warning: {len(violations)} blocking violation(s) exist;"
            " a launcher must refuse this plan until they are resolved",
            file=sys.stderr,
        )
    return 0


def cmd_adopt(args: argparse.Namespace) -> int:
    if args.apply and not args.yes:
        print("refusing to apply without --yes", file=sys.stderr)
        return 2
    campaign = _campaign(args)
    oracle = _oracle(campaign)
    targets = _targets(campaign, oracle)
    tasks = [t.task for t in targets]
    states = _states(campaign, oracle, tasks)

    moves_total = 0
    manifests = 0
    for task in sorted(tasks):
        state = states[task]
        moves = ledger.archive_plan(state)
        if moves:
            moves_total += len(moves)
            print(f"{task}: keep {getattr(state.ledger, 'name', 'none')}, archive {len(moves)}")
            for src, dst in moves:
                print(f"    {src.name} -> {dst.relative_to(state.seed_dir)}")
                if src in state.poisoned:
                    print(f"        I9: {state.poisoned[src]}")
        if state.ledger is None:
            continue
        if args.rebuild_manifest or args.apply:
            prior = ledger.read_manifest(state.seed_dir, state.ledger.name)
            payload = ledger.build_manifest(
                campaign, task, state.ledger, prior=prior
            )
            manifests += 1
            print(
                f"    manifest preview: run_id={payload['run_id']}"
                f" details={len(payload['details'])}"
                f" success={payload['success_nums']}"
                f" fail={payload['fail_nums']}"
            )

    print()
    print(
        f"candidates_to_archive={moves_total}"
        f"  manifests_rebuilt={manifests}"
        f"  apply={args.apply}"
    )
    if not args.apply:
        print("dry-run: nothing moved, nothing written. Use --apply --yes to commit.")
        return 0
    for task in sorted(tasks):
        if not states[task].candidates:
            continue
        try:
            with ledger.Lease.for_task(campaign, task):
                state = ledger.inspect(campaign, task, oracle)
                ledger.apply_archive(ledger.archive_plan(state))
                if state.ledger is not None:
                    prior = ledger.read_manifest(state.seed_dir, state.ledger.name)
                    payload = ledger.build_manifest(campaign, task, state.ledger, prior=prior)
                    ledger.write_manifest(state.seed_dir, payload)
        except ledger.LeaseError as exc:
            raise SystemExit(f"mechctl: {exc}") from exc
    print("applied: losers archived, ledgers pinned, manifests rebuilt.")
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    """Reclaim per-run caches without touching a mounted (live) directory."""
    import os as _os

    from . import clean as clean_mod

    runs_root = Path(
        args.runs_root
        or _os.environ.get("MECH_RUNS")
        or DEFAULT_RUNS_ROOT
    )
    try:
        report = clean_mod.sweep(runs_root, dry_run=args.dry_run)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"mechctl: cannot inspect Docker mounts: {exc}", file=sys.stderr)
        return 1
    print(report.summary())
    for entry in report.violations:
        print(f"[BAD] removed a mounted cache: {entry}")
    if args.dry_run:
        for entry in report.candidates[: args.show]:
            print(f"  would remove {entry}")
    else:
        for entry in report.removed[: args.show]:
            print(f"  removed {entry}")
    return 1 if report.violations else 0


def cmd_disk_preflight(args: argparse.Namespace) -> int:
    try:
        runner_mod.preflight(args.paths, args.min_free_gb)
    except runner_mod.DiskHeadroomError as exc:
        print(f"mechctl: I9 disk headroom: {exc}", file=sys.stderr)
        return runner_mod.DISK_HEADROOM_RC
    return 0


def cmd_reset_init(args: argparse.Namespace) -> int:
    campaign = _campaign(args)
    if args.task not in layout_counts(campaign.layout_root):
        raise SystemExit(f"mechctl: {args.task} has no layout files")
    lease = ledger.Lease.for_task(campaign, args.task)
    try:
        lease.acquire()
    except ledger.LeaseError as exc:
        raise SystemExit(f"mechctl: {exc}") from exc
    try:
        journal.record_reset(_journal_path(campaign), args.task, "operator reset-init")
    finally:
        lease.release()
    print(f"{args.task}: initialization retry budget reset")
    return 0


def _boot_failure(
    watcher: supervise_mod.PolicyWatcher, report: supervise_mod.StopReport, rc: int,
    *, result_changed: bool,
) -> str | None:
    if report.status == health.INIT_FAILURE:
        return watcher.boot_failure or report.reason
    if rc == health.INIT_FAILURE_RC:
        return "runner reported initialization failure"
    if result_changed or watcher.saw_episode or rc == runner_mod.DISK_HEADROOM_RC:
        return None
    if watcher.boot_failure:
        return watcher.boot_failure
    if (rc != 0 and not report.stopped) or report.reason.startswith(health.STOP_QUIET):
        return f"no episode finished (rc={rc}, {report.reason})"
    return None


def _report_infra(journal_path: Path, task: str, run_id: str, reason: str) -> int:
    print(f"{task} {health.INFRA_QUARANTINE}: {reason}")
    try:
        journal.record(journal_path, task, None, health.INFRA_QUARANTINE,
                       detail=f"run_id={run_id} {reason}")
    except OSError as exc:
        print(f"mechctl: I9 could not write journal: {exc}", file=sys.stderr)
    return health.INFRA_QUARANTINE_RC


def cmd_run_one(args: argparse.Namespace) -> int:
    """What a slot does: pin the ledger, rebuild the manifest, run one container."""
    campaign = _campaign(args)
    oracle = _oracle(campaign)
    targets = {t.task: t for t in _targets(campaign, oracle)}
    target = targets.get(args.task)
    if target is None:
        raise SystemExit(f"mechctl: {args.task} has no layout files; refusing to run")
    expected = target.target
    if campaign.exact_targets is not None:
        expected = campaign.exact_targets.get(args.task)
        if expected is None or (args.episodes is not None and args.episodes != expected):
            raise SystemExit(f"mechctl: {args.task} does not match the fixed cohort")
    planned_episodes = expected if args.episodes is None else args.episodes
    if not 1 <= planned_episodes <= target.target:
        raise SystemExit(
            f"mechctl: {args.task} episode target must be in [1, {target.target}], "
            f"got {planned_episodes}"
        )
    if args.delta < 0:
        raise SystemExit("mechctl: --delta must be nonnegative")

    profile = Path(args.profile).resolve()
    runner_path = profile.with_name(runner_mod.DEFAULT_RUNNER.name)
    if not runner_path.is_file():
        runner_path = runner_mod.DEFAULT_RUNNER
    if args.runner:
        runner_path = Path(args.runner).resolve()
    if args.execute and not (runner_path.is_file() and os.access(runner_path, os.X_OK)):
        raise SystemExit(f"mechctl: runner is missing or not executable: {runner_path}")
    log_path = (
        Path(args.log) if args.log else campaign.state_dir / "logs" / f"{args.task}.log"
    )
    seed_dir = campaign.seed_dir_for(args.task)
    output_paths = (campaign.runs_root, seed_dir, campaign.state_dir)
    if args.execute:
        try:
            runner_mod.preflight((*output_paths, log_path), args.min_free_gb)
        except runner_mod.DiskHeadroomError as exc:
            print(f"mechctl: I9 disk headroom: {exc}", file=sys.stderr)
            return runner_mod.DISK_HEADROOM_RC

    # Refuse a ledger that cannot be continued safely.  I1/I2/I3 mean the
    # campaign and the scorer disagree about where or how much progress exists,
    # V7 means the next batch would overwrite recorded episodes. I9 blocks
    # continuation until adoption removes the infrastructure-damaged result.
    #
    # V5 is excluded on purpose: a stale manifest is exactly what this command
    # rebuilds from the ledger, so it is the cure, not a blocker.
    found = [
        violation
        for violation in verify_mod.check_task(campaign, args.task, oracle, lease=False)
        if violation.code != "V5_MANIFEST"
    ]
    verify_mod.require(found, f"to run {args.task}")

    journal_path = _journal_path(campaign)
    quarantined = _quarantined(journal_path, args.task)
    lease = ledger.Lease.for_task(campaign, args.task)
    # The name must exist before the lease is taken: acquire() writes it in the
    # same O_EXCL create, so no window is left where the lease cannot name a
    # container and a second slot talks itself into taking over.
    container = f"mechctl-{args.task}-{os.getpid()}"
    try:
        lease.acquire(container)
    except ledger.LeaseError as exc:
        raise SystemExit(f"mechctl: {exc}") from exc
    release_lease = True
    try:
        tripped = drive.init_quarantine(journal.load(journal_path)).get(args.task)
        if tripped:
            print(f"{args.task}: {tripped}")
            return health.SOFT_OOM_QUARANTINED_RC
        try:
            ledger_dir = ledger.ensure_ledger(campaign, args.task, gpu=args.gpu)
        except ledger.AmbiguousLedger as exc:
            raise SystemExit(f"mechctl: {exc}") from exc
        if campaign.exact_layouts:
            if any(index < planned_episodes for index in quarantined):
                raise SystemExit(f"mechctl: {args.task} has quarantined planned layouts")
            if (ledger_dir / ledger.RESULT_NAME).exists():
                issue = ledger.layout_prefix_violation(
                    ledger.read_result(ledger_dir), planned_episodes,
                )
                if issue:
                    raise SystemExit(f"mechctl: {args.task}: {issue}")
        prior = ledger.read_manifest(seed_dir, ledger_dir.name)
        payload = ledger.build_manifest(
            campaign, args.task, ledger_dir, prior=prior, abandoned=quarantined
        )
        ledger.write_manifest(seed_dir, payload)

        # eval_num is the number of episodes the run should have RECORDED in
        # total, so a smoke run asks for "what is already there + N", never a
        # flat N -- eval_env exits immediately when its own count already meets
        # EVAL_NUM.
        have = len(ledger.details_of(ledger_dir))
        eval_num = min(planned_episodes, have + args.delta) if args.delta else planned_episodes
        if eval_num <= have:
            print(f"{args.task} already at {have}>={planned_episodes}; nothing to do")
            return 0

        before_state = ledger.inspect(campaign, args.task, oracle)
        before = before_state.official_count
        # Layouts the evaluator will walk, in its order: everything on disk minus
        # what this manifest already records as done or abandoned.
        before_ids = set(ledger.layout_ids(ledger.details_of(ledger_dir)))
        walk = ledger.layout_order(
            campaign, args.task, excluded=before_ids | set(quarantined)
        )
        journal.record(journal_path, args.task, None, journal.CLAIM)
        # A name this plane owns: supervise refuses to stop anything that does
        # not start with mechctl-, so a concurrent campaign container named
        # mech-* can never be caught by mistake.
        # lease already names this container (written by acquire).
        invocation = runner_mod.build_invocation(
            runner=runner_path,
            task=args.task,
            gpu=str(args.gpu),
            seed=campaign.seed,
            eval_num=eval_num,
            run_id=ledger_dir.name,
            layout=str(args.layout),
            key_file=args.key_file or campaign.key_file,
            container_name=container,
            campaign_id=containers_mod.campaign_id(campaign),
            output_paths=(*output_paths, ledger_dir),
            min_free_gb=args.min_free_gb,
        )
        invocation.env.update(
            MECH_PROFILE=str(profile), MECH_BENCH=str(campaign.bench.resolve()),
            MECH_POLICY=campaign.policy, MECH_PYTHON=sys.executable,
            MECH_RUNS=str(campaign.runs_root.resolve()),
        )
        stop_report = None
        if not args.execute:
            rc, dry_run = 0, True
        else:
            dry_run = False
            record_root = ledger_dir / ledger.LIVE_POLICY_DIR
            record_root.mkdir(exist_ok=True)
            records = Path(tempfile.mkdtemp(prefix="attempt-", dir=record_root)).resolve()
            invocation.env["LONGMECH_RESULT_DIR"] = str(records)
            camera_watcher = supervise_mod.CameraLogWatcher(log_path)
            policy_watcher = supervise_mod.PolicyWatcher(log_path, records)
            baseline = ledger.begin_result_guard(ledger_dir)
            started = time.time()
            try:
                proc, handle = runner_mod.spawn(invocation, log_path=log_path)
            except runner_mod.DiskHeadroomError as exc:
                ledger.finish_result_guard(ledger_dir, baseline)
                print(f"mechctl: I9 disk headroom: {exc}", file=sys.stderr)
                return runner_mod.DISK_HEADROOM_RC
            release_lease = False
            try:
                try:
                    lease.bind_runner(proc.pid)
                except OSError as exc:
                    # The original lease still names the container. Keep
                    # monitoring even if the state disk filled after launch.
                    print(f"mechctl: could not update {lease.path}: {exc}", file=sys.stderr)
                # Renew the lease on every poll.  The lease carries a timestamp
                # and a fallback that trusts age; without renewal any run longer
                # than the TTL is judged stale and a second container is started
                # against the same ledger (2026-11-27 19:07).
                def _snapshot() -> supervise_mod.Snapshot:
                    try:
                        payload = json.loads(lease.path.read_text(encoding="utf-8"))
                        if ledger.lease_needs_renewal(
                            payload,
                            now=time.time(),
                            interval=max(60.0, float(args.poll_interval)),
                        ):
                            lease.renew()
                    except (OSError, ValueError):
                        pass
                    return supervise_mod.Snapshot(
                        now=time.time(),
                        # Before the first batch there is no _result.json; count
                        # the quiet window from launch so a container that never
                        # records anything is still stopped.
                        ledger_mtime=supervise_mod.ledger_mtime(ledger_dir),
                        # Liveness inside an episode: the ledger only moves when a
                        # batch lands, the log moves whenever the simulator runs.
                        log_mtime=supervise_mod.file_mtime(log_path),
                        started_at=started,
                        has_result=ledger.result_exists(ledger_dir),
                        unstable_nums=supervise_mod.read_unstable(
                            seed_dir, ledger_dir.name
                        ),
                        exception_seen_at=camera_watcher.poll(time.time()),
                        infra_reason=policy_watcher.poll(),
                        initialization_error=policy_watcher.boot_failure,
                    )

                stop_report = supervise_mod.supervise(
                    is_running=lambda: proc.poll() is None,
                    snapshot=_snapshot,
                    stop=supervise_mod.stop_container,
                    abort=supervise_mod.abort_container,
                    name=container,
                    interval=args.poll_interval,
                    max_unstable=args.max_unstable,
                    max_quiet_seconds=args.max_quiet,
                    settle_seconds=args.settle,
                    first_result_timeout=args.first_result_timeout,
                )
            finally:
                i9_stop = stop_report is not None and stop_report.status in (
                    health.INFRA_QUARANTINE, health.INIT_FAILURE,
                )
                timeout = args.wait_timeout
                if i9_stop and timeout is None:
                    timeout = supervise_mod.ABORT_WAIT_SECONDS
                try:
                    rc = proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired as exc:
                    if not i9_stop:
                        raise SystemExit(
                            f"mechctl: runner still active, lease retained at {lease.path}"
                        ) from exc
                else:
                    release_lease = not i9_stop or stop_report.stopped
                finally:
                    handle.close()

            if not release_lease:
                _report_infra(
                    journal_path, args.task, ledger_dir.name,
                    f"{stop_report.reason}. Exit unconfirmed, lease retained at {lease.path}",
                )
                return health.ABORT_UNCONFIRMED_RC

            # The runner can write the last evidence and exit between polls.
            infra_reason = policy_watcher.poll(final=True)
            if stop_report.status == health.INFRA_QUARANTINE:
                infra_reason = infra_reason or stop_report.reason
            if rc == health.INFRA_QUARANTINE_RC:
                infra_reason = infra_reason or "runner reported infra_quarantine"
            result_changed = baseline != ledger.result_stamp(ledger_dir)
            boot_failure = None
            if infra_reason is None:
                boot_failure = _boot_failure(
                    policy_watcher, stop_report, rc, result_changed=result_changed,
                )
                if not boot_failure and rc != 0 and not stop_report.stopped and result_changed:
                    infra_reason = f"runner exited unexpectedly (rc={rc}) after changing the result"
            reason = ledger.finish_result_guard(
                ledger_dir, baseline, infra_reason=infra_reason or boot_failure,
            )
            if boot_failure:
                status, code = drive.record_init_failure(
                    journal_path, args.task, boot_failure, init_retry_cap=args.init_retry_cap,
                )
                print(f"{args.task}: {status}")
                return code
            if reason:
                return _report_infra(journal_path, args.task, ledger_dir.name, reason)
            if rc == runner_mod.DISK_HEADROOM_RC:
                return rc  # The runner's own preflight can detect a later drop.

        after_state = ledger.inspect(campaign, args.task, oracle)
        if after_state.poisoned:
            path, reason = next(iter(after_state.poisoned.items()))
            return _report_infra(journal_path, args.task, path.name, reason)
        if after_state.ledger is not None:
            if campaign.exact_layouts:
                issue = ledger.layout_prefix_violation(
                    ledger.read_result(after_state.ledger), planned_episodes,
                )
                if issue:
                    return _report_infra(journal_path, args.task, after_state.ledger.name, issue)
            refreshed = ledger.build_manifest(
                campaign,
                args.task,
                after_state.ledger,
                prior=payload,
                abandoned=quarantined,
            )
            ledger.write_manifest(seed_dir, refreshed)
        grew = after_state.official_count > before

        # Attribute the layouts this run burned.  The journal used to record every
        # event with layout_id=None, and journal.quarantine() skips those, so the
        # 3-strike deterministic-failure rule could never fire and every manifest
        # carried abandoned_layout_ids=[].  The id is derivable rather than
        # logged: the evaluator walks `walk` in order and only records what
        # succeeds, so a layout before the last success that still has no result
        # was attempted and failed.
        if after_state.ledger is not None:
            after_ids = set(ledger.layout_ids(ledger.details_of(after_state.ledger)))
            burned = ledger.unattributed_attempts(walk, after_ids)
            for layout_id in burned:
                journal.record(
                    journal_path,
                    args.task,
                    layout_id,
                    journal.OTHER,
                    detail="capture-failure: retired without recording an episode",
                )
            if burned:
                print(
                    f"{args.task}: {len(burned)} layout(s) retired unrecorded:"
                    f" {burned[:8]}{'...' if len(burned) > 8 else ''}"
                )

        journal.record(
            journal_path,
            args.task,
            None,
            journal.OK if grew else journal.OTHER,
            detail=(
                f"rc={rc} before={before}"
                f" after={after_state.official_count} eval_num={eval_num}"
                + (
                    f" stop={stop_report.reason}"
                    if stop_report is not None and stop_report.stopped
                    else ""
                )
            ),
        )
    finally:
        if release_lease:
            lease.release()

    print(
        f"{args.task} ledger={ledger_dir.name} eval_num={eval_num}"
        f" before={before} after={after_state.official_count}"
        f" rc={rc} dry_run={dry_run}"
        + (f" stop={stop_report.reason}" if stop_report is not None else "")
    )
    return 0


def cmd_containers(args: argparse.Namespace) -> int:
    """The only place that answers 'which containers are ours'."""
    campaign = _campaign(args)
    if args.label_args:
        for token in containers_mod.label_args(campaign, args.run_id or ""):
            print(token)
        return 0
    try:
        if args.stop:
            stopped = containers_mod.stop(campaign, grace=args.grace)
            print(f"stopped {len(stopped)} container(s)")
        elif args.names:
            print("\n".join(containers_mod.names(campaign)))
        elif args.run_epochs:
            print("\n".join(containers_mod.run_epochs(campaign)))
        else:
            print(containers_mod.count(campaign))
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"mechctl: cannot query Docker: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_shortfall(args: argparse.Namespace) -> int:
    """<task> <have> <target> for tasks still short, or rewrite jobs.txt."""
    campaign = _campaign(args)
    oracle = _oracle(campaign)
    targets = _targets(campaign, oracle)
    states = _states(campaign, oracle, [t.task for t in targets])
    rows = sorted((row for row in drive.shortfall(targets, states) if row.gap),
                  key=lambda row: row.task)

    if args.write_jobs:
        tripped = drive.init_quarantine(journal.load(_journal_path(campaign)))
        for task, state in states.items():
            if state.poisoned:
                print(f"{task}: I9 result in quarantine, run `mechctl adopt`", file=sys.stderr)
        queued = []
        for row in rows:
            if row.task in tripped:
                print(f"{row.task}: {tripped[row.task]}", file=sys.stderr)
            elif not states[row.task].poisoned:
                queued.append(row)
        path = Path(args.write_jobs)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            "".join(f"{row.task} {row.target}\n" for row in queued), encoding="utf-8",
        )
        os.replace(tmp, path)
        print(f"wrote {path}  tasks={len(queued)}", file=sys.stderr)

    for row in rows:
        print(f"{row.task} {row.have} {row.target}")
    return 0


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mechctl", description=__doc__)
    parser.add_argument(
        "--profile",
        default=default_profile(),
        help="campaign profile (default: $MECH_PROFILE or launch/cluster/mech-profile.yml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="read-only conformance report")
    p_verify.add_argument("--quiet", action="store_true")
    p_verify.add_argument("--ignore-lease", action="store_true")
    p_verify.set_defaults(func=cmd_verify)

    p_report = sub.add_parser("report", help="target / have / gap table")
    p_report.set_defaults(func=cmd_report)

    p_plan = sub.add_parser("plan", help="write plan.json")
    p_plan.add_argument("--out", default="plan.json")
    p_plan.set_defaults(func=cmd_plan)

    p_containers = sub.add_parser(
        "containers", help="which containers belong to this campaign"
    )
    p_containers.add_argument("--names", action="store_true")
    p_containers.add_argument("--count", action="store_true")
    p_containers.add_argument("--run-epochs", action="store_true")
    p_containers.add_argument("--stop", action="store_true")
    p_containers.add_argument("--grace", type=int, default=5)
    p_containers.add_argument("--label-args", action="store_true",
                              help="print docker --label tokens for a run")
    p_containers.add_argument("--run-id", default="")
    p_containers.set_defaults(func=cmd_containers)

    p_short = sub.add_parser("shortfall", help="tasks still short, from the ledger")
    p_short.add_argument("--write-jobs", default=None)
    p_short.set_defaults(func=cmd_shortfall)

    p_disk = sub.add_parser("disk-preflight", help="check free space on output filesystems")
    p_disk.add_argument("paths", nargs="+", type=Path)
    p_disk.set_defaults(func=cmd_disk_preflight)

    p_run = sub.add_parser("run-one", help="pin ledger + manifest, then run a container")
    for subparser in (p_disk, p_run):
        subparser.add_argument(
            "--min-free-gb", type=float,
            default=os.environ.get("MECH_MIN_FREE_GB") or runner_mod.MIN_FREE_GB_DEFAULT,
            help="minimum available GiB on each output filesystem ($MECH_MIN_FREE_GB or 80)",
        )
    p_run.add_argument("--task", required=True)
    p_run.add_argument("--gpu", required=True)
    p_run.add_argument("--slot", default="0")
    p_run.add_argument("--layout", default="1")
    p_run.add_argument("--log", default=None)
    p_run.add_argument("--key-file", help="override the profile's key_file")
    p_run.add_argument("--runner", default=os.environ.get("MECH_RUNNER"),
                       help="runner executable (default: $MECH_RUNNER or run_mech_container.sh)")
    p_run.add_argument("--execute", action="store_true",
                       help="actually start the container (default: dry-run)")
    p_run.add_argument("--poll-interval", type=float, default=supervise_mod.POLL_INTERVAL_DEFAULT)
    p_run.add_argument("--max-unstable", type=int, default=health.MAX_UNSTABLE_DEFAULT)
    p_run.add_argument("--max-quiet", type=float, default=health.MAX_QUIET_SECONDS_DEFAULT)
    p_run.add_argument("--settle", type=float, default=health.SETTLE_SECONDS_DEFAULT)
    p_run.add_argument("--wait-timeout", type=float, default=None)
    p_run.add_argument("--episodes", type=int, help="total episode target from the job queue")
    p_run.add_argument("--delta", type=int, default=0,
                       help="record have+N episodes (smoke); 0 means the target")
    p_run.add_argument("--first-result-timeout", type=float,
                       default=supervise_mod.FIRST_RESULT_TIMEOUT_DEFAULT)
    p_run.add_argument(
        "--init-retry-cap", type=_positive_int,
        default=os.environ.get("MECH_INIT_RETRY_CAP") or drive.INIT_RETRY_CAP_DEFAULT,
        help="failed boots allowed per task ($MECH_INIT_RETRY_CAP or 3)",
    )
    p_run.set_defaults(func=cmd_run_one)

    p_reset = sub.add_parser("reset-init", help="reset a task's initialization retry budget")
    p_reset.add_argument("--task", required=True)
    p_reset.set_defaults(func=cmd_reset_init)

    p_clean = sub.add_parser(
        "clean", help="reclaim caches of run dirs no container has mounted"
    )
    p_clean.add_argument("--runs-root", default=None,
                         help="default: $MECH_RUNS or /tmp/longmech/runs")
    p_clean.add_argument("--dry-run", action="store_true")
    p_clean.add_argument("--show", type=int, default=0,
                         help="print this many paths (0 = summary only)")
    p_clean.set_defaults(func=cmd_clean)

    p_adopt = sub.add_parser("adopt", help="adopt one ledger per task")
    p_adopt.add_argument("--apply", action="store_true")
    p_adopt.add_argument("--yes", action="store_true")
    p_adopt.add_argument("--rebuild-manifest", action="store_true")
    p_adopt.set_defaults(func=cmd_adopt)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
