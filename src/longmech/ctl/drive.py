"""The pass loop.

Deliberately narrow: it re-measures from the ledger every pass, never from a
cached count, and it refuses to run on a tree that ``verify`` would block.  The
container launch itself is an injected callable (``Runner``) so this module can
be exercised without starting anything.

Dry run is the default.  A pass only launches when the caller passes
``dry_run=False`` *and* a runner, which keeps an accidental invocation harmless.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from . import health, journal, ledger
from . import verify as verify_mod
from .config import Campaign
from .plan import Plan, PlanRow
from .target import Target

STALL_DEFAULT_SECONDS = 2 * 3600
INIT_RETRY_CAP_DEFAULT = 3

Runner = Callable[[str, int, Path, str], "RunOutcome"]


@dataclass(frozen=True)
class RunOutcome:
    """What one container reported.  Success is still judged by the ledger."""

    ok: bool
    detail: str = ""
    camera_failure: bool = False
    init_failure: bool = False
    infra_failure: bool = False


def init_failures(events: Iterable[journal.Event], task: str) -> int:
    """Count failed boots since the last scored progress or operator reset."""
    failures = 0
    for event in events:
        if event.task != task or event.layout_id is not None:
            continue
        if event.outcome in (journal.OK, journal.RESET):
            failures = 0
        elif event.outcome == health.INIT_FAILURE:
            failures += 1
    return failures


def init_quarantine(events: Iterable[journal.Event]) -> dict[str, str]:
    return journal.tripped(event for event in events if event.layout_id is None)


def record_init_failure(
    path: Path, task: str, reason: str, *, init_retry_cap: int = INIT_RETRY_CAP_DEFAULT,
) -> tuple[str, int]:
    """Record one failed launch under its task lease and return its status and exit code."""
    count = init_failures(journal.load(path), task) + 1
    detail = f"{count}/{init_retry_cap} failed boots: {reason}"
    if count >= init_retry_cap:
        status = f"{health.SOFT_OOM_QUARANTINED} ({detail})"
        journal.record_trip(path, task, status)
        return status, health.SOFT_OOM_QUARANTINED_RC
    journal.record(path, task, None, health.INIT_FAILURE, detail=detail)
    return f"{health.INIT_FAILURE} ({detail})", health.INIT_FAILURE_RC


@dataclass(frozen=True)
class Row:
    task: str
    target: int
    have: int

    @property
    def gap(self) -> int:
        return max(0, self.target - self.have)


def shortfall(targets: Iterable[Target], states: dict[str, ledger.LedgerState]) -> list[Row]:
    """Recompute every gap from the ledger; nothing is cached."""
    rows: list[Row] = []
    for target in targets:
        state = states.get(target.task)
        have = 0 if state is None else state.progress_count
        rows.append(Row(task=target.task, target=int(target.target), have=have))
    return rows


def done(rows: Iterable[Row]) -> bool:
    return all(row.gap == 0 for row in rows)


@dataclass(frozen=True)
class StallVerdict:
    drop: bool
    reason: str


def stall_verdict(
    *,
    task: str,
    last_progress: float | None,
    last_claim: float | None,
    now: float,
    stall_seconds: float = STALL_DEFAULT_SECONDS,
) -> StallVerdict:
    """Drop a task only if it was actually claimed and made no progress.

    The previous driver treated "present in jobs.txt" as "was scheduled", so a
    task that no slot ever reached accumulated stall time and was dropped.
    """
    if last_claim is None:
        return StallVerdict(False, "never_claimed")
    if last_progress is None:
        idle = now - last_claim
    else:
        idle = now - max(last_progress, last_claim)
    if idle >= stall_seconds:
        return StallVerdict(True, f"no progress for {int(idle)}s while claimed")
    return StallVerdict(False, "progressing")


@dataclass
class PassReport:
    launched: int = 0
    skipped: int = 0
    gaps_before: int = 0
    gaps_after: int = 0
    dry_run: bool = True
    notes: list[str] | None = None

    def __post_init__(self) -> None:
        if self.notes is None:
            self.notes = []


def run_pass(
    *,
    campaign: Campaign,
    plan: Plan,
    oracle,
    targets: list[Target],
    runner: Runner | None = None,
    dry_run: bool = True,
    journal_path: Path | None = None,
    stall_seconds: float = STALL_DEFAULT_SECONDS,
    init_retry_cap: int = INIT_RETRY_CAP_DEFAULT,
    now: float | None = None,
) -> PassReport:
    """One pass over the plan, measured exclusively from the ledger."""
    if init_retry_cap < 1:
        raise ValueError("init_retry_cap must be positive")
    now = time.time() if now is None else now
    journal_path = journal_path or (campaign.state_dir / "journal.jsonl")
    states = {task: ledger.inspect(campaign, task, oracle) for task in (t.task for t in targets)}
    rows = {row.task: row for row in shortfall(targets, states)}
    report = PassReport(
        gaps_before=sum(row.gap for row in rows.values()), dry_run=dry_run
    )

    # Gate only the tasks this pass intends to touch: refusing to work because an
    # untouched task elsewhere is inconsistent would stall the whole campaign on
    # a problem that has nothing to do with it.  A task with work to do is still
    # refused individually.
    launchable = [task for task, row in rows.items() if row.gap > 0 or states[task].poisoned]
    violations = verify_mod.check(campaign, launchable, oracle, lease=False)
    verify_mod.require(violations, "to run a pass")

    planned = {row.task: row for row in plan.rows}
    tripped = init_quarantine(journal.load(journal_path))
    for task in sorted(rows):
        row = rows[task]
        planned_row: PlanRow | None = planned.get(task)
        progress = journal.last_progress(journal_path, task)
        claimed = journal.last_claim(journal_path, task)
        verdict = stall_verdict(
            task=task,
            last_progress=progress,
            last_claim=claimed,
            now=now,
            stall_seconds=stall_seconds,
        )
        if row.gap == 0:
            report.skipped += 1
            continue
        if task in tripped:
            report.skipped += 1
            report.notes.append(f"{task}: {tripped[task]}")
            continue
        if verdict.drop:
            report.skipped += 1
            report.notes.append(f"{task}: dropped ({verdict.reason})")
            continue

        state = states[task]
        ledger_dir = state.ledger
        run_id = None if ledger_dir is None else Path(ledger_dir).name
        if planned_row is not None and planned_row.run_id != run_id:
            report.notes.append(
                f"{task}: plan run_id {planned_row.run_id} != ledger {run_id};"
                " refusing this task"
            )
            report.skipped += 1
            continue

        if dry_run or runner is None:
            report.notes.append(
                f"{task}: would run eval_num={row.target}"
                f" into {run_id or '<new ledger>'}"
            )
            continue

        lease = ledger.Lease.for_task(campaign, task)
        try:
            lease.acquire()
        except ledger.LeaseError as exc:
            report.notes.append(f"{task}: {exc}")
            report.skipped += 1
            continue
        try:
            active_trip = init_quarantine(journal.load(journal_path)).get(task)
            if active_trip:
                report.skipped += 1
                report.notes.append(f"{task}: {active_trip}")
                continue
            ledger_dir = ledger.ensure_ledger(campaign, task)
            journal.record(journal_path, task, None, journal.CLAIM)
            seed_dir = campaign.seed_dir_for(task)
            prior = ledger.read_manifest(seed_dir, ledger_dir.name)
            payload = ledger.build_manifest(
                campaign,
                task,
                ledger_dir,
                prior=prior,
                abandoned=_quarantined(journal_path, task),
            )
            ledger.write_manifest(seed_dir, payload)
            baseline = ledger.begin_result_guard(ledger_dir)
            outcome = runner(task, row.target, ledger_dir, ledger_dir.name)
            report.launched += 1
            infra_reason = None
            if outcome.init_failure or outcome.infra_failure:
                infra_reason = outcome.detail or health.INFRA_QUARANTINE
            elif not outcome.ok and not outcome.camera_failure:
                infra_reason = outcome.detail or "runner failed after launch"
            infra_reason = ledger.finish_result_guard(
                ledger_dir, baseline, infra_reason=infra_reason,
            )
            if outcome.init_failure:
                status, _ = record_init_failure(
                    journal_path, task, infra_reason, init_retry_cap=init_retry_cap,
                )
                report.notes.append(f"{task}: {status}")
                continue
            if infra_reason:
                journal.record(journal_path, task, None, health.INFRA_QUARANTINE,
                               detail=infra_reason)
                report.notes.append(f"{task}: {health.INFRA_QUARANTINE} ({infra_reason})")
                continue
            after = ledger.inspect(campaign, task, oracle)
            if after.poisoned:
                report.notes.append(f"{task}: I9 {health.INFRA_QUARANTINE} ({after.poisoned})")
                continue
            grew = after.progress_count > row.have
            # The run just wrote episodes, so the manifest written before launch
            # now under-describes the ledger.  Leaving it stale is V5: the next
            # batch would start writing at the old counters and overwrite them.
            if after.ledger is not None:
                refreshed = ledger.build_manifest(
                    campaign,
                    task,
                    after.ledger,
                    prior=payload,
                    abandoned=_quarantined(journal_path, task),
                )
                ledger.write_manifest(seed_dir, refreshed)
            journal.record(
                journal_path,
                task,
                None,
                journal.OK if grew else (
                    journal.CAMERA if outcome.camera_failure else journal.OTHER
                ),
                detail=outcome.detail,
            )
        finally:
            lease.release()

    after_states = {
        task: ledger.inspect(campaign, task, oracle) for task in (t.task for t in targets)
    }
    report.gaps_after = sum(
        row.gap for row in shortfall(targets, after_states)
    )
    return report


def _quarantined(journal_path: Path, task: str) -> list[int]:
    events = [e for e in journal.load(journal_path) if e.task == task]
    return [layout for _, layout in journal.quarantine(events)]
