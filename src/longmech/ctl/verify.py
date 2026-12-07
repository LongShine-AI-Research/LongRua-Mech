"""Fail-closed conformance gates.

Every check here corresponds to a failure mode that is invisible in a casual
"it ran fine" report:

I1  ``_result.json``'s ``eval_time`` disagrees with ``details``
I2  the campaign's count and the scorer's count differ
I3  more than one candidate directory, or the ledger is not the scorer's pick
I4  ``details`` keys were renumbered (changes which episodes are "first 25/50")
I9  a result was contaminated by an infrastructure failure
V5  a resume manifest's counters disagree with ``details`` (next batch overwrites)
V6  another process holds the write lease
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from . import ledger
from .config import Campaign

SEVERITY_BLOCK = "block"
SEVERITY_WARN = "warn"


@dataclass(frozen=True)
class Violation:
    code: str
    task: str
    detail: str
    severity: str = SEVERITY_BLOCK

    def __str__(self) -> str:
        return f"[{self.severity}] {self.code} {self.task}: {self.detail}"


def check_task(campaign: Campaign, task: str, oracle, lease: bool = True) -> list[Violation]:
    """All gates for one task."""
    out: list[Violation] = []
    state = ledger.inspect(campaign, task, oracle)

    for path, reason in state.poisoned.items():
        out.append(Violation("I9_INFRA_POISON", task, f"{path.name}: {reason}"))

    if lease:
        lease_file = ledger.Lease.for_task(campaign, task).path
        if lease_file.is_file():
            try:
                text = lease_file.read_text(encoding="utf-8").replace("\n", " ")
            except OSError:
                text = "unreadable"
            out.append(
                Violation("V6_LEASE_HELD", task, f"{lease_file.name}: {text}", SEVERITY_WARN)
            )

    # I3: exactly one candidate, and it must be the scorer's pick
    if len(state.candidates) > 1:
        out.append(
            Violation(
                "I3_NOT_UNIQUE",
                task,
                f"{len(state.candidates)} candidate directories;"
                f" scorer reads {state.official_dir.name if state.official_dir else None}",
            )
        )
    if state.ledger is None:
        return out  # no eligible ledger to audit
    if not state.aligned:
        out.append(
            Violation(
                "I3_DIR_MISMATCH",
                task,
                f"ledger={state.ledger.name} scorer={getattr(state.official_dir, 'name', None)}",
            )
        )

    # I2: the number the planner will use must be the number the scorer reads
    if state.count != state.official_count:
        out.append(
            Violation(
                "I2_COUNT_MISMATCH",
                task,
                f"ledger details={state.count} official={state.official_count}",
            )
        )

    details = ledger.details_of(state.ledger)
    result = ledger.read_result(state.ledger)

    # I1
    problem = ledger.result_eval_time_violation(details, result)
    if problem:
        out.append(Violation("I1_RESULT_EVAL_TIME", task, problem))

    # I4 / V7
    problem = ledger.append_only_violation(details)
    if problem:
        out.append(Violation("V7_KEYS", task, problem))

    # V5
    problem = ledger.manifest_violation(state.seed_dir, state.ledger.name)
    if problem:
        out.append(Violation("V5_MANIFEST", task, problem))

    return out


def check(
    campaign: Campaign,
    tasks: Iterable[str],
    oracle,
    *,
    lease: bool = True,
) -> list[Violation]:
    out: list[Violation] = []
    for task in tasks:
        out.extend(check_task(campaign, task, oracle, lease=lease))
    return out


def blocking(violations: Iterable[Violation]) -> list[Violation]:
    return [v for v in violations if v.severity == SEVERITY_BLOCK]


def render(violations: list[Violation]) -> str:
    if not violations:
        return "no violations"
    return "\n".join(str(v) for v in violations)


def require(violations: list[Violation], where: str) -> None:
    """Raise instead of starting a run on a known-inconsistent tree."""
    problems = blocking(violations)
    if problems:
        joined = "\n  ".join(str(v) for v in problems)
        raise SystemExit(f"mechctl: refusing {where}:\n  {joined}")
