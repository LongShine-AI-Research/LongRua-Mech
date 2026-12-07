"""The plan: an immutable artifact the launcher consumes read-only.

The previous architecture had the driver delegate job generation to
``launch_mech.sh``, which re-derived jobs from the *profile* and therefore
silently replaced the driver's 44-task plan with the profile's 26-task one.
Separating plan from launch makes that class of bug structural rather than
accidental: the launcher may not compute a plan, and a plan that disagrees with
the ledger is refused instead of trusted.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import DEFAULT_POLICY, Campaign
from .target import Target

PLAN_SCHEMA = "mechctl-plan/v1"


@dataclass(frozen=True)
class PlanRow:
    task: str
    target: int
    disk: int
    yml_cap: int | None
    need: int
    limiter: str
    ledger: str | None          # bench-relative ledger dir, or null when empty
    run_id: str | None
    have: int                   # what the scorer currently counts
    official_dir: str | None

    @property
    def gap(self) -> int:
        return max(0, self.target - self.have)


@dataclass(frozen=True)
class Plan:
    campaign: str
    benchmark: str
    env_cfg: str
    seed: int
    policy: str
    rows: list[PlanRow] = field(default_factory=list)
    schema: str = PLAN_SCHEMA

    @property
    def total_target(self) -> int:
        return sum(row.target for row in self.rows)

    @property
    def total_have(self) -> int:
        return sum(row.have for row in self.rows)

    @property
    def total_gap(self) -> int:
        return sum(row.gap for row in self.rows)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "campaign": self.campaign,
            "benchmark": self.benchmark,
            "env_cfg": self.env_cfg,
            "seed": self.seed,
            "policy": self.policy,
            "totals": {
                "target": self.total_target,
                "have": self.total_have,
                "gap": self.total_gap,
            },
            "rows": [asdict(row) for row in self.rows],
        }


def build(campaign: Campaign, targets: list[Target], states: dict[str, Any]) -> Plan:
    """Assemble a plan from resolved targets and inspected ledger states."""
    rows: list[PlanRow] = []
    for target in targets:
        state = states.get(target.task)
        ledger_rel = None
        run_id = None
        official_rel = None
        have = 0
        if state is not None:
            try:
                have = int(state.progress_count)
            except (TypeError, ValueError):
                have = 0
            if state.ledger is not None:
                ledger_rel = campaign.bench_relative(Path(state.ledger))
                run_id = Path(state.ledger).name
            if state.official_dir is not None:
                official_rel = campaign.bench_relative(Path(state.official_dir))
        rows.append(
            PlanRow(
                task=target.task,
                target=target.target,
                disk=target.disk,
                yml_cap=target.yml_cap,
                need=target.need,
                limiter=target.limiter,
                ledger=ledger_rel,
                run_id=run_id,
                have=have,
                official_dir=official_rel,
            )
        )
    return Plan(
        campaign=str(campaign.bench),
        benchmark=campaign.benchmark,
        env_cfg=campaign.env_cfg,
        seed=campaign.seed,
        policy=campaign.policy,
        rows=rows,
    )


def write(plan: Plan, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(plan.as_dict(), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def load(path: Path) -> Plan:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != PLAN_SCHEMA:
        raise ValueError(f"unknown plan schema {data.get('schema')!r}")
    rows = [
        PlanRow(**{key: row.get(key) for key in PlanRow.__dataclass_fields__})
        for row in data.get("rows") or []
    ]
    return Plan(
        campaign=data.get("campaign", ""),
        benchmark=data.get("benchmark", "RoboDojo"),
        env_cfg=data.get("env_cfg", "arx_x5"),
        seed=int(data.get("seed", 0)),
        policy=data.get("policy", DEFAULT_POLICY),
        rows=rows,
    )


def verify_against(plan: Plan, targets: list[Target], states: dict[str, Any]) -> list[str]:
    """Refuse a plan that no longer describes reality.

    The launcher calls this before starting anything: if the ledger moved or a
    target changed since the plan was written, starting would act on stale
    intent -- exactly the failure the old launcher committed every pass.
    """
    problems: list[str] = []
    planned = {row.task: row for row in plan.rows}
    resolved = {target.task: target for target in targets}
    if set(planned) != set(resolved):
        only_plan = sorted(set(planned) - set(resolved))
        only_disk = sorted(set(resolved) - set(planned))
        problems.append(
            f"task set differs: plan-only={only_plan[:6]} disk-only={only_disk[:6]}"
        )
    for task in sorted(set(planned) & set(resolved)):
        row, target = planned[task], resolved[task]
        if row.target != target.target:
            problems.append(
                f"{task}: plan target {row.target} != resolved {target.target}"
            )
        state = states.get(task)
        if state is None:
            continue
        if state.poisoned:
            problems.append(f"{task}: I9 result in quarantine")
        if int(row.have) != int(state.progress_count):
            problems.append(
                f"{task}: plan have {row.have} != eligible progress {state.progress_count}"
            )
        ledger_now = None if state.ledger is None else Path(state.ledger).name
        if row.run_id != ledger_now:
            problems.append(f"{task}: plan run_id {row.run_id} != ledger {ledger_now}")
    return problems
