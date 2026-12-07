"""plan.json: immutable, and refused when it no longer describes reality."""

from __future__ import annotations

from pathlib import Path

from longmech.ctl import ledger
from longmech.ctl import plan as plan_mod
from longmech.ctl.config import Campaign
from longmech.ctl.target import build_targets


def _targets(campaign: Campaign, oracle):
    return build_targets(
        campaign.layout_root,
        campaign.task_yml,
        oracle.random_of(),
        exclude={task: 0 for task in oracle.open_tasks()},
    )


def _states(campaign: Campaign, oracle, targets):
    return {t.task: ledger.inspect(campaign, t.task, oracle) for t in targets}


def test_plan_totals(campaign: Campaign, oracle) -> None:
    targets = _targets(campaign, oracle)
    states = _states(campaign, oracle, targets)
    plan = plan_mod.build(campaign, targets, states)
    assert plan.total_target == 110       # 25 + 25 + 50 + 10
    assert plan.total_have == 29          # 25 + 0 + 1 + 3
    assert plan.total_gap == 81


def test_plan_records_evidence(campaign: Campaign, oracle) -> None:
    targets = _targets(campaign, oracle)
    states = _states(campaign, oracle, targets)
    plan = plan_mod.build(campaign, targets, states)
    rows = {row.task: row for row in plan.rows}
    assert rows["paired_task"].target == 25
    assert rows["paired_task"].ledger is not None
    assert rows["solo_task"].have == 1          # official, not ledger's 5
    assert rows["solo_task"].ledger is not None
    assert "mech-solo_task-l0-s0-g0-100" in rows["solo_task"].ledger


def test_plan_roundtrip(campaign: Campaign, oracle, tmp_path: Path) -> None:
    targets = _targets(campaign, oracle)
    states = _states(campaign, oracle, targets)
    original = plan_mod.build(campaign, targets, states)
    path = plan_mod.write(original, tmp_path / "plan.json")
    loaded = plan_mod.load(path)
    assert loaded.total_target == original.total_target
    assert [r.task for r in loaded.rows] == [r.task for r in original.rows]


def test_verify_against_accepts_a_fresh_plan(campaign: Campaign, oracle) -> None:
    targets = _targets(campaign, oracle)
    states = _states(campaign, oracle, targets)
    plan = plan_mod.build(campaign, targets, states)
    assert plan_mod.verify_against(plan, targets, states) == []


def test_verify_against_detects_a_moved_ledger(campaign: Campaign, oracle) -> None:
    targets = _targets(campaign, oracle)
    states = _states(campaign, oracle, targets)
    plan = plan_mod.build(campaign, targets, states)

    # the shadowing directory is archived, so the ledger becomes the scorer's pick
    state = states["solo_task"]
    ledger.apply_archive(ledger.archive_plan(state))
    states_after = _states(campaign, oracle, targets)
    problems = plan_mod.verify_against(plan, targets, states_after)
    assert any("have" in p or "run_id" in p for p in problems)


def test_verify_against_detects_a_changed_target(campaign: Campaign, oracle) -> None:
    targets = _targets(campaign, oracle)
    states = _states(campaign, oracle, targets)
    plan = plan_mod.build(campaign, targets, states)

    from longmech.ctl.target import Target

    shifted = [
        Target(
            task=t.task,
            disk=t.disk,
            yml_cap=t.yml_cap,
            need=t.need,
            target=t.target + 1,
            limiter=t.limiter,
        )
        for t in targets
    ]
    problems = plan_mod.verify_against(plan, shifted, states)
    assert any("target" in p for p in problems)


def test_verify_against_detects_extra_tasks(campaign: Campaign, oracle) -> None:
    targets = _targets(campaign, oracle)
    states = _states(campaign, oracle, targets)
    plan = plan_mod.build(campaign, targets, states)
    problems = plan_mod.verify_against(plan, targets[:-1], states)
    assert any("task set differs" in p for p in problems)
