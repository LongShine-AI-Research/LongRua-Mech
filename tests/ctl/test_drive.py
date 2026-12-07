"""The pass loop: re-measured from the ledger, dry-run by default."""

from __future__ import annotations

from longmech.ctl import drive, ledger
from longmech.ctl import plan as plan_mod
from longmech.ctl.config import Campaign
from longmech.ctl.drive import RunOutcome
from longmech.ctl.target import build_targets


def _subset(campaign: Campaign, oracle, names):
    targets = build_targets(
        campaign.layout_root,
        campaign.task_yml,
        oracle.random_of(),
        exclude={task: 0 for task in oracle.open_tasks()},
    )
    return [t for t in targets if t.task in names]


def test_shortfall_uses_the_official_count(campaign: Campaign, oracle) -> None:
    targets = _subset(campaign, oracle, {"solo_task"})
    states = {t.task: ledger.inspect(campaign, t.task, oracle) for t in targets}
    rows = drive.shortfall(targets, states)
    assert rows[0].have == 1     # official, not the ledger's 5
    assert rows[0].gap == 49
    assert drive.done(rows) is False


def test_stall_requires_an_actual_claim() -> None:
    """A task that no slot ever reached must not accrue stall time."""
    verdict = drive.stall_verdict(
        task="t", last_progress=None, last_claim=None, now=10_000
    )
    assert verdict.drop is False
    assert verdict.reason == "never_claimed"


def test_stall_drops_only_after_idle_while_claimed() -> None:
    now = 10_000
    assert drive.stall_verdict(
        task="t", last_progress=now - 10, last_claim=now - 10, now=now, stall_seconds=100
    ).drop is False
    dropped = drive.stall_verdict(
        task="t", last_progress=now - 500, last_claim=now - 400, now=now, stall_seconds=100
    )
    assert dropped.drop is True


def test_dry_run_starts_nothing(campaign: Campaign, oracle, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    targets = _subset(campaign, oracle, {"clean_small"})
    states = {t.task: ledger.inspect(campaign, t.task, oracle) for t in targets}
    plan = plan_mod.build(campaign, targets, states)

    called: list[str] = []

    def runner(task, target, ledger_dir, run_id):
        called.append(task)
        return RunOutcome(ok=True)

    report = drive.run_pass(
        campaign=campaign,
        plan=plan,
        oracle=oracle,
        targets=targets,
        runner=runner,
        dry_run=True,
        journal_path=tmp_path / "journal.jsonl",
    )
    assert called == []
    assert report.launched == 0
    assert report.gaps_before == 7
    assert any("would run" in note for note in report.notes)


def test_pass_launches_and_shrinks_the_gap(
    campaign: Campaign, oracle, tmp_path, monkeypatch, write_result
) -> None:
    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    targets = _subset(campaign, oracle, {"clean_small"})
    states = {t.task: ledger.inspect(campaign, t.task, oracle) for t in targets}
    plan = plan_mod.build(campaign, targets, states)

    def runner(task, target, ledger_dir, run_id):
        # the "container" records the remaining layouts in the SAME directory
        write_result(ledger_dir, list(range(target)))
        return RunOutcome(ok=True, detail="simulated")

    report = drive.run_pass(
        campaign=campaign,
        plan=plan,
        oracle=oracle,
        targets=targets,
        runner=runner,
        dry_run=False,
        journal_path=tmp_path / "journal.jsonl",
    )
    assert report.launched == 1
    assert report.gaps_before == 7
    assert report.gaps_after == 0

    state = ledger.inspect(campaign, "clean_small", oracle)
    assert state.count == 10
    assert state.aligned is True
    assert state.unique is True


def test_pass_refuses_a_shadowed_task(
    campaign: Campaign, oracle, tmp_path, monkeypatch
) -> None:
    """solo_task is shadowed; the pass must refuse rather than write invisibly."""
    import pytest

    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    targets = _subset(campaign, oracle, {"solo_task"})
    states = {t.task: ledger.inspect(campaign, t.task, oracle) for t in targets}
    plan = plan_mod.build(campaign, targets, states)
    with pytest.raises(SystemExit):
        drive.run_pass(
            campaign=campaign,
            plan=plan,
            oracle=oracle,
            targets=targets,
            dry_run=True,
            journal_path=tmp_path / "journal.jsonl",
        )


def test_written_manifest_matches_the_ledger(
    campaign: Campaign, oracle, tmp_path, monkeypatch, write_result
) -> None:
    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    targets = _subset(campaign, oracle, {"clean_small"})
    states = {t.task: ledger.inspect(campaign, t.task, oracle) for t in targets}
    plan = plan_mod.build(campaign, targets, states)

    def runner(task, target, ledger_dir, run_id):
        write_result(ledger_dir, list(range(target)))
        return RunOutcome(ok=True)

    drive.run_pass(
        campaign=campaign,
        plan=plan,
        oracle=oracle,
        targets=targets,
        runner=runner,
        dry_run=False,
        journal_path=tmp_path / "journal.jsonl",
    )
    # the manifest now describes 10 episodes, so V5 must be clean
    assert ledger.manifest_violation(campaign.seed_dir_for("clean_small")) is None
