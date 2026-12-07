"""CLI behaviour: read-only by default, destructive only on explicit request."""

from __future__ import annotations

from pathlib import Path

from longmech.ctl import cli, ledger
from longmech.ctl.config import Campaign


def run(profile: Path, *args: str) -> int:
    return cli.main(["--profile", str(profile), *args])


def test_verify_exits_nonzero_on_blocking(profile_file: Path, capsys) -> None:
    code = run(profile_file, "verify")
    captured = capsys.readouterr()
    assert code == 1
    assert "I3_DIR_MISMATCH" in captured.out
    assert "official_total" in captured.out


def test_report_is_zero(profile_file: Path, capsys) -> None:
    assert run(profile_file, "report") == 0
    assert "target_total" in capsys.readouterr().out


def test_plan_writes_but_does_not_touch_eval_result(
    profile_file: Path, bench: Path, tmp_path: Path, capsys
) -> None:
    out = tmp_path / "plan.json"
    assert run(profile_file, "plan", "--out", str(out)) == 0
    assert out.is_file()
    assert "target=" in capsys.readouterr().out
    # planning must not move or write anything under eval_result
    assert not list(bench.glob("eval_result/**/_archive"))


def test_adopt_is_dry_run_by_default(
    profile_file: Path, campaign: Campaign, capsys
) -> None:
    seed_dir = campaign.seed_dir_for("solo_task")
    before = sorted(p.name for p in seed_dir.iterdir())
    assert run(profile_file, "adopt") == 0
    captured = capsys.readouterr()
    assert "dry-run" in captured.out
    assert "candidates_to_archive=" in captured.out
    # nothing moved, nothing written
    assert sorted(p.name for p in seed_dir.iterdir()) == before
    assert not (seed_dir / ledger.ARCHIVE_DIRNAME).exists()


def test_adopt_apply_without_yes_refuses(profile_file: Path, bench: Path, capsys) -> None:
    manifests = dict((p, p.read_bytes()) for p in bench.glob("eval_result/**/_resume_*.json"))
    assert run(profile_file, "adopt", "--apply") == 2
    assert "refusing to apply" in capsys.readouterr().err
    assert {p: p.read_bytes() for p in bench.glob("eval_result/**/_resume_*.json")} == manifests


def test_adopt_apply_archives_and_rebuilds(
    profile_file: Path, campaign: Campaign, capsys
) -> None:
    seed_dir = campaign.seed_dir_for("solo_task")
    assert run(profile_file, "adopt", "--apply", "--yes") == 0
    assert (seed_dir / ledger.ARCHIVE_DIRNAME).is_dir()
    assert len(ledger.candidates(seed_dir)) == 1
    assert ledger.manifest_violation(seed_dir) is None
