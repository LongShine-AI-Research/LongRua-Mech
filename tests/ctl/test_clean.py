"""The cache sweep: mounted directories are never touched."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from longmech.ctl import clean


def _run_dir(root: Path, name: str, *, payload: int = 1) -> Path:
    run = root / name
    for sub in ("xdg", "kit", "cuda"):
        target = run / "cache" / sub
        target.mkdir(parents=True, exist_ok=True)
        (target / "blob").write_bytes(b"x" * payload)
    (run / "home").mkdir(parents=True, exist_ok=True)
    (run / "home" / "rollout.jsonl").write_text("{}", encoding="utf-8")
    (run / "data").mkdir(parents=True, exist_ok=True)
    return run


def test_a_mounted_run_directory_is_never_touched(tmp_path: Path) -> None:
    live = _run_dir(tmp_path, "task_l0_s0_g0_100")
    dead = _run_dir(tmp_path, "task_l0_s0_g1_200")
    report = clean.sweep(tmp_path, dry_run=False, mounts=lambda: {live.name})
    assert report.violations == []
    assert (live / "cache" / "kit").is_dir()
    assert not (dead / "cache" / "kit").is_dir()
    # The audit trail inside a swept directory survives.
    assert (dead / "home" / "rollout.jsonl").is_file()
    assert (dead / "data").is_dir()


def test_an_epoch_collision_does_not_protect_the_wrong_directory(tmp_path: Path) -> None:
    """Two runs can share the trailing digits; only the mounted one is safe.

    ``imitate_sorting_sequence`` and ``match_and_pick_from_conveyor`` were created
    in the same second and share 1795572724, so a protection set keyed on an epoch
    cannot tell them apart -- and the run directory's epoch is a different number
    again (it is minted per invocation).  The mount table is the only answer.
    """
    live = _run_dir(tmp_path, "imitate_sorting_sequence_l0_s0_g0_1795572724")
    dead = _run_dir(tmp_path, "match_and_pick_from_conveyor_l0_s0_g1_1795572724")
    report = clean.sweep(tmp_path, dry_run=False, mounts=lambda: {live.name})
    assert (live / "cache" / "kit").is_dir()
    assert not (dead / "cache" / "kit").is_dir()
    assert report.violations == []


def test_dry_run_reports_without_removing(tmp_path: Path) -> None:
    dead = _run_dir(tmp_path, "task_l0_s0_g2_300")
    report = clean.sweep(tmp_path, dry_run=True, mounts=lambda: set())
    assert report.bytes_freed > 0
    assert report.removed == []
    assert (dead / "cache" / "kit").is_dir()


def test_missing_runs_root_is_not_an_error(tmp_path: Path) -> None:
    report = clean.sweep(tmp_path / "absent", dry_run=False, mounts=lambda: set())
    assert report.candidates == []
    assert report.violations == []


def test_mount_inspection_failure_leaves_caches_intact(tmp_path: Path, monkeypatch) -> None:
    live = _run_dir(tmp_path, "task_l0_s0_g0_100")

    def fake_docker(argv, *, check, **kwargs):
        assert check
        if argv[:2] == ["docker", "ps"]:
            return subprocess.CompletedProcess(argv, 0, stdout="running-id\n")
        assert argv[:2] == ["docker", "inspect"]
        raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(subprocess, "run", fake_docker)
    with pytest.raises(subprocess.CalledProcessError):
        clean.sweep(tmp_path, dry_run=False)
    assert (live / "cache" / "kit").is_dir()
