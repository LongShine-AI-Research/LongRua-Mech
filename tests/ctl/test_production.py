"""The production seams: ledger creation, invocation building, CLI adapters."""

from __future__ import annotations

import json
import subprocess
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from longmech.ctl import cli, ledger, runner, supervise
from longmech.ctl.config import Campaign


# --------------------------------------------------------------------------
# ensure_ledger
# --------------------------------------------------------------------------
def test_ensure_ledger_returns_the_only_candidate(campaign: Campaign) -> None:
    got = ledger.ensure_ledger(campaign, "clean_small")
    assert got.name == "mech-clean_small-l0-s0-g0-100"


def test_ensure_ledger_refuses_ambiguity(campaign: Campaign) -> None:
    """Writing into one of two candidate dirs would be invisible to the scorer."""
    with pytest.raises(ledger.AmbiguousLedger):
        ledger.ensure_ledger(campaign, "solo_task")


def test_ensure_ledger_creates_the_first_one(campaign: Campaign) -> None:
    created = ledger.ensure_ledger(campaign, "open_task", gpu="3")
    assert created.is_dir()
    assert created.parent == campaign.seed_dir_for("open_task")
    assert created.name.startswith("mech-open_task-")
    assert "-g3-" in created.name
    # empty until the first batch lands: invisible to the scorer, not a candidate
    assert ledger.candidates(created.parent) == []
    # but it is reused, so a task never spreads across fresh directories
    assert ledger.ensure_ledger(campaign, "open_task", gpu="4") == created


# --------------------------------------------------------------------------
# runner invocation
# --------------------------------------------------------------------------
def test_invocation_pins_run_id_and_target(tmp_path: Path) -> None:
    key = tmp_path / "key"
    key.write_text("secret-key\n", encoding="utf-8")
    invocation = runner.build_invocation(
        runner=Path("/x/run_mech_container.sh"),
        task="t",
        gpu="2",
        seed=0,
        eval_num=37,
        run_id="ledger-dir",
        key_file=str(key),
    )
    assert invocation.argv == ["/x/run_mech_container.sh", "2", "t", "1", "0"]
    assert invocation.env["EVAL_NUM"] == "37"
    assert invocation.env["MECH_RESUME_RUN_ID"] == "ledger-dir"
    assert invocation.env["MECH_KEY"] == "secret-key"


def test_exported_key_wins_over_the_file(tmp_path: Path, monkeypatch) -> None:
    """Each slot draws its own key from the pool; the file is only a fallback."""
    key = tmp_path / "key"
    key.write_text("from-file", encoding="utf-8")
    monkeypatch.setenv("MECH_KEY", "from-pool")
    invocation = runner.build_invocation(
        runner=Path("/x"),
        task="t",
        gpu="0",
        seed=0,
        eval_num=1,
        run_id="r",
        key_file=str(key),
    )
    assert invocation.env["MECH_KEY"] == "from-pool"


def test_dry_run_execute_does_nothing(tmp_path: Path) -> None:
    invocation = runner.Invocation(argv=["echo", "would-run"], env={})
    result = runner.execute(invocation, log_path=tmp_path / "log", dry_run=True)
    assert result.dry_run is True
    assert result.ok is True
    assert not (tmp_path / "log").exists()


# --------------------------------------------------------------------------
# CLI: shortfall is the single definition of "still short"
# --------------------------------------------------------------------------
def test_shortfall_uses_targets_and_official_counts(profile_file: Path, capsys) -> None:
    assert cli.main(["--profile", str(profile_file), "shortfall"]) == 0
    rows = {}
    for line in capsys.readouterr().out.strip().splitlines():
        task, have, want = line.split()
        rows[task] = (int(have), int(want))
    # paired_task already has 25/25; the rest are short
    assert "paired_task" not in rows
    assert rows["paired_task_random"] == (0, 25)   # paired half, not 50
    assert rows["clean_small"] == (3, 10)          # disk-limited
    assert rows["solo_task"] == (1, 50)            # official count, not the union's 5


def test_shortfall_writes_jobs(profile_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "jobs.txt"
    cli.main(["--profile", str(profile_file), "shortfall", "--write-jobs", str(out)])
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    parsed = dict(line.split() for line in lines)
    assert parsed["paired_task_random"] == "25"
    assert parsed["solo_task"] == "50"


# --------------------------------------------------------------------------
# CLI: run-one pins the ledger and rebuilds the manifest without launching
# --------------------------------------------------------------------------
def test_run_one_dry_run_pins_ledger_and_manifest(
    profile_file: Path, campaign: Campaign, tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    code = cli.main(
        [
            "--profile",
            str(profile_file),
            "run-one",
            "--task",
            "clean_small",
            "--gpu",
            "9",
            "--log",
            str(tmp_path / "run.log"),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "eval_num=10" in out
    assert "dry_run=True" in out

    seed_dir = campaign.seed_dir_for("clean_small")
    manifest = ledger.existing_manifest(seed_dir)
    assert manifest is not None
    assert manifest["run_id"] == "mech-clean_small-l0-s0-g0-100"
    assert manifest["details"] and manifest["success_nums"] + manifest["fail_nums"] == len(
        manifest["details"]
    )
    assert ledger.manifest_violation(seed_dir) is None


def test_run_one_delta_asks_for_have_plus_n(
    profile_file: Path, campaign: Campaign, tmp_path: Path, monkeypatch, capsys
) -> None:
    """A smoke run must ask for "already recorded + 1", not a flat 1.

    eval_env exits immediately when its own count already meets EVAL_NUM, so a
    flat 1 against a ledger holding 3 would do nothing at all.
    """
    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    assert cli.main(
        [
            "--profile", str(profile_file), "run-one",
            "--task", "clean_small", "--gpu", "0", "--delta", "1",
            "--log", str(tmp_path / "run.log"),
        ]
    ) == 0
    out = capsys.readouterr().out
    assert "eval_num=4" in out          # 3 already recorded + 1


def test_run_one_renews_lease_and_passes_selected_profile(
    profile_file: Path, campaign: Campaign, monkeypatch,
) -> None:
    # The environment policy overrides the old label in the selected profile.
    with profile_file.open("a", encoding="utf-8") as profile:
        profile.write("policy: LegacyLabel\n")
    monkeypatch.setenv("MECH_POLICY", campaign.policy)
    monkeypatch.setenv("MECH_PROFILE", str(profile_file.with_name("other.yml")))
    clock = 1000.0
    monkeypatch.setattr(ledger.time, "time", lambda: clock)
    lease_path = ledger.Lease.for_task(campaign, "clean_small").path

    def fake_spawn(invocation, *, log_path):
        assert invocation.argv[0] == str(runner.DEFAULT_RUNNER)
        assert invocation.env["MECH_PROFILE"] == str(profile_file)
        assert invocation.env["MECH_POLICY"] == campaign.policy
        assert invocation.env["MECH_BENCH"] == str(campaign.bench)
        assert log_path == campaign.state_dir / "logs" / "clean_small.log"
        payload = json.loads(lease_path.read_text(encoding="utf-8"))
        assert payload["container"] == invocation.container_name
        assert payload["at"] == clock
        return SimpleNamespace(pid=12345, wait=lambda timeout: 0), StringIO()

    def fake_supervise(*, snapshot, **kwargs):
        nonlocal clock
        clock += 90
        snapshot()
        assert json.loads(lease_path.read_text(encoding="utf-8"))["at"] == clock
        return supervise.StopReport(stopped=False, reason="exited", polls=1)

    monkeypatch.setattr(runner, "check_disk_headroom", lambda *a, **kw: [])
    monkeypatch.setattr(runner, "spawn", fake_spawn)
    monkeypatch.setattr(supervise, "supervise", fake_supervise)
    assert cli.main([
        "--profile", str(profile_file), "run-one", "--task", "clean_small", "--gpu", "0",
        "--execute",
    ]) == 0
    assert not lease_path.exists()


def test_run_one_wait_timeout_keeps_the_runner_lease(
    profile_file: Path, campaign: Campaign, monkeypatch, write_result,
) -> None:
    task = "clean_small"
    runner_pid = 12345
    seed_dir = campaign.seed_dir_for(task)
    run_dir = seed_dir / "mech-clean_small-l0-s0-g0-100"

    def wait(*, timeout):
        raise subprocess.TimeoutExpired(str(runner.DEFAULT_RUNNER), timeout)

    def fake_supervise(**kwargs):
        write_result(run_dir, list(range(4)))
        return supervise.StopReport(stopped=True, reason="stop:quiet", polls=1)

    def fake_spawn(invocation, *, log_path):
        return SimpleNamespace(pid=runner_pid, wait=wait), StringIO()

    monkeypatch.setattr(runner, "check_disk_headroom", lambda *a, **kw: [])
    monkeypatch.setattr(runner, "spawn", fake_spawn)
    monkeypatch.setattr(supervise, "supervise", fake_supervise)
    with pytest.raises(SystemExit, match="lease retained"):
        cli.main([
            "--profile", str(profile_file), "run-one", "--task", task, "--gpu", "0",
            "--execute", "--wait-timeout", "0.01",
        ])

    manifest = ledger.read_manifest(seed_dir, run_dir.name)
    assert manifest is not None and len(manifest["details"]) == 3
    path = ledger.Lease.for_task(campaign, task).path
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert not ledger.lease_is_stale(
        payload, host=payload["host"], now=payload["at"] + 60, ttl_seconds=1,
        pid_alive=lambda pid: pid == runner_pid, container_running=lambda name: False,
    )


def test_run_one_delta_is_a_noop_when_already_at_target(
    profile_file: Path, tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    assert cli.main(
        [
            "--profile", str(profile_file), "run-one",
            "--task", "paired_task", "--gpu", "0", "--delta", "1",
        ]
    ) == 0
    assert "nothing to do" in capsys.readouterr().out


def test_run_one_refuses_a_shadowed_task(profile_file: Path, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    with pytest.raises(SystemExit):
        cli.main(
            ["--profile", str(profile_file), "run-one", "--task", "solo_task", "--gpu", "0"]
        )


def test_run_one_refuses_a_renumbered_ledger(
    profile_file: Path, campaign: Campaign, tmp_path, monkeypatch
) -> None:
    """V7: continuing would overwrite recorded episodes."""
    ledger_dir = campaign.seed_dir_for("clean_small") / "mech-clean_small-l0-s0-g0-100"
    path = ledger_dir / "_result.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["details"].pop("1")
    data["eval_time"] = len(data["details"])
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    with pytest.raises(SystemExit):
        cli.main(
            ["--profile", str(profile_file), "run-one", "--task", "clean_small", "--gpu", "0"]
        )


def test_run_one_refuses_an_unknown_task(profile_file: Path, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    with pytest.raises(SystemExit):
        cli.main(
            ["--profile", str(profile_file), "run-one", "--task", "nope", "--gpu", "0"]
        )
