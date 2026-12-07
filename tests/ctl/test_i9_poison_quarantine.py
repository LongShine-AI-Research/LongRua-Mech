"""I9 through the ledger, supervision and campaign entry points."""

from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from longmech.ctl import cli, ledger, runner, supervise
from longmech.ctl.config import CLUSTER_LAUNCH_DIR


@pytest.fixture(autouse=True)
def fake_docker(tmp_path, monkeypatch):
    stub = tmp_path / "docker"
    stub.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")


def _json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _script(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _scored(run: Path, count: int, score: float) -> None:
    _json(run / "_result.json", {
        "run_id": run.name,
        "eval_time": count,
        "total_score": score,
        "details": {
            str(i): {"layout_id": i, "success": score > 0, "total_score": score}
            for i in range(count)
        },
    })


def test_adopt_keeps_13_healthy_episodes_over_50_enospc_episodes(
    profile_file, campaign, capsys,
):
    seed = campaign.seed_dir_for("paired_task_random")
    healthy = seed / "20261204T100000"
    poisoned = seed / "20261204T120000"
    _scored(healthy, 13, 47.7)
    _scored(poisoned, 50, 0)
    _json(poisoned / "policy" / "first" / "episode_record.json", {
        "run_id": poisoned.name,
        "status": "infra_error",
        "env_steps": 0,
        "calls": 0,
        "error": "No space left on device (os error 28)",
    })

    assert ledger.choose(ledger.candidates(seed)) == healthy
    assert cli.main(["--profile", str(profile_file), "shortfall"]) == 0
    assert "paired_task_random 13 25" in capsys.readouterr().out
    assert cli.main(["--profile", str(profile_file), "adopt", "--apply", "--yes"]) == 0
    assert ledger.candidates(seed) == [healthy]
    assert ledger.read_result(healthy)["total_score"] == 47.7
    assert (seed / "_archive" / poisoned.name / "_result.json").is_file()
    assert poisoned.name in capsys.readouterr().out


def test_verify_blocks_42_episode_partial_poison_from_a_matching_window(
    profile_file, campaign, tmp_path, monkeypatch, capsys,
):
    run = campaign.seed_dir_for("paired_task_random") / "partial"
    _scored(run, 42, 0)
    result = ledger.read_result(run)
    result["window_id"] = "20261204T120000"
    _json(run / "_result.json", result)
    policy_root = tmp_path / "policy"
    policy_root.mkdir()
    (policy_root / "other-window.log").write_text("ENOSPC\n", encoding="utf-8")
    monkeypatch.setenv("MECH_POLICY_RECORDS", str(policy_root))
    assert ledger.choose([run], policy_root=policy_root) == run

    (policy_root / "20261204T120000.log").write_text(
        'episode finished {"env_steps": 0, "calls": 0}\nENOSPC\n', encoding="utf-8"
    )
    assert cli.main(["--profile", str(profile_file), "verify", "--quiet"]) == 1
    out = capsys.readouterr().out
    assert "I9_INFRA_POISON paired_task_random: partial" in out
    assert "42 zero-score layouts" in out
    assert ledger.choose([run], policy_root=policy_root) is None


def test_zero_scores_without_correlated_infra_evidence_remain_eligible(tmp_path):
    run = tmp_path / "zero-scores"
    _scored(run, 50, 0)
    _json(run / "policy" / "result.json", {
        "run_id": "unrelated", "status": "infra_error", "env_steps": 0, "calls": 0,
    })
    assert ledger.choose([run]) == run


def test_all_poisoned_can_be_archived_but_cannot_be_scheduled(
    profile_file, campaign, tmp_path, capsys,
):
    seed = campaign.seed_dir_for("paired_task_random")
    run = seed / "poisoned"
    _scored(run, 50, 0)
    _json(run / ledger.INFRA_MARKER, {"run_id": run.name, "reason": "ENOSPC"})
    prefix = ["--profile", str(profile_file)]
    queue = tmp_path / "jobs"
    assert cli.main([*prefix, "shortfall", "--write-jobs", str(queue)]) == 0
    output = capsys.readouterr()
    assert "paired_task_random 0 25" in output.out
    assert "I9" in output.err
    assert "paired_task_random" not in queue.read_text(encoding="utf-8")
    assert cli.main([*prefix, "adopt", "--apply", "--yes"]) == 0
    assert ledger.candidates(seed) == []
    assert (seed / "_archive" / run.name / "_result.json").is_file()
    assert ledger.ensure_ledger(campaign, "paired_task_random") != run


def test_adopt_cannot_archive_an_unvalidated_result_while_writer_holds_lease(
    profile_file, campaign, write_result,
):
    run = campaign.seed_dir_for("clean_small") / "mech-clean_small-l0-s0-g0-100"
    with ledger.Lease.for_task(campaign, "clean_small"):
        ledger.begin_result_guard(run)
        write_result(run, range(10))
        with pytest.raises(SystemExit, match="another writer holds"):
            cli.main(["--profile", str(profile_file), "adopt", "--apply", "--yes"])
        assert run.is_dir()
        assert ledger.choose([run]) is None


def test_supervisor_stops_on_two_consecutive_finished_zero_step_episodes(tmp_path):
    log = tmp_path / "slot.log"
    log.write_text("old run: No space left on device (os error 28)\n", encoding="utf-8")
    records = tmp_path / "this-attempt"
    watch = supervise.PolicyWatcher(log, records)
    stopped = []
    episode = 0

    def snapshot():
        return supervise.Snapshot(now=0, ledger_mtime=0, unstable_nums=0,
                                  infra_reason=watch.poll())

    def next_poll(_):
        nonlocal episode
        episode += 1
        if episode == 2:  # Polling the same record again is not a second episode.
            return
        steps = {1: 0, 3: 1, 4: 0, 5: 0}[episode]
        record = {"status": "completed", "env_steps": steps, "calls": steps}
        _json(records / str(episode) / "episode_record.json", record)
        _json(records / str(episode) / "result.json", record)

    report = supervise.supervise(
        is_running=lambda: True, snapshot=snapshot, abort=stopped.append,
        stop=lambda _: pytest.fail("I9 must bypass the graceful stop"),
        name="mechctl-test", sleep=next_poll, max_polls=7,
    )
    assert stopped == ["mechctl-test"]
    assert report.status == "infra_quarantine"
    assert "2 consecutive" in report.reason
    assert episode == 5


def test_live_zero_step_counts_require_finished_episodes(tmp_path):
    log = tmp_path / "new.log"
    records = tmp_path / "records"
    watch = supervise.PolicyWatcher(log, records)
    log.write_text("episode started env_steps=0 calls=0\n" * 2, encoding="utf-8")
    for episode in ("ep1", "ep2"):
        _json(records / episode / "result.json", {"status": "started", "env_steps": 0, "calls": 0})
    assert watch.poll() is None
    assert not watch.saw_episode
    _json(records / "ep1" / "result.json", {"status": "completed", "env_steps": 0, "calls": 0})
    with log.open("a", encoding="utf-8") as handle:
        handle.write("episode finished env_steps=0 calls=0\n")
    assert watch.poll() is None  # One episode can appear in both sources.
    with log.open("a", encoding="utf-8") as handle:
        handle.write("episode finished\nepisode finished env_steps=0 calls=0\n")
    assert watch.poll() is None  # The middle episode has no counters.
    with log.open("a", encoding="utf-8") as handle:
        handle.write("episode finished env_steps=0 calls=0\n")
    assert watch.poll() == "2 consecutive zero-step episodes"


def test_force_stop_falls_back_to_killing_only_the_named_container():
    calls = []

    def docker(argv, *, timeout, **kwargs):
        assert timeout == supervise.DOCKER_ABORT_TIMEOUT_SECONDS
        calls.append(argv)
        if argv[1] == "stop":
            raise subprocess.TimeoutExpired(argv, timeout)

    supervise.abort_container("mechctl-test", run=docker)
    assert calls == [
        ["docker", "stop", "--time", "0", "mechctl-test"],
        ["docker", "kill", "mechctl-test"],
    ]


def test_run_one_refuses_below_80_gib_before_starting_a_runner(
    profile_file, campaign, tmp_path, monkeypatch, capsys,
):
    runner_path = tmp_path / "runner.sh"
    launched = tmp_path / "launched"
    runner_path.write_text(f'#!/bin/bash\ntouch -- "{launched}"\n', encoding="utf-8")
    runner_path.chmod(0o755)
    monkeypatch.delenv("MECH_MIN_FREE_GB", raising=False)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=79 * 1024**3))

    assert cli.main([
        "--profile", str(profile_file), "run-one", "--task", "clean_small", "--gpu", "0",
        "--runner", str(runner_path), "--execute",
    ]) == 75
    assert "79.0 GiB free" in capsys.readouterr().err
    assert not launched.exists()
    assert not (campaign.state_dir / "journal.jsonl").exists()


def test_cluster_shell_preflight_refuses_before_creating_a_run_or_calling_docker(
    profile_file, campaign, tmp_path, monkeypatch,
):
    launched = tmp_path / "docker-called"
    _script(tmp_path / "docker", f'touch -- "{launched}"')
    policy = tmp_path / campaign.policy
    policy.mkdir()
    runs = tmp_path / "runs"
    monkeypatch.setenv("MECH_PROFILE", str(profile_file))
    monkeypatch.setenv("MECH_PYTHON", sys.executable)
    monkeypatch.setenv("MECH_POLICY_DIR", str(policy))
    monkeypatch.setenv("MECH_RUNS", str(runs))
    monkeypatch.setenv("MECH_KEY", "fixture-key")
    monkeypatch.setenv("MECH_IMAGE", "fixture-image")
    monkeypatch.setenv("MECH_MIN_FREE_GB", str(2**64))
    for name in ("CONDA", "CUROBO", "X11", "ASSETS_OFFICIAL", "OV_SEED", "CODEX_BIN"):
        monkeypatch.setenv(f"MECH_{name}", str(tmp_path))
    result = subprocess.run(
        ["bash", str(CLUSTER_LAUNCH_DIR / "run_mech_container.sh"), "0", "clean_small"],
        capture_output=True, text=True, check=False, timeout=10,
    )
    assert result.returncode == 75
    assert "I9 disk headroom" in result.stderr
    assert not launched.exists()
    assert not runs.exists()


def test_quick_infra_error_exit_cannot_make_new_scores_resumable(
    profile_file, campaign, tmp_path, capsys,
):
    run = campaign.seed_dir_for("clean_small") / "mech-clean_small-l0-s0-g0-100"
    next_result = tmp_path / "new_result.json"
    _json(next_result, {"eval_time": 4, "details": {
        str(i): {"layout_id": i, "success": i < 3} for i in range(4)
    }})
    fake = tmp_path / "runner.sh"
    fake.write_text(
        '#!/bin/bash\nset -e\n'
        f'cp -- "{next_result}" "{run / "_result.json"}"\n'
        'mkdir -p "$LONGMECH_RESULT_DIR/a"\n'
        'echo \'{"status": "infra_error", "env_steps": 0, "calls": 0}\' '
        '> "$LONGMECH_RESULT_DIR/a/result.json"\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    assert cli.main([
        "--profile", str(profile_file), "run-one", "--task", "clean_small", "--gpu", "0",
        "--runner", str(fake), "--execute", "--min-free-gb", "0", "--poll-interval", "0.01",
    ]) == 76
    assert "infra_quarantine" in capsys.readouterr().out
    assert ledger.choose([run]) is None
    assert len(ledger.read_manifest(run.parent, run.name)["details"]) == 3


def test_runner_exit_checks_a_final_episode_summary_without_a_newline(
    profile_file, campaign, tmp_path, capsys,
):
    run = campaign.seed_dir_for("clean_small") / "mech-clean_small-l0-s0-g0-100"
    fake = _script(tmp_path / "runner", """
echo 'episode stopped env_steps=0 calls=0'
printf '%s' 'episode stopped env_steps=0 calls=0'
""")
    assert cli.main([
        "--profile", str(profile_file), "run-one", "--task", "clean_small", "--gpu", "0",
        "--runner", str(fake), "--execute", "--min-free-gb", "0", "--poll-interval", "0.01",
    ]) == 76
    assert "2 consecutive zero-step episodes" in capsys.readouterr().out
    assert ledger.choose([run]) == run


@pytest.mark.parametrize("abort_confirmed", [True, False])
def test_unconfirmed_exit_preserves_guard_and_write_lease(
    profile_file, campaign, write_result, capsys, monkeypatch, abort_confirmed,
):
    run = campaign.seed_dir_for("clean_small") / "mech-clean_small-l0-s0-g0-100"

    def wait(timeout):
        assert timeout == supervise.ABORT_WAIT_SECONDS
        if abort_confirmed:
            raise subprocess.TimeoutExpired("runner", timeout)
        return 0

    def spawn(invocation, *, log_path):
        write_result(run, range(5))
        _json(Path(invocation.env["LONGMECH_RESULT_DIR"]) / "episode_record.json", {
            "status": "infra_error",
        })
        return SimpleNamespace(pid=9999, poll=lambda: None, wait=wait), StringIO()

    def abort(name):
        if not abort_confirmed:
            raise supervise.ContainerStopUnconfirmed(f"could not confirm Docker stopped {name}")

    monkeypatch.setattr(runner, "spawn", spawn)
    monkeypatch.setattr(supervise, "abort_container", abort)
    assert cli.main([
        "--profile", str(profile_file), "run-one", "--task", "clean_small", "--gpu", "0",
        "--execute", "--min-free-gb", "0",
    ]) == 79
    assert "infra_quarantine" in capsys.readouterr().out
    assert ledger.Lease.for_task(campaign, "clean_small").path.is_file()
    assert ledger.choose([run]) is None
    assert len(ledger.read_manifest(run.parent, run.name)["details"]) == 3


def test_prelaunch_guard_blocks_even_if_enospc_prevents_postmortem_write(tmp_path, monkeypatch):
    run = tmp_path / "guarded"
    _scored(run, 13, 47.7)
    baseline = ledger.begin_result_guard(run)
    assert ledger.choose([run]) == run
    _scored(run, 50, 0)

    def no_space(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(ledger, "_write_guard", no_space)
    assert ledger.finish_result_guard(run, baseline, infra_reason="ENOSPC") == "ENOSPC"
    assert ledger.choose([run]) is None


@pytest.mark.parametrize("corruption", ["truncate", "wrong_shape", "delete", "crash"])
def test_damaged_result_stays_quarantined_even_without_policy_records(
    profile_file, campaign, tmp_path, capsys, corruption,
):
    run = campaign.seed_dir_for("clean_small") / "mech-clean_small-l0-s0-g0-100"
    result_path = run / "_result.json"
    body = {
        "truncate": f"printf '{{' > '{result_path}'",
        "wrong_shape": f"printf '{{\"details\":null}}' > '{result_path}'",
        "delete": f"rm -- '{result_path}'",
        "crash": f"touch -- '{result_path}'\nexit 139",
    }[corruption]
    fake = _script(tmp_path / "runner", body)
    prefix = ["--profile", str(profile_file)]
    assert cli.main([
        *prefix, "run-one", "--task", "clean_small", "--gpu", "0", "--runner", str(fake),
        "--execute", "--min-free-gb", "0", "--poll-interval", "0.01",
    ]) == 76
    assert cli.main([*prefix, "verify", "--quiet"]) == 1
    assert "I9_INFRA_POISON clean_small" in capsys.readouterr().out
    assert len(ledger.read_manifest(run.parent, run.name)["details"]) == 3


def test_soft_oom_boot_is_quarantined_on_third_launch_and_stays_out_of_queue(
    profile_file, tmp_path, capsys, monkeypatch,
):
    launches = tmp_path / "launches"
    fake = tmp_path / "runner.sh"
    fake.write_text(
        '#!/bin/bash\n'
        f'echo "boot" >> "{launches}"\n'
        'echo "torch.OutOfMemoryError: CUDA out of memory" >&2\n'
        'exit 0\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.delenv("MECH_INIT_RETRY_CAP", raising=False)
    prefix = ["--profile", str(profile_file)]
    run_one = [*prefix, "run-one", "--task", "clean_small", "--gpu", "0",
               "--runner", str(fake), "--execute", "--min-free-gb", "0", "--poll-interval", "0.01"]
    assert [cli.main(run_one) for _ in range(4)] == [77, 77, 78, 78]
    assert launches.read_text(encoding="utf-8").splitlines() == ["boot"] * 3
    assert "soft_oom_quarantined" in capsys.readouterr().out

    queue = tmp_path / "jobs.txt"
    assert cli.main([*prefix, "shortfall", "--write-jobs", str(queue)]) == 0
    assert "clean_small" not in queue.read_text(encoding="utf-8")
    assert "soft_oom_quarantined" in capsys.readouterr().err

    assert cli.main([*prefix, "reset-init", "--task", "clean_small"]) == 0
    assert cli.main(run_one) == 77


def test_cluster_worker_retries_three_boots_then_claims_next_task(
    profile_file, campaign, tmp_path, monkeypatch,
):
    launched = tmp_path / "launched"
    fake = _script(tmp_path / "runner", f"""
echo "$2" >> '{launched}'
if [[ "$2" == clean_small ]]; then
  echo 'VkResult VK_ERROR_OUT_OF_DEVICE_MEMORY' >&2
fi
""")
    state = campaign.state_dir
    state.mkdir()
    (state / "jobs.txt").write_text("clean_small 10\npaired_task_random 25\n", encoding="utf-8")
    (state / "keys.txt").write_text("fixture-key\n", encoding="utf-8")
    monkeypatch.setenv("MECH_PROFILE", str(profile_file))
    monkeypatch.setenv("MECH_PYTHON", sys.executable)
    monkeypatch.setenv("MECH_RUNNER", str(fake))
    monkeypatch.setenv("MECH_MIN_FREE_GB", "0")
    monkeypatch.delenv("MECH_INIT_RETRY_CAP", raising=False)
    subprocess.run(["bash", str(CLUSTER_LAUNCH_DIR / "slot_worker.sh"), "0", "1", "2"],
                   check=True, timeout=30)
    assert launched.read_text(encoding="utf-8").splitlines() == [
        "clean_small", "clean_small", "clean_small", "paired_task_random",
    ]
    log = (state / "logs" / "g0s1.log").read_text(encoding="utf-8")
    assert "3/3 failed boots" in log
    assert "clean_small rc=78" in log
