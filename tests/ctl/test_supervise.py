"""Supervision: stop before the layout pool is burned, and never stop someone
else's container."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from longmech.ctl import health, runner, supervise


# --------------------------------------------------------------------------
# the safety property that matters most
# --------------------------------------------------------------------------
def test_refuses_to_stop_a_campaign_container() -> None:
    """The campaign's own containers are named mech-*; they are off limits."""
    calls: list[list[str]] = []

    def run(args, **kwargs):
        calls.append(list(args))
        return None

    with pytest.raises(supervise.UnsafeContainerName):
        supervise.stop_container("mech-fold_clothes-l0-g3-1795678265", run=run)
    assert calls == []


def test_stops_an_owned_container() -> None:
    calls: list[list[str]] = []

    def run(args, **kwargs):
        calls.append(list(args))
        return None

    supervise.stop_container("mechctl-foo-123", grace=5, run=run)
    assert calls == [["docker", "stop", "--time", "5", "mechctl-foo-123"]]


# --------------------------------------------------------------------------
# snapshots
# --------------------------------------------------------------------------
def test_quiet_window_is_zero_before_the_first_batch() -> None:
    """No _result.json yet must not look like "infinitely quiet"."""
    snap = supervise.Snapshot(now=100.0, ledger_mtime=0.0, unstable_nums=0)
    assert snap.quiet_seconds == 0.0


def test_quiet_window_uses_the_result_mtime() -> None:
    snap = supervise.Snapshot(now=100.0, ledger_mtime=40.0, unstable_nums=0)
    assert snap.quiet_seconds == 60.0


def test_read_unstable_from_manifest(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "_resume_run1.json").write_text(
        json.dumps({"unstable_nums": 5}), encoding="utf-8"
    )
    assert supervise.read_unstable(seed_dir, "run1") == 5
    assert supervise.read_unstable(seed_dir, "other") == 0


def test_benign_startup_lines_are_not_camera_failures() -> None:
    """The exact lines that caused a false positive on 2026-11-26."""
    from longmech.ctl import health

    benign = [
        "Found duplicate of category 'Replicator' - was 'Annotators', adding 'Fabric Reader'",
        "    data = _resize_data_for_overscan(data, data_params)",
        "    out, info = self.tiled_cameras[cam_id].get_data(annotator_name, out=out)",
    ]
    for line in benign:
        assert not health.looks_like_camera_failure(line), line


def test_only_a_giving_up_manager_is_a_capture_failure() -> None:
    """The bare TypeError is routine (135 of them in one successful run)."""
    from longmech.ctl import health

    assert not health.looks_like_camera_failure(
        "TypeError: unsupported operand type(s) for -: 'NoneType' and 'NoneType'"
    )
    assert not health.looks_like_camera_failure(
        "[TiledCaptureManager] reinit_cameras (reason=get_obs capture failed: ...)"
    )
    assert health.looks_like_camera_failure(
        "[get_obs] reinit_cameras retry failed: TypeError: unsupported operand"
    )


def test_watcher_ignores_earlier_runs(tmp_path: Path) -> None:
    """A slot log is appended across runs; history is not this run's failure."""
    log = tmp_path / "run.log"
    log.write_text(
        "TypeError: unsupported operand type(s) for -: 'NoneType' and 'NoneType'\n",
        encoding="utf-8",
    )
    watcher = supervise.CameraLogWatcher(log)  # starts at EOF
    assert watcher.poll(now=10.0) is None
    with log.open("a", encoding="utf-8") as handle:
        handle.write("[get_obs] reinit_cameras retry failed: TypeError: x\n")
    assert watcher.poll(now=20.0) == 20.0


def test_camera_watcher_remembers_and_is_sticky(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    log.write_text("all good\n", encoding="utf-8")
    watcher = supervise.CameraLogWatcher(log, start_at_end=False)
    assert watcher.poll(now=10.0) is None
    with log.open("a", encoding="utf-8") as handle:
        handle.write("[get_obs] reinit_cameras retry failed: TypeError: x\n")
    assert watcher.poll(now=20.0) == 20.0
    # sticky: the first sighting is remembered, later polls do not move it
    assert watcher.poll(now=99.0) == 20.0


# --------------------------------------------------------------------------
# the loop
# --------------------------------------------------------------------------
def _snapshots(*snaps):
    seq = list(snaps)

    def next_snapshot() -> supervise.Snapshot:
        return seq.pop(0) if len(seq) > 1 else seq[0]

    return next_snapshot


def test_exits_when_the_process_exits() -> None:
    report = supervise.supervise(
        is_running=lambda: False,
        snapshot=lambda: supervise.Snapshot(now=0, ledger_mtime=0, unstable_nums=0),
        stop=lambda name: pytest.fail("must not stop"),
        name="mechctl-x-1",
    )
    assert report.stopped is False
    assert report.reason == "process-exited"


def test_stops_on_unstable_threshold() -> None:
    stopped: list[str] = []
    report = supervise.supervise(
        is_running=lambda: True,
        snapshot=lambda: supervise.Snapshot(now=0, ledger_mtime=0, unstable_nums=9),
        stop=stopped.append,
        name="mechctl-x-1",
        sleep=lambda _: None,
        max_unstable=8,
    )
    assert report.stopped is True
    assert "unstable" in report.reason
    assert stopped == ["mechctl-x-1"]


def test_stops_when_the_ledger_goes_quiet() -> None:
    stopped: list[str] = []
    report = supervise.supervise(
        is_running=lambda: True,
        snapshot=lambda: supervise.Snapshot(
            now=10_000.0, ledger_mtime=1_000.0, unstable_nums=0, started_at=500.0
        ),
        stop=stopped.append,
        name="mechctl-x-1",
        sleep=lambda _: None,
        max_quiet_seconds=900,
    )
    assert report.stopped is True
    assert "no-ledger-growth" in report.reason


def test_does_not_stop_before_the_batch_lands() -> None:
    """An exception seen at t=100 with the last batch at t=90 must wait."""
    polls: list[int] = []

    def is_running() -> bool:
        polls.append(1)
        return len(polls) < 3

    report = supervise.supervise(
        is_running=is_running,
        snapshot=lambda: supervise.Snapshot(
            now=110.0, ledger_mtime=90.0, unstable_nums=0, exception_seen_at=100.0
        ),
        stop=lambda name: pytest.fail("must wait for the in-flight batch"),
        name="mechctl-x-1",
        sleep=lambda _: None,
        max_unstable=99,
        max_quiet_seconds=10_000,
        settle_seconds=300,
    )
    assert report.stopped is False


def test_stops_after_the_settle_window() -> None:
    stopped: list[str] = []
    report = supervise.supervise(
        is_running=lambda: True,
        snapshot=lambda: supervise.Snapshot(
            now=500.0, ledger_mtime=90.0, unstable_nums=0, exception_seen_at=100.0
        ),
        stop=stopped.append,
        name="mechctl-x-1",
        sleep=lambda _: None,
        max_unstable=99,
        max_quiet_seconds=10_000,
        settle_seconds=300,
    )
    assert report.stopped is True
    assert "exception" in report.reason
    assert stopped == ["mechctl-x-1"]


def test_max_polls_bounds_the_loop() -> None:
    report = supervise.supervise(
        is_running=lambda: True,
        snapshot=lambda: supervise.Snapshot(now=0, ledger_mtime=0, unstable_nums=0),
        stop=lambda name: pytest.fail("no rule fired"),
        name="mechctl-x-1",
        sleep=lambda _: None,
        max_unstable=99,
        max_quiet_seconds=10_000,
        max_polls=3,
    )
    assert report.stopped is False
    assert report.polls == 3


def test_a_resumed_ledger_still_gets_the_first_batch_budget() -> None:
    """A resumed ledger HAS a _result.json; that must not shorten the budget."""
    report = supervise.supervise(
        is_running=lambda: True,
        snapshot=lambda: supervise.Snapshot(
            now=3_000.0, ledger_mtime=100.0, unstable_nums=0,
            started_at=2_900.0, has_result=True,
        ),
        stop=lambda name: pytest.fail("killed before its first new batch"),
        name="mechctl-x-1",
        sleep=lambda _: None,
        max_unstable=99,
        max_quiet_seconds=900,
        first_result_timeout=7_200,
        max_polls=3,
    )
    assert report.stopped is False


def test_a_stale_result_file_does_not_trigger_an_immediate_stop() -> None:
    """Regression for the 2026-11-26 smoke.

    Resumed tasks have a _result.json whose mtime is days old.  Measuring
    quiet as now-mtime made the very first poll look like 47 hours of silence,
    so all 24 containers were stopped before their first batch.
    """
    report = supervise.supervise(
        is_running=lambda: True,
        snapshot=lambda: supervise.Snapshot(
            now=200.0, ledger_mtime=100.0, unstable_nums=0,
            started_at=190.0, has_result=True,
        ),
        stop=lambda name: pytest.fail("stopped on a stale mtime"),
        name="mechctl-x-1",
        sleep=lambda _: None,
        max_unstable=99,
        max_quiet_seconds=900,
        max_polls=3,
    )
    assert report.stopped is False


def test_first_batch_is_not_killed_by_the_quiet_rule() -> None:
    """A first episode takes 25-90 min; 900 s must not end it.

    Regression: the quiet window was measured from launch when no _result.json
    existed, which would have stopped every fresh task at the 15-minute mark --
    a 24-slot smoke run would have killed all 24.
    """
    report = supervise.supervise(
        is_running=lambda: True,
        snapshot=lambda: supervise.Snapshot(
            now=900.0, ledger_mtime=0.0, unstable_nums=0,
            started_at=0.0, has_result=False,
        ),
        stop=lambda name: pytest.fail("killed a legitimate first batch"),
        name="mechctl-x-1",
        sleep=lambda _: None,
        max_unstable=99,
        max_quiet_seconds=900,
        first_result_timeout=7200,
        max_polls=2,
    )
    assert report.stopped is False


def test_a_run_that_never_produces_a_batch_is_stopped() -> None:
    stopped: list[str] = []
    report = supervise.supervise(
        is_running=lambda: True,
        snapshot=lambda: supervise.Snapshot(
            now=8000.0, ledger_mtime=0.0, unstable_nums=0,
            started_at=0.0, has_result=False,
        ),
        stop=stopped.append,
        name="mechctl-x-1",
        sleep=lambda _: None,
        max_unstable=99,
        max_quiet_seconds=900,
        first_result_timeout=7200,
    )
    assert report.stopped is True
    assert stopped == ["mechctl-x-1"]


# --------------------------------------------------------------------------
# the name reaches the container
# --------------------------------------------------------------------------
def test_invocation_carries_the_container_name(tmp_path: Path) -> None:
    invocation = runner.build_invocation(
        runner=Path("/x"),
        task="t",
        gpu="0",
        seed=0,
        eval_num=10,
        run_id="r",
        key_file=str(tmp_path / "missing"),
        container_name="mechctl-t-42",
    )
    assert invocation.env["MECH_CONTAINER_NAME"] == "mechctl-t-42"
    assert invocation.container_name == "mechctl-t-42"


def test_a_slow_episode_is_not_silence_when_the_log_is_moving() -> None:
    """Silence is "nothing moved", not "no episode landed".

    The ledger is rewritten once per batch, i.e. when a whole episode finishes
    (25-90 min here), so ledger-quiet is the normal state for most of an episode.
    The log keeps moving while the simulator runs, and that is the clock the
    quiet rule has to read -- 900 s without either really does mean nothing is
    stepping.
    """
    now = 10_000.0
    # Mid-episode: last batch landed an hour ago, but the simulator is printing.
    snap = supervise.Snapshot(
        now=now, ledger_mtime=now - 3600, log_mtime=now - 30, unstable_nums=0,
        started_at=now - 7200, has_result=True,
    )
    assert snap.wrote_since_launch is True
    assert snap.quiet_seconds == pytest.approx(30.0)
    report = supervise.supervise(
        is_running=lambda: True,
        snapshot=lambda: snap,
        stop=lambda name: pytest.fail("killed a working episode"),
        name="mechctl-x-1",
        sleep=lambda _: None,
        max_unstable=99,
        max_quiet_seconds=health.MAX_QUIET_SECONDS_DEFAULT,
        max_polls=3,
    )
    assert report.stopped is False


def test_a_wedged_run_is_stopped_once_both_clocks_are_silent() -> None:
    """The 15-minute rule still has teeth when nothing at all is moving."""
    now = 10_000.0
    snap = supervise.Snapshot(
        now=now, ledger_mtime=now - 3600, log_mtime=now - 3600, unstable_nums=0,
        started_at=now - 7200, has_result=True,
    )
    stopped: list[str] = []
    report = supervise.supervise(
        is_running=lambda: True,
        snapshot=lambda: snap,
        stop=lambda name: stopped.append(name),
        name="mechctl-x-1",
        sleep=lambda _: None,
        max_unstable=99,
        max_quiet_seconds=health.MAX_QUIET_SECONDS_DEFAULT,
        max_polls=3,
    )
    assert report.stopped is True
    assert stopped == ["mechctl-x-1"]
