"""Stopping rules, including the one that must not depend on log monitoring."""

from __future__ import annotations

from longmech.ctl import health


def test_stable_run_keeps_going() -> None:
    decision = health.should_stop(unstable_nums=0, quiet_seconds=10)
    assert decision.stop is False


def test_unstable_cap_stops_the_run() -> None:
    """A dead annotator retires layouts without advancing eval_time.

    Without this bound one run burns the whole remaining layout pool.
    """
    decision = health.should_stop(unstable_nums=8, quiet_seconds=1, max_unstable=8)
    assert decision.stop is True
    assert "unstable" in decision.reason


def test_quiet_ledger_stops_the_run() -> None:
    decision = health.should_stop(
        unstable_nums=0, quiet_seconds=901, max_quiet_seconds=900
    )
    assert decision.stop is True
    assert "no-ledger-growth" in decision.reason


def test_batch_boundary_without_exception_is_ready() -> None:
    assert health.batch_boundary_ready(
        exception_seen_at=None, ledger_mtime=0, now=100
    )


def test_batch_boundary_waits_for_the_batch_to_land() -> None:
    # exception at t=100, ledger last written at t=90 -> not safe yet
    assert not health.batch_boundary_ready(
        exception_seen_at=100, ledger_mtime=90, now=110, settle_seconds=300
    )
    # the in-flight batch landed
    assert health.batch_boundary_ready(
        exception_seen_at=100, ledger_mtime=105, now=110, settle_seconds=300
    )
    # or the settle window elapsed with nothing landing
    assert health.batch_boundary_ready(
        exception_seen_at=100, ledger_mtime=90, now=401, settle_seconds=300
    )


def test_decide_prefers_the_hard_bound() -> None:
    decision = health.decide(
        unstable_nums=9,
        quiet_seconds=1,
        exception_seen_at=None,
        ledger_mtime=0,
        now=100,
        max_unstable=8,
    )
    assert decision.stop is True
    assert "unstable" in decision.reason


def test_decide_stops_at_boundary_after_exception() -> None:
    decision = health.decide(
        unstable_nums=0,
        quiet_seconds=1,
        exception_seen_at=100,
        ledger_mtime=105,
        now=110,
    )
    assert decision.stop is True
    assert "exception" in decision.reason


def test_camera_marker_classifier() -> None:
    """Only the manager giving up counts; the TypeError is routine noise.

    Measured on 2026-11-26: a run that recorded episodes logged 135 TypeErrors,
    and a run stopped as "camera failure" logged 120-267 with zero
    reinit_cameras.  Matching the TypeError killed healthy runs.
    """
    assert not health.looks_like_camera_failure(
        "TypeError: unsupported operand type(s) for -: 'NoneType' and 'NoneType'"
    )
    assert not health.looks_like_camera_failure(
        "[TiledCaptureManager] reinit_cameras (reason=get_obs capture failed: ...)"
    )
    assert health.looks_like_camera_failure(
        "[get_obs] reinit_cameras retry failed: TypeError: unsupported operand"
    )
    assert not health.looks_like_camera_failure("episode 12 finished success")
