"""Watch one container and stop it before it burns the layout pool.

A sticky capture failure does not crash the evaluator: it retires layouts and
keeps asking for more.  Retired envs are excluded from ``success_nums`` /
``fail_nums``, so ``eval_time`` never advances and a single run will consume
every remaining layout (604 on 2026-11-25).  With ``EVAL_NUM`` pinned to the
task's target that is worse than the old per-run cap, so something outside the
container has to stop it.

Two safety properties matter more than the rules themselves:

* the only container this module will ever stop is one whose name starts with
  ``mechctl-`` -- names it created itself.  A campaign runs other containers
  named ``mech-*`` concurrently and none of them may be touched;
* capture errors usually stop at a batch boundary to keep completed episodes.
  I9 stops as soon as it sees infrastructure or initialization failure.

Everything is injected (clock, sleep, running predicate, snapshot, stop) so the
policy is testable without Docker.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import containers, health

CONTAINER_PREFIX = "mechctl-"
STOP_GRACE_SECONDS = 30
DOCKER_ABORT_TIMEOUT_SECONDS = 10
ABORT_WAIT_SECONDS = 30
# One episode runs 25-90 minutes; give the first batch two hours before calling
# a run catatonic.
FIRST_RESULT_TIMEOUT_DEFAULT = 2 * 3600
POLL_INTERVAL_DEFAULT = 2.0


class UnsafeContainerName(RuntimeError):
    """Refusing to stop a container this plane did not create."""


class ContainerStopUnconfirmed(RuntimeError):
    """Docker could not confirm that the container stopped."""


# --------------------------------------------------------------------------
# stopping
# --------------------------------------------------------------------------
def _require_owned_name(name: str) -> None:
    if not name.startswith(CONTAINER_PREFIX):
        raise UnsafeContainerName(
            f"refusing to stop {name!r}: not a {CONTAINER_PREFIX}* container. "
            "The campaign's own containers use the 'mech-' prefix and must not "
            "be touched."
        )


def stop_container(
    name: str,
    *,
    grace: int = STOP_GRACE_SECONDS,
    run: Callable[..., object] | None = None,
) -> None:
    """``docker stop`` exactly one container, and only an owned one."""
    _require_owned_name(name)
    runner = run or subprocess.run
    runner(["docker", "stop", "--time", str(int(grace)), name], check=False)


def abort_container(name: str, *, run: Callable[..., object] | None = None) -> None:
    """Force-stop an owned container with bounded Docker calls."""
    _require_owned_name(name)
    runner = run or subprocess.run

    def docker(argv, **kwargs):
        return runner(argv, timeout=DOCKER_ABORT_TIMEOUT_SECONDS, **kwargs)

    for command in (["stop", "--time", "0"], ["kill"]):
        try:
            docker(["docker", *command, name], check=True, capture_output=True)
        except (OSError, subprocess.SubprocessError):
            continue
        return

    # With --rm, a container can exit between the failing poll and Docker stop.
    try:
        if not containers.is_running(name, run=docker):
            return
    except (OSError, subprocess.SubprocessError):
        pass
    raise ContainerStopUnconfirmed(f"could not confirm Docker stopped {name}")


# --------------------------------------------------------------------------
# snapshots
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Snapshot:
    now: float
    ledger_mtime: float
    unstable_nums: int
    exception_seen_at: float | None = None
    started_at: float | None = None
    has_result: bool = True
    # Last write to the run's own log.  This is the liveness input: the ledger is
    # only rewritten when a whole episode lands (25-90 min), so on its own it
    # cannot tell a slow episode from a wedged simulator.
    log_mtime: float = 0.0
    infra_reason: str | None = None
    initialization_error: str | None = None

    @property
    def quiet_seconds(self) -> float:
        """How long NOTHING has moved during this run.

        Silence is the later of three clocks: the ledger, the process log, and
        the launch time.

        * the ledger, because a batch landing is the progress that matters;
        * the log, because simulation output keeps arriving *within* an episode,
          and without it a healthy 90-minute episode looks like 90 minutes of
          silence;
        * the launch time, because a resumed ledger's mtime is days old and using
          it raw made the first poll look like days of silence -- that killed all
          24 containers of the 2026-11-26 smoke before their first batch.
        """
        clocks = [self.ledger_mtime, self.log_mtime]
        if self.started_at is not None:
            clocks.append(self.started_at)
        # 0.0 is a legitimate timestamp (tests build snapshots with epoch 0), so
        # only "no clock at all" collapses to zero.
        if not clocks or (self.started_at is None and max(clocks) <= 0):
            return 0.0
        return self.now - max(clocks)

    @property
    def wrote_since_launch(self) -> bool:
        """True only once a batch landed during THIS run.

        A resumed ledger already has a _result.json, so "has_result" says nothing
        about whether this container has produced anything yet -- and the first
        new episode still takes 25-90 minutes.
        """
        if not self.ledger_mtime or self.started_at is None:
            return False
        return self.ledger_mtime >= self.started_at

    @property
    def since_start_seconds(self) -> float:
        # 0.0 is a legitimate timestamp in tests, so test for None
        if self.started_at is None:
            return 0.0
        return self.now - self.started_at


def ledger_mtime(ledger_dir: Path) -> float:
    result = Path(ledger_dir) / "_result.json"
    try:
        return result.stat().st_mtime
    except OSError:
        return 0.0


def file_mtime(path: Path) -> float:
    """Last write to ``path``, or 0 when it does not exist yet.

    Used for the run log, which is the liveness clock *inside* an episode: the
    ledger only moves when an episode lands, so a healthy 90-minute episode would
    otherwise be indistinguishable from a wedged simulator.
    """
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return 0.0


def read_unstable(seed_dir: Path, run_id: str) -> int:
    """``unstable_nums`` from the resume manifest (batch granularity).

    Read from the manifest rather than scraping logs: it is the evaluator's own
    accounting, and it survives a log format change.
    """
    path = Path(seed_dir) / f"_resume_{run_id}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    try:
        return int(data.get("unstable_nums", 0) or 0)
    except (TypeError, ValueError):
        return 0


class CameraLogWatcher:
    """Remembers when a capture-failure marker first appeared in the run log."""

    def __init__(self, path: Path, *, start_at_end: bool = True) -> None:
        self.path = Path(path)
        self._seen_at: float | None = None
        # The slot log is appended to across runs.  Reading from the beginning
        # meant a failure from a previous run counted as this run's -- on
        # 2026-11-26 the logs already held ~9600 such lines, so every container
        # was stopped on its first poll.
        self._offset = 0
        if start_at_end:
            try:
                self._offset = self.path.stat().st_size
            except OSError:
                self._offset = 0

    def poll(self, now: float) -> float | None:
        if self._seen_at is not None:
            return self._seen_at
        try:
            with self.path.open("rb") as handle:
                handle.seek(self._offset)
                chunk = handle.read()
                self._offset = handle.tell()
        except OSError:
            return None
        text = chunk.decode("utf-8", errors="replace")
        for line in text.splitlines():
            if health.looks_like_camera_failure(line):
                self._seen_at = now
                break
        return self._seen_at


class PolicyWatcher:
    """Read this attempt's appended log and isolated per-episode records."""

    def __init__(self, log_path: Path, record_dir: Path) -> None:
        self.log_path = Path(log_path)
        self.record_dir = Path(record_dir)
        self.infra_reason: str | None = None
        self.initialization_error: str | None = None
        self.saw_episode = False
        try:
            self._offset = self.log_path.stat().st_size
        except FileNotFoundError:
            self._offset = 0
        self._partial = ""
        self._log_streak = 0
        self._log_zero_steps = False

    def _poll_log(self, *, final: bool) -> None:
        try:
            with self.log_path.open("rb") as handle:
                handle.seek(self._offset)
                chunk = handle.read()
                self._offset = handle.tell()
        except OSError:
            return
        lines = (self._partial + chunk.decode("utf-8", errors="replace")).split("\n")
        self._partial = "" if final else lines.pop()
        for index, line in enumerate([*lines, self._partial]):
            if line.startswith("# mechctl "):
                continue
            reason = health.infra_log_reason(line)
            if reason:
                self.infra_reason = reason
                return
            if not self.saw_episode and not self.initialization_error:
                self.initialization_error = health.initialization_log_reason(line)
            if index == len(lines) or not health.finished_log_episode(line):
                continue
            episode = health.log_episode(line)
            self.saw_episode |= len(episode) == 2
            self._log_streak = self._log_streak + 1 if health.zero_step_episode(episode) else 0
            if self._log_streak >= health.ZERO_STEP_LIMIT:
                self._log_zero_steps = True

    def _episode_records(self) -> list[tuple[int, Path, dict]]:
        records_by_episode: dict[Path, tuple[int, Path, dict]] = {}
        for name in health.POLICY_RECORD_NAMES:
            for path in self.record_dir.rglob(name):
                try:
                    written = path.stat().st_mtime_ns
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue  # A record may still be in the middle of a write.
                if not isinstance(record, dict) or not record:
                    continue
                reason = health.infra_record_reason(record)
                if reason:
                    self.infra_reason = f"{path.name}: {reason}"
                if record.get("status") in (
                    "pending", "starting", "started", "running", "initializing", "in_progress",
                ):
                    continue
                # Prefer episode_record.json for counters when both files exist.
                records_by_episode.setdefault(path.parent, (written, path, record))
        return sorted(records_by_episode.values())

    def poll(self, *, final: bool = False) -> str | None:
        if self.infra_reason:
            return self.infra_reason
        self._poll_log(final=final)
        if self.infra_reason:
            return self.infra_reason
        records = self._episode_records()
        self.saw_episode |= bool(records)
        if not self.infra_reason:
            streak = 0
            for _, _, record in records:
                streak = streak + 1 if health.zero_step_episode(record) else 0
                if streak >= health.ZERO_STEP_LIMIT:
                    break
            # Each source can establish a streak. Combining their counts would
            # count a single episode twice when it appears in both sources.
            if streak >= health.ZERO_STEP_LIMIT or self._log_zero_steps:
                self.infra_reason = f"{health.ZERO_STEP_LIMIT} consecutive zero-step episodes"
        return self.infra_reason

    @property
    def boot_failure(self) -> str | None:
        return None if self.saw_episode else self.initialization_error


# --------------------------------------------------------------------------
# the loop
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class StopReport:
    stopped: bool
    reason: str
    polls: int

    @property
    def status(self) -> str:
        return self.reason.partition(": ")[0]


def supervise(
    *,
    is_running: Callable[[], bool],
    snapshot: Callable[[], Snapshot],
    stop: Callable[[str], None],
    name: str,
    abort: Callable[[str], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    interval: float = POLL_INTERVAL_DEFAULT,
    max_unstable: int = health.MAX_UNSTABLE_DEFAULT,
    max_quiet_seconds: float = health.MAX_QUIET_SECONDS_DEFAULT,
    settle_seconds: float = health.SETTLE_SECONDS_DEFAULT,
    first_result_timeout: float = FIRST_RESULT_TIMEOUT_DEFAULT,
    max_polls: int | None = None,
) -> StopReport:
    polls = 0
    while is_running():
        polls += 1
        snap = snapshot()
        # Before the first batch there is no _result.json, and a legitimate first
        # episode takes 25-90 minutes.  The quiet rule must not be applied to
        # that window or every fresh task is killed at the 15-minute mark; a
        # separate, much longer timeout covers "never produced anything".
        # The clock is the same either way; only the budget differs.  A first
        # episode legitimately takes 25-90 minutes, so before any batch exists
        # the generous timeout applies.
        quiet_seconds = snap.quiet_seconds
        max_quiet = (
            max_quiet_seconds if snap.wrote_since_launch else first_result_timeout
        )
        decision = health.decide(
            unstable_nums=snap.unstable_nums,
            quiet_seconds=quiet_seconds,
            exception_seen_at=snap.exception_seen_at,
            ledger_mtime=snap.ledger_mtime,
            now=snap.now,
            infra_reason=snap.infra_reason,
            initialization_error=None if snap.wrote_since_launch else snap.initialization_error,
            max_unstable=max_unstable,
            max_quiet_seconds=max_quiet,
            settle_seconds=settle_seconds,
        )
        if decision.stop:
            if abort is not None and decision.reason.startswith(
                (health.INFRA_QUARANTINE, health.INIT_FAILURE)
            ):
                try:
                    abort(name)
                except ContainerStopUnconfirmed as exc:
                    return StopReport(False, f"{decision.reason} ({exc})", polls)
            else:
                stop(name)
            return StopReport(True, decision.reason, polls)
        if max_polls is not None and polls >= max_polls:
            return StopReport(False, "stop:max-polls", polls)
        sleep(interval)
    return StopReport(False, "process-exited", polls)
