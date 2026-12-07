"""In-run stopping rules.

A sticky capture failure does not raise, it retires layouts; and retired
("unstable") envs are excluded from ``success_nums``/``fail_nums``, so
``eval_time`` never advances and the evaluator keeps asking for more layouts.
One run with a dead annotator therefore burns the whole remaining layout pool --
on 2026-11-25 that was 604 layouts against 348 recorded.

So a constant ``eval_num = target`` needs host-side stopping rules. I9 stops
immediately on infrastructure poison or a simulator boot error. I8 uses two
other rules:

1.  batch-boundary stop: once an exception is seen, wait for the current batch to
    land in ``_result.json`` (its mtime moves, or a settle window elapses) and
    only then stop, so nothing already evaluated is thrown away;
2.  hard bound: ``unstable_nums`` over a cap, or the ledger unchanged for too
    long, stops the run even if no log line was ever matched.

Rule 2 is the one that must not be optional: log patterns are a convenience, the
pool is not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_UNSTABLE_DEFAULT = 8
# What "quiet" has to mean for 15 minutes to be an anomaly.
#
# It cannot mean "no new _result.json": the evaluator writes that once per batch,
# i.e. when a whole episode finishes (25-90 min here), so a working run is
# legitimately ledger-quiet for most of an episode.  Silence is therefore measured
# as "neither the ledger NOR the process log has moved", and the log does move
# during a healthy episode -- across 24 running containers its worst staleness was
# 111 s.  With that input, 900 s really does mean nothing is stepping.
MAX_QUIET_SECONDS_DEFAULT = 900
SETTLE_SECONDS_DEFAULT = 300

STOP_NONE = "run"
STOP_UNSTABLE = "stop:unstable"
STOP_QUIET = "stop:no-ledger-growth"
STOP_EXCEPTION = "stop:camera-exception"

INFRA_QUARANTINE = "infra_quarantine"
INFRA_QUARANTINE_RC = 76
ZERO_STEP_LIMIT = 2
POLICY_RECORD_NAMES = ("episode_record.json", "result.json")

INIT_FAILURE = "init_failure"
INIT_FAILURE_RC = 77
SOFT_OOM_QUARANTINED = "soft_oom_quarantined"
SOFT_OOM_QUARANTINED_RC = 78
ABORT_UNCONFIRMED_RC = 79


def infra_log_reason(text: str) -> str | None:
    lower = text.lower()
    if re.search(r"\benospc\b|no space left on device|\bos error 28\b", lower):
        return "ENOSPC (No space left on device)"
    if re.search(r"\binfra_error\b", text, re.IGNORECASE):
        return "policy status=infra_error"
    return None


def infra_record_reason(record: dict) -> str | None:
    status = record.get("status")
    if status in ("infra_error", INFRA_QUARANTINE):
        return f"policy status={status}"
    for field in ("error", "reason", "message"):
        reason = infra_log_reason(str(record.get(field, "")))
        if reason:
            return reason
    return None


def _zero(value: object) -> bool:
    return not isinstance(value, bool) and value in (0, "0")


def zero_step_episode(record: dict) -> bool:
    return _zero(record.get("env_steps")) and _zero(record.get("calls"))


def finished_log_episode(text: str) -> bool:
    return bool(re.search(
        r"\bepisode[ _-]+(?:finished|completed|ended|stopped|result|summary)\b|"
        r"\b(?:finished|completed|ended|stopped) episode\b|"
        r"\bstatus[\"']?\s*[:=]+\s*[\"']?(?:completed|finished)\b",
        text, re.IGNORECASE,
    ))


def log_episode(text: str) -> dict[str, str]:
    """Counters on a policy episode summary line, if present."""
    return dict(re.findall(r'\b(env_steps|calls)["\']?\s*[:=]+\s*["\']?(\d+)\b(?!\.)', text))


def initialization_log_reason(text: str) -> str | None:
    """Signals checked by the supervisor before any episode finishes."""
    if re.search(
        r"\bsoft[-_ ]oom\b|\bout of (?:gpu |cuda |device )?memory|outofmemoryerror|"
        r"cudaerrormemoryallocation|cuda_error_out_of_memory|vk_error_out_of_device_memory|"
        r"failed to (?:initialize|start|boot) (?:the )?"
        r"(?:simulator|simulationapp|isaac sim|kit)\b|"
        r"\b(?:simulator|simulationapp) (?:initialization|boot|startup) failed",
        text, re.IGNORECASE,
    ):
        return text.strip()[:300]
    return None


@dataclass(frozen=True)
class Decision:
    stop: bool
    reason: str

    def __bool__(self) -> bool:  # pragma: no cover - convenience only
        return self.stop


def should_stop(
    *,
    unstable_nums: int,
    quiet_seconds: float,
    max_unstable: int = MAX_UNSTABLE_DEFAULT,
    max_quiet_seconds: float = MAX_QUIET_SECONDS_DEFAULT,
) -> Decision:
    """Rule 2: hard bound, independent of log monitoring."""
    if unstable_nums >= max_unstable:
        return Decision(True, f"{STOP_UNSTABLE}({unstable_nums}>={max_unstable})")
    if quiet_seconds >= max_quiet_seconds:
        return Decision(
            True, f"{STOP_QUIET}({int(quiet_seconds)}s>={int(max_quiet_seconds)}s)"
        )
    return Decision(False, STOP_NONE)


def batch_boundary_ready(
    *,
    exception_seen_at: float | None,
    ledger_mtime: float,
    now: float,
    settle_seconds: float = SETTLE_SECONDS_DEFAULT,
) -> bool:
    """Rule 1: is it safe to stop without discarding an evaluated batch?

    Safe when the ledger has been rewritten since the exception (the batch that
    was in flight has landed), or when the settle window has elapsed (nothing is
    going to land).
    """
    if exception_seen_at is None:
        return True
    if ledger_mtime >= exception_seen_at:
        return True
    return (now - exception_seen_at) >= settle_seconds


def decide(
    *,
    unstable_nums: int,
    quiet_seconds: float,
    exception_seen_at: float | None,
    ledger_mtime: float,
    now: float,
    infra_reason: str | None = None,
    initialization_error: str | None = None,
    max_unstable: int = MAX_UNSTABLE_DEFAULT,
    max_quiet_seconds: float = MAX_QUIET_SECONDS_DEFAULT,
    settle_seconds: float = SETTLE_SECONDS_DEFAULT,
) -> Decision:
    """I9 failures take effect immediately, before I8 checks."""
    if infra_reason:
        return Decision(True, f"{INFRA_QUARANTINE}: {infra_reason}")
    if initialization_error:
        return Decision(True, f"{INIT_FAILURE}: {initialization_error}")
    hard = should_stop(
        unstable_nums=unstable_nums,
        quiet_seconds=quiet_seconds,
        max_unstable=max_unstable,
        max_quiet_seconds=max_quiet_seconds,
    )
    if hard.stop:
        return hard
    if exception_seen_at is not None and batch_boundary_ready(
        exception_seen_at=exception_seen_at,
        ledger_mtime=ledger_mtime,
        now=now,
        settle_seconds=settle_seconds,
    ):
        return Decision(True, STOP_EXCEPTION)
    return Decision(False, STOP_NONE)


# Markers must be things that only appear when capture actually failed.
#
# An earlier set included "Replicator", "annotator" and "overscan" as hints.  Every
# simulator start logs `Found duplicate of category 'Replicator'` at t+13s, so the
# watcher declared a camera failure on every run and the 24-slot smoke stopped
# itself before its first batch.  These are now the two lines that the capture
# path emits when -- and only when -- it has given up on a frame:
#
#   [TiledCaptureManager] reinit_cameras (reason=get_obs capture failed: TypeError: ...)
#   TypeError: unsupported operand type(s) for -: 'NoneType' and 'NoneType'
# Only the manager *giving up* is a death.  The bare TypeError is routine: a run
# that recorded episodes successfully logged 135 of them, and a run that was
# stopped as "camera failure" logged 120-267 with zero reinit_cameras.  Matching
# the TypeError killed healthy runs.
CAMERA_MARKERS = (
    "reinit_cameras retry failed",
)


def looks_like_camera_failure(line: str) -> bool:
    """Cheap classifier for log lines; never authoritative on its own."""
    return any(marker in line for marker in CAMERA_MARKERS)
