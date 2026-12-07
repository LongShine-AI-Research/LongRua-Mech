"""The ledger: the one ``_result.json`` the bench summariser will read.

The summariser answers "which episodes are done?" with
``latest_timestamp_dir(seed_dir)`` -- the lexicographically largest direct child
of the ``<seed>_<info>`` directory that contains a ``_result.json``. We check that
the scorer reads the selected ledger before continuing it.

The main hazards are:

* **Shadowing** (I3): more than one candidate directory means the scorer reads a
  different one than the campaign accumulates into.  We detect it, and ``adopt``
  can archive the losers so exactly one candidate remains.
* **Manifest overwrite** (V5): ``eval_env`` writes ``details[index]`` with
  ``index = idx + success_nums + fail_nums``.  A rebuilt manifest whose counters
  disagree with ``details`` makes the next batch overwrite recorded episodes at
  low indices.  ``build_manifest`` derives the counters FROM ``details`` and
  asserts the invariant.
* **Infrastructure poison** (I9): an ineligible result must never win adoption
  or enter the next resume manifest. The launch guard survives an interrupted
  supervisor or a disk too full to write a crash marker after the fact.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import health
from .config import Campaign

RESULT_NAME = "_result.json"
MANIFEST_PREFIX = "_resume_"
ARCHIVE_DIRNAME = "_archive"
INFRA_MARKER = "_infra_quarantine.json"
LIVE_POLICY_DIR = "_policy_runs"


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------
def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_result(run_dir: Path) -> dict[str, Any]:
    return _read_json(Path(run_dir) / RESULT_NAME)


def _details(result: dict[str, Any]) -> dict[str, Any]:
    details = result.get("details")
    return details if isinstance(details, dict) else {}


def _valid_result_shape(result: dict[str, Any]) -> bool:
    details = result.get("details")
    return isinstance(details, dict) and all(isinstance(entry, dict) for entry in details.values())


def details_of(run_dir: Path) -> dict[str, Any]:
    return _details(read_result(run_dir))


def layout_ids(details: dict[str, Any]) -> list[int]:
    """Layout ids recorded in ``details`` (the value, not the key)."""
    out: set[int] = set()
    for entry in details.values():
        if isinstance(entry, dict) and "layout_id" in entry:
            try:
                out.add(int(entry["layout_id"]))
            except (TypeError, ValueError):
                continue
    return sorted(out)


def has_result(run_dir: Path) -> bool:
    return (Path(run_dir) / RESULT_NAME).is_file()


def result_exists(run_dir: Path) -> bool:
    """Alias kept explicit for the supervisor: has this run produced a batch?"""
    return has_result(run_dir)


def result_stamp(run_dir: Path) -> list[int] | None:
    """Detect a rewrite, including a truncated file or a same-length replacement."""
    try:
        st = (run_dir / RESULT_NAME).stat()
    except FileNotFoundError:
        return None
    return [st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size]


def _write_guard(run_dir: Path, baseline: list[int] | None, **fields: str) -> None:
    tmp = run_dir / f"{INFRA_MARKER}.tmp"
    tmp.write_text(json.dumps({"baseline": baseline, **fields}) + "\n", encoding="utf-8")
    tmp.replace(run_dir / INFRA_MARKER)


def begin_result_guard(run_dir: Path) -> list[int] | None:
    """Under the write lease, record the last validated result before launching."""
    baseline = result_stamp(run_dir)
    _write_guard(run_dir, baseline)
    return baseline


def finish_result_guard(
    run_dir: Path, baseline: list[int] | None, *, infra_reason: str | None = None,
) -> str | None:
    """Validate a changed result before clearing its prelaunch guard."""
    if baseline != result_stamp(run_dir):
        if not infra_reason:
            result = read_result(run_dir)
            if not _valid_result_shape(result):
                infra_reason = f"launch left a missing or malformed {RESULT_NAME}"
            else:
                details = _details(result)
                infra_reason = (result_eval_time_violation(details, result)
                                or append_only_violation(details))
        if infra_reason:
            try:
                _write_guard(run_dir, baseline, reason=infra_reason)
            except OSError:
                # ENOSPC may prevent a new write. The original guard still blocks.
                pass
            return infra_reason
    (run_dir / INFRA_MARKER).unlink(missing_ok=True)
    return infra_reason


def _has_marker_without_result(run_dir: Path) -> bool:
    marker = run_dir / INFRA_MARKER
    # A new run starts with baseline=None. With no result yet it cannot have
    # poisoned a score. A disappeared result with a nonempty baseline can.
    return marker.is_file() and _read_json(marker).get("baseline", True) is not None


def candidates(seed_dir: Path) -> list[Path]:
    """Direct children with a result or I9 evidence that a result disappeared."""
    seed_dir = Path(seed_dir)
    if not seed_dir.is_dir():
        return []
    return sorted(
        child
        for child in seed_dir.iterdir()
        if child.is_dir()
        and child.name != ARCHIVE_DIRNAME
        and not child.name.startswith(MANIFEST_PREFIX)
        and (has_result(child) or _has_marker_without_result(child))
    )


def _zero_score_layouts(result: dict[str, Any]) -> int:
    def zero_score(entry: dict) -> bool:
        score = entry.get("total_score", entry.get("score"))
        return not isinstance(score, bool) and score in (0, "0", "0.0")

    details = _details(result)
    if zero_score(result):
        return len(layout_ids(details))
    zeros = {key: entry for key, entry in details.items()
             if isinstance(entry, dict) and zero_score(entry)}
    return len(layout_ids(zeros))


def _evidence_files(root: Path) -> Iterable[Path]:
    # Supervised attempts are correlated by the prewritten marker. An attempt
    # that never changed _result.json must not taint the previous ledger.
    for directory, dirs, names in os.walk(root):
        dirs[:] = [name for name in dirs if name not in (ARCHIVE_DIRNAME, LIVE_POLICY_DIR)]
        for name in names:
            if name in health.POLICY_RECORD_NAMES or name == INFRA_MARKER or name.endswith(".log"):
                yield Path(directory) / name


def _correlated(record: dict, run_ids: set[str], window_ids: set[str]) -> bool:
    if record.get("run_id") and str(record["run_id"]) not in run_ids:
        return False
    record_windows = {str(record[key]) for key in ("window_id", "window") if record.get(key)}
    return not window_ids or record_windows <= window_ids


def poison_reason(
    run_dir: Path, *, policy_root: Path | None = None, result: dict | None = None,
) -> str | None:
    """I9 evidence scoped to this ledger, separate from the scorer's counters."""
    run_dir = Path(run_dir)
    result = read_result(run_dir) if result is None else result
    reason = health.infra_record_reason(result)
    if reason:
        return f"{RESULT_NAME}: {reason}"

    run_ids = {run_dir.name}
    if result.get("run_id"):
        run_ids.add(str(result["run_id"]))
    window_ids = {str(result[key]) for key in ("window_id", "window") if result.get(key)}
    paths = list(_evidence_files(run_dir))
    if policy_root is not None:
        for identity in sorted(run_ids | window_ids):
            if Path(identity).name == identity and identity not in ("", ".", ".."):
                paths.extend(_evidence_files(Path(policy_root) / identity))
                paths.append(Path(policy_root) / f"{identity}.log")

    zeros = _zero_score_layouts(result)
    for path in paths:
        if path.suffix == ".log":
            if zeros < 5:
                continue
            try:
                with path.open(encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        reason = health.infra_log_reason(line)
                        if reason or health.zero_step_episode(health.log_episode(line)):
                            signal = reason or "zero steps/calls"
                            return f"{zeros} zero-score layouts; {path.name}: {signal}"
            except OSError:
                continue
            continue
        record = _read_json(path)
        if not _correlated(record, run_ids, window_ids):
            continue
        if path.name == INFRA_MARKER:
            if path == run_dir / INFRA_MARKER and "baseline" in record:
                if record["baseline"] == result_stamp(run_dir):
                    continue
                return record.get("reason") or "unvalidated result change in a guarded launch"
            return f"{path.name}: {record.get('reason') or health.INFRA_QUARANTINE}"
        reason = health.infra_record_reason(record)
        if reason:
            return f"{path.name}: {reason}"
        if zeros >= 5 and health.zero_step_episode(record):
            return f"{zeros} zero-score layouts; {path.name}: zero steps/calls"
    if not _valid_result_shape(result) and has_result(run_dir):
        return f"malformed or unreadable {RESULT_NAME}"
    return None


def _selection(
    cands: Iterable[Path], policy_root: Path | None,
) -> tuple[Path | None, int, dict[Path, str]]:
    best: tuple[int, str, Path] | None = None
    poisoned = {}
    for cand in cands:
        result = read_result(cand)
        reason = poison_reason(cand, policy_root=policy_root, result=result)
        if reason:
            poisoned[cand] = reason
            continue
        count = len(_details(result))
        key = (count, cand.name)
        if best is None or key > (best[0], best[1]):
            best = (count, cand.name, cand)
    return (None, 0, poisoned) if best is None else (best[2], best[0], poisoned)


def choose(cands: Iterable[Path], *, policy_root: Path | None = None) -> Path | None:
    """Pick the largest healthy ledger, breaking ties by name."""
    return _selection(cands, policy_root)[0]


class AmbiguousLedger(RuntimeError):
    """More than one directory carries a result; adopt before writing."""


class PoisonedLedger(AmbiguousLedger):
    """A candidate has I9 evidence and must be archived before resuming."""


def ensure_ledger(campaign: Campaign, task: str, gpu: str = "0") -> Path:
    """Return the ledger, creating the first one if the task has no results.

    Refuses when several candidates exist: writing into one of them would be
    invisible to the scorer, and which one is "right" is a migration decision
    (``mechctl adopt``), not something a slot may guess.
    """
    import time as _time

    seed_dir = campaign.seed_dir_for(task)
    cands = candidates(seed_dir)
    if len(cands) == 1:
        reason = poison_reason(cands[0], policy_root=campaign.policy_records)
        if reason:
            raise PoisonedLedger(f"{task}: I9 {cands[0].name}: {reason}; run `mechctl adopt`")
        return cands[0]
    if len(cands) > 1:
        raise AmbiguousLedger(
            f"{task}: {len(cands)} directories carry _result.json "
            f"({', '.join(c.name for c in cands[:4])}); run `mechctl adopt` first"
        )
    seed_dir.mkdir(parents=True, exist_ok=True)
    # A directory created by an earlier attempt that never recorded a batch has no
    # _result.json, so it is not a candidate -- but it is still the directory this
    # task should keep using.  Creating a fresh one every pass would leave a trail
    # of empty run dirs and, worse, mean the task never accumulates anywhere.
    preexisting = sorted(
        child
        for child in seed_dir.iterdir()
        if child.is_dir() and child.name != ARCHIVE_DIRNAME
    )
    if preexisting:
        return preexisting[-1]
    epoch = int(_time.time())
    prefix = f"mech-{task}-l0-s{campaign.seed}-g{gpu}-"
    while True:
        run_id = f"{prefix}{epoch}"
        ledger_dir = seed_dir / run_id
        if not (manifest_path(seed_dir, run_id).exists()
                or (seed_dir / ARCHIVE_DIRNAME / run_id).exists()):
            break
        epoch += 1  # A rapid retry after adoption must not inherit an archived run ID.
    ledger_dir.mkdir(parents=True, exist_ok=True)
    return ledger_dir


# --------------------------------------------------------------------------
# integrity
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LedgerState:
    task: str
    seed_dir: Path
    candidates: tuple[Path, ...]
    ledger: Path | None
    count: int
    official_dir: Path | None
    official_count: int
    poisoned: dict[Path, str] = field(default_factory=dict)

    @property
    def progress_count(self) -> int:
        """Keep I9 results out of scheduling while retaining the raw scorer count."""
        return self.count if self.official_dir in self.poisoned else self.official_count

    @property
    def unique(self) -> bool:
        return len(self.candidates) == 1

    @property
    def aligned(self) -> bool:
        """True when the campaign's ledger IS the scorer's directory."""
        if self.ledger is None or self.official_dir is None:
            return False
        return self.ledger.resolve() == self.official_dir.resolve()

    @property
    def shadowed(self) -> bool:
        return self.ledger is not None and not self.aligned


def inspect(campaign: Campaign, task: str, oracle) -> LedgerState:
    seed_dir = campaign.seed_dir_for(task)
    cands = tuple(candidates(seed_dir))
    ledger, count, poisoned = _selection(cands, campaign.policy_records)
    official = oracle.latest_dir(seed_dir)
    try:
        official_count = oracle.count(seed_dir)
    except (AttributeError, TypeError, ValueError):
        if official not in poisoned:
            raise
        official_count = 0  # The scorer could not read the quarantined result.
    return LedgerState(
        task=task,
        seed_dir=seed_dir,
        candidates=cands,
        ledger=ledger,
        count=count,
        official_dir=official,
        official_count=official_count,
        poisoned=poisoned,
    )


def append_only_violation(details: dict[str, Any]) -> str | None:
    """``details`` must keep the evaluator's positional keys 0..n-1.

    The summariser does ``int(key)`` and sorts by it, so renumbering or
    compacting keys changes which episodes count as "the first 25/50".
    """
    keys: list[int] = []
    for key in details:
        try:
            keys.append(int(key))
        except (TypeError, ValueError):
            return f"non-integer details key {key!r}"
    if not keys:
        return None
    keys.sort()
    if keys != list(range(len(keys))):
        return f"details keys are not 0..{len(keys) - 1}: {keys[:8]}..."
    return None


def layout_prefix_violation(result: dict[str, Any], limit: int) -> str | None:
    """Detect skipped, duplicated, substituted or extra layouts in a fixed cohort."""
    details = result.get("details")
    if not _valid_result_shape(result) or type(result.get("eval_time")) is not int:
        return "missing official details or integer eval_time"
    if result["eval_time"] != len(details) or len(details) > limit:
        return f"inconsistent eval_time or more than {limit} recorded episodes"
    if violation := append_only_violation(details):
        return violation
    ids = [entry.get("layout_id") for entry in details.values()]
    if any(type(index) is not int for index in ids):
        return "missing integer layout_id in official detail"
    if len(set(ids)) != len(ids):
        return "duplicate layout IDs in official result"
    if sorted(ids) != list(range(len(ids))):
        return f"layout IDs {sorted(ids)} differ from the planned prefix"
    return None


def layout_order(
    campaign: Campaign, task: str, excluded: Iterable[int] = ()
) -> list[int]:
    """Layout ids in the order the evaluator will walk them.

    ``SeedManager`` sorts the layout files by their numeric suffix and drops the
    ids the manifest lists as completed or abandoned, so what is left is
    ascending.  This is the order the evaluator retires seeds in when a capture
    fails: it asks for the next one and moves on.
    """
    from . import target as target_mod

    total = target_mod.layout_counts(campaign.layout_root).get(task, 0)
    skip = {int(x) for x in excluded}
    return [i for i in range(total) if i not in skip]


def unattributed_attempts(
    order: Iterable[int], recorded: Iterable[int]
) -> list[int]:
    """Layouts this run tried and did not record, derived from the ledger.

    On a capture failure the evaluator retires the seed instead of recording it,
    so it walks ``order`` from the front and only stops once enough episodes have
    landed.  When a run lands layout *x*, every layout before *x* that still has
    no result was attempted and failed.

    Returns empty when nothing landed: without a successful id there is no upper
    bound on how far the walk got, and guessing would quarantine healthy layouts
    after a run the supervisor killed early.
    """
    landed = {int(x) for x in recorded}
    last = -1
    for position, layout_id in enumerate(order):
        if int(layout_id) in landed:
            last = position
    if last < 0:
        return []
    return [
        int(layout_id)
        for position, layout_id in enumerate(order)
        if position <= last and int(layout_id) not in landed
    ]


def result_eval_time_violation(details: dict[str, Any], result: dict[str, Any]) -> str | None:
    """I1 for ``_result.json``: its own ``eval_time`` must equal len(details)."""
    eval_time = result.get("eval_time")
    if eval_time is None:
        return None
    try:
        eval_time = int(eval_time)
    except (TypeError, ValueError):
        return f"non-integer eval_time {eval_time!r}"
    if eval_time != len(details):
        return f"eval_time={eval_time} but len(details)={len(details)}"
    return None


# --------------------------------------------------------------------------
# resume manifest (campaign-authored data, never bench code)
# --------------------------------------------------------------------------
def manifest_path(seed_dir: Path, run_id: str) -> Path:
    return Path(seed_dir) / f"{MANIFEST_PREFIX}{run_id}.json"


def existing_manifest(seed_dir: Path) -> dict[str, Any] | None:
    seed_dir = Path(seed_dir)
    if not seed_dir.is_dir():
        return None
    found = sorted(seed_dir.glob(f"{MANIFEST_PREFIX}*.json"))
    for path in reversed(found):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            return data
    return None


def build_manifest(
    campaign: Campaign,
    task: str,
    ledger_dir: Path,
    *,
    abandoned: Iterable[int] = (),
    prior: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A resume manifest that is a faithful continuation of ``ledger_dir``.

    The counters are derived from ``details`` -- never copied from a previous
    manifest -- because ``eval_env`` resumes writing at
    ``index = success_nums + fail_nums`` and a mismatch overwrites episodes.
    """
    details = details_of(ledger_dir)
    run_id = Path(ledger_dir).name

    success = sum(
        1 for entry in details.values() if isinstance(entry, dict) and entry.get("success")
    )
    total = len(details)
    fail = total - success
    score_sum = 0.0
    for entry in details.values():
        if isinstance(entry, dict):
            try:
                score_sum += float(entry.get("score") or 0.0)
            except (TypeError, ValueError):
                continue

    if success + fail != total:  # pragma: no cover - arithmetic guard
        raise AssertionError("success+fail must equal len(details)")

    # The directory this manifest continues is the ledger itself.  Inheriting an
    # older manifest's save_dir looks harmless until adopt archives that
    # directory: eval_env would then resume into a path that no longer exists,
    # create it, and re-introduce the shadowing this plane exists to remove.
    save_dir = campaign.bench_relative(ledger_dir)

    payload: dict[str, Any] = {
        "run_id": run_id,
        "save_dir": save_dir,
        "task_name": task,
        "policy_name": campaign.policy,
        "config_name": campaign.env_cfg,
        "eval_seed": campaign.seed,
        "additional_info": campaign.additional_info,
        "success_nums": success,
        "fail_nums": fail,
        # Per-run counter: eval_env resets it to 0 at start and never restores it
        # on resume, so copying an old manifest's total would be false data
        # (and would trip the supervisor's unstable rule at launch).
        "unstable_nums": 0,
        "total_score": score_sum,
        "completed_layout_ids": layout_ids(details),
        "abandoned_layout_ids": sorted({int(x) for x in abandoned}),
        "details": details,
        "restart_count": 0,
    }
    assert_manifest_invariant(payload)
    return payload


def assert_manifest_invariant(payload: dict[str, Any]) -> None:
    """V5: the counters must describe ``details`` exactly."""
    details = payload.get("details") or {}
    total = len(details)
    success = int(payload.get("success_nums", -1))
    fail = int(payload.get("fail_nums", -1))
    if success < 0 or fail < 0:
        raise AssertionError("manifest counters missing")
    if success + fail != total:
        raise AssertionError(
            f"V5 violated: success({success})+fail({fail}) != len(details)={total};"
            " the next batch would overwrite episodes"
        )
    expected_ids = layout_ids(details)
    if sorted(int(x) for x in payload.get("completed_layout_ids") or []) != expected_ids:
        raise AssertionError("V5 violated: completed_layout_ids disagree with details")
    real_success = sum(
        1 for e in details.values() if isinstance(e, dict) and e.get("success")
    )
    if real_success != success:
        raise AssertionError(
            f"V5 violated: success_nums={success} but details hold {real_success}"
        )


def write_manifest(seed_dir: Path, payload: dict[str, Any]) -> Path:
    """Atomic write, mirroring the evaluator's own tmp+rename style."""
    path = manifest_path(seed_dir, str(payload["run_id"]))
    tmp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_manifest(seed_dir: Path, run_id: str) -> dict[str, Any] | None:
    """The manifest that belongs to one ledger, and only that one."""
    path = manifest_path(seed_dir, run_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def manifest_violation(seed_dir: Path, run_id: str | None = None) -> str | None:
    """Check the manifest that continues THIS ledger against its details (V5).

    ``run_id`` matters: after adopt, manifests for archived runs stay on disk
    and often sort higher than the kept ledger's.  Checking "the newest
    manifest" would report the archived one forever and never clear.
    """
    if run_id is not None:
        manifest = read_manifest(seed_dir, run_id)
    else:
        manifest = existing_manifest(seed_dir)
    if manifest is None:
        return None
    run_id = manifest.get("run_id")
    if not run_id:
        return "manifest has no run_id"
    ledger = Path(seed_dir) / str(run_id)
    if not ledger.is_dir():
        return f"manifest points at missing save_dir run_id={run_id}"
    details = details_of(ledger)
    total = len(details)
    try:
        counters = int(manifest.get("success_nums", -1)) + int(
            manifest.get("fail_nums", -1)
        )
    except (TypeError, ValueError):
        return "manifest counters are not integers"
    if counters != total:
        return (
            f"manifest counters {counters} != len(details) {total};"
            " resuming would overwrite episodes"
        )
    return None


# --------------------------------------------------------------------------
# archiving losers (migration only; never run implicitly)
# --------------------------------------------------------------------------
def archive_plan(state: LedgerState) -> list[tuple[Path, Path]]:
    """Move losers aside, including every candidate when all are poisoned."""
    archive_root = Path(state.seed_dir) / ARCHIVE_DIRNAME
    moves: list[tuple[Path, Path]] = []
    for cand in state.candidates:
        if state.ledger is None:
            if cand not in state.poisoned:
                continue
        elif cand.resolve() == state.ledger.resolve():
            continue
        dst = archive_root / cand.name
        suffix = 1
        while dst.exists():
            dst = archive_root / f"{cand.name}.{suffix}"
            suffix += 1
        moves.append((cand, dst))
    return moves


def apply_archive(moves: Iterable[tuple[Path, Path]]) -> None:
    """Move losers aside.  Byte-preserving; nothing is deleted."""
    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)


# --------------------------------------------------------------------------
# write lease (V6)
# --------------------------------------------------------------------------
class LeaseError(RuntimeError):
    pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lease_needs_renewal(
    payload: dict[str, Any], *, now: float, interval: float
) -> bool:
    """Whether a held lease should rewrite its timestamp.

    A lease is claimed once and then held for the whole run, and a run is as long
    as its delta demands -- twelve hours at --delta 10.  With no renewal the
    recorded ``at`` ages past any TTL, the next slot judges the lease stale, and
    two containers write the same ``_result.json`` concurrently on long-running ledgers.

    The container field fixed the primary signal, but it only reaches leases
    written after that change; a lease from an older process still falls back to
    age.  Renewing removes the fallback's only failure mode.
    """
    try:
        at = float(payload.get("at", 0))
    except (TypeError, ValueError):
        return True
    return (now - at) >= interval


def lease_is_stale(
    payload: dict[str, Any],
    *,
    host: str,
    now: float,
    ttl_seconds: int,
    pid_alive: Callable[[int], bool],
    container_running: Callable[[str], bool],
) -> bool:
    """Whether a lease may be taken over.

    Current leases protect the owner, its runner and its container. The owner
    writes manifests before Docker starts and after it exits. Older records
    use the container if named, or the PID and TTL otherwise.
    """
    if payload.get("host") != host:
        return False
    container = str(payload.get("container") or "")
    protect_owner = payload.get("protect_owner") is True
    if container and not protect_owner:
        return not container_running(container)
    try:
        pid = int(payload.get("pid", -1))
    except (TypeError, ValueError):
        return False
    owner_alive = pid_alive(pid)
    if protect_owner:
        if owner_alive:
            return False
        runner_pid = payload.get("runner_pid")
        if isinstance(runner_pid, int) and runner_pid > 0 and pid_alive(runner_pid):
            return False
        return not container or not container_running(container)
    if not owner_alive:
        return True
    try:
        age = now - float(payload.get("at", 0))
    except (TypeError, ValueError):
        return True
    return age > ttl_seconds


@dataclass
class Lease:
    """One writer per (task, seed).

    Two containers resuming the same ledger both call ``save_json``; the second
    whole-file replace would erase the first one's episodes.  An exclusive lock
    file -- created O_EXCL, carrying pid and host -- makes that impossible.
    """

    path: Path
    task: str
    acquired: bool = False
    #: Only consulted for leases written before the container was recorded.
    ttl_seconds: int = 24 * 3600
    container: str | None = None
    runner_pid: int | None = None

    @classmethod
    def for_task(cls, campaign: Campaign, task: str) -> Lease:
        root = campaign.state_dir / "locks"
        return cls(path=root / f"{task}.lock", task=task)

    def _stale(self) -> bool:
        from . import containers as containers_mod

        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(payload, dict):
            return False
        try:
            return lease_is_stale(
                payload,
                host=socket.gethostname(),
                now=time.time(),
                ttl_seconds=self.ttl_seconds,
                pid_alive=_pid_alive,
                container_running=containers_mod.is_running,
            )
        except (OSError, subprocess.CalledProcessError):
            return False

    def _payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "at": time.time(),
            "protect_owner": True,
        }
        if self.container:
            payload["container"] = self.container
        if self.runner_pid is not None:
            payload["runner_pid"] = self.runner_pid
        return payload

    def renew(self) -> None:
        """Refresh this lease's timestamp while the run is alive."""
        if self.acquired:
            self._write(self._payload())

    def bind_runner(self, pid: int) -> None:
        """Protect a spawned runner if the supervisor exits before it does."""
        if self.acquired:
            self.runner_pid = pid
            self.renew()

    def claim(self, container: str) -> None:
        """Name the container this lease protects, atomically.

        Called once the container name is known, which is after the lease is
        taken but before anything is spawned.  Without it the only evidence is
        the pid and the age, and the age is what went wrong.
        """
        if not self.acquired:
            return
        self.container = container
        self._write(self._payload())

    def _write(self, payload: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self.path)

    def acquire(self, container: str | None = None) -> Lease:
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Keep the guard inode stable across stale lock removal and replacement.
        guard_path = self.path.with_suffix(self.path.suffix + ".guard")
        with guard_path.open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            return self._acquire(container)

    def _acquire(self, container: str | None) -> Lease:
        for _ in range(3):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                if not self._stale():
                    owner = "unknown"
                    try:
                        owner = self.path.read_text(encoding="utf-8").replace("\n", " ")
                    except OSError:
                        pass
                    raise LeaseError(
                        f"{self.task}: another writer holds {self.path} ({owner})"
                    ) from None
                try:
                    self.path.unlink()
                except OSError:
                    pass
                continue
            # Write the container name in the same atomic create that takes the
            # lease.  Naming it later (claim, after verify/ensure_ledger/
            # build_manifest) leaves a window in which the lease carries only pid
            # and age; a second slot entering that window sees a lease it cannot
            # attribute to a live container and takes it over -- which is how two
            # slots ended up running one task against a single ledger on
            # 2026-11-27 22:07.
            self.container = container
            self.runner_pid = None
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self._payload(), handle)
            self.acquired = True
            return self
        raise LeaseError(f"{self.task}: could not acquire {self.path}")

    def release(self) -> None:
        if not self.acquired:
            return
        try:
            self.path.unlink()
        except OSError:
            pass
        self.acquired = False

    def __enter__(self) -> Lease:
        return self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()
