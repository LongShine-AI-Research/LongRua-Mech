"""Ledger selection, archiving, manifest rebuild, lease.

Covers the four silent failures: shadowing (I3), manifest overwrite (V5),
renumbered details (V7), concurrent writers (V6).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from longmech.ctl import containers, journal, ledger
from longmech.ctl.config import Campaign


def _campaign_with_layouts(count: int) -> Campaign:
    """A throwaway bench with ``count`` layout files for task ``t``."""
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="mechctl-layouts-"))
    layout_root = root / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / "0"
    layout_root.mkdir(parents=True)
    for index in range(count):
        (layout_root / f"t_{index}.json").write_text("{}\n", encoding="utf-8")
    return Campaign(bench=root)


def test_candidates_and_choose(campaign: Campaign) -> None:
    seed_dir = campaign.seed_dir_for("solo_task")
    cands = ledger.candidates(seed_dir)
    assert [c.name for c in cands] == [
        "mech-solo_task-l0-s0-g0-100",
        "mech-solo_task-l0-s0-g7-200",
    ]
    chosen = ledger.choose(cands)
    assert chosen is not None and chosen.name == "mech-solo_task-l0-s0-g0-100"


def test_inspect_reports_shadowing(campaign: Campaign, oracle) -> None:
    state = ledger.inspect(campaign, "solo_task", oracle)
    assert state.count == 5           # ledger holds five episodes
    assert state.official_count == 1  # scorer reads the other directory
    assert state.unique is False
    assert state.aligned is False
    assert state.shadowed is True


def test_archive_leaves_exactly_one_candidate(campaign: Campaign, oracle) -> None:
    state = ledger.inspect(campaign, "solo_task", oracle)
    moves = ledger.archive_plan(state)
    assert len(moves) == 1
    assert moves[0][1].name == "mech-solo_task-l0-s0-g7-200"
    assert moves[0][1].parent.name == ledger.ARCHIVE_DIRNAME

    ledger.apply_archive(moves)
    after = ledger.inspect(campaign, "solo_task", oracle)
    assert after.unique is True
    assert after.aligned is True
    assert after.official_count == 5
    # archived bytes are preserved, not deleted
    assert (after.seed_dir / ledger.ARCHIVE_DIRNAME / moves[0][1].name / "_result.json").is_file()


def test_archive_dir_is_not_a_candidate(campaign: Campaign, oracle) -> None:
    state = ledger.inspect(campaign, "solo_task", oracle)
    ledger.apply_archive(ledger.archive_plan(state))
    cands = ledger.candidates(state.seed_dir)
    assert len(cands) == 1
    assert ledger.ARCHIVE_DIRNAME not in {c.name for c in cands}


def test_append_only_detects_renumbering() -> None:
    assert ledger.append_only_violation({"0": {}, "1": {}}) is None
    assert ledger.append_only_violation({}) is None
    assert ledger.append_only_violation({"0": {}, "2": {}}) is not None
    assert ledger.append_only_violation({"x": {}}) is not None


def test_result_eval_time_invariant() -> None:
    details = {"0": {}, "1": {}}
    assert ledger.result_eval_time_violation(details, {"eval_time": 2}) is None
    assert ledger.result_eval_time_violation(details, {"eval_time": 1}) is not None
    assert ledger.result_eval_time_violation(details, {}) is None


def test_build_manifest_derives_counters_from_details(campaign: Campaign) -> None:
    ledger_dir = campaign.seed_dir_for("solo_task") / "mech-solo_task-l0-s0-g0-100"
    payload = ledger.build_manifest(campaign, "solo_task", ledger_dir)
    assert payload["run_id"] == "mech-solo_task-l0-s0-g0-100"
    assert payload["success_nums"] == 5
    assert payload["fail_nums"] == 0
    assert payload["total_score"] == pytest.approx(5.0)
    assert payload["completed_layout_ids"] == [0, 1, 2, 3, 4]
    assert payload["save_dir"].endswith("mech-solo_task-l0-s0-g0-100")
    # V5 invariant holds by construction
    ledger.assert_manifest_invariant(payload)


def test_manifest_never_inherits_a_stale_save_dir(campaign: Campaign) -> None:
    """A prior manifest naming another directory must not win.

    adopt archives losers; if the rebuilt manifest kept the old save_dir,
    eval_env would resume into the archived path and create it again.
    """
    ledger_dir = campaign.seed_dir_for("solo_task") / "mech-solo_task-l0-s0-g0-100"
    stale = {
        "save_dir": "eval_result/RoboDojo/solo_task/LongMech/arx_x5/"
        "0_x/mech-solo_task-l0-s0-g7-200",
        "unstable_nums": 4,
    }
    payload = ledger.build_manifest(campaign, "solo_task", ledger_dir, prior=stale)
    assert payload["save_dir"].endswith("mech-solo_task-l0-s0-g0-100")
    assert "g7-200" not in payload["save_dir"]
    # unstable_nums is per-run state and must NOT be inherited
    assert payload["unstable_nums"] == 0


def test_v5_rejects_inconsistent_counters() -> None:
    payload = {
        "details": {"0": {"layout_id": 0, "success": True, "score": 1.0}},
        "success_nums": 0,
        "fail_nums": 0,
        "completed_layout_ids": [0],
    }
    with pytest.raises(AssertionError, match="V5"):
        ledger.assert_manifest_invariant(payload)


def test_manifest_roundtrip_has_no_violation(campaign: Campaign) -> None:
    ledger_dir = campaign.seed_dir_for("solo_task") / "mech-solo_task-l0-s0-g0-100"
    seed_dir = campaign.seed_dir_for("solo_task")
    payload = ledger.build_manifest(campaign, "solo_task", ledger_dir)
    ledger.write_manifest(seed_dir, payload)
    assert ledger.manifest_violation(seed_dir, payload["run_id"]) is None


def test_manifest_on_disk_with_stale_counters_is_flagged(campaign: Campaign) -> None:
    seed_dir = campaign.seed_dir_for("solo_task")
    bad = {
        "run_id": "mech-solo_task-l0-s0-g0-100",
        "success_nums": 0,
        "fail_nums": 0,
        "details": {},
    }
    ledger.write_manifest(seed_dir, bad)
    problem = ledger.manifest_violation(seed_dir, "mech-solo_task-l0-s0-g0-100")
    assert problem is not None and "overwrite" in problem


def test_manifest_for_an_archived_run_does_not_block_the_ledger(
    campaign: Campaign,
) -> None:
    """After adopt, stale manifests for archived runs remain and often sort
    higher than the kept ledger's.  Checking "the newest manifest" would keep
    reporting a directory that no longer exists."""
    seed_dir = campaign.seed_dir_for("solo_task")
    keep = "mech-solo_task-l0-s0-g0-100"
    # a good manifest for the ledger itself
    ledger.write_manifest(
        seed_dir,
        ledger.build_manifest(campaign, "solo_task", seed_dir / keep),
    )
    # plus a doomed manifest for a directory adopt would have archived
    ledger.write_manifest(
        seed_dir,
        {
            "run_id": "mech-solo_task-l0-s0-g7-999",
            "success_nums": 0,
            "fail_nums": 0,
            "details": {},
        },
    )
    assert ledger.manifest_violation(seed_dir, keep) is None
    # the unscoped form still reports the orphan, which is why verify scopes it
    assert ledger.manifest_violation(seed_dir) is not None


def test_lease_is_exclusive(campaign: Campaign, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    first = ledger.Lease.for_task(campaign, "solo_task").acquire()
    try:
        with pytest.raises(ledger.LeaseError):
            ledger.Lease.for_task(campaign, "solo_task").acquire()
    finally:
        first.release()
    # released: acquirable again
    again = ledger.Lease.for_task(campaign, "solo_task").acquire()
    again.release()


def test_stale_lease_is_reclaimed(campaign: Campaign, tmp_path: Path, monkeypatch) -> None:
    import socket

    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    lease = ledger.Lease.for_task(campaign, "solo_task")
    lease.path.parent.mkdir(parents=True, exist_ok=True)
    lease.path.write_text(
        json.dumps({"pid": 999_999_999, "host": socket.gethostname(), "at": 0}),
        encoding="utf-8",
    )
    acquired = lease.acquire()
    assert acquired.acquired is True
    acquired.release()


def test_foreign_host_lease_is_not_stolen(campaign: Campaign, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))
    lease = ledger.Lease.for_task(campaign, "solo_task")
    lease.path.parent.mkdir(parents=True, exist_ok=True)
    lease.path.write_text(
        json.dumps({"pid": os.getpid(), "host": "another-host", "at": 0}),
        encoding="utf-8",
    )
    with pytest.raises(ledger.LeaseError):
        lease.acquire()


def test_layout_order_drops_what_the_manifest_already_covers() -> None:
    """The evaluator walks ascending ids minus completed and abandoned ones."""
    campaign = _campaign_with_layouts(4)
    order = ledger.layout_order(campaign, "t", excluded={1, 3})
    assert order == [0, 2]


def test_unattributed_attempts_names_the_layouts_retired_unrecorded() -> None:
    """A capture failure retires a seed; the id is derivable from the ledger.

    The evaluator walks its seed list in order and only records what succeeds, so
    every layout before the last success that has no result was attempted and
    failed.  This is the signal the journal needs and never had: it recorded
    layout_id=None, journal.quarantine() skipped those, and abandoned_layout_ids
    was empty in every manifest.
    """
    order = [0, 1, 2, 3]
    assert ledger.unattributed_attempts(order, recorded={0, 2}) == [1]


def test_unattributed_attempts_stays_silent_when_nothing_landed() -> None:
    """No success means no upper bound on how far the walk got.

    Guessing here would quarantine healthy layouts after a run the supervisor
    killed in its first minute.
    """
    assert ledger.unattributed_attempts([0, 1, 2], recorded=set()) == []


def test_quarantine_fires_once_a_layout_is_credited_with_failures() -> None:
    """The 3-strike rule only works if events carry a layout id."""
    events = [
        journal.Event(at=1.0, task="t", layout_id=1, outcome=journal.OTHER, detail=""),
        journal.Event(at=2.0, task="t", layout_id=1, outcome=journal.OTHER, detail=""),
        journal.Event(at=3.0, task="t", layout_id=1, outcome=journal.OTHER, detail=""),
    ]
    assert journal.quarantine(events) == [("t", 1)]


def test_one_success_clears_a_quarantined_layout() -> None:
    """A layout that finally records an episode is not abandoned."""
    events = [
        journal.Event(at=1.0, task="t", layout_id=1, outcome=journal.OTHER, detail=""),
        journal.Event(at=2.0, task="t", layout_id=1, outcome=journal.OTHER, detail=""),
        journal.Event(at=3.0, task="t", layout_id=1, outcome=journal.OTHER, detail=""),
        journal.Event(at=4.0, task="t", layout_id=1, outcome=journal.OK, detail=""),
    ]
    assert journal.quarantine(events) == []


def test_a_live_container_keeps_its_lease_no_matter_how_old() -> None:
    """Age must not steal a lease from a run that is still working.

    Regression for 2026-11-27: a --delta 10 run at ~70 minutes an episode lasts
    about twelve hours, the lease TTL was six, so the next slot judged a live run
    stale, took the lease, started a second container for the same ledger, and
    both wrote _result.json while re-running each other's layouts.
    """
    payload = {
        "pid": 589581,
        "host": "h",
        "at": 0.0,
        "container": "mechctl-fill_egg_holder-589581",
    }
    stale = ledger.lease_is_stale(
        payload,
        host="h",
        now=12 * 3600,
        ttl_seconds=6 * 3600,
        pid_alive=lambda pid: True,
        container_running=lambda name: name.endswith("589581"),
    )
    assert stale is False


def test_a_finished_container_frees_its_lease_at_once() -> None:
    payload = {"pid": 1, "host": "h", "at": 0.0, "container": "mechctl-x-1"}
    stale = ledger.lease_is_stale(
        payload, host="h", now=1.0, ttl_seconds=6 * 3600,
        pid_alive=lambda pid: True, container_running=lambda name: False,
    )
    assert stale is True


def test_a_lease_from_another_host_is_never_stale() -> None:
    payload = {"pid": 1, "host": "other", "at": 0.0, "container": "mechctl-x-1"}
    stale = ledger.lease_is_stale(
        payload, host="h", now=10**9, ttl_seconds=1,
        pid_alive=lambda pid: False, container_running=lambda name: False,
    )
    assert stale is False


def test_a_legacy_lease_falls_back_to_pid_then_age() -> None:
    """Leases written before the container was recorded still work."""
    dead = {"pid": 2, "host": "h", "at": 0.0}
    assert ledger.lease_is_stale(
        dead, host="h", now=1.0, ttl_seconds=6 * 3600,
        pid_alive=lambda pid: False, container_running=lambda name: False,
    ) is True
    alive_but_old = {"pid": 3, "host": "h", "at": 0.0}
    assert ledger.lease_is_stale(
        alive_but_old, host="h", now=7 * 3600, ttl_seconds=6 * 3600,
        pid_alive=lambda pid: True, container_running=lambda name: False,
    ) is True


def test_a_long_run_must_renew_or_it_looks_stale() -> None:
    """Without renewal any run longer than the TTL is stolen.

    Regression for 2026-11-27 19:07: fill_egg_holder and
    imitate_sorting_sequence each ended up with two containers on one ledger.
    Their leases were written before the container field existed, so staleness
    fell back to age; the runs had been alive 31 hours, the recorded timestamp
    never moved, and the next slot took the lease while the old container kept
    writing the same _result.json.
    """
    now = 100_000.0
    stale_payload = {"pid": 1, "host": "h", "at": now - 31 * 3600}
    assert ledger.lease_is_stale(
        stale_payload, host="h", now=now, ttl_seconds=24 * 3600,
        pid_alive=lambda pid: True, container_running=lambda name: False,
    ) is True
    # After a renewal the same lease is nowhere near the TTL.
    renewed = dict(stale_payload, at=now - 60)
    assert ledger.lease_is_stale(
        renewed, host="h", now=now, ttl_seconds=24 * 3600,
        pid_alive=lambda pid: True, container_running=lambda name: False,
    ) is False


def test_renewal_is_due_once_the_interval_elapses() -> None:
    now = 10_000.0
    assert ledger.lease_needs_renewal({"at": now - 30}, now=now, interval=60) is False
    assert ledger.lease_needs_renewal({"at": now - 90}, now=now, interval=60) is True
    # A lease with no usable timestamp is renewed rather than trusted.
    assert ledger.lease_needs_renewal({}, now=now, interval=60) is True


def test_acquire_names_the_container_in_the_same_create(tmp_path) -> None:
    """The lease must name its container before any slow work happens.

    acquire() used to write only pid/host/at and claim() added the container
    after verify, ensure_ledger and the manifest rebuild. A second slot entering
    that window saw a lease it could not attribute to a live container, judged it
    takeable, and started a rival container on the same ledger -- observed on
    2026-11-27 22:07 for fill_egg_holder and imitate_sorting_sequence.
    """
    lease = ledger.Lease(path=tmp_path / "t.lock", task="t")
    lease.acquire("mechctl-t-123")
    payload = json.loads((tmp_path / "t.lock").read_text())
    assert payload["container"] == "mechctl-t-123"
    assert payload["pid"] == os.getpid()
    lease.release()


def test_named_lease_protects_owner_before_docker_starts(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(containers, "is_running", lambda name: False)
    path = tmp_path / "t.lock"
    lease = ledger.Lease(path=path, task="t").acquire("mechctl-t-123")
    try:
        with pytest.raises(ledger.LeaseError):
            ledger.Lease(path=path, task="t").acquire("mechctl-t-456")
    finally:
        lease.release()


@pytest.mark.parametrize(("ids", "count", "message"), [
    ([0, 0], 2, "duplicate"),
    ([0, 2], 2, "planned prefix"),
    ([0, 1, 2], 2, "more than 2"),
    ([0, True], 2, "missing integer"),
    ([0, 1], 2, None),
    ([0], 2, None),  # an exact prefix can resume
])
def test_exact_cohort_prefix_rejects_duplicate_and_substituted_layouts(ids, count, message):
    result = {
        "eval_time": len(ids),
        "details": {str(i): {"layout_id": index} for i, index in enumerate(ids)},
    }
    violation = ledger.layout_prefix_violation(result, count)
    if message is None:
        assert violation is None
    else:
        assert message in violation
