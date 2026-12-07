"""The oracle must be the bench's own code, not a reimplementation."""

from __future__ import annotations

from pathlib import Path

import pytest

from longmech.ctl.config import Campaign
from longmech.ctl.oracle import Oracle, OracleError


def test_official_pairing_requires_a_run_sibling(oracle: Oracle) -> None:
    """The bench pairs from eval_result dirs, so an unrun sibling is invisible.

    paired_task_random has layout files but no results yet, so the scorer still
    treats paired_task as standalone.  That is exactly why planning must not use
    this view (see target.random_of_from_tasks).
    """
    assert oracle.random_of() == {}
    assert oracle.need("paired_task") == 50
    assert oracle.generalization_tasks() == {"paired_task"}


def test_latest_dir_is_lexicographic_not_newest(campaign: Campaign, oracle: Oracle) -> None:
    """The contract violation this package exists to neutralise.

    ``g7-200`` sorts after ``g0-100`` even though it holds one episode, so the
    scorer reads the wrong directory unless the campaign makes it unique.
    """
    latest = oracle.latest_dir(campaign.seed_dir_for("solo_task"))
    assert latest is not None
    assert latest.name == "mech-solo_task-l0-s0-g7-200"
    assert oracle.count(campaign.seed_dir_for("solo_task")) == 1


def test_open_tasks(oracle: Oracle) -> None:
    assert oracle.open_tasks() == {"open_task"}


def test_missing_summarizer_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(OracleError):
        Oracle(tmp_path / "nope.py", tmp_path)


def test_incomplete_summarizer_is_refused(tmp_path: Path, campaign: Campaign) -> None:
    stub = tmp_path / "partial.py"
    stub.write_text("ROOT = ''\n", encoding="utf-8")
    with pytest.raises(OracleError):
        Oracle(stub, campaign.eval_root)
