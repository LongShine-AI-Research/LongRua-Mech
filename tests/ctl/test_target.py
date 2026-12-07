"""The target rule must be the same one the runtime applies.

Regression guard for the 24 tasks whose jobs.txt target (30/50) exceeded
``_task.yml`` (25) and could therefore never satisfy a shortfall check.
"""

from __future__ import annotations

from pathlib import Path

from longmech.ctl import target as target_mod
from longmech.ctl.target import (
    LIMITER_LAYOUTS,
    LIMITER_YML,
    build_targets,
    cap_for,
    effective_target,
    layout_counts,
    official_need,
    random_of_from_tasks,
    task_yml_caps,
)


def test_layout_counts(bench: Path) -> None:
    counts = layout_counts(bench / "Assets/Eval_Layout/RoboDojo/arx_x5/0")
    assert counts["paired_task"] == 30
    assert counts["solo_task"] == 60
    assert counts["clean_small"] == 10


def test_task_yml_caps_folds_common(bench: Path) -> None:
    caps = task_yml_caps(bench / "task/RoboDojo/config/_task.yml")
    assert caps["paired_task"] == 25
    assert caps["__common__"] == 50
    assert cap_for(caps, "solo_task") == 50
    assert cap_for(caps, "clean_small") == 50  # via common
    assert cap_for(caps, "unknown_task") == 50


def test_official_need_pairing(oracle) -> None:
    random_of = random_of_from_tasks(
        {"paired_task", "paired_task_random", "solo_task"},
        oracle.generalization_tasks(),
    )
    assert random_of == {"paired_task": "paired_task_random"}
    assert official_need("paired_task", random_of) == 25
    assert official_need("paired_task_random", random_of) == 25
    assert official_need("solo_task", random_of) == 50


def test_pairing_is_stable_before_the_sibling_runs(oracle) -> None:
    """Planning must not flip a base task from 50 to 25 mid-campaign."""
    planned = random_of_from_tasks(
        {"paired_task", "paired_task_random"}, oracle.generalization_tasks()
    )
    resolved = effective_target("paired_task", 30, {"__common__": 50}, planned)
    assert resolved.target == 25


def test_paired_task_is_capped_at_25_not_50(oracle) -> None:
    """The bug: --all-layouts asked for 50, runtime delivered 25."""
    caps = {"paired_task": 25, "__common__": 50}
    resolved = effective_target("paired_task", 30, caps, oracle.random_of())
    assert resolved.target == 25
    assert resolved.limiter == LIMITER_YML


def test_task_yml_is_never_exceeded(oracle) -> None:
    caps = {"solo_task": 25, "__common__": 50}
    resolved = effective_target("solo_task", 60, caps, oracle.random_of())
    assert resolved.target == 25
    assert resolved.target <= 25


def test_disk_shortfall_limits_target(oracle) -> None:
    resolved = effective_target("clean_small", 10, {"__common__": 50}, oracle.random_of())
    assert resolved.target == 10
    assert resolved.limiter == LIMITER_LAYOUTS


def test_target_never_exceeds_any_cap(oracle) -> None:
    random_of = oracle.random_of()
    caps = {"paired_task": 25, "solo_task": 50, "__common__": 50}
    for task, disk in (("paired_task", 30), ("solo_task", 60), ("clean_small", 10)):
        resolved = effective_target(task, disk, caps, random_of)
        assert resolved.target <= disk
        assert resolved.target <= (resolved.yml_cap or 10**9)
        assert resolved.target <= resolved.need


def test_build_targets_excludes_open(bench: Path, oracle) -> None:
    targets = build_targets(
        bench / "Assets/Eval_Layout/RoboDojo/arx_x5/0",
        bench / "task/RoboDojo/config/_task.yml",
        oracle.random_of(),
        exclude={"open_task": 0},
    )
    names = {t.task for t in targets}
    assert "open_task" not in names
    by_name = {t.task: t.target for t in targets}
    assert by_name == {
        "clean_small": 10,
        "paired_task": 25,
        "paired_task_random": 25,
        "solo_task": 50,
    }


def test_limiter_constant_is_reported() -> None:
    assert target_mod.LIMITER_OFFICIAL == "official requirement"
