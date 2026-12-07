"""Fixture bench.

The fixture mirrors the real layout closely enough that the conformance gates are
exercised against the same shapes the bench produces:

    <bench>/eval_result/RoboDojo/<task>/LongMech/arx_x5/0_<info>/<run>/_result.json
    <bench>/Assets/Eval_Layout/RoboDojo/arx_x5/0/<task>_<n>.json
    <bench>/task/RoboDojo/config/_task.yml

``summarize_result.py`` is a stub exposing the real module's API
(``latest_timestamp_dir``, ``load_entries``, ``list_subdirs``, ``SEED_RE``,
``is_paired_task``, ``discover_random_tasks``, the two episode constants and
``DIMENSIONS``).  Semantic conformance against the real file is checked by
running ``mechctl verify`` on the evaluation host, not here.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from longmech.ctl.config import Campaign
from longmech.ctl.oracle import Oracle

ADDITIONAL_INFO = "ckpt_name=none,action_type=joint"


@pytest.fixture(autouse=True)
def isolate_campaign_environment(tmp_path: Path, monkeypatch) -> None:
    # Tests that write manifests must always point to the fixture bench.
    for name in (
        "MECH_BENCH", "MECH_POLICY", "MECH_PROFILE", "PROFILE", "MECH_RUNNER",
        "MECH_KEY", "MECH_KEY_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MECH_STATE", str(tmp_path / "state"))


STUB_SUMMARIZER = textwrap.dedent(
    '''
    """Stub of the bench summariser: same API, same selection rule."""

    import json
    import os
    import re

    ROOT = os.environ.get("ROBODOJO_EVAL_ROOT", "")
    SEED_RE = re.compile(r"^(\\d+)_")
    STANDALONE_EPISODES = 50
    PAIRED_HALF_EPISODES = 25
    EXPECTED_SEEDS = [0, 1, 2]

    GENERALIZATION_TASKS = ["paired_task"]

    DIMENSIONS = {
        "Generalization": GENERALIZATION_TASKS,
        "Open": ["open_task"],
    }


    def list_subdirs(path):
        if not os.path.isdir(path):
            return []
        return sorted(
            name for name in os.listdir(path) if os.path.isdir(os.path.join(path, name))
        )


    def latest_timestamp_dir(run_dir):
        candidates = []
        for name in list_subdirs(run_dir):
            if os.path.isfile(os.path.join(run_dir, name, "_result.json")):
                candidates.append(name)
        if not candidates:
            return None
        return os.path.join(run_dir, sorted(candidates)[-1])


    def load_entries(ts_dir):
        try:
            with open(os.path.join(ts_dir, "_result.json")) as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError):
            return None
        details = data.get("details", {})
        items = []
        for key, entry in details.items():
            try:
                layout = int(key)
            except (TypeError, ValueError):
                continue
            items.append((layout, bool(entry.get("success", False)),
                          float(entry.get("score", 0.0) or 0.0)))
        items.sort(key=lambda x: x[0])
        return [(s, sc) for _, s, sc in items]


    def discover_random_tasks():
        all_task_dirs = set(list_subdirs(ROOT))
        random_of = {}
        for task in GENERALIZATION_TASKS:
            random_name = task + "_random"
            if random_name in all_task_dirs:
                random_of[task] = random_name
        return random_of


    def is_paired_task(task, random_of):
        return task in GENERALIZATION_TASKS and task in random_of
    '''
).lstrip()


def _layout_files(layout_root: Path, task: str, count: int) -> None:
    for index in range(count):
        (layout_root / f"{task}_{index}.json").write_text("{}\n", encoding="utf-8")


def _result(run_dir: Path, layout_ids, *, success=True) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    details = {
        str(position): {
            "layout_id": int(layout_id),
            "success": bool(success),
            "score": 1.0 if success else 0.0,
        }
        for position, layout_id in enumerate(layout_ids)
    }
    payload = {
        "details": details,
        "eval_time": len(details),
        "success_rate": 100.0 if success and details else 0.0,
        "score": 100.0 if success and details else 0.0,
    }
    (run_dir / "_result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


@pytest.fixture()
def bench(tmp_path: Path) -> Path:
    root = tmp_path / "bench"
    layout_root = root / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / "0"
    layout_root.mkdir(parents=True)

    _layout_files(layout_root, "paired_task", 30)
    _layout_files(layout_root, "paired_task_random", 30)
    _layout_files(layout_root, "solo_task", 60)
    _layout_files(layout_root, "clean_small", 10)
    _layout_files(layout_root, "open_task", 10)

    config = root / "task" / "RoboDojo" / "config"
    config.mkdir(parents=True)
    (config / "_task.yml").write_text(
        textwrap.dedent(
            """
            common:
              eval_nums: 50
            tasks:
              paired_task:
                eval_nums: 25
              paired_task_random:
                eval_nums: 25
              solo_task:
                eval_nums: 50
            """
        ).lstrip(),
        encoding="utf-8",
    )

    summarizer = root / "scripts" / "internal" / "summarize_result.py"
    summarizer.parent.mkdir(parents=True)
    summarizer.write_text(STUB_SUMMARIZER, encoding="utf-8")

    seed_dir = (
        root
        / "eval_result"
        / "RoboDojo"
        / "solo_task"
        / "LongMech"
        / "arx_x5"
        / f"0_{ADDITIONAL_INFO}"
    )
    # Shadowing: the lexicographically larger run holds FEWER episodes, which is
    # exactly the real failure (g<gpu> sorts before epoch).
    _result(seed_dir / "mech-solo_task-l0-s0-g0-100", list(range(5)))
    _result(seed_dir / "mech-solo_task-l0-s0-g7-200", [0])

    clean_seed = (
        root
        / "eval_result"
        / "RoboDojo"
        / "paired_task"
        / "LongMech"
        / "arx_x5"
        / f"0_{ADDITIONAL_INFO}"
    )
    _result(clean_seed / "mech-paired_task-l0-s0-g0-100", list(range(25)))

    small_seed = (
        root
        / "eval_result"
        / "RoboDojo"
        / "clean_small"
        / "LongMech"
        / "arx_x5"
        / f"0_{ADDITIONAL_INFO}"
    )
    _result(small_seed / "mech-clean_small-l0-s0-g0-100", list(range(3)))

    return root


@pytest.fixture()
def campaign(bench: Path) -> Campaign:
    return Campaign(
        bench=bench,
        benchmark="RoboDojo",
        env_cfg="arx_x5",
        seed=0,
        policy="LongMech",
        additional_info=ADDITIONAL_INFO,
    )


@pytest.fixture()
def oracle(campaign: Campaign) -> Oracle:
    return Oracle(campaign.summarizer, campaign.eval_root)


@pytest.fixture()
def write_result():
    """Write a ``_result.json`` with ``layout_ids`` at positions 0..n-1."""
    return _result


@pytest.fixture()
def profile_file(tmp_path: Path, bench: Path) -> Path:
    path = tmp_path / "mech-profile.yml"
    path.write_text(
        f"bench: {bench}\nbenchmark: RoboDojo\nenv_cfg: arx_x5\nseed: 0\n",
        encoding="utf-8",
    )
    return path
