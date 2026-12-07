"""The single owner of "how many episodes does this task need".

Before this module the answer was computed in three places that disagreed:

* ``plan_jobs.resolve``  -- min(profile request, layout files, _task.yml)
* ``plan_jobs --all-layouts`` -- min(layout files, 50), _task.yml ignored
* ``eval_client/main.py`` -- ``eval_num = min(EVAL_NUM, _task.yml eval_nums)``

The third one wins at runtime, so any target the first two produce that is above
``_task.yml`` is unreachable and makes a driver loop forever.  ``effective_target``
is now the only place that knows the rule; every caller must use it.

Note the official requirement is part of the minimum, not an afterthought: a
paired task needs 25 + 25, so asking for 50 of each half wastes ~25 episodes per
half on results the summariser will never read.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .config import read_yaml
from .oracle import Oracle

LAYOUT_NAME = re.compile(r"(?P<task>.+)_(?P<index>\d+)\.json\Z")

LIMITER_LAYOUTS = "layout files"
LIMITER_YML = "_task.yml eval_nums"
LIMITER_OFFICIAL = "official requirement"
LIMITER_NONE = "none"


@dataclass(frozen=True)
class Target:
    """One task's resolved episode target and the evidence for it."""

    task: str
    disk: int
    yml_cap: int | None
    need: int
    target: int
    limiter: str

    def evidence(self) -> str:
        cap = "none" if self.yml_cap is None else self.yml_cap
        return (
            f"min(disk={self.disk}, yml={cap}, need={self.need})"
            f" = {self.target}  [{self.limiter}]"
        )


def layout_counts(layout_dir: Path) -> dict[str, int]:
    """Count layout files per task in one ``Eval_Layout`` seed directory."""
    counts: dict[str, int] = {}
    layout_dir = Path(layout_dir)
    if not layout_dir.is_dir():
        return counts
    for entry in layout_dir.iterdir():
        match = LAYOUT_NAME.match(entry.name)
        if match and entry.is_file():
            task = match.group("task")
            counts[task] = counts.get(task, 0) + 1
    return counts


def ordered_layout_files(layout_dir: Path, task: str) -> list[Path]:
    """Match SeedManager's numeric sort. Layout IDs index this ordered list."""
    candidates = []
    for entry in layout_dir.glob(f"{task}_*.json"):
        match = LAYOUT_NAME.fullmatch(entry.name)
        if match and match['task'] == task and entry.is_file():
            candidates.append((int(match['index']), entry))
    if len({index for index, _ in candidates}) != len(candidates):
        raise ValueError(f"{task}: ambiguous layout file order (duplicate numeric suffix)")
    return [entry for _, entry in sorted(candidates)]


def task_yml_caps(task_yml: Path) -> dict[str, int]:
    """Per-task caps from ``_task.yml`` with the ``common`` default folded in."""
    task_yml = Path(task_yml)
    if not task_yml.is_file():
        return {}
    config = read_yaml(task_yml) or {}
    caps: dict[str, int] = {}
    common = (config.get("common") or {}).get("eval_nums")
    if isinstance(common, int):
        caps["*"] = common
        caps.setdefault("__common__", common)
    for name, settings in (config.get("tasks") or {}).items():
        if isinstance(settings, dict) and isinstance(settings.get("eval_nums"), int):
            caps[name] = int(settings["eval_nums"])
    return caps


def cap_for(caps: Mapping[str, int], task: str) -> int | None:
    if task in caps:
        return caps[task]
    return caps.get("__common__")


def official_need(task: str, random_of: Mapping[str, str]) -> int:
    """Episodes the bench summariser will actually read for ``task``.

    ``random_of`` maps base -> random sibling, as ``discover_random_tasks``
    builds it.  A paired half and every ``_random`` sibling need 25; a
    standalone task needs 50.
    """
    if task in set(random_of.values()):        # a _random sibling
        return 25
    if task in random_of:                      # a base with a random sibling
        return 25
    return 50


def random_of_from_tasks(
    tasks: Mapping[str, int] | set[str] | list[str] | tuple[str, ...],
    generalization: Mapping[str, int] | set[str] | list[str] | tuple[str, ...],
) -> dict[str, str]:
    """Pairing for PLANNING, derived from the planned task set.

    The bench discovers pairing from ``eval_result`` directories, so a
    ``_random`` sibling that has never run does not exist as far as the scorer is
    concerned -- and the base task's requirement flips from 50 to 25 the moment
    the sibling first runs.  Planning against that moving target would change a
    task's target mid-campaign, so targets use the end state: pair every layout
    task whose sibling is also being planned.
    """
    names = set(tasks)
    gen = set(generalization)
    return {
        task: f"{task}_random"
        for task in names
        if task in gen and f"{task}_random" in names
    }


def effective_target(
    task: str,
    disk: int,
    caps: Mapping[str, int],
    random_of: Mapping[str, str],
    *,
    required: int | None = None,
) -> Target:
    """The one place that decides how many episodes a task gets."""
    yml_cap = cap_for(caps, task)
    need = official_need(task, random_of) if required is None else required
    candidates: list[tuple[int, str]] = [(int(disk), LIMITER_LAYOUTS)]
    if yml_cap is not None:
        candidates.append((int(yml_cap), LIMITER_YML))
    candidates.append((need, LIMITER_OFFICIAL))
    target, limiter = min(candidates, key=lambda pair: pair[0])
    return Target(
        task=task,
        disk=int(disk),
        yml_cap=yml_cap,
        need=need,
        target=target,
        limiter=limiter,
    )


def build_targets(
    layout_dir: Path,
    task_yml: Path,
    random_of: Mapping[str, str],
    exclude: Mapping[str, int] | None = None,
) -> list[Target]:
    """Resolve a target for every task that has layout files.

    ``exclude`` names tasks that must not be planned for this caller.
    """
    counts = layout_counts(layout_dir)
    caps = task_yml_caps(task_yml)
    excluded = exclude or {}
    out: list[Target] = []
    for task, disk in sorted(counts.items()):
        if disk == 0 or task in excluded:
            continue
        out.append(effective_target(task, disk, caps, random_of))
    return out


def official_targets(layout_dir: Path, task_yml: Path, oracle: Oracle) -> list[Target]:
    """Resolve the five-dimension campaign, including missing required ledgers."""
    dimensions = oracle.dimensions()
    if not dimensions:
        raise ValueError("official summarizer has no DIMENSIONS")
    counts = layout_counts(layout_dir)
    caps = task_yml_caps(task_yml)
    if not task_yml.is_file():
        raise ValueError(f"missing official task configuration: {task_yml}")
    pairing = {task: f"{task}_random" for task in dimensions.get("Generalization", ())}
    paired = set(pairing) | set(pairing.values())
    tasks = {task for entries in dimensions.values() for task in entries} | paired
    return [
        effective_target(
            task, counts.get(task, 0), caps, pairing,
            required=oracle.paired_half_episodes if task in paired else oracle.standalone_episodes,
        )
        for task in sorted(tasks)
    ]
