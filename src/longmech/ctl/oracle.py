"""The bench summariser, imported instead of reimplemented.

Rationale: the whole failure mode this package exists to prevent is "the campaign
believes N episodes are done and the scorer believes M".  Any independent
reimplementation of the scorer's rules can drift; importing the bench's own
module makes conformance structural.

The summariser is import-safe: ``ROOT`` comes from ``ROBODOJO_EVAL_ROOT`` and
nothing parses argv at import time, so we set ``ROOT`` ourselves after import.
It is never modified.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


class OracleError(RuntimeError):
    """The bench summariser is missing or lacks the API we depend on."""


_REQUIRED = (
    "latest_timestamp_dir",
    "load_entries",
    "list_subdirs",
    "is_paired_task",
    "discover_random_tasks",
    "STANDALONE_EPISODES",
    "PAIRED_HALF_EPISODES",
)


class Oracle:
    """Read-only view of what the bench summariser would report."""

    def __init__(self, summarizer: Path, eval_root: Path) -> None:
        summarizer = Path(summarizer)
        if not summarizer.is_file():
            raise OracleError(f"summariser not found: {summarizer}")
        module = self._load(summarizer)
        missing = [name for name in _REQUIRED if not hasattr(module, name)]
        if missing:
            raise OracleError(
                f"{summarizer} lacks {missing}; refusing to guess the scoring rules"
            )
        module.ROOT = str(eval_root)
        self._m = module
        self.summarizer = summarizer
        self.eval_root = Path(eval_root)

    @staticmethod
    def _load(path: Path) -> ModuleType:
        spec = importlib.util.spec_from_file_location("_bench_summarize_result", path)
        if spec is None or spec.loader is None:  # pragma: no cover
            raise OracleError(f"cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # ---- official rules ----------------------------------------------------
    @property
    def standalone_episodes(self) -> int:
        return int(self._m.STANDALONE_EPISODES)

    @property
    def paired_half_episodes(self) -> int:
        return int(self._m.PAIRED_HALF_EPISODES)

    def random_of(self) -> dict[str, str]:
        """base task -> ``<base>_random`` for tasks that are paired **on disk**.

        Note this is discovered from ``eval_result`` (the bench's own rule), so a
        sibling that has never run is not paired yet.  Planning must use
        ``target.random_of_from_tasks`` instead -- see its docstring.
        """
        return dict(self._m.discover_random_tasks())

    def generalization_tasks(self) -> set[str]:
        return set(self.dimensions().get("Generalization", ()))

    def dimensions(self) -> dict[str, tuple[str, ...]]:
        """Published benchmark dimensions with their task order preserved."""
        dimensions = getattr(self._m, "DIMENSIONS", None)
        return {name: tuple(tasks) for name, tasks in dimensions.items()} if dimensions else {}

    def need(self, task: str) -> int:
        random_of = self.random_of()
        if task in set(random_of.values()) or task in random_of:
            return self.paired_half_episodes
        return self.standalone_episodes

    # ---- official reads ----------------------------------------------------
    def latest_dir(self, seed_dir: Path) -> Path | None:
        """The directory the summariser will read for this seed, or None."""
        result = self._m.latest_timestamp_dir(str(seed_dir))
        return Path(result) if result else None

    def entries(self, seed_dir: Path) -> list | None:
        latest = self.latest_dir(seed_dir)
        if latest is None:
            return None
        return self._m.load_entries(str(latest))

    def count(self, seed_dir: Path) -> int:
        entries = self.entries(seed_dir)
        return 0 if entries is None else len(entries)

    def seed_dirs(self, task: str, policy: str, env_cfg: str) -> list[Path]:
        """Every ``<seed>_<info>`` directory for one task."""
        task_path = self.eval_root / task
        out: list[Path] = []
        seed_re = getattr(self._m, "SEED_RE", None)
        for policy_name in self._m.list_subdirs(str(task_path)):
            if policy_name != policy:
                continue
            policy_path = task_path / policy_name
            for embodiment in self._m.list_subdirs(str(policy_path)):
                if embodiment != env_cfg:
                    continue
                emb_path = policy_path / embodiment
                for run in self._m.list_subdirs(str(emb_path)):
                    if seed_re is not None and not seed_re.match(run):
                        continue
                    out.append(emb_path / run)
        return out

    def open_tasks(self) -> set[str]:
        """Tasks in the bench's Open dimension."""
        return set(self.dimensions().get("Open", ()))
