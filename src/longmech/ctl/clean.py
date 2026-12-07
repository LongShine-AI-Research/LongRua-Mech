"""Reclaim the regenerable per-run caches, and never touch a live one.

The rule this module enforces is narrow on purpose: a run directory's
``cache/{xdg,kit,cuda}`` may be removed only when no running container has it
mounted.  Everything else in the directory -- ``home/`` with the agent's rollout
transcript, ``data/`` and ``config/`` with the episode record -- is kept.

Why this exists as code rather than as a shell loop: the protection set is easy
to get wrong, and getting it wrong is not a disk problem, it is a correctness
problem.  Isaac Sim keeps its shader cache and DerivedDataCache under the mounted
``kit`` directory; removing a live one makes the process abort inside
``std::filesystem::space()`` ("cannot get free space ... DerivedDataCache").  The
in-container restart then fails "Failed to create local file data store" and
``rtx::shaderdb`` initialisation, and a half-initialised RTX never publishes
``/rtx/dataWindowNDC/*`` -- so ``_resize_data_for_overscan`` reads ``None``, its
guard ``None != 0`` passes, and every capture raises
``unsupported operand type(s) for -: 'NoneType'``.  That cascade looked exactly
like a camera failing, and it cost a night of measurement.

Two earlier protection sets were wrong in this way:

* the worker diffed ``RUNS_ROOT`` before and after its own run and deleted every
  directory that appeared -- i.e. every directory the other 23 slots had just
  created (283 sweeps, 2666 directories);
* ``run_epochs`` matched the trailing epoch of ``mechctl.run-id``, which is minted
  with the *ledger* and is neither current nor unique, against a directory named
  after the *invocation*.

So the sweep asks the kernel-backed truth instead: what is mounted right now.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import containers

CACHE_SUBDIRS = ("xdg", "kit", "cuda")


@dataclass
class SweepReport:
    """What a sweep did, in a form a caller can assert on."""

    protected: set[str] = field(default_factory=set)
    candidates: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    bytes_freed: int = 0
    dry_run: bool = False
    #: A live directory the sweep touched.  Must always be empty.
    violations: list[str] = field(default_factory=list)

    def summary(self) -> str:
        head = "[dry-run] " if self.dry_run else ""
        return (
            f"{head}protected={len(self.protected)}"
            f" candidates={len(self.candidates)}"
            f" removed={len(self.removed)}"
            f" freed={self.bytes_freed / 2**30:.1f} GiB"
        )


def _size(path: Path) -> int:
    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file():
                total += child.stat().st_size
        except OSError:
            continue
    return total


def sweep(
    runs_root: Path,
    *,
    dry_run: bool = True,
    mounts: Callable[[], set[str]] | None = None,
    cache_subdirs: Iterable[str] = CACHE_SUBDIRS,
) -> SweepReport:
    """Remove ``cache/<sub>`` from every run directory that is not mounted.

    ``mounts`` is injectable so the rule can be tested without docker.
    """
    runs_root = Path(runs_root)
    protected = (mounts or (lambda: containers.mounted_run_dirs(runs_root)))()
    report = SweepReport(protected=set(protected), dry_run=dry_run)
    if not runs_root.is_dir():
        return report

    for directory in sorted(runs_root.iterdir()):
        cache = directory / "cache"
        if directory.is_symlink() or cache.is_symlink() or not cache.is_dir():
            continue
        name = directory.name
        if name in protected:
            continue
        for sub in cache_subdirs:
            target = cache / sub
            if target.is_symlink() or not target.is_dir():
                continue
            report.candidates.append(f"{name}/cache/{sub}")
            report.bytes_freed += _size(target)
            if dry_run:
                continue
            shutil.rmtree(target, ignore_errors=True)
            report.removed.append(f"{name}/cache/{sub}")

    # The invariant, checked after the fact: a protected directory still has every
    # cache subdirectory it had before, or the sweep was not safe.
    if not dry_run:
        for name in protected:
            directory = runs_root / name
            if not directory.is_dir():
                continue
            if not (directory / "cache").is_dir():
                continue
            # We cannot know what it had, but we can insist we did not remove it.
            for entry in report.removed:
                if entry.split("/")[0] == name:
                    report.violations.append(entry)
    return report
