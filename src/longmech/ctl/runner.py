"""How one container is started.

Kept separate from ``drive`` so the decision surface (what to run, with which
``eval_num``, into which directory) is testable without Docker, and so the
production command is one obvious place to review.

The contract is the runner script's own:

    run_mech_container.sh <gpu> <task> <layout> <seed>
    env: EVAL_NUM, MECH_RESUME_RUN_ID, MECH_KEY

Two of those are the whole point of the redesign:

* ``MECH_RESUME_RUN_ID`` pins ``save_dir`` to the ledger, so a run appends to the
  scored directory instead of creating a new one that would shadow it;
* ``EVAL_NUM`` is the task's target, not ``have + 10`` -- progress is bounded by
  the ledger and by ``health``, not by arithmetic in a shell script.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .config import CLUSTER_LAUNCH_DIR, DEFAULT_KEY_FILE

DEFAULT_RUNNER = CLUSTER_LAUNCH_DIR / "run_mech_container.sh"
DEFAULT_LAYOUT = "1"
MIN_FREE_GB_DEFAULT = 80.0
DISK_HEADROOM_RC = 75
GIB = 1024**3


class DiskHeadroomError(RuntimeError):
    """The output filesystem cannot safely accommodate a run."""


def check_disk_headroom(path: Path | str, min_free_gb: float = MIN_FREE_GB_DEFAULT) -> float:
    """Return available GiB or raise. Use the nearest existing parent of a new path."""
    if not math.isfinite(min_free_gb) or min_free_gb < 0:
        raise DiskHeadroomError("minimum free space must be finite and nonnegative")
    try:
        probe = Path(path).resolve()
        while True:
            try:
                probe.stat()
            except FileNotFoundError:
                if probe == probe.parent:
                    raise
                probe = probe.parent
            else:
                break
        free = shutil.disk_usage(probe).free / GIB
    except (OSError, RuntimeError) as exc:
        raise DiskHeadroomError(f"cannot check disk headroom for {path}: {exc}") from exc
    if free < min_free_gb:
        raise DiskHeadroomError(f"{path}: {free:.1f} GiB free, need at least {min_free_gb:g} GiB")
    return free


def preflight(paths: Iterable[Path], min_free_gb: float) -> None:
    for path in paths:
        check_disk_headroom(path, min_free_gb)


@dataclass(frozen=True)
class Invocation:
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)
    container_name: str = ""
    output_paths: tuple[Path, ...] = ()
    min_free_gb: float = MIN_FREE_GB_DEFAULT

    def as_argv(self) -> str:
        return " ".join(self.argv)


def read_key(path: str | os.PathLike[str]) -> str:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def build_invocation(
    *,
    runner: Path,
    task: str,
    gpu: str,
    seed: int,
    eval_num: int,
    run_id: str,
    layout: str = DEFAULT_LAYOUT,
    key_file: str = DEFAULT_KEY_FILE,
    container_name: str = "",
    campaign_id: str = "",
    output_paths: tuple[Path, ...] = (),
    min_free_gb: float = MIN_FREE_GB_DEFAULT,
) -> Invocation:
    env = dict(os.environ)
    if container_name:
        # The runner treats this as the docker --name; supervise may only stop a
        # container it named itself.
        env["MECH_CONTAINER_NAME"] = container_name
    if campaign_id:
        # run_mech_container.sh turns this into --label mechctl.campaign=<id>, which
        # is how containers.owned() recognises the campaign later.
        env["MECH_CAMPAIGN_ID"] = campaign_id
    env["EVAL_NUM"] = str(int(eval_num))
    env["MECH_RESUME_RUN_ID"] = run_id
    env["MECH_MIN_FREE_GB"] = str(min_free_gb)
    # A slot may export its own key from the pool; only fall back to the file.
    if not env.get("MECH_KEY"):
        key = read_key(key_file)
        if key:
            env["MECH_KEY"] = key
    argv = [str(runner), str(gpu), task, str(layout), str(int(seed))]
    return Invocation(argv, env, container_name, output_paths, min_free_gb)


def execute(
    invocation: Invocation,
    *,
    log_path: Path,
    dry_run: bool = True,
) -> RunResult:
    if dry_run:
        return RunResult(returncode=0, dry_run=True)
    preflight((*invocation.output_paths, log_path), invocation.min_free_gb)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n# mechctl {invocation.as_argv()}\n")
        handle.flush()
        proc = subprocess.run(
            invocation.argv, env=invocation.env, stdout=handle, stderr=handle
        )
    return RunResult(returncode=int(proc.returncode), dry_run=False)


def spawn(
    invocation: Invocation,
    *,
    log_path: Path,
):
    """Start the runner without waiting; caller supervises and closes the log."""
    preflight((*invocation.output_paths, log_path), invocation.min_free_gb)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("a", encoding="utf-8")
    try:
        handle.write(f"\n# mechctl spawn {invocation.as_argv()}\n")
        handle.flush()
        proc = subprocess.Popen(
            invocation.argv, env=invocation.env, stdout=handle, stderr=handle
        )
    except BaseException:
        handle.close()
        raise
    return proc, handle


@dataclass(frozen=True)
class RunResult:
    returncode: int
    dry_run: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0
