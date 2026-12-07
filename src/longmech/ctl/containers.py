"""The one owner of "which containers belong to this campaign".

Before this module four shell sites each matched ``^mech-`` on ``docker ps``.
When the control plane started naming its containers ``mechctl-*`` (so that
``supervise`` can stop exactly its own), all four silently stopped seeing them:

* the driver's drain wait would see zero and start the next pass while the
  current one was still running;
* ``--stop`` would leave the new containers alive;
* ``--clean`` would delete the shader cache of a container that was writing it;
* ``--status`` would under-report.

Patching the pattern in four places would recreate the same trap the next time a
name changes, so ownership is now a property of the container, not of its name:

* every container the plane starts carries ``mechctl.campaign=<id>`` and
  ``mechctl.run-id=<run id>`` labels;
* ``owned()`` selects on the label and, only for containers started before the
  label existed, on a single documented prefix set.

Nothing outside this module is allowed to inspect a container name.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .config import Campaign

LABEL_CAMPAIGN = "mechctl.campaign"
LABEL_RUN_ID = "mechctl.run-id"
LABEL_ROLE = "mechctl.role"

# Containers created before labels existed.  They are indistinguishable from
# another campaign's containers on a shared host, so this is a compatibility
# net only; new containers always carry the label.
LEGACY_PREFIXES = ("mech-", "mechctl-")

FORMAT = "\t".join(
    (
        "{{.Names}}",
        '{{.Label "mechctl.campaign"}}',
        '{{.Label "mechctl.run-id"}}',
    )
)

DockerRun = Callable[..., object]


@dataclass(frozen=True)
class Container:
    name: str
    campaign: str = ""
    run_id: str = ""

    @property
    def epoch(self) -> str:
        """Trailing numeric epoch of the run id, used to match cache dirs."""
        tail = self.run_id.rsplit("-", 1)[-1]
        return tail if tail.isdigit() else ""


def campaign_id(campaign: Campaign) -> str:
    """Stable id for one bench, short enough to be a label value."""
    resolved = str(Path(campaign.bench).resolve()).encode("utf-8")
    return hashlib.sha256(resolved).hexdigest()[:12]


def label_args(campaign: Campaign, run_id: str, role: str = "eval") -> list[str]:
    """Arguments to attach to ``docker run`` so ownership is self-describing."""
    return [
        "--label",
        f"{LABEL_CAMPAIGN}={campaign_id(campaign)}",
        "--label",
        f"{LABEL_RUN_ID}={run_id}",
        "--label",
        f"{LABEL_ROLE}={role}",
    ]


def parse(raw: str) -> list[Container]:
    out: list[Container] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        name = parts[0].strip()
        if not name:
            continue
        label = parts[1].strip() if len(parts) > 1 else ""
        run_id = parts[2].strip() if len(parts) > 2 else ""
        out.append(Container(name=name, campaign=label, run_id=run_id))
    return out


def list_(run: DockerRun | None = None) -> list[Container]:
    runner = run or subprocess.run
    proc = runner(
        ["docker", "ps", "--format", FORMAT],
        capture_output=True,
        text=True,
        check=True,
    )
    raw = getattr(proc, "stdout", "") or ""
    return parse(raw)


def is_owned(container: Container, campaign: Campaign) -> bool:
    """Label first; prefix only when there is no label at all."""
    if container.campaign:
        return container.campaign == campaign_id(campaign)
    return container.name.startswith(LEGACY_PREFIXES)


def owned(campaign: Campaign, run: DockerRun | None = None) -> list[Container]:
    return [c for c in list_(run) if is_owned(c, campaign)]


def names(campaign: Campaign, run: DockerRun | None = None) -> list[str]:
    return [c.name for c in owned(campaign, run)]


def count(campaign: Campaign, run: DockerRun | None = None) -> int:
    return len(owned(campaign, run))


# `docker ps --format '{{.Mounts}}'` truncates a long source to "/var/lib/longmech/…",
# and `{{range .Mounts}}` is not iterable in that context ("range can't iterate
# over").  Neither can name a directory, so ask `docker inspect`, which prints the
# full sources.
MOUNT_FORMAT = "{{range .Mounts}}{{.Source}};{{end}}"


def is_running(name: str, run: DockerRun | None = None) -> bool:
    """Whether that exact container exists and is running right now.

    The lease needs this to tell "the run that holds me is still working" from
    "the process died and left a container behind".  Age cannot answer that: a
    --delta 10 run legitimately lasts twelve hours.
    """
    return any(container.name == name for container in list_(run))


def mounted_sources(run: DockerRun | None = None) -> set[str]:
    """Host paths a running container currently bind-mounts.

    This is the only correct protection set for the cache sweep: it says what a
    live process is writing right now.

    Container labels carry ``mechctl.run-id``, and its trailing epoch was minted
    when the *ledger* was created -- days earlier than the run that is executing,
    and not even unique across distinct ledgers created in the same second.  A run directory, by
    contrast, is named after the invocation
    (``<task>_l<layout>_s<seed>_g<gpu>_<epoch>``).  Matching one against the other
    never lines up, so a sweep keyed on run ids deletes live caches -- which is
    how Isaac ended up aborting in std::filesystem::space() and every capture
    raised "unsupported operand type(s) for -: 'NoneType'".
    """
    runner = run or subprocess.run
    listing = runner(
        ["docker", "ps", "--quiet"], capture_output=True, text=True, check=True
    )
    ids = [line.strip() for line in (getattr(listing, "stdout", "") or "").splitlines()]
    ids = [i for i in ids if i]
    if not ids:
        return set()
    proc = runner(
        ["docker", "inspect", "--format", MOUNT_FORMAT, *ids],
        capture_output=True,
        text=True,
        check=True,
    )
    out: set[str] = set()
    for line in (getattr(proc, "stdout", "") or "").splitlines():
        for source in line.split(";"):
            source = source.strip()
            if source.startswith("/"):
                out.add(source)
    return out


def mounted_run_dirs(runs_root: Path, run: DockerRun | None = None) -> set[str]:
    """Basenames of the run directories under ``runs_root`` that are mounted."""
    root = str(Path(runs_root).resolve()).rstrip("/") + "/"
    out: set[str] = set()
    for source in mounted_sources(run):
        cleaned = str(Path(source).resolve())
        if not cleaned.startswith(root):
            continue
        rest = cleaned[len(root):]
        if not rest:
            continue
        out.add(rest.split("/")[0])
    return out


def run_epochs(campaign: Campaign, run: DockerRun | None = None) -> list[str]:
    """Epochs of runs currently alive, for the cache sweep's protection set."""
    out = {c.epoch for c in owned(campaign, run) if c.epoch}
    return sorted(out)


def stop(
    campaign: Campaign,
    *,
    grace: int = 5,
    run: DockerRun | None = None,
) -> list[str]:
    """Stop every owned container.  Never selected by name pattern."""
    target = names(campaign, run)
    if not target:
        return []
    runner = run or subprocess.run
    runner(["docker", "stop", "-t", str(int(grace)), *target], check=True)
    return target


def iter_names(containers: Iterable[Container]) -> list[str]:  # pragma: no cover
    return [c.name for c in containers]
