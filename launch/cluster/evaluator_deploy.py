"""Paper evaluator entry point, staged separately from the submitted policy adapter."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from . import episode_loop

_LOG = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _audit_episode(env: Any, client: Any, drive: Callable) -> None:
    if list(env.get_running_env_idx_list()) != [0]:
        raise ValueError("the audit join requires one running evaluator environment")
    # A terminal action may remove the environment from the active set.
    layout_id = int(env.env_seeds[0])
    directory = Path(env.save_dir) / "longmech_audit"
    started_at_utc = _utc_now()
    episode_id = drive(env, client)
    finished_at_utc = _utc_now()
    path = directory / f"{layout_id}.json"
    try:
        uid = str(UUID(episode_id)) if isinstance(episode_id, str) else None
        directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps({
                "layout_id": layout_id, "episode_id": uid,
                "run_sha256": os.environ.get("LONGMECH_PAPER_RUN_SHA256"),
                "started_at_utc": started_at_utc,
                "finished_at_utc": finished_at_utc,
            }) + "\n", encoding="utf-8",
        )
        temporary.replace(path)
    except (OSError, ValueError):
        # Let the official evaluator persist its score. Paper aggregation requires
        # this sidecar and will reject the ledger if the join could not be written.
        _LOG.exception("could not write paper receipt for layout %s", layout_id)


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    _audit_episode(TASK_ENV, model_client, episode_loop.eval_one_episode)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    _audit_episode(TASK_ENV, model_client, episode_loop.eval_one_episode_batch)
