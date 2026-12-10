"""Websocket entry point staged only for the paper's PyRUA-Lean condition."""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from typing import Any
from uuid import UUID, uuid4

from longmech.agent.config import AgentConfig
from longmech.agent.providers.codex_usage import capture_usage
from longmech.protocol.robodojo.sam3_remote import RemoteSam3
from longmech.protocol.types import ObservationEnvelope
from longmech.runtime.freeze import validate_deployment_freeze

# This file runs in the dedicated XPolicyLab policy server for this condition.
sys.path.insert(0, str(Path(__file__).resolve().parent / "lean-source" / "src"))
from pyrualean.hosts.xpolicylab_bridge import STATUS_KEY, WAIT, Bridge, EpisodeOver  # noqa: E402

_LOG = logging.getLogger(__name__)


class _ReceiptBridge(Bridge):
    """Pass official observations and close pending actions with an empty terminal marker."""

    def __init__(self) -> None:
        super().__init__(poll_s=1)
        self.evaluator_closed = False
        self.interrupted_planner = False

    def update_obs(self, raw: Mapping[str, Any]) -> None:
        obs = ObservationEnvelope.from_raw(raw).to_wire()
        receipt = obs["additional_info"]["longmech"]
        if "step_limit" not in receipt:
            raise ValueError("the evaluator did not supply an action budget")
        obs["additional_info"] = {STATUS_KEY: receipt}
        # Mirror the whitelisted detailed_instruction to top-level instruction for unmodified
        # public PyRUA-Lean (3cb319e), which reads obs["instruction"] when building TaskCard.
        obs["instruction"] = obs["extra_info"]["detailed_instruction"]
        with self._cv:
            if self._finished:
                raise EpisodeOver("the action port is closed")
            super().update_obs(obs)

    def episode_end(self, info: dict | None) -> None:
        raise RuntimeError("verdict RPC is unavailable")

    def finish(self) -> None:
        with self._cv:
            self._over = {}
            self._action = None
            super().finish()

    def close(self) -> None:
        with self._cv:
            self.evaluator_closed = True
            self.finish()

    def wait_for_agent(self, wait, proc, events, remaining: float, idle_timeout: float) -> int:
        """Run the pinned idle guard with short waits so evaluator closure can stop Codex."""
        deadline = time.monotonic() + remaining
        progress = time.monotonic()
        previous_size = -1
        while not self.evaluator_closed:
            try:
                return proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            size = events.stat().st_size
            if size != previous_size:
                previous_size, progress = size, now
            if now >= deadline or (idle_timeout > 0 and now - progress >= idle_timeout):
                return wait(proc, events, 0, idle_timeout)
        exited = proc.poll()
        if exited is not None:
            return exited
        signals_sent = set()
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return proc.wait()
        signals_sent.add(signal.SIGTERM)
        try:
            code = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
                signals_sent.add(signal.SIGKILL)
            code = proc.wait()
        self.interrupted_planner = -code in signals_sent
        return code


class Model:
    def __init__(self, deployment: Mapping[str, Any]) -> None:
        if any(deployment.get(key, value) != value for key, value in (
            ("num_envs", 1), ("action_type", "joint"), ("protocol", "ws"),
        )):
            raise ValueError("PyRUA-Lean requires one environment, joint actions and websocket RPC")
        self.config = AgentConfig.from_deployment(deployment)
        self.records = Path(os.environ["LONGMECH_RESULT_DIR"]).resolve()
        endpoint = os.environ["LONGMECH_SAM3_URL"]
        if os.environ.get("LONGMECH_REQUIRE_FREEZE") == "1":
            lock = validate_deployment_freeze(deployment, require_locked=True)
            declared = AgentConfig.from_deployment({"agent": deployment["agent"]})
            if self.config != declared or not lock.model_snapshot:
                raise ValueError("agent overrides conflict with the frozen baseline")
            self.config = replace(declared, model=lock.model_snapshot)
            health = RemoteSam3(endpoint).health()
            if not health.get("ready") or health.get("checkpoint_sha256") != (
                lock.sam3_checkpoint_sha256.lower()
            ):
                raise ValueError("SAM 3 service differs from the frozen baseline checkpoint")
        if self.config.runtime != "codex":
            raise ValueError("the matched baseline uses the Codex runtime")
        os.environ["PYRUALEAN_SAM3_URL"] = endpoint
        self._lock = Lock()
        self._bridge = _ReceiptBridge()
        self._endpoint = endpoint
        self._episode_id = uuid4()
        self._worker: Thread | None = None

    def reset(self) -> None:
        with self._lock:
            self._close()
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError("the previous PyRUA-Lean episode is still stopping")
            self._bridge = _ReceiptBridge()
            self._episode_id = uuid4()
            self._worker = None

    def update_obs(self, obs: dict) -> None:
        with self._lock:
            self._bridge.update_obs(obs)
            if self._worker is None:
                self._worker = Thread(
                    target=self._run, args=(self._bridge, self._episode_id), daemon=True,
                )
                self._worker.start()

    def get_action(self) -> list[dict] | None:
        action = self._bridge.get_action()
        return None if action == WAIT else action

    def close_episode(self) -> str | None:
        with self._lock:
            self._close()
            if self._worker is not None and not self._worker.is_alive():
                record = self.records / str(self._episode_id) / "episode_record.json"
                if record.is_file():
                    return str(self._episode_id)
            return None

    def _close(self) -> None:
        self._bridge.close()
        if self._worker is not None:
            self._worker.join(timeout=30)

    def _run(self, bridge: _ReceiptBridge, episode_id: UUID) -> None:
        try:
            from pyrualean import play
            from pyrualean.hosts.xpolicylab_robodojo_rgb import Cell

            sam3_local = None
            with suppress(ImportError):
                from pyrualean.hosts import sam3_local

            out = self.records / str(episode_id)
            out.mkdir(parents=True)
            config = self.config
            # The pinned baseline has a process-wide chdir and spawns Codex in-process.
            # Only one episode runs in this policy server at a time.
            cwd = Path.cwd()
            original_sam3_shared = getattr(sam3_local, "shared", None) if sam3_local else None
            endpoint = getattr(self, "_endpoint", None) or os.environ.get("LONGMECH_SAM3_URL")
            if sam3_local is not None and endpoint:
                sam3_local.shared = lambda **_kw: RemoteSam3(endpoint)
            original_wait = getattr(play, "_wait_with_idle_guard", None)
            original_popen = getattr(getattr(play, "subprocess", None), "Popen", None)
            with TemporaryDirectory(prefix="longmech-lean-", dir=out) as scratch:
                codex_dir = Path(scratch)
                if callable(original_wait):
                    play._wait_with_idle_guard = (
                        lambda *args: bridge.wait_for_agent(original_wait, *args)
                    )
                elif callable(original_popen):
                    def _managed_wait(
                        proc: Any, _events: Any, remaining: float, _idle: float,
                    ) -> int:
                        deadline = time.monotonic() + float(remaining)
                        while not bridge.evaluator_closed:
                            try:
                                return int(original_popen.wait(proc, timeout=0.5))
                            except subprocess.TimeoutExpired:
                                if time.monotonic() >= deadline:
                                    raise
                        exited = proc.poll()
                        if exited is not None:
                            return int(exited)
                        signals_sent = set()
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                            signals_sent.add(signal.SIGTERM)
                        except ProcessLookupError:
                            return int(original_popen.wait(proc))
                        try:
                            return int(original_popen.wait(proc, timeout=5))
                        except subprocess.TimeoutExpired:
                            with suppress(ProcessLookupError):
                                os.killpg(proc.pid, signal.SIGKILL)
                                signals_sent.add(signal.SIGKILL)
                            code = int(original_popen.wait(proc))
                        bridge.interrupted_planner = -code in signals_sent
                        return code

                    class _ManagedPopen:
                        __class_getitem__ = classmethod(lambda cls, _item: cls)

                        def __init__(self, *args: Any, **kwargs: Any) -> None:
                            self._proc = original_popen(*args, **kwargs)

                        def __getattr__(self, name: str) -> Any:
                            return getattr(self._proc, name)

                        def wait(self, timeout: float | None = None) -> int:
                            limit = 3600.0 if timeout is None else float(timeout)
                            return _managed_wait(self._proc, None, limit, 0.0)

                    play.subprocess.Popen = _ManagedPopen
                try:
                    result = play.play_episode(
                        Cell(suite="arx_x5", task="episode", seed=0), out,
                        arm="cells", robot="robodojo_xpl_rgb", primitives="no-vla",
                        feedback=config.feedback, images=config.images, runtime=config.runtime,
                        model=config.model, reasoning_effort=config.reasoning_effort,
                        max_turns=config.max_turns, budget_s=config.budget_s,
                        codex_home=str(codex_dir), base_url=os.environ["OPENAI_BASE_URL"],
                        api_key_env="OPENAI_API_KEY", boot_options={"bridge": bridge},
                    )
                finally:
                    os.chdir(cwd)
                    if callable(original_sam3_shared):
                        sam3_local.shared = original_sam3_shared
                    if callable(original_wait):
                        play._wait_with_idle_guard = original_wait
                    if callable(original_popen):
                        play.subprocess.Popen = original_popen
                capture_usage(out, codex_dir, exited_cleanly=result.get("codex_returncode") == 0)
            # The official evaluator owns success. Store the planner lifecycle only.
            status = result["status"]
            generation = result.get("generation") or {}
            completed = (
                status in ("completed", "call_budget")
                and (result.get("codex_returncode") == 0 or bridge.interrupted_planner)
                and not generation.get("errors")
                and not result.get("error")
            )
            reason = status
            if generation.get("errors"):
                reason = "planner_error"
            elif completed and bridge.interrupted_planner:
                reason = "evaluator_closed"
            temporary = out / "episode_record.tmp"
            temporary.write_text(json.dumps({
                "config": asdict(config),
                "status": (
                    "completed"
                    if completed
                    else ("infra_error" if status == "boot_error" else "failed")
                ),
                "reason": reason,
                "turns": generation.get("turns") or 0,
            }) + "\n", encoding="utf-8")
            temporary.replace(out / "episode_record.json")
        except Exception:
            _LOG.exception("PyRUA-Lean episode worker failed")
        finally:
            bridge.finish()
