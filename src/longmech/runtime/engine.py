"""The host owns each episode's action port, provider loop, and REPL state."""

from __future__ import annotations

import ast
import json
import os
import signal
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import wraps
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from queue import Empty, Queue
from threading import Thread, Timer
from time import monotonic
from typing import Any
from uuid import UUID, uuid4

from ..agent import AgentConfig
from ..agent.prompt import build_prompt
from ..agent.providers import make_provider
from ..agent.providers.codex_runtime import CodexRuntime
from ..agent.providers.provider_wire import Message, Provider, ProviderError, parse_decision
from ..protocol import EpisodeFinished
from ..protocol.robodojo.native import NativeBackend
from ..protocol.robodojo.robot import RoboDojoRobot
from .compliance_gate import ComplianceGate
from .custody import HostCustodyLedger
from .recover import recovery_feedback
from .sandbox import Capabilities, CellLimit, Sandbox, SandboxError


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    """Runtime accounting. The evaluator owns the official outcome."""

    reason: str
    turns: int
    env_steps: int | None
    elapsed_s: float
    summary: str = ""
    spine_active: bool = False
    calls: int = 0


def _optional_module(name: str):
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name and (name == exc.name or name.startswith(exc.name + ".")):
            return None
        raise


def _spine(config: AgentConfig) -> dict[str, Any]:
    if not config.builtin_spine or config.spine_policy == "none":
        return {}
    module = _optional_module("longmech.mechanisms.spine")
    return {} if module is None else dict(module.spine_bindings())


def _pin_guards(config: AgentConfig, robo: RoboDojoRobot, backend: NativeBackend,
                placement_guard: Any, ledger: HostCustodyLedger) -> None:
    raw_pin = os.environ.get("LONGMECH_RELEASE_GUARD", "").strip().lower()
    pin_requested = raw_pin not in {"", "0", "off", "false", "no"}
    enforce = config.host_guards or pin_requested or placement_guard is not None
    advisory = os.environ.get("LONGMECH_ADVISORY_GUARDS") == "1"
    if not (enforce or advisory):
        return
    guards = _optional_module("longmech.runtime.guards")
    if guards is None:
        raise RuntimeError("the requested host guard module is unavailable")
    policy = guards.HostGuardPolicy.from_env()
    if placement_guard is None:
        placement_guard = guards.PlacementGuard(
            replace(policy, release_guard=True), observe=backend.observe_release,
            enforce=enforce, audit=ledger.release_check,
        )
    if not isinstance(placement_guard, guards.PlacementGuard):
        raise TypeError("placement_guard must be a host-bound PlacementGuard")
    if not placement_guard.policy.release_guard:
        raise ValueError("placement_guard must enable release checks when pinned")
    placement_guard = replace(placement_guard, enforce=enforce, audit=ledger.release_check)
    # The native port checks the measured release pose at dispatch. Synthetic
    # and external observers may also certify a planned preflight.
    robo.placement_guard = placement_guard
    robo.placement_guard_at_port = placement_guard.observe == backend.observe_release
    robo.POLICY_MEMBERS = (*robo.POLICY_MEMBERS, "prepare_release")
    backend.pin_placement_guard(placement_guard, guards.guard_evidence, ledger.release_check)


class _RobotCapabilities(Capabilities):
    def __init__(self, robo: RoboDojoRobot, members: tuple[str, ...]) -> None:
        super().__init__({name: getattr(robo, name) for name in members})


def _wrapped(function: Callable, api: Capabilities, robo: RoboDojoRobot) -> Callable:
    @wraps(function)
    def policy_call(*args, **kwargs):
        if set(kwargs) & {"host_guards", "release_guard", "guard_policy", "action_guard"}:
            raise SandboxError("host policy settings are unavailable to cells")
        # Keep the capability facade in policy scope. Trusted mechanisms receive the robot.
        return function(*(robo if arg is api else arg for arg in args), **{
            key: robo if value is api else value for key, value in kwargs.items()
        })

    return policy_call


def _check_stepwise_cell(code: str, members: tuple[str, ...]) -> None:
    """Allow one direct primitive call, optionally printed, with literal arguments."""
    message = "Step-wise cells need one direct robo method call with literal arguments."
    if len(code) > 16_000:
        raise SandboxError(message)
    try:
        statements = ast.parse(code).body
        if len(statements) != 1 or not isinstance(statements[0], ast.Expr):
            raise ValueError
        call = statements[0].value
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id == "print" and len(call.args) == 1 and not call.keywords):
            call = call.args[0]
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id == "robo"
                and call.func.attr in members):
            raise ValueError
        for arg in call.args:
            ast.literal_eval(arg)
        for keyword in call.keywords:
            if keyword.arg is None:
                raise ValueError
            ast.literal_eval(keyword.value)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise SandboxError(message) from exc


def _call_provider(provider: Provider, history: tuple[Message, ...], deadline: float,
                   backend: NativeBackend) -> str:
    result: Queue = Queue(maxsize=1)

    def work() -> None:
        try:
            call_timeout = min(300.0, max(0.01, deadline - monotonic()))
            result.put(provider.complete(history, timeout_s=call_timeout))
        except Exception as exc:
            result.put(exc)

    Thread(target=work, daemon=True, name="longmech-provider").start()
    while not backend.episode_over():
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("episode time budget exhausted")
        try:
            value = result.get(timeout=min(remaining, 0.2))
        except Empty:
            continue
        if isinstance(value, Exception):
            raise value
        if not isinstance(value, str):
            raise ProviderError("provider returned no decision text")
        return value
    raise EpisodeFinished("the action port closed")


def _codex_events(path: Path) -> tuple[int, bool, str]:
    started = completed = 0
    failed = False
    detail = ""
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "turn.started":
                started += 1
            elif kind == "turn.completed":
                completed += 1
            elif kind == "turn.failed" or kind == "error":
                failed |= kind == "turn.failed"
                detail = str(event.get("error") or event.get("message") or "")[:2000]
    return max(started, completed), failed, detail


def _stderr_tail(path: Path) -> str:
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - 4000))
        return stream.read().decode("utf-8", errors="replace").strip()


class EpisodeEngine:
    def __init__(self, config: AgentConfig, provider: Provider | None = None, *,
                 placement_guard: Any = None) -> None:
        self.config = config
        self._provider = provider
        self._placement_guard = placement_guard

    def run(
        self, backend: NativeBackend | Callable[[], NativeBackend], *,
        episode_id: UUID | None = None,
    ) -> EpisodeResult:
        """Run one episode. A backend factory puts device startup inside the audit."""
        start = monotonic()
        deadline = start + self.config.budget_s
        directory = Path(os.environ.get("LONGMECH_RESULT_DIR") or "results").expanduser() / str(
            episode_id or uuid4()
        )
        ledger = HostCustodyLedger()
        record: dict[str, Any] = {
            "status": "completed", "reason": "episode_startup_failed", "turns": 0, "calls": 0,
            "prompt_sha256": None, "config": asdict(self.config), "error": None,
        }
        timer: Timer | None = None
        try:
            directory.mkdir(mode=0o700, parents=True)
            for name in ("prompt.txt", "cells.jsonl", "codex_events.jsonl", "codex_stderr.txt"):
                (directory / name).touch()
            if callable(backend):
                backend = backend()
            timer = Timer(max(0.0, deadline - monotonic()), backend.cancel)
            timer.daemon = True
            timer.start()
            summary, spine_active = self._run(backend, deadline, directory, ledger, record)
        except Exception as exc:
            record.update(status="infra_error", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if timer is not None:
                timer.cancel()
            try:
                if directory.is_dir():
                    env_steps = None
                    refinement_summary = None
                    if not callable(backend):
                        env_steps = backend.env_steps()
                        ledger.update_budget(env_steps, backend.step_limit())
                        ref_fn = getattr(backend, "refinement_summary", None)
                        if callable(ref_fn):
                            refinement_summary = ref_fn()
                    record.update(
                        env_steps=env_steps, elapsed_s=monotonic() - start,
                        custody_summary=ledger.custody_summary(),
                    )
                    if refinement_summary is not None:
                        record["refinement_summary"] = refinement_summary
                    pending = directory / "episode_record.tmp"
                    try:
                        pending.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                        pending.replace(directory / "episode_record.json")
                    finally:
                        pending.unlink(missing_ok=True)
            finally:
                if not callable(backend):
                    backend.cancel()
        return EpisodeResult(
            record["reason"], record["turns"], record["env_steps"], record["elapsed_s"],
            summary, spine_active, record["calls"],
        )

    def _run(
        self, backend: NativeBackend, deadline: float, directory: Path, ledger: HostCustodyLedger,
        record: dict[str, Any],
    ) -> tuple[str, bool]:
        config = self.config
        gate = ComplianceGate(backend)
        observation = gate.observation(backend.observation().to_wire())
        set_refinement = getattr(backend, "set_refinement_enabled", None)
        if callable(set_refinement):
            set_refinement(config.enable_refinement)
        robot = RoboDojoRobot(backend, enable_servo_tools=config.enable_servo_tools, custody=ledger)
        _pin_guards(config, robot, backend, self._placement_guard, ledger)
        spine = _spine(config)
        members = robot.POLICY_MEMBERS
        api = _RobotCapabilities(robot, members)
        bindings = {name: _wrapped(value, api, robot) if not isinstance(value, type) else value
                    for name, value in spine.items()}
        if spine:
            from ..evidence import Gate

            bindings["Gate"] = Gate
        if set(bindings) & {"robo", "print", "display"}:
            raise RuntimeError("spine bindings overlap the runtime API")
        displayed: list[bytes] = []

        def display(value: Any) -> None:
            if config.images == "none" or len(displayed) >= 8:
                return
            from ..protocol.robodojo.native import _png

            if type(value) is bytes and value.startswith(b"\x89PNG\r\n\x1a\n"):
                displayed.append(value)
            else:
                from numpy import ndarray, uint8

                if (type(value) is not ndarray or value.ndim != 3 or value.shape[2] != 3
                        or value.dtype != uint8 or value.nbytes > 8_000_000):
                    raise SandboxError("display expects a camera PNG or a uint8 RGB array")
                displayed.append(_png(value))

        repl = Sandbox({"robo": api, **bindings}, display)
        cameras = tuple(name for name, frame in observation.vision.items() if "color" in frame)

        def snapshots(step: int = -1) -> tuple[bytes, ...]:
            return tuple(robot.artifact(f"{camera}.png", step=step) for camera in cameras)

        prompt = build_prompt(
            observation.spec, robot, members, spine=spine, runtime=config.runtime,
            max_turns=config.max_turns, spine_policy=config.spine_policy, stepwise=config.stepwise,
        )
        payload = prompt.encode("utf-8")
        (directory / "prompt.txt").write_bytes(payload)
        record["prompt_sha256"] = sha256(payload).hexdigest()
        initial_images = snapshots(0) if config.images != "none" else ()
        finished = False
        summary = ""
        cell_calls = 0

        def stop() -> str | None:
            if monotonic() >= deadline:
                return "time_budget"
            if backend.episode_over():
                return "action_port_closed"
            return None

        def log_call(tool: str, **data: Any) -> None:
            record["calls"] += 1
            with (directory / "cells.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps({"call": record["calls"], "tool": tool, **data}) + "\n")

        def execute_cell(code: str) -> tuple[str, tuple[bytes, ...]]:
            nonlocal cell_calls
            if finished or stop():
                return "The episode is closed. No cell executed.", ()
            if cell_calls >= config.max_turns:
                return "Cell budget exhausted. Call finish with your observed outcome.", ()
            cell_calls += 1
            displayed.clear()
            error = ""
            try:
                if config.stepwise:
                    _check_stepwise_cell(code, members)
                repl.execute(code, deadline=deadline)
            except EpisodeFinished:
                error = "The action port closed. No further motion is possible."
            except (Exception, CellLimit) as exc:
                error = recovery_feedback(exc)
            text = "\n".join(filter(None, (repl.take_output(), error))) or "Cell complete."
            if config.feedback == "state":
                text += f"\n{robot.state()}"
            requested = tuple(robot.take_images()) + tuple(displayed)
            images = () if config.images == "none" else requested[:8]
            if config.images == "always" and not backend.episode_over():
                images += snapshots()
            if config.runtime == "codex" and cell_calls == config.max_turns:
                text += "\nCell budget exhausted. Call finish with your observed outcome."
            log_call("python", code=code[:16_000], output=text, images=len(images))
            return text, images

        def finish_episode(status: str, text: str) -> str:
            nonlocal finished, summary
            if not finished:
                finished, summary = True, text[:500]
                log_call("finish", status=status, summary=summary)
            return "Episode finish recorded. End the turn without further actions."

        if config.runtime == "codex":
            record["reason"] = "codex_startup_failed"
            if reason := stop():
                record["reason"] = reason
            else:
                result = CodexRuntime(config).run(
                    directory, initial_images, execute_cell=execute_cell,
                    finish_episode=finish_episode, stop=stop, cancel=backend.cancel,
                )
                turns, failed, detail = _codex_events(directory / "codex_events.jsonl")
                record["turns"] = turns
                stopped = result.stop_reason is not None and result.returncode in (
                    0, -signal.SIGTERM, -signal.SIGKILL,
                )
                no_activity = turns == 0 and record["calls"] == 0
                startup_failed = no_activity and result.stop_reason != "action_port_closed"
                if startup_failed or (not stopped and (result.returncode != 0 or failed)):
                    if not no_activity:
                        record["reason"] = "codex_process_failed"
                    details = detail or _stderr_tail(directory / "codex_stderr.txt")
                    raise ProviderError(
                        f"Codex exited with code {result.returncode} "
                        f"after {turns} turns and {record['calls']} calls. {details}"
                    )
                record["reason"] = (
                    "finished" if finished else result.stop_reason or (
                        "turn_budget" if cell_calls >= config.max_turns else "codex_exited"
                    )
                )
        else:
            record["reason"] = "provider_error"
            record["reason"] = self._run_provider(
                backend, deadline, Message("user", prompt, initial_images),
                execute_cell, finish_episode, stop, record,
            )
        return summary, bool(spine)

    def _run_provider(
        self, backend: NativeBackend, deadline: float, initial: Message, execute_cell: Callable,
        finish_episode: Callable, stop: Callable[[], str | None], record: dict[str, Any],
    ) -> str:
        provider = self._provider if self._provider is not None else make_provider(self.config)
        history = [initial]
        for _ in range(self.config.max_turns):
            if reason := stop():
                return reason
            try:
                answer = _call_provider(provider, tuple(history), deadline, backend)
            except (TimeoutError, EpisodeFinished):
                if reason := stop():
                    return reason
                raise
            record["turns"] += 1
            history.append(Message("assistant", answer[:24_000]))
            try:
                decision = parse_decision(answer)
            except ProviderError as exc:
                history.append(Message("user", str(exc)))
                continue
            if decision.finish is not None:
                finish_episode("reported", decision.finish)
                return "finished"
            if reason := stop():
                return reason
            text, images = execute_cell(decision.code or "")
            history.append(Message("user", text, images))
            # Retain the text transcript and only the two most recent image-bearing turns.
            image_turns = [i for i, message in enumerate(history) if message.images]
            for i in image_turns[:-2]:
                history[i] = replace(history[i], images=())
        return stop() or "turn_budget"
