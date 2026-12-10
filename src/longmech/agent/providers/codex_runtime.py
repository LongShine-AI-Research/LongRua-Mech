"""One isolated Codex CLI process and one MCP endpoint per episode."""

from __future__ import annotations

import json
import os
import signal
import subprocess
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any

from ..config import AgentConfig
from .codex_usage import capture_usage
from .mcp_server import CellTool, FinishTool, serve_mcp
from .provider_wire import frame_for_wire

_CHILD_ENV = (
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "TMPDIR", "TZ",
    "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR",
)


def codex_argv(config: AgentConfig, *, executable: str = "codex", mcp_url: str | None = None,
              images: tuple[Path, ...] = (), base_url: str | None = None,
              api_key_env: str | None = None) -> list[str]:
    argv = [
        executable, "exec", "--json", "--ignore-user-config", "--ignore-rules",
        "--skip-git-repo-check", "--sandbox", "read-only", "-m", config.model,
        "-c", f"model_reasoning_effort={json.dumps(config.reasoning_effort)}",
        "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
        "-c", "project_doc_max_bytes=0", "-c", 'cli_auth_credentials_store="file"',
        "--disable", "shell_tool", "--disable", "shell_snapshot", "--disable", "apps",
        "--disable", "browser_use", "--disable", "computer_use", "--disable", "multi_agent",
        "--disable", "multi_agent_v2", "--disable", "memories",
        "--disable", "external_agent_memory_import",
    ]
    compact_limit = os.environ.get("CODEX_AUTO_COMPACT_TOKEN_LIMIT", "").strip()
    if compact_limit:
        argv += ["-c", f"model_auto_compact_token_limit={int(compact_limit)}"]
    if mcp_url:
        argv += [
            "-c", f"mcp_servers.longmech.url={json.dumps(mcp_url)}",
            "-c", "mcp_servers.longmech.required=true",
            "-c", f"mcp_servers.longmech.tool_timeout_sec={config.budget_s}",
        ]
    if base_url:
        argv += [
            "-c", 'model_provider="gateway"',
            "-c", 'model_providers.gateway.name="gateway"',
            "-c", f"model_providers.gateway.base_url={json.dumps(base_url.rstrip('/'))}",
            "-c", 'model_providers.gateway.wire_api="responses"',
        ]
        if api_key_env:
            argv += ["-c", f"model_providers.gateway.env_key={json.dumps(api_key_env)}"]
    for image in images:
        argv.extend(("-i", str(image)))
    return [*argv, "-"]


def _environment(home: Path, *, api_key_env: str, gateway: bool) -> dict[str, str]:
    env = {name: os.environ[name] for name in _CHILD_ENV if name in os.environ}
    env.update(CODEX_HOME=str(home), SHELL="/bin/bash")
    no_proxy = os.environ.get("no_proxy") or os.environ.get("NO_PROXY", "")
    env["NO_PROXY"] = env["no_proxy"] = ",".join(filter(None, (no_proxy, "127.0.0.1,localhost")))
    key = os.environ.get(api_key_env)
    if gateway:
        if key:
            env[api_key_env] = key
    elif key or os.environ.get("CODEX_API_KEY"):
        env["CODEX_API_KEY"] = key or os.environ["CODEX_API_KEY"]
    else:
        # Carry only CLI credentials into the isolated home.
        source = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "auth.json"
        if source.is_file():
            auth = home / "auth.json"
            auth.touch(mode=0o600)
            copyfile(source, auth)
    return env


@dataclass(frozen=True, slots=True)
class CodexExit:
    returncode: int
    stop_reason: str | None


def _terminate(process: subprocess.Popen) -> None:
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _ensure_trailing_newline(path: Path) -> None:
    with suppress(OSError):
        if path.is_file() and path.stat().st_size > 0:
            with path.open("rb+") as handle:
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    handle.write(b"\n")


class CodexRuntime:
    def __init__(self, config: AgentConfig, *, executable: str = "codex") -> None:
        self.config = config
        self.executable = executable
        self._resume_prompt: bytes | None = None
        self._append_logs: bool = False
        self._events_offset: int = 0
        self._usage_accumulator: dict[str, Any] | None = None

    def run(
        self, directory: Path, images: tuple[bytes, ...], *, execute_cell: CellTool,
        finish_episode: FinishTool, stop: Callable[[], str | None], cancel: Callable[[], None],
    ) -> CodexExit:
        scratch = os.environ.get("LONGMECH_CODEX_SCRATCH")
        scratch_dir = Path(scratch).expanduser().resolve() if scratch else None
        base_url = os.environ.get("LONGMECH_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        api_key_env = os.environ.get("LONGMECH_API_KEY_ENV") or "OPENAI_API_KEY"
        with TemporaryDirectory(prefix="longmech-", dir=scratch_dir) as tmp:
            root = Path(tmp).resolve()
            workdir, home = root / "work", root / "codex-home"
            workdir.mkdir()
            home.mkdir(mode=0o700)
            env = _environment(home, api_key_env=api_key_env, gateway=bool(base_url))
            paths = []
            for index, image in enumerate(images):
                payload, fmt = frame_for_wire(image)
                ext = "jpg" if fmt == "jpeg" else "png"
                path = workdir / f"camera-{index + 1}.{ext}"
                path.write_bytes(payload)
                paths.append(path)
            prompt_path = directory / "prompt.txt"
            if self._resume_prompt is not None:
                prompt_path = workdir / "resume_prompt.txt"
                prompt_path.write_bytes(self._resume_prompt)
            events_path = directory / "codex_events.jsonl"
            stderr_path = directory / "codex_stderr.txt"
            if self._append_logs:
                _ensure_trailing_newline(events_path)
                _ensure_trailing_newline(stderr_path)
            if self._append_logs and self._events_offset > 0:
                events_offset = self._events_offset
            elif self._append_logs and events_path.is_file():
                events_offset = events_path.stat().st_size
            else:
                events_offset = 0
            log_mode = "ab" if self._append_logs else "wb"
            with (
                prompt_path.open("rb") as prompt,
                events_path.open(log_mode) as events,
                stderr_path.open(log_mode) as stderr,
                serve_mcp(execute_cell, finish_episode) as mcp_url,
            ):
                argv = codex_argv(
                    self.config, executable=self.executable, mcp_url=mcp_url,
                    images=tuple(paths), base_url=base_url,
                    api_key_env=api_key_env if api_key_env in env else None,
                )
                process = subprocess.Popen(
                    argv, cwd=workdir, env=env, stdin=prompt, stdout=events, stderr=stderr,
                    start_new_session=True,
                )
                reason = None
                try:
                    while process.poll() is None:
                        if reason := stop():
                            break
                        with suppress(subprocess.TimeoutExpired):
                            process.wait(timeout=0.1)
                finally:
                    if process.poll() is None:
                        # Wake any cell blocked waiting for the evaluator before terminating.
                        try:
                            cancel()
                        finally:
                            _terminate(process)
                    else:
                        reason = None
            capture_usage(
                directory,
                home,
                exited_cleanly=process.returncode == 0 and not reason,
                events_offset=events_offset,
                accumulator=self._usage_accumulator,
            )
            return CodexExit(process.returncode, reason)
