import asyncio
import base64
import json
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from anyio import to_thread
from httpx import ASGITransport, AsyncClient
from PIL import Image

from longmech.agent import AgentConfig
from longmech.agent.providers import codex_runtime
from longmech.agent.providers.mcp_server import make_mcp_server
from longmech.agent.providers.provider_wire import ProviderError
from longmech.protocol.robodojo.native import NativeBackend
from longmech.protocol.types import CAMERAS
from longmech.runtime.engine import EpisodeEngine

ORIGIN = "http://127.0.0.1:58123"
MCP_PATH = "/mcp/test-episode"


class Station:
    def get_obs(self):
        return {
            "extra_info": {"detailed_instruction": "Inspect the camera frames."},
            "state": {
                f"{arm}_{channel}_joint_state": values
                for arm in ("left", "right")
                for channel, values in (("arm", [0.0] * 6), ("ee", [1.0]))
            },
            "vision": {
                name: {"color": np.full((3, 4, 3), shade, dtype=np.uint8)}
                for shade, name in enumerate(CAMERAS, 1)
            },
        }


@pytest.fixture(autouse=True)
def paths(monkeypatch, tmp_path):
    monkeypatch.setenv("LONGMECH_RESULT_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("LONGMECH_CODEX_SCRATCH", str(tmp_path))


def _record(tmp_path):
    directory, = (tmp_path / "results").iterdir()
    return json.loads((directory / "episode_record.json").read_text()), directory


def test_one_codex_process_uses_one_mcp_session_and_shared_cells(monkeypatch, tmp_path):
    monkeypatch.setenv("LONGMECH_BASE_URL", "https://gateway.example/v1/")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://ignored.example/v1")
    monkeypatch.setenv("LONGMECH_API_KEY_ENV", "TEST_GATEWAY_TOKEN")
    monkeypatch.setenv("TEST_GATEWAY_TOKEN", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "ignored-key")
    app = None
    launches = []

    async def run_inline(tool, *args):
        return tool(*args)

    # The restricted test runner cannot wake asyncio from a worker via socketpair.
    monkeypatch.setattr(to_thread, "run_sync", run_inline)

    @contextmanager
    def in_process_server(execute_cell, finish_episode):
        nonlocal app
        app = make_mcp_server(execute_cell, finish_episode, path=MCP_PATH).streamable_http_app()
        yield ORIGIN + MCP_PATH

    def popen(argv, *, cwd, env, stdin, stdout, stderr, start_new_session):
        home = Path(env["CODEX_HOME"])
        launches.append(home)
        assert start_new_session and home.is_dir() and not list(home.iterdir())
        assert home.parent == cwd.parent and home.parent.parent == tmp_path
        assert argv[:2] == ["codex", "exec"] and "--json" in argv
        assert 'approval_policy="never"' in argv
        assert 'model_reasoning_effort="xhigh"' in argv
        assert 'model_provider="gateway"' in argv
        assert 'model_providers.gateway.base_url="https://gateway.example/v1"' in argv
        assert 'model_providers.gateway.env_key="TEST_GATEWAY_TOKEN"' in argv
        assert f'mcp_servers.longmech.url="{ORIGIN}{MCP_PATH}"' in argv
        assert env["TEST_GATEWAY_TOKEN"] == "test-key" and "OPENAI_API_KEY" not in env
        assert "test-key" not in " ".join(argv)
        assert argv[argv.index("-m") + 1] == "gpt-6.2-sol"
        assert "127.0.0.1" in env["NO_PROXY"]
        assert b"Inspect the camera frames." in stdin.read()
        attachments = [Path(argv[i + 1]) for i, arg in enumerate(argv) if arg == "-i"]
        assert len(attachments) == 3
        for shade, path in enumerate(attachments, 1):
            with Image.open(path) as image:
                assert image.format == "PNG" and image.getpixel((0, 0)) == (shade,) * 3
        stdout.write(b'{"type":"thread.started"}\n{"type":"turn.started"}\n')
        stderr.write(b"diagnostic line\n")

        async def use_mcp():
            async with (
                app.router.lifespan_context(app),
                AsyncClient(transport=ASGITransport(app=app), base_url=ORIGIN) as client,
            ):
                request_count = 0

                async def rpc(method, params=None):
                    nonlocal request_count
                    request_count += 1
                    reply = await asyncio.wait_for(client.post(
                        MCP_PATH, headers={"Accept": "application/json, text/event-stream"},
                        json={"jsonrpc": "2.0", "id": request_count, "method": method,
                              "params": params or {}},
                    ), timeout=2)
                    assert reply.status_code == 200, reply.text
                    return reply.json()["result"]

                initialized = await rpc("initialize", {
                    "protocolVersion": "2025-03-26", "capabilities": {},
                    "clientInfo": {"name": "test-codex", "version": "0"},
                })
                assert "tools" in initialized["capabilities"]
                tools = {tool["name"]: tool for tool in (await rpc("tools/list"))["tools"]}
                assert set(tools) == {"python", "finish"}
                assert tools["python"]["inputSchema"]["required"] == ["code"]
                assert tools["finish"]["inputSchema"]["required"] == ["status", "summary"]
                for tool in tools.values():
                    assert tool["annotations"] == {
                        "readOnlyHint": True, "destructiveHint": False, "openWorldHint": False,
                    }

                async def call(name, **arguments):
                    result = await rpc("tools/call", {"name": name, "arguments": arguments})
                    assert not result["isError"], result
                    return result["content"]

                result = await call("python", code="counter = 41\nrobo.show('cam_head')")
                assert result[0]["type"] == "text"
                assert result[1]["type"] == "image" and result[1]["mimeType"] == "image/png"
                with Image.open(BytesIO(base64.b64decode(result[1]["data"]))) as image:
                    assert image.getpixel((0, 0)) == (1, 1, 1)
                result = await call("python", code="print(counter + 1)")
                assert result[0]["text"].startswith("42\nCell budget exhausted.")
                result = await call("python", code="raise ValueError('should not execute')")
                assert "Cell budget exhausted" in result[0]["text"]
                await call("finish", status="success", summary="Observed the scene.")

        asyncio.run(use_mcp())
        stdout.write(b'{"type":"turn.completed"}\n')
        return SimpleNamespace(poll=lambda: 0, returncode=0)

    monkeypatch.setattr(codex_runtime, "serve_mcp", in_process_server)
    monkeypatch.setattr(codex_runtime, "subprocess", SimpleNamespace(Popen=popen))
    config = AgentConfig(builtin_spine=False, max_turns=2)
    result = EpisodeEngine(config).run(NativeBackend(Station()))
    assert len(launches) == 1 and not launches[0].exists()
    assert result.reason == "finished" and result.summary == "Observed the scene."
    assert result.turns == 1 and result.calls == 3
    record, directory = _record(tmp_path)
    assert (record["status"], record["turns"], record["calls"]) == ("completed", 1, 3)
    assert record["error"] is None
    assert (directory / "codex_stderr.txt").read_text() == "diagnostic line\n"
    events = (directory / "codex_events.jsonl").read_text().splitlines()
    assert [json.loads(line)["type"] for line in events] == [
        "thread.started", "turn.started", "turn.completed",
    ]
    cells = (directory / "cells.jsonl").read_text().splitlines()
    assert [json.loads(line)["tool"] for line in cells] == ["python", "python", "finish"]


@pytest.mark.parametrize(("returncode", "events", "turns", "reason"), [
    (0, b'{"type":"thread.started"}\n', 0, "codex_startup_failed"),
    (1, b'{"type":"thread.started"}\n', 0, "codex_startup_failed"),
    (1, b'{"type":"turn.started"}\n', 1, "codex_process_failed"),
])
def test_codex_early_exit_or_nonzero_exit_is_infrastructure_error(
    monkeypatch, tmp_path, returncode, events, turns, reason,
):
    monkeypatch.delenv("LONGMECH_BASE_URL", raising=False)
    monkeypatch.delenv("LONGMECH_API_KEY_ENV", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-fallback")

    @contextmanager
    def endpoint(*_):
        yield ORIGIN + MCP_PATH

    def popen(argv, *, env, stdout, stderr, **_):
        assert 'model_provider="gateway"' in argv
        assert 'model_providers.gateway.env_key="OPENAI_API_KEY"' in argv
        assert env["OPENAI_API_KEY"] == "test-fallback"
        stdout.write(events)
        stderr.write(b"No space left on device\n")
        return SimpleNamespace(poll=lambda: returncode, returncode=returncode)

    monkeypatch.setattr(codex_runtime, "serve_mcp", endpoint)
    monkeypatch.setattr(codex_runtime, "subprocess", SimpleNamespace(Popen=popen))
    config = AgentConfig(builtin_spine=False, images="none")
    with pytest.raises(ProviderError, match="No space left on device"):
        EpisodeEngine(config).run(NativeBackend(Station()))
    record, directory = _record(tmp_path)
    assert record["status"] == "infra_error" and record["reason"] == reason
    assert record["turns"] == turns and record["calls"] == 0
    assert "No space left on device" in record["error"]
    assert (directory / "codex_stderr.txt").read_text() == "No space left on device\n"
