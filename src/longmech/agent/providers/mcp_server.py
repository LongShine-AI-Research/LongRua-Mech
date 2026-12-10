"""A loopback HTTP MCP server that exposes one episode's cell executor."""

from __future__ import annotations

import socket
from asyncio import Lock
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from secrets import token_urlsafe
from threading import Thread
from time import monotonic, sleep
from typing import Any, Literal

from .provider_wire import frame_for_wire

CellTool = Callable[[str], tuple[str, tuple[bytes, ...]]]
FinishTool = Callable[[str, str], str]


def make_mcp_server(execute_cell: CellTool, finish_episode: FinishTool, *,
                    path: str = "/mcp") -> Any:
    """Build the episode's two tools. All robot actions still go through host checks."""
    from anyio import to_thread
    from mcp.server.fastmcp import FastMCP, Image
    from mcp.types import TextContent, ToolAnnotations

    server = FastMCP(
        "longmech", host="127.0.0.1", streamable_http_path=path,
        stateless_http=True, json_response=True,
    )
    annotations = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    lock = Lock()

    async def serialized(tool, *args):
        async with lock:
            return await to_thread.run_sync(tool, *args)

    @server.tool(annotations=annotations)
    async def python(code: str):
        """Run a Python cell. Variables persist and requested RGB frames are returned."""
        text, images = await serialized(execute_cell, code)
        encoded = (frame_for_wire(image) for image in images)
        return [TextContent(type="text", text=text),
                *(Image(data=payload, format=fmt) for payload, fmt in encoded)]

    @server.tool(annotations=annotations)
    async def finish(status: Literal["success", "failure", "stuck"], summary: str):
        """Stop running cells and report the observed outcome for this episode."""
        return await serialized(finish_episode, status, summary)

    return server


@contextmanager
def serve_mcp(execute_cell: CellTool, finish_episode: FinishTool) -> Iterator[str]:
    """Start the HTTP listener before launching Codex and shut it down on exit."""
    import uvicorn

    path = f"/mcp/{token_urlsafe(24)}"
    app = make_mcp_server(execute_cell, finish_episode, path=path).streamable_http_app()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(
            app, log_level="warning", access_log=False, proxy_headers=False,
            timeout_graceful_shutdown=2,
        ))
        worker = Thread(target=server.run, kwargs={"sockets": [listener]},
                        daemon=True, name="longmech-mcp")
        worker.start()
        try:
            deadline = monotonic() + 5
            while not server.started:
                if not worker.is_alive() or monotonic() >= deadline:
                    raise RuntimeError("loopback MCP server did not start")
                sleep(0.01)
            yield f"http://127.0.0.1:{port}{path}"
        finally:
            server.should_exit = True
            worker.join(timeout=3)
