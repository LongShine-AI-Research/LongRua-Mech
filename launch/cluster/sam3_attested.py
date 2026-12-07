#!/usr/bin/env python3
"""Attest the existing upstream SAM3 checkpoint on its host and serve a local bridge."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import ProxyHandler, build_opener


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def upstream_identity(health: dict) -> tuple:
    if health.get("ok") is not True or not isinstance(health.get("uptime_s"), int):
        raise ValueError("upstream SAM3 service did not return a healthy process identity")
    return health["pid"], health["checkpoint"], round(time.time()) - health["uptime_s"]


def capture(port: int, expected: str) -> dict:
    """Run on the model host. Reject files that changed after the server started."""
    http = build_opener(ProxyHandler({}))
    url = f"http://127.0.0.1:{port}/health"
    with http.open(url, timeout=10) as response:
        pid, filename, service_start = upstream_identity(json.load(response))
    proc = Path(f"/proc/{int(pid)}")
    fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    start_ticks = int(fields[19])  # /proc/[pid]/stat field 22
    boot = next(line for line in Path("/proc/stat").read_text().splitlines()
                if line.startswith("btime "))
    start_time = int(boot.split()[1]) + start_ticks / os.sysconf("SC_CLK_TCK")
    command = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
    checkpoint = Path(filename)
    if not checkpoint.is_absolute() or checkpoint.resolve(strict=True) != checkpoint:
        raise ValueError("upstream SAM3 service checkpoint must be a canonical absolute path")
    if command[command.index("--checkpoint") + 1] != filename:
        raise ValueError("health checkpoint differs from the serving process command line")
    loader = (proc / "cwd") / next(arg for arg in command if arg.endswith("_sam3_server.py"))
    digests = []
    for path in (checkpoint, loader):
        before = path.stat()
        digest = sha256(path)
        after = path.stat()
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if (max(before.st_ctime, before.st_mtime) >= start_time
                or any(getattr(before, field) != getattr(after, field) for field in fields)):
            raise ValueError(f"file changed after server startup: {path}")
        digests.append(digest)
    if digests[0] != expected:
        raise ValueError("running upstream SAM3 service checkpoint differs from the paper pin")
    with http.open(url, timeout=10) as response:
        checked_pid, checked_file, checked_start = upstream_identity(json.load(response))
    if (pid, filename) != (checked_pid, checked_file) or abs(service_start - checked_start) > 2:
        raise ValueError("upstream SAM3 service changed during attestation")
    return {
        "pid": pid, "checkpoint": filename, "service_start": service_start,
        "checkpoint_sha256": digests[0], "loader_sha256": digests[1],
    }


def serve(port: int, upstream_port: int, bridge_path: Path, attestation: dict) -> None:
    bridge_sha256 = sha256(bridge_path)
    spec = importlib.util.spec_from_file_location("attested_bridge", bridge_path)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    upstream = bridge.Upstream(f"http://127.0.0.1:{upstream_port}")

    def verify() -> None:
        status, info = upstream.request("/health")
        pid, path, start = upstream_identity(info)
        if (status != 200 or pid != attestation["pid"] or path != attestation["checkpoint"]
                or abs(start - attestation["service_start"]) > 5):
            raise ValueError("upstream SAM3 service no longer matches the attested process")

    class Handler(bridge.make_handler(upstream, False)):
        def do_GET(self) -> None:
            if self.path != "/health":
                self.reply(404, {"error": "unknown endpoint"})
                return
            try:
                verify()
            except (OSError, ValueError, KeyError):
                self.reply(503, {"ready": False, "error": "SAM3 process attestation unavailable"})
                return
            self.reply(200, {
                "ready": True, "checkpoint_sha256": attestation["checkpoint_sha256"],
                "loader_sha256": attestation["loader_sha256"], "bridge_sha256": bridge_sha256,
            })

        def _segment(self, request: dict) -> dict:
            verify()
            return super()._segment(request)

    verify()
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"SAM3 attested bridge listening on {port}", flush=True)
        server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("capture")
    collect.add_argument("--port", type=int, default=18301)
    collect.add_argument("--checkpoint-sha256", required=True)
    proxy = commands.add_parser("serve")
    proxy.add_argument("--port", type=int, default=18304)
    proxy.add_argument("--upstream-port", type=int, default=18302)
    proxy.add_argument("--bridge", type=Path, required=True)
    proxy.add_argument("--attestation", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "capture":
        print(json.dumps(capture(args.port, args.checkpoint_sha256)))
    else:
        attestation = json.loads(args.attestation.read_text(encoding="utf-8"))
        serve(args.port, args.upstream_port, args.bridge, attestation)


if __name__ == "__main__":
    main()
