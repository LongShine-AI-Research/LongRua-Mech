# Copyright 2026 LongMech Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""One SAM3 process shared over loopback HTTP, including an SSH loopback forward.

Start ``python -m longmech.protocol.robodojo.sam3_remote --checkpoint PATH`` on
the model host and set ``LONGMECH_SAM3_URL=http://127.0.0.1:8766`` in each policy.
For another machine, forward that loopback port with SSH first. The service never
binds a public interface. Images and bool/uint8 masks use lossless PNG transport;
inference failures remain errors, rather than becoming an unsuccessful detection.
"""

from __future__ import annotations

import argparse
import base64
import io
import ipaddress
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image

from .sam3_local import Segmented

MAX_REQUEST_BYTES = 32 * 1024 * 1024


def _encode_png(pixels: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _decode_png(encoded: str, *, rgb: bool = False) -> np.ndarray:
    raw = base64.b64decode(encoded, validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "PNG":
            raise ValueError("image must be a lossless PNG")
        return np.asarray(image.convert("RGB") if rgb else image).copy()


def _result_dict(result: Segmented) -> dict[str, Any]:
    mask = None if result.mask is None else np.asarray(result.mask)
    if mask is not None and (mask.ndim != 2 or mask.dtype not in (np.bool_, np.uint8)):
        raise ValueError("SAM3 mask must be a two-dimensional bool or uint8 array")
    return {
        "found": result.found,
        "score": result.score,
        "box": result.box,
        "reason": result.reason,
        "mask_png": None if mask is None else _encode_png(mask),
        "mask_dtype": None if mask is None else str(mask.dtype),
    }


class RemoteSam3:
    """The LocalSam3 segment interface, addressed through a loopback HTTP origin."""

    def __init__(self, base_url: str, timeout_s: float = 25.0) -> None:
        parts = urlsplit(base_url)
        try:
            loopback = (
                parts.hostname == "localhost"
                or ipaddress.ip_address(parts.hostname or "").is_loopback
            )
        except ValueError:
            loopback = False
        if (
            parts.scheme != "http"
            or not loopback
            or parts.path not in ("", "/")
            or parts.query
            or parts.fragment
            or parts.username is not None
        ):
            raise ValueError("SAM3 URL must be an HTTP loopback origin; use an SSH forward")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        # A model request to loopback must not be sent to an environment HTTP proxy.
        self._http = build_opener(ProxyHandler({}))

    def _request(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
        request = Request(
            self.base_url + path, data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with self._http.open(request, timeout=self.timeout_s) as response:
                return json.load(response)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"SAM3 HTTP {exc.code}: {detail}") from exc

    def health(self) -> dict[str, Any]:
        """Readiness plus the model's existing CUDA memory counters, when available."""

        return self._request("/health")

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> Segmented:
        pixels = np.ascontiguousarray(np.asarray(image)[..., :3].astype(np.uint8))
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError("SAM3 image must have RGB channels")
        result = self._request(
            "/segment",
            {
                "image_png": _encode_png(pixels),
                "text_prompt": text_prompt,
                "point": point,
                "min_score": min_score,
            },
        )
        mask = None
        if result["mask_png"] is not None:
            dtype = result["mask_dtype"]
            if dtype not in ("bool", "uint8"):
                raise ValueError(f"unsupported SAM3 mask dtype: {dtype!r}")
            mask = _decode_png(result["mask_png"]).astype(dtype)
        return Segmented(
            found=result["found"],
            score=result["score"],
            box=result["box"],
            mask=mask,
            reason=result["reason"],
        )


def _health(backend: Any) -> dict[str, Any]:
    status: dict[str, Any] = {"ready": True}
    torch = getattr(backend, "_torch", None)
    if torch is not None:
        cuda = torch.cuda
        free, total = cuda.mem_get_info()
        status["cuda"] = {
            "allocated_bytes": cuda.memory_allocated(),
            "reserved_bytes": cuda.memory_reserved(),
            "peak_allocated_bytes": cuda.max_memory_allocated(),
            "peak_reserved_bytes": cuda.max_memory_reserved(),
            "free_bytes": free,
            "total_bytes": total,
        }
    return status


def make_server(
    backend: Any, *, port: int = 0, max_request_bytes: int = MAX_REQUEST_BYTES,
    checkpoint_sha256: str | None = None,
) -> ThreadingHTTPServer:
    """Serve one already-loaded model on IPv4 loopback; serialize its mutable image state."""

    model_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def reply(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            if self.path != "/health":
                self.reply(404, {"error": "unknown endpoint"})
                return
            with model_lock:
                status = _health(backend)
                if checkpoint_sha256 is not None:
                    status["checkpoint_sha256"] = checkpoint_sha256
                self.reply(200, status)

        def do_POST(self) -> None:
            if self.path != "/segment":
                self.reply(404, {"error": "unknown endpoint"})
                return
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                if size < 0:
                    self.reply(411, {"error": "Content-Length is required"})
                    return
                if size > max_request_bytes:
                    self.reply(413, {"error": "SAM3 request body exceeds limit"})
                    return
                request = json.loads(self.rfile.read(size))
                pixels = _decode_png(request["image_png"], rgb=True)
                with model_lock:
                    result = _result_dict(
                        backend.segment(
                            pixels,
                            text_prompt=request.get("text_prompt"),
                            point=request.get("point"),
                            min_score=request.get("min_score", 0.2),
                        )
                    )
            except (ValueError, TypeError, KeyError) as exc:
                self.reply(400, {"error": str(exc)})
                return
            except Exception as exc:
                self.reply(500, {"error": str(exc)})
                return
            self.reply(200, result)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="SAM3 checkpoint (default: SAM3_CHECKPOINT_PATH)")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    # Loading the CLI/help or a remote policy never constructs a CUDA model.
    from ...runtime.freeze import compute_file_sha256
    from .sam3_local import LocalSam3

    filename = args.checkpoint or os.environ.get("SAM3_CHECKPOINT_PATH")
    if not filename:
        parser.error("set --checkpoint or SAM3_CHECKPOINT_PATH")
    checkpoint = Path(filename).expanduser().resolve()
    before = checkpoint.stat()
    digest = compute_file_sha256(checkpoint)
    backend = LocalSam3(checkpoint=str(checkpoint))
    after = checkpoint.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in fields):
        raise RuntimeError("SAM3 checkpoint changed during model startup")
    server = make_server(backend, port=args.port, checkpoint_sha256=digest)
    print(f"SAM3 ready at http://127.0.0.1:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
