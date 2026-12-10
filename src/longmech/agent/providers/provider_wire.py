"""The provider-neutral, episode-local conversation and next-cell formats."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal, Protocol
from urllib.request import Request, urlopen


class ProviderError(RuntimeError):
    """An inference request or response was unusable."""


IMAGE_JPEG_QUALITY: int | None = 85


def _sniff_format(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    return "png"


def frame_for_wire(data: bytes) -> tuple[bytes, str]:
    """Re-encode lossless RGB frames as JPEG q85 for outbound VLM transport.

    Host perception and non-RGB masks remain lossless; invalid or non-RGB inputs
    fall back to their original bytes and format so a turn never fails on encoding.
    """
    fmt = _sniff_format(data)
    if fmt == "jpeg" or IMAGE_JPEG_QUALITY is None:
        return data, fmt
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(data)) as image:
            if image.mode != "RGB":
                return data, fmt
            for options in (
                {"quality": IMAGE_JPEG_QUALITY, "subsampling": 0},
                {"quality": IMAGE_JPEG_QUALITY, "optimize": True},
                {"quality": IMAGE_JPEG_QUALITY},
            ):
                buffer = io.BytesIO()
                try:
                    image.save(buffer, format="JPEG", **options)
                except Exception:
                    continue
                return buffer.getvalue(), "jpeg"
            return data, fmt
    except Exception:
        return data, fmt


@dataclass(frozen=True, slots=True)
class Message:
    role: Literal["user", "assistant"]
    text: str
    images: tuple[bytes, ...] = ()


class Provider(Protocol):
    def complete(self, messages: tuple[Message, ...], *, timeout_s: float) -> str: ...


@dataclass(frozen=True, slots=True)
class Decision:
    code: str | None = None
    finish: str | None = None


def parse_decision(text: str) -> Decision:
    if not isinstance(text, str) or len(text) > 24_000:
        raise ProviderError("response must be a single short cell or finish request")
    block = re.fullmatch(r"\s*```(?:python|py)\s*\n(.*?)\n```\s*", text, re.DOTALL)
    if block is not None and block[1].strip():
        return Decision(code=block[1])
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if isinstance(value, dict) and len(value) == 1:
        field, content = next(iter(value.items()))
        if isinstance(content, str) and content.strip():
            if field == "code":
                return Decision(code=content)
            if field == "finish" and len(content) <= 500:
                return Decision(finish=content)
    raise ProviderError('respond with a Python cell or {"finish": "short summary"}')


def post_json(url: str, payload: dict, headers: dict[str, str], timeout_s: float) -> dict:
    """HTTP transport shared by the API providers. Keep raw service errors host-side."""
    request = Request(
        url, json.dumps(payload, allow_nan=False).encode(),
        headers={"Content-Type": "application/json", **headers}, method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_s) as response:
            body = json.loads(response.read(16_000_001))
    except (OSError, ValueError) as exc:
        raise ProviderError(f"inference request failed ({type(exc).__name__})") from exc
    if not isinstance(body, dict):
        raise ProviderError("provider response must be an object")
    return body
