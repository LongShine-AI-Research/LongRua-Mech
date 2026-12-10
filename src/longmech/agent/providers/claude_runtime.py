"""Claude Messages API transport over the shared conversation format."""

from __future__ import annotations

import base64
import os
from collections.abc import Callable

from ..config import AgentConfig
from .provider_wire import Message, ProviderError, frame_for_wire, post_json


def claude_payload(config: AgentConfig, messages: tuple[Message, ...]) -> dict:
    history = []
    for message in messages:
        content = [{"type": "text", "text": message.text}]
        for image in message.images:
            payload, fmt = frame_for_wire(image)
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": f"image/{fmt}",
                "data": base64.b64encode(payload).decode("ascii"),
            }})
        history.append({"role": message.role, "content": content})
    return {
        "model": config.model,
        "max_tokens": config.max_output_tokens,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": config.reasoning_effort},
        "messages": history,
    }


class ClaudeRuntime:
    def __init__(self, config: AgentConfig, *, transport: Callable = post_json) -> None:
        self.config = config
        self.transport = transport
        self.url = (os.environ.get("ANTHROPIC_BASE_URL") or
                    "https://api.anthropic.com").rstrip("/") + "/v1/messages"
        self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")

    def complete(self, messages: tuple[Message, ...], *, timeout_s: float) -> str:
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        value = self.transport(self.url, claude_payload(self.config, messages), headers, timeout_s)
        try:
            text = "".join(part["text"] for part in value["content"] if part["type"] == "text")
        except (KeyError, TypeError) as exc:
            raise ProviderError("expected a Claude Messages response") from exc
        if not text:
            raise ProviderError("provider returned no decision text")
        return text
