"""OpenAI-compatible Chat Completions transport, with explicit reasoning effort."""

from __future__ import annotations

import base64
import os
from collections.abc import Callable

from ..config import AgentConfig
from .provider_wire import Message, ProviderError, frame_for_wire, post_json


def openai_payload(config: AgentConfig, messages: tuple[Message, ...]) -> dict:
    history = []
    for message in messages:
        content = message.text
        if message.images:
            content = [{"type": "text", "text": message.text}]
            for image in message.images:
                payload, fmt = frame_for_wire(image)
                inline = base64.b64encode(payload).decode("ascii")
                content.append({"type": "image_url", "image_url": {
                    "url": f"data:image/{fmt};base64,{inline}",
                }})
        history.append({"role": message.role, "content": content})
    return {
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "max_completion_tokens": config.max_output_tokens,
        "messages": history,
    }


class OpenAIRuntime:
    def __init__(self, config: AgentConfig, *, base_url: str | None = None,
                 api_key: str | None = None, transport: Callable = post_json) -> None:
        self.config = config
        self.url = (base_url or os.environ.get("OPENAI_BASE_URL") or
                    "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        self.api_key = os.environ.get("OPENAI_API_KEY") if api_key is None else api_key
        self.transport = transport

    def complete(self, messages: tuple[Message, ...], *, timeout_s: float) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        value = self.transport(self.url, openai_payload(self.config, messages), headers, timeout_s)
        try:
            text = value["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("expected a Chat Completions response") from exc
        if not isinstance(text, str):
            raise ProviderError("provider returned no decision text")
        return text
