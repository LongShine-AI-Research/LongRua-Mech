"""Provider selection uses the same immutable configuration as the host loop."""

import os

from ..config import AgentConfig
from .claude_runtime import ClaudeRuntime
from .openai_runtime import OpenAIRuntime
from .provider_wire import Provider


def make_provider(config: AgentConfig) -> Provider:
    if config.runtime == "codex":
        raise ValueError("codex runs an episode session, not a text provider")
    if config.runtime == "claude":
        return ClaudeRuntime(config)
    if config.runtime == "dsh":
        endpoint = os.environ.get("DSH_BASE_URL")
        if not endpoint:
            raise ValueError("dsh requires DSH_BASE_URL for its Chat Completions gateway")
        return OpenAIRuntime(config, base_url=endpoint, api_key=os.environ.get("DSH_API_KEY", ""))
    return OpenAIRuntime(config)
