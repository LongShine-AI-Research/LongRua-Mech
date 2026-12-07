"""Host-owned tool transport for one episode."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class EpisodeFinished(RuntimeError):
    """The action port closed or the episode exhausted its execution budget."""


class ToolError(ValueError):
    """A device could not execute a requested primitive."""


class ReleaseRefused(ToolError):
    """A pinned host guard blocked an opening command."""

    def __init__(self, evidence: dict[str, Any]) -> None:
        self.evidence = evidence
        super().__init__(f"release blocked by host guard: {evidence}")


class Backend(ABC):
    @abstractmethod
    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    def has_tool(self, name: str) -> bool: ...

    @abstractmethod
    def artifact(self, name: str, step: int = -1) -> bytes: ...

    def episode_over(self) -> bool:
        return False

    def env_steps(self) -> int | None:
        return None

    def step_limit(self) -> int | None:
        return None

    def cancel(self) -> None:
        """Stop any further motion in this episode."""
        return None
