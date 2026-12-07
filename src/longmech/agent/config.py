"""One validated policy configuration shared by all launchers and providers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Literal

RUNTIMES = ("codex", "openai", "claude", "dsh")
REASONING_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "ultra", "max")
SPINE_POLICIES = ("none", "strict", "preconditioned")


@dataclass(frozen=True, slots=True)
class AgentConfig:
    model: str = "gpt-6.2-sol"
    reasoning_effort: str = "xhigh"
    runtime: str = "codex"
    max_turns: int = 100
    budget_s: float = 5400.0
    images: str = "on-demand"
    feedback: str = "pure"
    builtin_spine: bool = True
    host_guards: bool = False
    enable_servo_tools: bool = False
    enable_refinement: bool = True
    max_output_tokens: int = 8192
    stepwise: bool = False
    spine_policy: Literal["none", "strict", "preconditioned"] = "preconditioned"

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a nonempty provider model identifier")
        for name, allowed in (
            ("runtime", RUNTIMES),
            ("reasoning_effort", REASONING_EFFORTS),
            ("images", ("on-demand", "always", "none")),
            ("feedback", ("pure", "state")),
            ("spine_policy", SPINE_POLICIES),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {', '.join(allowed)}")
        for name in ("max_turns", "max_output_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.budget_s) not in (int, float) or not (
            math.isfinite(self.budget_s) and self.budget_s > 0
        ):
            raise ValueError("budget_s must be positive and finite")
        for name in (
            "builtin_spine", "enable_servo_tools", "enable_refinement", "host_guards", "stepwise",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.stepwise and self.spine_policy != "none":
            raise ValueError("stepwise control requires spine_policy=none")

    @classmethod
    def from_deployment(cls, values: Mapping[str, Any]) -> AgentConfig:
        """Read only AgentConfig keys. Official launcher overrides take precedence."""
        names = {field.name for field in fields(cls)}
        settings = values.get("agent", {})
        if not isinstance(settings, Mapping) or set(settings) - names:
            raise ValueError("unknown key in the agent configuration")
        if "openai_options" in values:
            raise ValueError("configure shared provider settings directly under agent")
        overrides = {key: values[key] for key in names if key in values}
        return cls(**(dict(settings) | overrides))
