"""A single-episode action port between the XPolicyLab RPC loop and the host."""

from __future__ import annotations

from collections.abc import Mapping
from threading import Condition
from typing import Any

from ..backend import EpisodeFinished
from ..types import ObservationEnvelope
from .native import joint_action


class ActionBridge:
    """Only one action can be outstanding. Closing the port carries no payload."""

    def __init__(self) -> None:
        self._ready = Condition()
        self._observation: ObservationEnvelope | None = None
        self._pending: dict[str, list[float]] | None = None
        self._delivered = False
        self._dispatched_steps = 0
        self._closed = False

    def update_obs(self, raw: Mapping[str, Any]) -> None:
        observation = ObservationEnvelope.from_raw(raw)
        with self._ready:
            if self._closed:
                raise EpisodeFinished("the action port is closed")
            if self._observation is not None and not self._delivered:
                raise ValueError("expected an action before the next observation")
            self._observation = observation
            self._dispatched_steps = max(self._dispatched_steps, observation.receipt.get("step", 0))
            self._pending = None
            self._delivered = False
            self._ready.notify_all()

    def get_obs(self) -> dict[str, Any]:
        with self._ready:
            if self._closed:
                raise EpisodeFinished("the action port is closed")
            if self._observation is None:
                raise RuntimeError("waiting for the initial observation")
            return self._observation.to_wire()

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        action = joint_action(action)
        with self._ready:
            if self._closed:
                raise EpisodeFinished("the action port is closed")
            if self._pending is not None or self._observation is None:
                raise RuntimeError("the action port requires one outstanding step at a time")
            self._pending = action
            self._ready.notify_all()
            self._ready.wait_for(lambda: self._pending is None or self._closed)
            return self.get_obs(), 0.0, False, {}

    def get_action(self, timeout_s: float = 1.0) -> list[dict[str, list[float]]] | None:
        """A timed poll returns None while working, [] when closed, or one joint action."""
        with self._ready:
            self._ready.wait_for(
                lambda: self._closed or (self._pending is not None and not self._delivered),
                timeout=timeout_s,
            )
            if self._closed:
                return []
            if self._pending is None or self._delivered:
                return None
            self._delivered = True
            self._dispatched_steps += 1
            return [self._pending]

    def dispatched_steps(self) -> int:
        """Host accounting includes the last handoff even if no observation follows it."""
        with self._ready:
            return self._dispatched_steps

    def episode_over(self) -> bool:
        with self._ready:
            return self._closed

    def close(self) -> None:
        with self._ready:
            self._closed = True
            self._observation = None
            self._pending = None
            self._ready.notify_all()

    def cancel_wait(self) -> None:
        """Wake a step blocked on its next observation when the host cancels."""
        self.close()
