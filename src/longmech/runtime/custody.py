"""Host-owned motion, sighting freshness, and step accounting for one episode."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


class HostCustodyLedger:
    """Record physical evidence and budget usage without changing the action policy."""

    def __init__(self) -> None:
        self._step_version = 0
        self._sightings: list[dict[str, Any]] = []
        self._fresh: list[dict[str, Any]] = []
        self._misses: dict[str, int] = {}
        self._missed_grasps: list[dict[str, Any]] = []
        self._unverified_carries: list[dict[str, Any]] = []
        self._phases: list[dict[str, Any]] = []
        self._release_checks: list[dict[str, Any]] = []
        self._env_steps: int | None = None
        self._step_limit: int | None = None

    def update_budget(self, env_steps: int | None, step_limit: int | None) -> None:
        if env_steps is not None:
            self._env_steps = max(self._env_steps or 0, env_steps)
        if step_limit is not None:
            self._step_limit = step_limit

    def _remaining(self) -> int | None:
        if self._step_limit is None or self._env_steps is None:
            return None
        return max(0, self._step_limit - self._env_steps)

    def sighting(self, tool: str, *, found: bool) -> None:
        record = {
            "id": len(self._sightings) + 1,
            "tool": tool,
            "step_version": self._step_version,
            "found": found,
            "stale": False,
            "stale_at_version": None,
        }
        self._sightings.append(record)
        self._fresh.append(record)

    def begin_phase(self, name: str, arm: str, *, reserve_steps: int) -> dict[str, Any]:
        remaining = self._remaining()
        return {
            "phase": name,
            "arm": arm,
            "reserve_steps": reserve_steps,
            "remaining_before": remaining,
            "below_reserve": None if remaining is None else remaining < reserve_steps,
        }

    def end_phase(
        self, phase: dict[str, Any], *, steps_used: int, contact: bool,
        holding: bool | None = None,
    ) -> None:
        if steps_used > 0 or contact:
            self._step_version += max(1, steps_used)
            for record in self._fresh:
                record.update(stale=True, stale_at_version=self._step_version)
            self._fresh.clear()
        name, arm = phase["phase"], phase["arm"]
        if name == "carry" and arm in self._misses:
            self._unverified_carries.append({
                "arm": arm, "step_version": self._step_version, "steps_used": steps_used,
                "missed_grasp_version": self._misses[arm],
            })
        if name == "grasp" and holding is False:
            self._misses[arm] = self._step_version
            self._missed_grasps.append({"arm": arm, "step_version": self._step_version})
        elif name == "grasp" and holding is True:
            self._misses.pop(arm, None)
        remaining = self._remaining()
        below_reserve = None if remaining is None else remaining < phase["reserve_steps"]
        self._phases.append({
            **phase, "remaining_after": remaining, "steps_used": steps_used,
            "below_reserve_after": below_reserve,
            "contact": contact, "step_version": self._step_version,
            "holding": holding if isinstance(holding, bool) else None,
        })

    def release_check(self, event: dict[str, Any]) -> None:
        self._release_checks.append(dict(event))

    def custody_summary(self) -> dict[str, Any]:
        """Return a JSON-compatible copy of the host audit trail."""
        return deepcopy({
            "step_version": self._step_version,
            "sightings": self._sightings,
            "missed_grasps": self._missed_grasps,
            "unverified_carry_attempts": self._unverified_carries,
            "release_checks": self._release_checks,
            "step_budget": {
                "env_steps": self._env_steps,
                "limit": self._step_limit,
                "remaining": self._remaining(),
                "phases": self._phases,
            },
        })
