"""Episode-local evidence and the data contracts used by the manipulation spine."""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Calibration:
    """Robot and surface geometry supplied by the device or caller, in metres."""

    table_z: float
    reach_envelope: tuple[float, ...] = ()
    camera_intrinsic: Sequence[Sequence[float]] | None = None
    camera_extrinsic: Sequence[Sequence[float]] | None = None
    arm_x: Mapping[str, float] = field(default_factory=dict)
    home_pose: Mapping[str, Sequence[float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "table_z", float(self.table_z))
        object.__setattr__(self, "reach_envelope", tuple(map(float, self.reach_envelope)))
        object.__setattr__(self, "arm_x", dict(self.arm_x or {}))
        object.__setattr__(self, "home_pose", dict(self.home_pose or {}))

    def as_ke(self) -> tuple[list[list[float]], list[list[float]]]:
        """Camera intrinsics and extrinsics in the spine's geometry convention."""

        if self.camera_intrinsic is None or self.camera_extrinsic is None:
            raise ValueError("camera_intrinsic and camera_extrinsic are required for geometry")
        return (
            [list(map(float, row)) for row in self.camera_intrinsic],
            [list(map(float, row)) for row in self.camera_extrinsic],
        )


#: Strong Kleene truth order for three-valued evidence gates: ``false < provisional < true``.
KLEENE_ORDER: tuple[str, str, str] = ("false", "provisional", "true")


@dataclass(frozen=True, slots=True)
class Gate:
    """One evidence check. ``None`` means the evidence is unavailable.

    Conjunction follows standard strong Kleene logic (``false < provisional < true``):
    any observed violation (``False``) immediately yields ``False`` and is never masked
    by a missing channel (``None``).
    """

    passed: bool | None
    reason: str = ""
    evidence_gap: tuple[str, ...] = ()

    @property
    def status(self) -> str:
        if self.passed is False:
            return "false"
        if self.passed is None:
            return "provisional"
        return "true"

    def __bool__(self) -> bool:
        return self.passed is True

    @classmethod
    def all(cls, *gates: Gate) -> Gate:
        """Strong Kleene conjunction (``false < provisional < true``).

        Returns ``False`` if any input is ``False`` (observed violation), ``None``
        (``provisional``) only if no input is ``False`` and at least one is ``None``,
        and ``True`` when all inputs hold.  Measured reasons and missing-channel gaps
        are always preserved for diagnostics.
        """

        if any(gate.passed is False for gate in gates):
            passed: bool | None = False
        elif any(gate.passed is None for gate in gates):
            passed = None
        else:
            passed = True
        reasons = dict.fromkeys(gate.reason for gate in gates if gate.reason)
        gaps = dict.fromkeys(name for gate in gates for name in gate.evidence_gap)
        return cls(passed, ", ".join(reasons), tuple(gaps))


def _finite(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass(slots=True)
class Sighting:
    """A mask report and its geometry. Quality scores describe perception confidence."""

    found: bool
    center_xyz: tuple[float, float, float] | None = None
    long_axis_deg: float | None = None
    width_m: float | None = None
    length_m: float | None = None
    top_z: float | None = None
    quality: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.found = bool(self.found)
        if self.center_xyz is not None:
            self.center_xyz = tuple(map(float, self.center_xyz))
        self.quality = dict(self.quality or {})

    @property
    def views(self) -> int:
        try:
            return int(self.quality.get("views") or 0)
        except (TypeError, ValueError, OverflowError):
            return 0

    @property
    def views_reported(self) -> bool:
        return self.quality.get("views") is not None

    @property
    def score(self) -> float | None:
        score = self.quality.get("score")
        return float(score) if _finite(score) else None

    @property
    def located(self) -> bool:
        return self.complete(("center_xyz", "top_z", "long_axis_deg"))

    @property
    def uncertain(self) -> bool:
        return bool(self.quality.get("note") or self.quality.get("uncertain"))

    @property
    def queries_agree(self) -> tuple[str, ...]:
        queries = self.quality.get("same_centroid_queries")
        if not queries:
            return ()
        if isinstance(queries, str):
            return (queries,)
        try:
            return tuple(queries)
        except TypeError:
            return ("(unnamed)",)

    @property
    def collides(self) -> bool:
        return bool(self.queries_agree)

    @property
    def ambiguous(self) -> bool:
        return self.uncertain or self.collides or self.quality.get("agree") is False

    @property
    def evidence_strong(self) -> bool:
        return self.located and self.views >= 2 and not self.uncertain

    def complete(self, need: Sequence[str] = ("center_xyz",)) -> bool:
        """Are all requested geometry fields present and finite?"""

        if not self.found:
            return False
        for name in need:
            value = getattr(self, name, None)
            if name == "center_xyz":
                if value is None or len(value) != 3 or not all(map(_finite, value)):
                    return False
            elif not _finite(value):
                return False
        return True

    def accept(
        self,
        *,
        need_across: Sequence[str] = (),
        min_views: int = 0,
        allow_ambiguous: bool = False,
    ) -> tuple[bool, str]:
        """Accept evidence for one target. Coincident descriptions support a single target."""

        if not self.found:
            return False, "found=False: no usable mask; re-observe"
        if not self.located:
            return False, "found=True but no usable geometry (centroid, top_z, or long_axis_deg)"
        missing = [name for name in need_across if not self.complete((name,))]
        if missing:
            return False, "missing required field(s): " + ", ".join(missing)
        if self.uncertain:
            return False, f"host reports the measurement is unreliable: {self.quality.get('note')}"
        if min_views and self.views_reported and self.views < min_views:
            return False, f"detection has {self.views} view(s), need {min_views}: re-observe"
        if self.quality.get("agree") is False and not allow_ambiguous:
            return False, "several prompts disagreed about where the object is"
        return True, ""


Detection = Sighting


@dataclass(slots=True)
class Verdict:
    """Independent answers about motion, grasp, placement, and episode termination."""

    reached: bool = False
    held: bool = False
    placed: bool = False
    truncated: bool = False
    reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.truncated or not (self.reached or self.held or self.placed)


@dataclass(slots=True)
class Outcome:
    """What a recovery decision achieved."""

    recovered: bool
    action: str
    detail: str = ""
    budget_left: int | None = None


@dataclass(slots=True)
class MoveResult:
    """A normalized view of the device's motion result."""

    reached: bool = False
    final_xyz: Sequence[float] | None = None
    dist_to_target_m: float = 0.0
    steps_used: int = 0
    blocked: bool = False
    truncated: bool = False
    ik_error: Any = None
    note: str | None = None
    path: Any = None
    orientation_error_deg: float = 0.0
    target_xyz: Sequence[float] | None = None
    raw: Any = None
    start_xyz: Sequence[float] | None = None


@dataclass(slots=True)
class Rollout:
    """One recorded stage inside the current episode."""

    stage: str
    action: str
    verdict: Verdict | None = None
    note: str = ""
    step: int | None = None


class EpisodeMemory:
    """Working memory created empty for each episode."""

    __slots__ = ("_facts", "_rollouts")

    def __init__(self) -> None:
        self._rollouts: list[Rollout] = []
        self._facts: dict[str, Any] = {}

    def record(
        self,
        stage: str,
        action: str,
        verdict: Verdict | None = None,
        note: str = "",
        step: int | None = None,
    ) -> Rollout:
        entry = Rollout(stage, action, verdict, note, step)
        self._rollouts.append(entry)
        return entry

    def remember(self, key: str, value: Any) -> None:
        self._facts[key] = value

    def recall(self, key: str, default: Any = None) -> Any:
        return self._facts.get(key, default)

    @property
    def rollouts(self) -> tuple[Rollout, ...]:
        return tuple(self._rollouts)

    def failures(self) -> tuple[Rollout, ...]:
        return tuple(r for r in self._rollouts if r.verdict is not None and r.verdict.failed)

    def __len__(self) -> int:
        return len(self._rollouts)


@dataclass(slots=True)
class Budget:
    """Local action accounting with an explicitly unknown or reported limit."""

    limit: int | None = None
    used: int = 0

    def __post_init__(self) -> None:
        if self.limit is not None:
            self.limit = _action_count(self.limit)
        self.used = _action_count(self.used)

    @property
    def remaining(self) -> int | None:
        return None if self.limit is None else max(0, self.limit - self.used)

    def can_spend(self, steps: int) -> bool | None:
        steps = _action_count(steps)
        remaining = self.remaining
        return None if remaining is None else remaining >= steps

    def spend(self, steps: int) -> int:
        self.used += _action_count(steps)
        return self.used


def _action_count(value: int) -> int:
    count = operator.index(value)
    if isinstance(value, bool) or count < 0:
        raise ValueError("action counts must be non-negative integers")
    return count
