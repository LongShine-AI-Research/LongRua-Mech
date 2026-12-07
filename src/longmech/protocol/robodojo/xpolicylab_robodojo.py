"""Evaluator-side projection from the official RoboDojo XPolicyLab interface."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..types import ObservationEnvelope, sanitize_receipt


def policy_observation(
    raw: Mapping[str, Any], receipt: Mapping[str, Any], *, debug: bool = False,
) -> dict[str, Any]:
    """Rebuild the wire observation using official fields and host action receipts."""
    candidate = dict(raw)
    if debug and not isinstance(candidate.get("extra_info"), Mapping):
        candidate["extra_info"] = {"detailed_instruction": candidate.get("instruction")}
    candidate["additional_info"] = {"longmech": sanitize_receipt(receipt)}
    observation = ObservationEnvelope.from_raw(candidate)
    if not observation.spec.detailed_instruction.strip():
        raise ValueError("the official Detail Description is missing")
    return observation.to_wire()


def action_receipt(env: Any, *, step: int, pictures_behind: int) -> dict[str, int]:
    raw = {"step": step, "pictures_behind": pictures_behind}
    for name in ("step_lim", "episode_step_limit"):
        limit = getattr(env, name, None)
        if "step_limit" in (limits := sanitize_receipt({"step_limit": limit})):
            raw.update(limits)
            break
    return sanitize_receipt(raw)
