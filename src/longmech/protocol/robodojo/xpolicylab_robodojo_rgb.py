"""Run the RGB-only policy against a single XPolicyLab action port."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any
from uuid import UUID

from ..types import ObservationEnvelope
from .native import NativeBackend, decode_image, joint_action
from .xpolicylab_bridge import ActionBridge

if TYPE_CHECKING:
    from ...agent.config import AgentConfig
    from ...runtime.engine import EpisodeResult


def make_segmenter(*, checkpoint: str | None = None, sha256: str | None = None) -> Any:
    address = os.environ.get("LONGMECH_SAM3_URL")
    if address:
        from .sam3_remote import RemoteSam3

        segmenter = RemoteSam3(address)
        if sha256 is not None:
            from ...runtime.freeze import FreezeVerificationError

            health = segmenter.health()
            actual = health.get("checkpoint_sha256")
            if (
                health.get("ready") is not True
                or not isinstance(actual, str)
                or actual.lower() != sha256.lower()
            ):
                raise FreezeVerificationError(
                    "SAM3 service must attest the loaded checkpoint SHA-256"
                )
        return segmenter
    if checkpoint or os.environ.get("SAM3_CHECKPOINT_PATH"):
        from .sam3_local import LocalSam3

        return LocalSam3(checkpoint=checkpoint)
    return None


def run_episode(
    port: ActionBridge, config: AgentConfig, segmenter: Any, *, episode_id: UUID | None = None,
) -> EpisodeResult:
    from ...runtime.engine import EpisodeEngine

    ep_label = str(episode_id) if episode_id is not None else None
    return EpisodeEngine(config).run(
        lambda: NativeBackend(
            port, segmenter, enable_refinement=config.enable_refinement, episode_id=ep_label,
        ),
        episode_id=episode_id,
    )


def run_debug(port: ActionBridge) -> None:
    """Exercise the RGB and joint ports using a deterministic hold action."""
    while not port.episode_over():
        observation = ObservationEnvelope.from_raw(port.get_obs())
        for camera in observation.vision.values():
            if "color" in camera:
                decode_image(camera["color"])
        action = {
            f"{arm}_{channel}_joint_state": observation.state[f"{arm}_{channel}_joint_state"]
            for arm in ("left", "right") for channel in ("arm", "ee")
        }
        port.step(joint_action(action))
