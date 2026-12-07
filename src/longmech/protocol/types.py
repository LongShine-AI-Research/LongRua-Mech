"""Policy-facing data and the official robot execution interface."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Protocol, runtime_checkable

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
STATE_FIELDS = {
    f"{side}_{field}": sizes
    for side in ("left", "right")
    for field, sizes in (
        ("arm_joint_state", (6,)),
        ("ee_joint_state", (1, 2)),
        ("ee_pose", (7,)),
        ("tcp_pose", (7,)),
        ("delta_ee_pose", (7,)),
    )
}
CAMERA_MATRICES = {
    "intrinsic_matrix": (3, (3,)),
    "extrinsic_matrix": (4, (4,)),
    "extrinsics_matrix": (4, (4,)),
}
RECEIPT_FIELDS = ("step", "step_limit", "pictures_behind")


def _mapping(value: Any) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _list(value: Any) -> list | tuple:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value if isinstance(value, (list, tuple)) else ()


def _vector(value: Any, sizes: tuple[int, ...]) -> list[float] | None:
    values = _list(value)
    if len(values) in sizes and all(
        isinstance(item, Real) and not isinstance(item, bool) and math.isfinite(item)
        for item in values
    ):
        return [float(item) for item in values]
    return None


def _rgb(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        data = bytes(value)
        if data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
            return data
        return None
    # NumPy is a device dependency and is only needed when camera frames arrive as arrays.
    import numpy as np

    if isinstance(value, np.ndarray) and value.dtype == np.uint8:
        if value.ndim == 1 and _rgb(value.tobytes()) is not None:
            return value.copy()
        if value.ndim == 3 and value.shape[2] == 3 and all(value.shape):
            return value.copy()
    return None


def sanitize_receipt(raw: Any) -> dict[str, int]:
    receipt = {}
    for key in RECEIPT_FIELDS:
        value = _mapping(raw).get(key)
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
            continue
        if key != "pictures_behind" or value in (0, 1):
            receipt[key] = int(value)
    return receipt


@dataclass(frozen=True, slots=True)
class EpisodeSpec:
    """The task description supplied by the official interface for this episode."""

    detailed_instruction: str


@dataclass(frozen=True, slots=True)
class ObservationEnvelope:
    """Canonical projection of a raw observation. Construct at each trust boundary."""

    spec: EpisodeSpec
    state: dict[str, list[float]]
    vision: dict[str, dict[str, Any]]
    receipt: dict[str, int]

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> ObservationEnvelope:
        instruction = _mapping(raw.get("extra_info")).get("detailed_instruction")
        state = _mapping(raw.get("state"))
        proprioception = {
            key: values
            for key, sizes in STATE_FIELDS.items()
            if (values := _vector(state.get(key), sizes)) is not None
        }
        vision = {}
        for name in CAMERAS:
            source = _mapping(_mapping(raw.get("vision")).get(name))
            camera = {}
            if (color := _rgb(source.get("color"))) is not None:
                camera["color"] = color
            shape = _list(source.get("shape"))
            if (
                len(shape) in (2, 3)
                and all(
                    isinstance(dim, Integral) and not isinstance(dim, bool) and dim > 0
                    for dim in shape
                )
                and (len(shape) == 2 or shape[2] == 3)
            ):
                camera["shape"] = tuple(int(dim) for dim in shape)
            for key, (rows, cols) in CAMERA_MATRICES.items():
                matrix = _list(source.get(key))
                if len(matrix) == rows:
                    vectors = [_vector(row, cols) for row in matrix]
                    if all(row is not None for row in vectors):
                        camera[key] = vectors
            if camera:
                vision[name] = camera
        receipt = sanitize_receipt(_mapping(raw.get("additional_info")).get("longmech"))
        return cls(
            EpisodeSpec(instruction if isinstance(instruction, str) else ""),
            proprioception,
            vision,
            receipt,
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "extra_info": {"detailed_instruction": self.spec.detailed_instruction},
            "state": self.state,
            "vision": self.vision,
            "additional_info": {"longmech": self.receipt},
        }


@runtime_checkable
class Device(Protocol):
    """Official observation/action port. The fourth step item contains action receipts."""

    def get_obs(self) -> Mapping[str, Any]: ...

    def step(self, action: dict[str, Any]) -> tuple[Mapping[str, Any], float, bool, dict]: ...
