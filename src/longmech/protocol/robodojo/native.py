"""Episode-local RGB toolkit over an official joint-action Device."""

from __future__ import annotations

import io
import math
import re
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from functools import partial
from threading import Event, Lock
from typing import Any

import numpy as np

from ..backend import Backend, EpisodeFinished, ReleaseRefused, ToolError
from ..types import CAMERAS, STATE_FIELDS, Device, ObservationEnvelope
from . import tools
from .refine import MultiViewLocalRefiner
from .servo import serve

STATEFUL = frozenset({"move_pose", "grip", "home", "look_from", "serve"})
_NON_SENSOR_EXCEPTIONS = (
    AttributeError, NameError, SyntaxError, ImportError, TypeError, EpisodeFinished,
)
#: Maximum span across open ARX-X5 jaws (GRIP_ZERO_M + GRIP_SPAN_M * 1.0 = 0.1114 m plus pad bevel).
_MAX_JAW_SPAN_M = 0.12
#: Half-span bound of a grasped part held inside the ARX-X5 jaw envelope.
_MAX_HELD_HALF_SPAN_M = 0.5 * _MAX_JAW_SPAN_M
#: Cross-sectional half-span bound for slender support bars (one 2.5 cm line step).
_MAX_BAR_HALF_SPAN_M = 0.025
#: Maximum object height straddled by top-down grasps (matches ``spine.top_graspable``).
_MAX_TOP_GRASP_HEIGHT_M = 0.25
#: Planar neighbourhood matching a recent multi-view sighting to the active grasp/release XY.
_SIGHTING_MATCH_RADIUS_M = 0.045
ActionGuard = Callable[[ObservationEnvelope, dict[str, Any]], None]


def decode_image(color: Any) -> np.ndarray:
    """Resolve raw RGB, encoded bytes, or an encoded uint8 buffer to RGB pixels."""
    if isinstance(color, np.ndarray) and color.ndim == 3:
        return color
    from PIL import Image

    if isinstance(color, np.ndarray):
        color = color.tobytes()
    with Image.open(io.BytesIO(color)) as image:
        return np.asarray(image.convert("RGB"))


def _png(color: np.ndarray) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(color).save(buffer, format="PNG")
    return buffer.getvalue()


def joint_action(raw: Mapping[str, Any]) -> dict[str, list[float]]:
    """Validate a complete dual-arm joint action before using the official interface."""
    fields = {key: sizes[0] for key, sizes in STATE_FIELDS.items() if "joint_state" in key}
    action = {}
    if set(raw) != set(fields):
        raise ToolError("expected joint position targets for both arms and grippers")
    for key, size in fields.items():
        values = raw[key]
        if (
            not isinstance(values, (tuple, list))
            or len(values) != size
            or not all(
                not isinstance(value, bool)
                and isinstance(value, (float, int))
                and math.isfinite(value)
                for value in values
            )
        ):
            raise ToolError(f"invalid target vector for {key}")
        if size == 1 and not 0 <= values[0] <= 1:
            raise ToolError("gripper targets must be in [0, 1]")
        action[key] = [float(value) for value in values]
    return action


class _DeviceView:
    """Expose only sanitized RGB observations and permitted action receipts to the tools."""

    def __init__(self, device: Device, cancelled: Event) -> None:
        self.device = device
        self.cancelled = cancelled
        self.guard: ActionGuard | None = None
        self.placement_guard: Any = None
        self.guard_evidence: Callable[..., dict[str, Any]] | None = None
        self.release_audit: Callable[[dict[str, Any]], None] | None = None
        self.last_release: dict[str, dict[str, Any]] = {}
        self._opening_targets: dict[str, float] = {}
        self._empty_grip: set[str] = set()
        self._empty_narrowing: set[str] = set()
        self._closing_grip: set[str] = set()
        self._opening_holds: dict[str, list[float]] = {}
        self.ended = False
        self.count = 0
        self.previous: ObservationEnvelope | None = None
        self._replace(device.get_obs())

    def _replace(self, raw: Mapping[str, Any]) -> None:
        current = ObservationEnvelope.from_raw(raw)
        obs = current.to_wire()
        presented = self.previous if current.receipt.get("pictures_behind") else current
        if presented is None:
            presented = current
        obs["image_state"] = presented.state
        obs["vision"] = {}
        for name, original in current.vision.items():
            camera = obs["vision"][name] = dict(original)
            previous_camera = presented.vision.get(name, {})
            for key in ("extrinsic_matrix", "extrinsics_matrix"):
                if key in camera and key in previous_camera:
                    camera[key] = previous_camera[key]
            if "color" in camera:
                camera["color"] = decode_image(camera["color"])
        self.previous = current
        self.obs = obs

    def get_obs(self) -> dict[str, Any]:
        return self.obs

    def get_status(self) -> dict[str, int]:
        receipt = self.obs["additional_info"]["longmech"]
        return {"step": self.count, **receipt}

    def episode_over(self) -> bool:
        over = getattr(self.device, "episode_over", None)
        return (
            self.ended
            or self.cancelled.is_set()
            or bool(callable(over) and over())
        )

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict]:
        if self.episode_over():
            raise EpisodeFinished("the official action port is closed")
        action = joint_action(action)
        if self.guard is not None:
            self.guard(ObservationEnvelope.from_raw(self.obs), joint_action(action))
        checks: list[dict[str, Any]] = []
        decisions: dict[str, dict[str, Any]] = {}
        applied = False
        next_state: Mapping[str, Any] | None = None
        dispatched_steps = getattr(self.device, "dispatched_steps", None)
        dispatched_before = dispatched_steps() if callable(dispatched_steps) else None
        try:
            if self.placement_guard is not None:
                self._check_opening(action, checks, decisions)
            if self.episode_over():
                raise EpisodeFinished("the official action port is closed")
            raw, _, ended, _ = self.device.step(action)
            if isinstance(raw, Mapping) and isinstance(raw.get("state"), Mapping):
                next_state = raw["state"]
            applied = True
        finally:
            if dispatched_before is not None and dispatched_steps() > dispatched_before:
                # On the final action the evaluator can close the port before
                # it returns the next observation. Count dispatch at the port.
                applied = True
            if applied:
                self._record_openings(action, decisions, next_state=next_state)
            if self.release_audit is not None:
                for check in checks:
                    self.release_audit({**check, "applied": applied})
        self.count += 1
        self.ended = bool(ended)
        self._replace(raw)
        return self.obs, 0.0, self.episode_over(), {"status": self.get_status()}

    def _record_openings(
        self, action: dict, decisions: dict, *, next_state: Mapping[str, Any] | None = None,
    ) -> None:
        for arm in tools.ARMS:
            target = action[f"{arm}_ee_joint_state"][0]
            measured = tools._opening(self.obs["state"], arm)
            previous = self._opening_targets.get(arm, measured)
            new_measured = (
                tools._opening(next_state, arm) if next_state is not None else measured
            )
            if target < previous:
                was_empty = arm in self._empty_grip
                moving_towards = (measured - new_measured) >= tools.GRIP_STILL
                if was_empty and target > 0.0 and new_measured <= target + tools.GRIP_STILL:
                    # Empty pre-narrowing reached its target cleanly: keep empty state.
                    self._empty_narrowing.discard(arm)
                    self._closing_grip.discard(arm)
                elif was_empty and target > 0.0 and moving_towards:
                    # Multi-step 25 Hz pre-narrowing in flight: remain empty until stall or settle.
                    self._empty_narrowing.add(arm)
                    self._closing_grip.discard(arm)
                else:
                    self._empty_narrowing.discard(arm)
                    self._empty_grip.discard(arm)
                    self._closing_grip.add(arm)
                    self.last_release.pop(arm, None)
                    self._opening_holds.pop(arm, None)
            elif target == previous and arm in self._empty_narrowing:
                moving_towards = (measured - new_measured) >= tools.GRIP_STILL
                if new_measured <= target + tools.GRIP_STILL:
                    self._empty_narrowing.discard(arm)
                    self._closing_grip.discard(arm)
                elif not moving_towards:
                    # Stopped above partial target on a wide object: switch to holding.
                    self._empty_narrowing.discard(arm)
                    self._empty_grip.discard(arm)
                    self._closing_grip.add(arm)
                    self.last_release.pop(arm, None)
                    self._opening_holds.pop(arm, None)
            elif target > previous and (
                target >= 1.0 - tools.GRIP_STILL or arm in self._empty_grip
            ):
                self._empty_narrowing.discard(arm)
                self._closing_grip.discard(arm)
            if arm in decisions:
                self.last_release[arm] = decisions[arm]
                self._opening_holds[arm] = action[f"{arm}_arm_joint_state"]
            self._opening_targets[arm] = target

    def _check_opening(self, action: dict, checks: list[dict], decisions: dict) -> None:
        state = self.obs["state"]
        for arm in tools.ARMS:
            measured = tools._opening(state, arm)
            previous = self._opening_targets.get(arm, measured)
            target = action[f"{arm}_ee_joint_state"][0]
            open_end = 1.0 - tools.GRIP_STILL
            if (measured < tools.HOLD_MIN_OPENING
                    or (previous >= open_end and measured >= open_end)):
                self._empty_grip.add(arm)
            if arm in self._empty_grip:
                continue
            increasing = target > previous
            continuing = target == previous and target - measured > 0.003
            if not (increasing or continuing):
                continue
            # While opening, keep the exact arm setpoint that was checked. The
            # measured joints can drift slightly during the gripper action.
            commanded = action[f"{arm}_arm_joint_state"]
            joints = tools._joints(state, arm)
            approved = self._opening_holds.get(arm)
            enforce = self.placement_guard.enforce
            if not increasing and approved is not None and commanded == approved:
                continue
            stationary = np.allclose(commanded, joints, rtol=0, atol=1e-8)
            decision = self.placement_guard.check_release(
                "pre_release", arm, tools._tcp(arm, joints),
            )
            status = decision["status"] if stationary else "refused"
            checks.append({
                "stage": "opening", "arm": arm, "step": self.count, "status": status,
                "geometry": decision.get("_support_geometry"),
                "observed": not decision["evidence_gap"],
                "evidence_gap": decision["evidence_gap"],
                "vetoed": enforce and status != "pass",
            })
            if enforce and not stationary:
                raise ToolError("guarded opening requires a stationary arm")
            if enforce and status != "pass":
                raise ReleaseRefused(self.guard_evidence([decision], released=False))
            decisions[arm] = decision


class _Primitives:
    def __init__(
        self,
        env: _DeviceView,
        segmenter: Any,
        threshold: float,
        *,
        enable_refinement: bool = True,
        episode_id: str | None = None,
    ) -> None:
        self.env = env
        self.sam3_client = segmenter
        self.colour_only = True
        self._small_feature_mm = threshold
        self._measured_heights: dict[str, tuple[float, str, float | None]] = {}
        self._pose_ledger: dict[str, dict[str, Any]] = {}
        self.enable_refinement = bool(enable_refinement)
        self.episode_id = episode_id
        self._default_refiner = MultiViewLocalRefiner(env.get_obs)
        self._custom_refiner: Any = None

    @property
    def refine_target(self) -> Any:
        if self._custom_refiner is not None:
            return self._custom_refiner
        return self._default_refiner if self.enable_refinement else None

    @refine_target.setter
    def refine_target(self, callback: Any) -> None:
        self._custom_refiner = callback

    def _check_cancelled(self) -> None:
        if self.env.cancelled.is_set():
            raise EpisodeFinished("the host stopped motion")


def segment(
    primitives: _Primitives, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
) -> dict[str, Any]:
    """Segment one image and return scored mask geometry."""
    color = primitives.env.get_obs()["vision"].get(camera, {}).get("color")
    if color is None or primitives.sam3_client is None:
        return {"error": "RGB or segmentation service unavailable"}
    result = primitives.sam3_client.segment(color, text_prompt=text_prompt, min_score=min_score)
    payload = {"camera": camera, "text_prompt": text_prompt, "found": False}
    if not result.found:
        return payload
    mask = np.asarray(result.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    count = int(rows.size)
    if not count:
        return payload
    return {
        **payload,
        "found": True,
        "score": result.score,
        "box_px": result.box,
        "mask_shape": list(mask.shape),
        "mask_moments": [count, int(rows.sum()), int(cols.sum())],
        "centroid_rc": [int(rows.sum()) // count, int(cols.sum()) // count],
    }


class NativeBackend(Backend):
    """RoboDojo backend with fresh RAM-only state, images, and perception caches."""

    def __init__(
        self,
        device: Device,
        segmenter: Any = None,
        *,
        small_feature_mm: float = 10.0,
        enable_refinement: bool = True,
        episode_id: str | None = None,
    ):
        if not math.isfinite(small_feature_mm) or not 0 <= small_feature_mm <= 100:
            raise ValueError("small_feature_mm must be in [0, 100]")
        self._cancelled = Event()
        self._claim_lock = Lock()
        self._claimed = False
        self.episode_id = episode_id
        self._env = _DeviceView(device, self._cancelled)
        self._release_references: dict[str, tuple[str, str, str | None, str]] = {}
        self._release_consumed: set[str] = set()
        self._preflight_support: dict[str, tuple[tuple[float, float], dict[str, Any]]] = {}
        self._recent_sightings: list[tuple[tuple[float, float], float, float]] = []
        self._elevated_sightings: list[tuple[tuple[float, float], float]] = []
        self._support_witnesses: dict[str, dict[str, Any]] = {}
        self._witness_history: list[dict[str, Any]] = []
        self._last_insert: dict[str, dict[str, Any]] = {}
        self._last_contact: dict[str, dict[str, Any]] = {}
        self._released_evidence: dict[str, dict[str, Any]] = {}
        self._grasp_clearance: dict[str, float] = {}
        self._refinement_events: list[dict[str, Any]] = []
        primitive = self._primitives = _Primitives(
            self._env,
            segmenter,
            small_feature_mm,
            enable_refinement=enable_refinement,
            episode_id=episode_id,
        )
        start = {arm: tools._joints(self._env.get_obs()["state"], arm) for arm in tools.ARMS}
        self._start_joints = start
        self._tools = {
            "preview_move": self._run_preview_move,
            "move_pose": self._run_move_pose,
            "grip": self._run_grip,
            "home": self._run_home,
            "look_from": self._run_look_from,
            "serve": self._run_serve,
            "locate": self._run_locate,
            "measure": self._run_measure,
            "verify": partial(tools.verify, primitive),
            "prepare_release": self._prepare_release,
            "segment": partial(segment, primitive),
            "back_project": partial(tools.back_project, primitive),
        }
        self._records: list[tuple[dict[str, Any], dict[str, np.ndarray]]] = []
        self._record()

    def observation(self) -> ObservationEnvelope:
        return ObservationEnvelope.from_raw(self._env.get_obs())

    def claim_episode(self) -> None:
        """Reject any attempt to run another REPL against this episode's state."""
        with self._claim_lock:
            if self._claimed or self._cancelled.is_set() or self._env.count:
                raise RuntimeError("an episode requires a fresh backend")
            self._claimed = True

    def pin_placement_guard(
        self, guard: Any, evidence: Callable[..., dict[str, Any]],
        audit: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if self._env.placement_guard is not None:
            raise RuntimeError("the placement guard is already pinned")
        self._env.placement_guard = guard
        self._env.guard_evidence = evidence
        self._env.release_audit = audit

    def pin_action_guard(self, guard: ActionGuard) -> None:
        if self._env.guard is not None:
            raise RuntimeError("the action guard is already pinned")
        self._env.guard = guard

    def last_release_decision(self, arm: str) -> dict[str, Any] | None:
        """Return the decision for the most recent opening in this gripper cycle."""
        return self._env.last_release.get(arm)

    def _clear_contact_state(self, arm: str) -> None:
        if arm == "both":
            self._last_insert.clear()
            self._last_contact.clear()
        else:
            self._last_insert.pop(arm, None)
            self._last_contact.pop(arm, None)

    @staticmethod
    def _is_tabletop_prompt(cleaned: str) -> bool:
        table_aliases = (
            "tabletop surface", "table surface", "work surface",
            "wooden surface", "wood surface",
            "tabletop", "worktable", "workspace", "table", "desk", "surface",
        )
        surface_modifiers = frozenset({
            "the", "a", "an", "bare", "empty", "open", "flat", "main", "top", "plain",
            "work", "working", "wood", "wooden", "laminate", "metal", "plastic", "smooth",
            "brown", "white", "black", "gray", "grey", "beige", "tan", "light", "dark",
            "left", "right", "center", "centre", "middle", "front", "back", "near", "far",
        })
        normalized = " ".join(cleaned.split())
        for noun in table_aliases:
            if normalized == noun:
                return True
            if normalized.endswith(f" {noun}"):
                prefix = normalized[: -(len(noun) + 1)]
                tokens = re.findall(r"[a-z]+", prefix)
                return bool(tokens) and set(tokens) <= surface_modifiers
        return False

    def _cache_support_witness(self, label: str, payload: Mapping[str, Any] | None) -> None:
        from ...runtime.guards import footprint_of

        if not isinstance(label, str) or not label.strip() or not isinstance(payload, Mapping):
            return
        if (
            not payload.get("found")
            or payload.get("geometry_error")
            or payload.get("height_guess")
            or (payload.get("views") or 0) < 2
            or (payload.get("robot_px_fraction") or 0.0) >= 0.05
            or footprint_of(payload) is None
        ):
            return
        entry: dict[str, Any] = {
            "found": True,
            "center_xyz": [float(v) for v in payload["center_xyz"][:3]],
            "length_m": float(payload["length_m"]),
            "width_m": float(payload["width_m"]),
            "long_axis_deg": float(payload.get("long_axis_deg", 0.0)),
            "top_z": float(payload["top_z"]),
            "views": int(payload.get("views") or 2),
            "camera": str(payload.get("camera") or "cam_head"),
        }
        if payload.get("bottom_z") is not None:
            entry["bottom_z"] = float(payload["bottom_z"])
        self._support_witnesses[label.strip().casefold()] = entry
        self._witness_history.append(entry)
        if len(self._witness_history) > 32:
            self._witness_history = self._witness_history[-32:]

    def _measure_flat_tabletop_pad(self, label: str) -> dict[str, Any] | None:
        from ...runtime.guards import footprint_of

        obs = self._env.get_obs()
        if bool(obs["additional_info"]["longmech"].get("pictures_behind")):
            return None
        vision = obs.get("vision")
        sam3 = self._primitives.sam3_client
        if not isinstance(vision, Mapping) or not vision or sam3 is None:
            return None
        shown = tools._shown(obs)
        z_table = float(tools.kin.TABLE_Z)
        valid_cams = 0
        best_cand: tuple[float, float, dict[str, Any]] | None = None
        for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            if cam not in vision:
                continue
            view = tools._view(cam, shown)
            img = vision[cam].get("color")
            if view is None or img is None:
                continue
            try:
                seg = sam3.segment(img, text_prompt=label, min_score=0.2)
            except _NON_SENSOR_EXCEPTIONS:
                raise
            except Exception:
                continue
            if (
                seg is None
                or not getattr(seg, "found", False)
                or getattr(seg, "mask", None) is None
            ):
                continue
            raw_mask = np.asarray(seg.mask, dtype=bool)
            if not raw_mask.any() or float(raw_mask.mean()) >= tools.sight.SECOND_VIEW_MAX_SHARE:
                continue
            outline = tools.sight.robot_pixels(view, shown, scale=1.0, between=False)
            on_robot = float(outline[raw_mask].mean())
            if on_robot >= tools.sight.SECOND_VIEW_ON_ROBOT:
                continue
            valid_cams += 1
            mask = raw_mask & ~outline
            rows, cols = np.nonzero(mask)
            if len(rows) < 12:
                continue
            xy, ok = view.on_plane(rows, cols, z_table)
            if int(ok.sum()) < 12:
                continue
            xy_pts = xy[ok]
            med = np.median(xy_pts, axis=0)
            dists = np.linalg.norm(xy_pts - med, axis=1)
            spread = float(np.median(dists))
            xy_pts = xy_pts[dists <= max(4.0 * spread, 0.03)]
            if len(xy_pts) < 12:
                continue
            heading, length, width, mid = tools._footprint(xy_pts)
            x, y = float(mid[0]), float(mid[1])
            if not (
                tools.kin.TABLE_X[0] - tools.OFF_TABLE_M
                <= x
                <= tools.kin.TABLE_X[1] + tools.OFF_TABLE_M
                and tools.kin.TABLE_Y[0] - tools.OFF_TABLE_M
                <= y
                <= tools.kin.TABLE_Y[1] + tools.OFF_TABLE_M
            ):
                continue
            span = max(float(length), float(width))
            if not (0.02 <= span <= 0.45):
                continue
            cand: dict[str, Any] = {
                "found": True,
                "center_xyz": [round(x, 4), round(y, 4), round(z_table, 4)],
                "top_z": round(z_table, 4),
                "bottom_z": round(z_table, 4),
                "height_m": 0.0,
                "length_m": round(float(length), 4),
                "width_m": round(float(width), 4),
                "long_axis_deg": round(float(heading), 1),
                "points": int(len(xy_pts)),
                "views": 2,
                "camera": "table_plane",
            }
            if footprint_of(cand) is None:
                continue
            score = float(getattr(seg, "score", 0.0) or 0.0)
            if best_cand is None or on_robot < best_cand[0]:
                best_cand = (on_robot, score, cand)
        if best_cand is None:
            return None
        best_on_robot, best_score, chosen = best_cand
        if valid_cams >= 2 or (best_on_robot < 0.05 and best_score >= 0.35):
            return chosen
        return None

    def _prune_witnesses_near(self, arm: str, radius_m: float = 0.05) -> None:
        if arm not in tools.ARMS or (not self._support_witnesses and not self._witness_history):
            return
        state = self._env.get_obs()["state"]
        tcp_now = tools._tcp(arm, tools._joints(state, arm))
        tx, ty = float(tcp_now[0]), float(tcp_now[1])

        def _moved(entry: Mapping[str, Any]) -> bool:
            if (
                entry.get("anchor_only")
                or float(entry.get("top_z", 0.0)) <= float(tools.kin.TABLE_Z) + 0.008
            ):
                return False
            center = entry.get("center_xyz")
            if not isinstance(center, Sequence) or len(center) < 2:
                return False
            span = max(float(entry.get("length_m", 0.0)), float(entry.get("width_m", 0.0)))
            near = math.hypot(tx - float(center[0]), ty - float(center[1])) <= radius_m
            return span <= 0.16 and near

        for key in list(self._support_witnesses):
            if _moved(self._support_witnesses[key]):
                self._support_witnesses.pop(key, None)
        self._witness_history = [item for item in self._witness_history if not _moved(item)]

    def _run_preview_move(self, **kwargs: Any) -> dict[str, Any]:
        return tools.preview_move(self._primitives, self._start_joints, **kwargs)

    def _run_move_pose(self, **kwargs: Any) -> dict[str, Any]:
        from ...runtime.guards import HANGING_ENGAGE_TOL_M, INSERTION_RETENTION_TOL_M

        arm = kwargs.get("arm", "right")
        gripper_cmd = float(kwargs.get("gripper", 0))
        prev_ins = self._last_insert.get(arm)
        prev_con = self._last_contact.get(arm)
        self._clear_contact_state(arm)
        self._released_evidence.pop(arm, None)
        if arm in tools.ARMS and gripper_cmd > 0:
            self._clear_consumed_release_ref(arm)
        before_steps = self._env.count
        result = tools.move_pose(self._primitives, self._start_joints, **kwargs)
        if self._env.count > before_steps or result.get("blocked"):
            self._primitives._measured_heights.clear()
        if arm in tools.ARMS:
            state = self._env.get_obs()["state"]
            tcp_now = [float(v) for v in tools._tcp(arm, tools._joints(state, arm))]
            if result.get("blocked"):
                self._elevated_sightings.clear()
                self._support_witnesses.clear()
                self._witness_history.clear()
                self._last_contact[arm] = {"tcp": tcp_now, "engaged": True}
            elif gripper_cmd >= 0:
                if (
                    prev_ins is not None
                    and math.dist(tcp_now, prev_ins["tcp_xyz"]) <= INSERTION_RETENTION_TOL_M
                ):
                    self._last_insert[arm] = prev_ins
                if (
                    prev_con is not None
                    and math.dist(tcp_now, prev_con["tcp"]) <= HANGING_ENGAGE_TOL_M
                ):
                    self._last_contact[arm] = prev_con
            if gripper_cmd > 0:
                self._record_grasp_clearance(arm)
                self._prune_elevated_sightings_near(arm)
                self._prune_witnesses_near(arm)
                self._recent_sightings.clear()
            elif gripper_cmd < 0:
                self._released_evidence[arm] = {
                    "insert": deepcopy(prev_ins),
                    "contact": deepcopy(prev_con),
                }
                self._clear_contact_state(arm)
                self._recent_sightings.clear()
                self._release_consumed.add(arm)
        return result

    def _run_locate(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        res = tools.locate(self._primitives, *args, **kwargs)
        prompt = args[0] if args else kwargs.get("text_prompt")
        if (
            isinstance(res, Mapping)
            and res.get("found")
            and not res.get("geometry_error")
            and isinstance(res.get("center_xyz"), Sequence)
            and res.get("top_z") is not None
        ):
            cx, cy = float(res["center_xyz"][0]), float(res["center_xyz"][1])
            top_z = float(res["top_z"])
            bot_z = float(res.get("bottom_z", tools.kin.TABLE_Z))
            self._recent_sightings.append(((cx, cy), top_z, bot_z))
            if len(self._recent_sightings) > 32:
                self._recent_sightings = self._recent_sightings[-32:]
            if (
                (res.get("views") or 0) >= 2
                and not res.get("height_guess")
                and top_z > float(tools.kin.TABLE_Z) + 0.025
            ):
                self._elevated_sightings.append(((cx, cy), top_z))
                if len(self._elevated_sightings) > 32:
                    self._elevated_sightings = self._elevated_sightings[-32:]
        if isinstance(prompt, str) and prompt.strip():
            self._cache_support_witness(prompt, res)
            if (
                isinstance(res, Mapping)
                and res.get("found")
                and "too little of it above the table" in str(res.get("geometry_error") or "")
            ):
                flat = self._measure_flat_tabletop_pad(prompt)
                if flat is not None:
                    self._cache_support_witness(prompt, flat)
        return res

    def _run_measure(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        res = tools.measure(self._primitives, *args, **kwargs)
        prompt = args[0] if args else kwargs.get("text_prompt")
        if (
            isinstance(prompt, str)
            and prompt.strip()
            and isinstance(res, Mapping)
            and (res.get("confidence") or {}).get("level") in ("S", "M")
            and not res.get("needs_view")
        ):
            center = res.get("fused_center_xyz") or ((res.get("primary") or {}).get("center_xyz"))
            if isinstance(center, Sequence) and len(center) == 3:
                self._support_witnesses.setdefault(
                    prompt.strip().casefold(),
                    {
                        "found": True,
                        "center_xyz": [float(v) for v in center],
                        "top_z": float(center[2]),
                        "views": max(2, len(res.get("cameras") or ())),
                        "anchor_only": True,
                    },
                )
        return res

    def _prune_elevated_sightings_near(self, arm: str, radius_m: float = 0.05) -> None:
        if arm not in tools.ARMS or not self._elevated_sightings:
            return
        state = self._env.get_obs()["state"]
        tcp_now = tools._tcp(arm, tools._joints(state, arm))
        tx, ty = float(tcp_now[0]), float(tcp_now[1])
        self._elevated_sightings = [
            item
            for item in self._elevated_sightings
            if math.hypot(tx - item[0][0], ty - item[0][1]) > radius_m
        ]

    def _clear_consumed_release_ref(self, arm: str) -> None:
        if arm == "both":
            for active_arm in list(self._release_consumed):
                self._release_references.pop(active_arm, None)
            self._release_consumed.clear()
            self._preflight_support.clear()
        else:
            self._preflight_support.pop(arm, None)
            if arm in self._release_consumed:
                self._release_references.pop(arm, None)
                self._release_consumed.discard(arm)

    def _record_grasp_clearance(self, arm: str) -> None:
        state = self._env.get_obs()["state"]
        tcp_now = tools._tcp(arm, tools._joints(state, arm))
        base_z = float(tools.kin.TABLE_Z)
        for (sx, sy), top_z, bot_z in self._recent_sightings:
            xy_dist = math.hypot(float(tcp_now[0]) - sx, float(tcp_now[1]) - sy)
            if xy_dist <= _SIGHTING_MATCH_RADIUS_M:
                if top_z >= float(tcp_now[2]) - 0.015 and bot_z > base_z + 0.01:
                    base_z = max(base_z, bot_z)
                if top_z < float(tcp_now[2]) - 0.005:
                    base_z = max(base_z, top_z)
        grasp_dz = float(tcp_now[2]) - base_z
        self._grasp_clearance[arm] = (
            max(0.0, grasp_dz - 0.015) if 0.015 < grasp_dz <= _MAX_TOP_GRASP_HEIGHT_M else 0.0
        )

    def _run_grip(self, **kwargs: Any) -> dict[str, Any]:
        arm = kwargs.get("arm", "right")
        self._primitives._measured_heights.clear()
        if float(kwargs.get("gripper", 1)) > 0:
            self._clear_contact_state(arm)
            self._released_evidence.pop(arm, None)
            self._clear_consumed_release_ref(arm)
            result = tools.grip(self._primitives, **kwargs)
            if arm in tools.ARMS:
                self._record_grasp_clearance(arm)
                self._prune_elevated_sightings_near(arm)
                self._prune_witnesses_near(arm)
            self._recent_sightings.clear()
            return result
        # Keep insert/contact evidence alive through pre_release check on OPEN;
        # snapshot for post_release landing check and clear live contact after opening.
        result = tools.grip(self._primitives, **kwargs)
        self._released_evidence[arm] = {
            "insert": deepcopy(self._last_insert.get(arm)),
            "contact": deepcopy(self._last_contact.get(arm)),
        }
        self._clear_contact_state(arm)
        self._recent_sightings.clear()
        if arm in tools.ARMS and (
            kwargs.get("opening") is None or float(kwargs["opening"]) >= 0.8
        ):
            self._release_consumed.add(arm)
        return result

    def _run_home(self, **kwargs: Any) -> dict[str, Any]:
        arm = kwargs.get("arm", "both")
        self._clear_contact_state(arm)
        self._clear_consumed_release_ref(arm)
        self._primitives._measured_heights.clear()
        self._recent_sightings.clear()
        if arm == "both":
            self._released_evidence.clear()
        else:
            self._released_evidence.pop(arm, None)
        return tools.home(self._primitives, self._start_joints, **kwargs)

    def _run_look_from(self, **kwargs: Any) -> dict[str, Any]:
        self._clear_contact_state(kwargs.get("arm", "right"))
        return tools.look_from(self._primitives, self._start_joints, **kwargs)

    def _run_serve(self, **kwargs: Any) -> dict[str, Any]:
        from ...runtime.guards import HANGING_ENGAGE_TOL_M, INSERTION_RETENTION_TOL_M

        arm = kwargs.get("arm", "right")
        prev_ins = self._last_insert.get(arm)
        prev_con = self._last_contact.get(arm)
        self._clear_contact_state(arm)
        self._released_evidence.pop(arm, None)
        if kwargs.get("mode") == "grasp":
            self._clear_consumed_release_ref(arm)
        result = serve(self._primitives, self._start_joints, **kwargs)
        self._primitives._measured_heights.clear()
        self._record_serve_evidence(arm, kwargs, result)
        self._recent_sightings.clear()
        if kwargs.get("mode") == "grasp" and arm in tools.ARMS:
            self._prune_elevated_sightings_near(arm)
            self._prune_witnesses_near(arm)
        elif kwargs.get("mode") == "turn" and arm in tools.ARMS and not result.get("error"):
            state = self._env.get_obs()["state"]
            tcp_now = [float(v) for v in tools._tcp(arm, tools._joints(state, arm))]
            if (
                prev_ins is not None
                and math.dist(tcp_now, prev_ins["tcp_xyz"]) <= INSERTION_RETENTION_TOL_M
            ):
                restored = dict(prev_ins)
                if result.get("ok") or result.get("contact"):
                    restored["contact_engaged"] = True
                    self._last_contact[arm] = {"tcp": tcp_now, "engaged": True}
                self._last_insert[arm] = restored
            elif (
                prev_con is not None
                and math.dist(tcp_now, prev_con["tcp"]) <= HANGING_ENGAGE_TOL_M
            ):
                self._last_contact[arm] = prev_con
        return result

    def _record_serve_evidence(
        self, arm: str, kwargs: Mapping[str, Any], result: Mapping[str, Any],
    ) -> None:
        if arm not in tools.ARMS or result.get("error"):
            return
        if result.get("mode") in ("insert", "press"):
            telemetry = result.get("refinement_telemetry")
            invoked = "target_refined" in result or isinstance(telemetry, Mapping)
            accepted = bool(result.get("target_refined"))
            raw_delta = result.get("refinement_delta_mm")
            self._refinement_events.append({
                "mode": result.get("mode"),
                "invoked": invoked,
                "accepted": accepted,
                "delta_mm": float(raw_delta) if accepted and raw_delta is not None else None,
                "status": telemetry.get("status") if isinstance(telemetry, Mapping) else None,
            })
        if result.get("mode") == "grasp" and result.get("held"):
            self._record_grasp_clearance(arm)
        elif result.get("mode") == "place" and result.get("placed"):
            self._release_consumed.add(arm)
        state = self._env.get_obs()["state"]
        tcp_now = [float(v) for v in tools._tcp(arm, tools._joints(state, arm))]
        events = result.get("contact") or ()
        contact_seen = any(
            isinstance(ev, dict) and ev.get("phase") in {"touch", "seat"} for ev in events
        )
        if contact_seen:
            self._last_contact[arm] = {"tcp": tcp_now, "engaged": True}
        if result.get("mode") == "insert":
            depth_mm = result.get("depth_mm")
            target_depth_mm = result.get("target_depth_mm")
            lateral_mm = result.get("lateral_mm")
            target_xyz = result.get("refined_target_xyz") or kwargs.get("target_xyz")
            self._last_insert[arm] = {
                "tcp_xyz": tcp_now,
                "target_xyz": [float(v) for v in target_xyz] if target_xyz is not None else None,
                "insertion_depth_m": None if depth_mm is None else float(depth_mm) / 1000.0,
                "target_depth_m": (
                    None if target_depth_mm is None else float(target_depth_mm) / 1000.0
                ),
                "contact_engaged": True if (contact_seen or bool(result.get("seated"))) else None,
                "lateral_error_m": None if lateral_mm is None else float(lateral_mm) / 1000.0,
                "axis_error_deg": result.get("axis_deg"),
            }

    def _ensure_support_witness(self, label: str | None) -> None:
        if not isinstance(label, str) or not label.strip():
            return
        cleaned = label.strip().casefold()
        if (
            label == "__auto_planar_support__"
            or self._is_tabletop_prompt(cleaned)
            or cleaned in self._support_witnesses
        ):
            return
        obs = self._env.get_obs()
        if bool(obs["additional_info"]["longmech"].get("pictures_behind")):
            return
        vision = obs.get("vision")
        if not isinstance(vision, Mapping) or "cam_head" not in vision:
            return
        try:
            loc = tools.locate(self._primitives, label, camera="cam_head")
        except _NON_SENSOR_EXCEPTIONS:
            raise
        except Exception:
            loc = None
        if isinstance(loc, Mapping):
            self._cache_support_witness(label, loc)
            if (
                cleaned not in self._support_witnesses
                and loc.get("found")
                and "too little of it above the table" in str(loc.get("geometry_error") or "")
            ):
                flat = self._measure_flat_tabletop_pad(label)
                if flat is not None:
                    self._cache_support_witness(label, flat)

    def _prepare_release(
        self,
        arm: str,
        object_prompt: str,
        support_prompt: str,
        floor_prompt: str | None = None,
        mode: str = "auto",
    ) -> dict[str, Any]:
        valid_modes = ("auto", "planar", "container", "hanging", "seated_insertion")
        if mode not in valid_modes:
            raise ToolError(f"release mode must be one of {valid_modes}, got {mode!r}")
        if mode == "container" and floor_prompt is None:
            raise ToolError("container release mode requires floor_prompt")
        labels = (object_prompt, support_prompt) if floor_prompt is None else (
            object_prompt, support_prompt, floor_prompt,
        )
        if any(not isinstance(label, str) or not 0 < len(label.strip()) <= 160 for label in labels):
            raise ToolError("release references must be nonempty visual descriptions")
        names = tuple(label.strip() for label in labels)
        if len(set(name.casefold() for name in names)) != len(names):
            raise ToolError("release references must name distinct physical parts")
        floor = None if len(names) == 2 else names[2]
        self._release_references[arm] = (names[0], names[1], floor, mode)
        self._release_consumed.discard(arm)
        self._preflight_support.pop(arm, None)
        self._ensure_support_witness(names[1])
        if floor is not None:
            self._ensure_support_witness(floor)
        return {"arm": arm, "registered": True, "mode": mode}

    def observe_release(self, stage: str, arm: str, xyz: Any) -> Any:
        """Measure held and support geometry from the current, sanitized RGB frame."""
        from ...runtime.guards import (
            HANGING_ENGAGE_TOL_M,
            INSERTION_RETENTION_TOL_M,
            GuardObservation,
            SupportGeometry,
            containment,
            footprint_of,
        )

        obs = self._env.get_obs()
        state = obs["state"]
        joints = tools._joints(state, arm)
        pose = tools.kin.fk(arm, joints)
        tcp = tools.kin.tcp(pose)
        measured = tools._opening(state, arm)
        target_open = self._env._opening_targets.get(arm)
        squeezed = (arm in self._env._closing_grip) or (
            target_open is not None and (target_open == 0.0 or target_open < measured - 1e-4)
        )
        planned_xyz = None
        if stage == "preflight" and xyz is not None:
            planned_xyz = [float(v) for v in xyz[:3]]
        rel_xyz = (
            planned_xyz
            if stage == "preflight"
            else (tcp if stage == "pre_release" else None)
        )
        evidence = GuardObservation(
            rotation=pose[:3, :3], opening=measured if squeezed else None, release_xyz=rel_xyz,
        )
        refs = self._release_references.get(arm)
        declared_mode = refs[3] if refs is not None else "auto"
        pictures_behind = bool(obs["additional_info"]["longmech"].get("pictures_behind"))
        vision = obs.get("vision")
        has_vision = isinstance(vision, Mapping) and bool(vision)
        auto_planar_token = "__auto_planar_support__"

        def _tabletop_payload() -> dict[str, Any]:
            tx0, tx1 = tools.kin.TABLE_X
            ty0, ty1 = tools.kin.TABLE_Y
            return {
                "found": True,
                "center_xyz": [0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1), float(tools.kin.TABLE_Z)],
                "length_m": float(tx1 - tx0),
                "width_m": float(ty1 - ty0),
                "long_axis_deg": 0.0,
                "top_z": float(tools.kin.TABLE_Z),
                "views": 3,
                "camera": "calibrated_plane",
            }

        def locate(label: str, *, camera: str = "cam_head") -> dict[str, Any] | None:
            if pictures_behind or not has_vision or camera not in vision:
                return None
            try:
                loc = tools.locate(self._primitives, label, camera=camera)
            except _NON_SENSOR_EXCEPTIONS:
                raise
            except Exception:
                return None
            if (loc.get("height_guess") or loc.get("geometry_error")
                    or (loc.get("views") or 0) < 2):
                return None
            return loc if footprint_of(loc) is not None else None

        def _resolve_support(
            label: str, ref_xyz: Any, *, is_floor: bool = False,
        ) -> dict[str, Any] | None:
            cleaned = label.strip().casefold()
            if self._is_tabletop_prompt(cleaned):
                return _tabletop_payload()
            if label == auto_planar_token:
                raw_z = float(ref_xyz[2]) if ref_xyz is not None else float(tools.kin.TABLE_Z)
                clr = self._grasp_clearance.get(arm, 0.015)
                est_seat = max(float(tools.kin.TABLE_Z), raw_z - clr)
                if (
                    raw_z <= float(tools.kin.TABLE_Z) + 0.025
                    or abs(est_seat - float(tools.kin.TABLE_Z)) <= 0.025
                    or not has_vision
                    or self._primitives.sam3_client is None
                ):
                    return _tabletop_payload()
                try:
                    if stage == "pre_release" and ref_xyz is not None:
                        cached = self._preflight_support.get(arm)
                        if (
                            cached is not None
                            and math.hypot(
                                float(ref_xyz[0]) - cached[0][0],
                                float(ref_xyz[1]) - cached[0][1],
                            ) <= 0.025
                            and abs(float(cached[1]["top_z"]) - est_seat) <= 0.025
                        ):
                            return cached[1]
                    if "cam_head" in vision and ref_xyz is not None:
                        shown = tools._shown(obs)
                        view = tools._view("cam_head", shown)
                        img = vision["cam_head"].get("color")
                        sam3 = self._primitives.sam3_client
                        has_witness = (
                            ref_xyz is not None
                            and any(
                                math.hypot(
                                    float(ref_xyz[0]) - sx, float(ref_xyz[1]) - sy,
                                ) <= _SIGHTING_MATCH_RADIUS_M
                                and abs(sz - est_seat) <= 0.03
                                for (sx, sy), sz in self._elevated_sightings
                            )
                        )
                        arm_away = (
                            stage == "preflight"
                            and ref_xyz is not None
                            and math.hypot(
                                float(tcp[0]) - float(ref_xyz[0]),
                                float(tcp[1]) - float(ref_xyz[1]),
                            ) > _MAX_HELD_HALF_SPAN_M
                        )
                        # Without a prior multi-view stationary witness, never probe live
                        # under the active gripper at pre_release where the held item itself
                        # occupies ref_xyz and could self-segment as its own support.
                        if not arm_away and not has_witness:
                            return None
                        if view is not None and img is not None and sam3 is not None:
                            probe_z = (
                                max(float(tools.kin.TABLE_Z) + 0.012, est_seat - 0.015)
                                if stage == "pre_release"
                                else est_seat
                            )
                            pt = np.asarray(
                                [float(ref_xyz[0]), float(ref_xyz[1]), probe_z], dtype=np.float64,
                            )
                            r_proj, c_proj, d_proj = view.project(pt)
                            row, col = int(round(float(r_proj))), int(round(float(c_proj)))
                            h, w = view.shape
                            if float(d_proj) > 0.02 and 0 <= row < h and 0 <= col < w:
                                try:
                                    seg = sam3.segment(img, point=[row, col])
                                except _NON_SENSOR_EXCEPTIONS:
                                    raise
                                except Exception:
                                    seg = None
                                if seg is not None and seg.found and seg.mask is not None:
                                    raw_mask = np.asarray(seg.mask, dtype=bool)
                                    outline = tools.sight.robot_pixels(
                                        view, shown, scale=1.0, between=False,
                                    )
                                    on_robot = (
                                        float(outline[raw_mask].mean()) if raw_mask.any() else 1.0
                                    )
                                    max_share = tools.sight.SECOND_VIEW_MAX_SHARE
                                    max_robot = (
                                        0.92
                                        if (stage == "pre_release" and has_witness)
                                        else tools.sight.SECOND_VIEW_ON_ROBOT
                                    )
                                    if (
                                        raw_mask.any()
                                        and float(raw_mask.mean()) < max_share
                                        and on_robot < max_robot
                                    ):
                                        mask = raw_mask & ~outline
                                        geo_3d, seen = tools._measure_in_colour(
                                            self._primitives, obs, "cam_head", mask, None, 0.2,
                                        )
                                        if geo_3d is not None and seen.get("views", 0) >= 2:
                                            if seen.get("guess"):
                                                return None
                                            cand = {
                                                **geo_3d,
                                                "found": True,
                                                "views": int(seen["views"]),
                                                "camera": "cam_head",
                                            }
                                            if (
                                                footprint_of(cand) is not None
                                                and abs(float(cand["top_z"]) - est_seat) <= 0.03
                                                and (
                                                    stage != "pre_release"
                                                    or float(cand["top_z"]) <= float(tcp[2]) - 0.012
                                                )
                                            ):
                                                if stage == "preflight":
                                                    self._preflight_support[arm] = (
                                                        (float(ref_xyz[0]), float(ref_xyz[1])),
                                                        cand,
                                                    )
                                                return cand
                                            return None
                                        if not has_witness:
                                            return None
                                        rows, cols = np.nonzero(raw_mask)
                                        if len(rows) >= 12:
                                            xy, ok = view.on_plane(rows, cols, est_seat)
                                            if int(ok.sum()) >= 12:
                                                pts_3d = np.column_stack([
                                                    xy[ok],
                                                    np.full(int(ok.sum()), est_seat,
                                                            dtype=np.float64),
                                                ])
                                                geo_plane = tools.object_geometry(pts_3d)
                                                if (
                                                    geo_plane is not None
                                                    and max(
                                                        float(geo_plane["length_m"]),
                                                        float(geo_plane["width_m"]),
                                                    ) <= 0.45
                                                ):
                                                    cand = {
                                                        **geo_plane,
                                                        "found": True,
                                                        "views": 2,
                                                        "camera": "cam_head_plane",
                                                    }
                                                    fp_cand = footprint_of(cand)
                                                    if (
                                                        fp_cand is not None
                                                        and inside(ref_xyz[:2], fp_cand)
                                                    ):
                                                        if stage == "preflight":
                                                            self._preflight_support[arm] = (
                                                                (float(ref_xyz[0]),
                                                                 float(ref_xyz[1])),
                                                                cand,
                                                            )
                                                        return cand
                except _NON_SENSOR_EXCEPTIONS:
                    raise
                except Exception:
                    return None
                return None
            loc = locate(label)
            if loc is not None and (loc.get("robot_px_fraction") or 0.0) < 0.05:
                self._cache_support_witness(label, loc)
                return loc
            cached = self._support_witnesses.get(cleaned)
            if footprint_of(cached) is not None:
                return cached
            if cached is not None and cached.get("anchor_only"):
                return None
            raw_z = float(ref_xyz[2]) if ref_xyz is not None else float(tools.kin.TABLE_Z)
            clr = self._grasp_clearance.get(arm, 0.015)
            est_seat = max(float(tools.kin.TABLE_Z), raw_z - clr)
            if is_floor or est_seat <= float(tools.kin.TABLE_Z) + 0.025:
                flat = self._measure_flat_tabletop_pad(label)
                if footprint_of(flat) is not None:
                    self._cache_support_witness(label, flat)
                    return flat
            if footprint_of(loc) is not None:
                return loc
            if loc is None and ref_xyz is not None:
                container_mode = declared_mode == "container" or (
                    refs is not None and refs[2] is not None
                )
                for witness in reversed(self._witness_history):
                    fp_w = footprint_of(witness)
                    if fp_w is None or not inside(ref_xyz[:2], fp_w):
                        continue
                    top_z_w = float(fp_w["top_z"])
                    if container_mode and not is_floor:
                        if top_z_w > float(tools.kin.TABLE_Z) + 0.025:
                            return witness
                    elif abs(top_z_w - est_seat) <= 0.03:
                        return witness
            return loc

        def inside(xy: Any, footprint: dict[str, Any]) -> bool:
            return containment({"center_xyz": xy}, footprint)["inside"]

        def _attach_held(base: GuardObservation, obj_prompt: str) -> GuardObservation:
            held = locate(obj_prompt, camera="cam_head")
            if held is None and f"cam_{arm}_wrist" in (vision or {}):
                held = locate(obj_prompt, camera=f"cam_{arm}_wrist")
            footprint = footprint_of(held)
            if stage != "post_release" and footprint is not None and not inside(tcp[:2], footprint):
                held = None
            if (
                held is None
                and stage != "post_release"
                and squeezed
                and measured >= tools.HOLD_MIN_OPENING
            ):
                ref_pt = planned_xyz if (stage == "preflight" and planned_xyz is not None) else tcp
                jaw_span = max(0.025, min(_MAX_JAW_SPAN_M, float(measured) * 0.09 + 0.015))
                h_below = self._grasp_clearance.get(arm, 0.015)
                top_z = float(ref_pt[2]) + 0.015
                bot_z = float(ref_pt[2]) - h_below
                held = {
                    "found": True,
                    "center_xyz": [float(ref_pt[0]), float(ref_pt[1]), 0.5 * (top_z + bot_z)],
                    "length_m": jaw_span,
                    "width_m": jaw_span,
                    "long_axis_deg": 0.0,
                    "top_z": top_z,
                    "views": 2,
                    "camera": "jaw_proprioception",
                }
            elif held is not None and stage == "preflight" and planned_xyz is not None:
                shifted = dict(held)
                center = list(shifted["center_xyz"])
                center[0], center[1] = float(planned_xyz[0]), float(planned_xyz[1])
                shifted["center_xyz"] = center
                held = shifted
            return replace(base, object_payload=held, object_prompt=obj_prompt)

        rel_snapshot = self._released_evidence.get(arm) or {}
        last_ins = (
            rel_snapshot.get("insert")
            if stage == "post_release"
            else self._last_insert.get(arm)
        )
        ins_fresh = last_ins is not None and (
            stage == "post_release"
            or math.dist(tcp, last_ins["tcp_xyz"]) <= INSERTION_RETENTION_TOL_M
        )
        if declared_mode == "seated_insertion" or (declared_mode == "auto" and ins_fresh):
            evidence = replace(evidence, support_geometry=SupportGeometry.SEATED_INSERTION)
            if refs is not None:
                evidence = replace(evidence, receptacle_prompt=refs[1])
                evidence = _attach_held(evidence, refs[0])
            if ins_fresh:
                evidence = replace(
                    evidence,
                    support_anchor_xyz=last_ins["target_xyz"],
                    insertion_depth_m=last_ins["insertion_depth_m"],
                    target_depth_m=last_ins["target_depth_m"],
                    contact_engaged=last_ins["contact_engaged"],
                    lateral_error_m=last_ins["lateral_error_m"],
                    axis_error_deg=last_ins["axis_error_deg"],
                )
            return evidence

        if declared_mode == "hanging":
            evidence = replace(evidence, support_geometry=SupportGeometry.HANGING)
            if refs is None:
                return evidence
            object_prompt, support_prompt, _floor_prompt, _mode = refs
            evidence = replace(
                evidence, object_prompt=object_prompt, receptacle_prompt=support_prompt,
            )
            evidence = _attach_held(evidence, object_prompt)
            last_c = (
                rel_snapshot.get("contact")
                if stage == "post_release"
                else self._last_contact.get(arm)
            )
            c_fresh = last_c is not None and bool(last_c.get("engaged")) and (
                stage == "post_release"
                or math.dist(tcp, last_c["tcp"]) <= HANGING_ENGAGE_TOL_M
            )
            if stage == "post_release":
                return replace(evidence, contact_engaged=True if c_fresh else None)
            support = _resolve_support(support_prompt, planned_xyz or tcp)
            support_fp = footprint_of(support)
            object_fp = footprint_of(evidence.object_payload)
            anchor = support_fp["center_xyz"] if support_fp is not None else None
            if anchor is None:
                witness = self._support_witnesses.get(support_prompt.strip().casefold())
                if (
                    isinstance(witness, Mapping)
                    and isinstance(witness.get("center_xyz"), Sequence)
                ):
                    anchor = [float(v) for v in witness["center_xyz"][:3]]
                else:
                    pose_entry = self._primitives._pose_ledger.get(support_prompt)
                    if (
                        isinstance(pose_entry, Mapping)
                        and isinstance(pose_entry.get("center"), Sequence)
                    ):
                        anchor = [float(v) for v in pose_entry["center"][:3]]
            ref_pt = planned_xyz if (stage == "preflight" and planned_xyz is not None) else tcp
            dist: float | None = None
            if anchor is not None:
                raw_dist = math.dist(ref_pt, anchor)
                is_proprio_held = (
                    (evidence.object_payload or {}).get("camera") == "jaw_proprioception"
                )
                if c_fresh or (object_fp is not None and not is_proprio_held):
                    obj_rad = (
                        _MAX_HELD_HALF_SPAN_M
                        if (object_fp is None or is_proprio_held)
                        else min(
                            _MAX_HELD_HALF_SPAN_M,
                            0.5 * max(object_fp["length_m"], object_fp["width_m"]),
                        )
                    )
                    if support_fp is not None:
                        hook_rad = min(
                            _MAX_BAR_HALF_SPAN_M,
                            0.5 * min(support_fp["length_m"], support_fp["width_m"]),
                        )
                    elif c_fresh:
                        hook_rad = _MAX_BAR_HALF_SPAN_M
                    else:
                        hook_rad = 0.0
                    dist = max(0.0, raw_dist - (obj_rad + hook_rad))
                else:
                    dist = raw_dist
            # Never fabricate contact engagement from coarse visual envelope overlap alone.
            engaged = True if c_fresh else None
            return replace(
                evidence,
                receptacle_payload=support,
                support_anchor_xyz=anchor,
                engagement_distance_m=dist,
                contact_engaged=engaged,
            )

        if refs is None:
            if stage == "post_release":
                return evidence
            refs = ("held object", auto_planar_token, None, "auto")
        object_prompt, support_prompt, floor_prompt, _mode = refs
        evidence = _attach_held(evidence, object_prompt)
        if stage == "post_release":
            return evidence
        support = _resolve_support(support_prompt, planned_xyz or tcp)
        support_label = (
            "calibrated_tabletop" if support_prompt == auto_planar_token else support_prompt
        )
        evidence = replace(
            evidence, receptacle_payload=support, receptacle_prompt=support_label,
        )
        if floor_prompt is None and declared_mode != "container":
            clr = self._grasp_clearance.get(arm, 0.0) if squeezed else 0.0
            support_fp = footprint_of(support)
            floor_z = (
                float(support_fp["top_z"])
                if support_fp is not None and support_fp.get("top_z") is not None
                else float(tools.kin.TABLE_Z)
            )
            if clr > 0.0 and evidence.release_xyz is not None:
                rx = list(evidence.release_xyz)
                if float(rx[2]) > floor_z:
                    rx[2] = max(floor_z, float(rx[2]) - float(clr))
                evidence = replace(evidence, release_xyz=rx)
            return evidence
        evidence = replace(evidence, support_geometry=SupportGeometry.CONTAINER)
        floor = (
            footprint_of(_resolve_support(floor_prompt, planned_xyz or tcp, is_floor=True))
            if floor_prompt is not None
            else None
        )
        rim = footprint_of(support)
        if floor is not None and rim is not None:
            floor_z, rim_z = floor["top_z"], rim["top_z"]
            if (floor_z is not None and rim_z is not None and floor_z < rim_z
                    and inside(floor["center_xyz"][:2], rim)):
                evidence = replace(evidence, cavity_rim_z=rim_z, cavity_depth_m=rim_z - floor_z)
        if rim is not None and evidence.cavity_rim_z is None:
            rim_z = rim["top_z"]
            bot_z = float((support or {}).get("bottom_z", tools.kin.TABLE_Z))
            if rim_z is not None and bot_z < float(rim_z) - 0.015:
                evidence = replace(
                    evidence, cavity_rim_z=float(rim_z), cavity_depth_m=float(rim_z) - bot_z,
                )
        return evidence

    def set_refinement_enabled(self, enabled: bool) -> None:
        """Enable or disable the live multi-view local feature refiner for contact servo."""
        self._primitives.enable_refinement = bool(enabled)

    def refinement_summary(self) -> dict[str, Any]:
        """Return read-only episode telemetry counts for wrist target refinement."""
        deltas = [
            float(ev["delta_mm"])
            for ev in self._refinement_events
            if ev.get("accepted") and ev.get("delta_mm") is not None
        ]
        return {
            "insert_press_calls": len(self._refinement_events),
            "invoked_calls": sum(1 for ev in self._refinement_events if ev.get("invoked")),
            "accepted_calls": sum(1 for ev in self._refinement_events if ev.get("accepted")),
            "accepted_deltas_mm": deltas,
        }

    def _record(self) -> None:
        obs = self._env.get_obs()
        metadata = {}
        frames = {}
        for name, camera in obs["vision"].items():
            color = camera.get("color")
            if color is not None:
                frames[name] = color
            metadata[name] = {key: value for key, value in camera.items() if key != "color"}
        self._records.append(
            (
                {
                    "step": len(self._records),
                    "truncated": self.episode_over(),
                    "state": obs["state"],
                    "image_state": obs["image_state"],
                    "cameras": metadata,
                    "instruction": obs["extra_info"]["detailed_instruction"],
                },
                frames,
            )
        )

    @staticmethod
    def _index(records: list, step: int) -> int:
        if step == -1:
            return len(records) - 1
        if not 0 <= step < len(records):
            raise ValueError(f"step {step} has no stored observation")
        return step

    def has_tool(self, name: str) -> bool:
        return name in self._tools or name == "view_env_state"

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        if name == "view_env_state":
            from copy import deepcopy

            index = self._index(self._records, input_dict.get("step", -1))
            return deepcopy(self._records[index][0])
        if name not in self._tools:
            raise ToolError(f"unknown native primitive {name!r}")
        if name not in STATEFUL:
            return self._tools[name](**input_dict)
        if self.episode_over():
            raise EpisodeFinished("the official action port is closed")
        try:
            payload = self._tools[name](**input_dict)
        finally:
            self._record()
        return {"payload": payload, "truncated": self.episode_over()}

    def artifact(self, name: str, step: int = -1) -> bytes:
        if name not in {f"{camera}.png" for camera in CAMERAS}:
            raise ValueError("only stored camera PNGs are available")
        _, frames = self._records[self._index(self._records, step)]
        if name[:-4] not in frames:
            raise ValueError(f"no image recorded for {name[:-4]}")
        return _png(frames[name[:-4]])

    def episode_over(self) -> bool:
        return self._env.episode_over()

    def env_steps(self) -> int:
        dispatched = getattr(self._env.device, "dispatched_steps", None)
        return max(self._env.count, self._env.get_status()["step"],
                   dispatched() if callable(dispatched) else 0)

    def cancel(self) -> None:
        self._cancelled.set()
        cancel_wait = getattr(self._env.device, "cancel_wait", None)
        if callable(cancel_wait):
            cancel_wait()


NativeToolkit = NativeBackend
