"""Freeze manifest validation, model snapshot pinning, and SAM 3 SHA-256 verification."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

PENDING_SHA256_SENTINEL = "UNPINNED_RUN_LOCK_BEFORE_FREEZE"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ENV_REF_RE = re.compile(r"^\$\{([A-Z0-9_]+)\}$")


class FreezeVerificationError(ValueError):
    """Raised when a frozen deployment manifest or asset digest fails verification."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Published external model contract and per-million-token API pricing."""

    api_model_id: str
    provider_api: str
    snapshot_env: str
    input_usd_per_1m: float
    cached_input_usd_per_1m: float
    output_usd_per_1m: float


DECLARED_MODELS: Mapping[str, ModelSpec] = {
    "gpt-6.2-sol": ModelSpec(
        api_model_id="gpt-6.2-sol",
        provider_api="responses",
        snapshot_env="LONGMECH_MODEL_SNAPSHOT",
        input_usd_per_1m=2.0,
        cached_input_usd_per_1m=0.10,
        output_usd_per_1m=10.0,
    ),
    "gpt-6.3-astra": ModelSpec(
        api_model_id="gpt-6.3-astra",
        provider_api="responses",
        snapshot_env="LONGMECH_MODEL_SNAPSHOT",
        input_usd_per_1m=8.0,
        cached_input_usd_per_1m=0.40,
        output_usd_per_1m=40.0,
    ),
}


@dataclass(frozen=True, slots=True)
class CheckpointVerification:
    """Result of verifying a local checkpoint file against a pinned SHA-256 digest."""

    path: Path
    expected_sha256: str
    actual_sha256: str | None
    ok: bool
    reason: str


@dataclass(frozen=True, slots=True)
class FreezeManifest:
    """Validated top-level ``freeze`` block from a deployment profile YAML."""

    profile_role: str
    policy_name: str
    api_model_id: str
    model_snapshot: str | None
    model_snapshot_env: str
    reasoning_effort: str
    sam3_asset_id: str
    sam3_checkpoint_path: str
    sam3_checkpoint_sha256: str
    required_env: tuple[str, ...]
    pinned_env: Mapping[str, str]
    policy_name_hygiene: str


def is_valid_sha256_hex(digest: str) -> bool:
    """Return True iff ``digest`` is a 64-character hexadecimal SHA-256 string."""
    return isinstance(digest, str) and bool(_SHA256_RE.fullmatch(digest.strip()))


def is_valid_model_snapshot(api_model_id: str, snapshot: str) -> bool:
    """Return True iff ``snapshot`` is the canonical model ID or a dated snapshot of it."""
    if not isinstance(snapshot, str) or not snapshot:
        return False
    if snapshot == api_model_id:
        return True
    prefix = f"{api_model_id}-"
    if not snapshot.startswith(prefix) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}", snapshot[len(prefix):]
    ):
        return False
    try:
        date.fromisoformat(snapshot[len(prefix):])
    except ValueError:
        return False
    return True


def compute_file_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream ``path`` and return its lowercase hexadecimal SHA-256 digest."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"checkpoint file not found: {resolved}")
    hasher = hashlib.sha256()
    with resolved.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def format_sha256_lock_command(
    checkpoint_path: str = "integrations/xpolicylab/LongMech/checkpoints/sam3.pt",
) -> str:
    """Return the pre-launch command that computes a real SHA-256 pin for a checkpoint."""
    return (
        f"sha256sum {checkpoint_path}  "
        f"# or: python -m longmech.runtime.freeze --hash {checkpoint_path}"
    )


def verify_checkpoint_sha256(
    path: str | Path,
    expected_sha256: str,
    *,
    strict: bool = True,
) -> CheckpointVerification:
    """Verify that ``path`` matches ``expected_sha256``.

    When ``strict=True``, unpinned sentinels, malformed digests, missing files, and
    digest mismatches raise ``FreezeVerificationError`` (or ``FileNotFoundError``).
    """
    resolved = Path(path).expanduser().resolve()
    expected = expected_sha256.strip() if isinstance(expected_sha256, str) else ""
    if not is_valid_sha256_hex(expected):
        reason = (
            f"expected_sha256 is not a locked 64-hex SHA-256 digest ({expected!r}); "
            f"lock before freeze with: {format_sha256_lock_command(str(path))}"
        )
        if strict:
            raise FreezeVerificationError(reason)
        return CheckpointVerification(resolved, expected, None, False, reason)

    expected_lower = expected.lower()
    if not resolved.is_file():
        reason = f"checkpoint file not found: {resolved}"
        if strict:
            raise FileNotFoundError(reason)
        return CheckpointVerification(resolved, expected_lower, None, False, reason)

    actual = compute_file_sha256(resolved)
    if not hmac.compare_digest(actual, expected_lower):
        reason = (
            f"SAM3 checkpoint SHA-256 mismatch for {resolved}: "
            f"expected {expected_lower}, got {actual}"
        )
        if strict:
            raise FreezeVerificationError(reason)
        return CheckpointVerification(resolved, expected_lower, actual, False, reason)

    return CheckpointVerification(resolved, expected_lower, actual, True, "verified")


def estimate_episode_cost_usd(
    model: str,
    *,
    input_tokens: int,
    cached_input_tokens: int = 0,
    output_tokens: int,
) -> float:
    """Compute direct API USD cost using declared model rates.

    Follows the Responses API usage schema where ``cached_input_tokens`` is a
    subset of total ``input_tokens`` billed at the cached-input tier:
    ``((input_tokens - cached_input_tokens) * r_in + cached_input_tokens * r_cac
    + output_tokens * r_out) / 1e6``.
    """
    if model not in DECLARED_MODELS:
        raise KeyError(f"undeclared model pricing for {model!r}")
    for name, value in (
        ("input_tokens", input_tokens),
        ("cached_input_tokens", cached_input_tokens),
        ("output_tokens", output_tokens),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if cached_input_tokens > input_tokens:
        raise ValueError("cached_input_tokens cannot exceed total input_tokens")
    spec = DECLARED_MODELS[model]
    non_cached_input = input_tokens - cached_input_tokens
    return (
        non_cached_input * spec.input_usd_per_1m
        + cached_input_tokens * spec.cached_input_usd_per_1m
        + output_tokens * spec.output_usd_per_1m
    ) / 1_000_000.0


def _require_nonempty_str(mapping: Mapping[str, Any], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise FreezeVerificationError(f"freeze.{key} must be a nonempty string")
    return value.strip()


def _resolve_snapshot_value(
    raw_snapshot: str,
    snapshot_env: str,
    env: Mapping[str, str],
) -> str | None:
    match = _ENV_REF_RE.fullmatch(raw_snapshot)
    if match is not None:
        env_name = match.group(1)
        if env_name != snapshot_env:
            raise FreezeVerificationError(
                f"freeze.model_snapshot references {env_name!r}, "
                f"expected freeze.model_snapshot_env {snapshot_env!r}"
            )
        value = env.get(env_name, "").strip()
        return value or None
    return raw_snapshot


def validate_deployment_freeze(
    deployment: Mapping[str, Any],
    *,
    require_locked: bool = False,
    check_checkpoint_file: bool = False,
    allow_undeclared_model: bool = True,
    base_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> FreezeManifest:
    """Validate the top-level ``freeze`` pinning contract in a deployment YAML mapping."""
    if not isinstance(deployment, Mapping):
        raise FreezeVerificationError("deployment config must be a mapping")
    freeze = deployment.get("freeze")
    if not isinstance(freeze, Mapping):
        raise FreezeVerificationError("deployment config is missing top-level 'freeze' mapping")
    agent = deployment.get("agent")
    if not isinstance(agent, Mapping):
        raise FreezeVerificationError("deployment config is missing 'agent' mapping")

    profile_role = _require_nonempty_str(freeze, "profile_role")
    if profile_role not in ("submission", "ablation"):
        raise FreezeVerificationError("freeze.profile_role must be 'submission' or 'ablation'")

    policy_name = deployment.get("policy_name")
    if not isinstance(policy_name, str) or not policy_name.strip():
        raise FreezeVerificationError("deployment policy_name must be a nonempty string")

    api_model_id = _require_nonempty_str(freeze, "api_model_id")
    agent_model = agent.get("model")
    if agent_model != api_model_id:
        raise FreezeVerificationError(
            f"freeze.api_model_id ({api_model_id!r}) must match agent.model ({agent_model!r})"
        )
    if not allow_undeclared_model and api_model_id not in DECLARED_MODELS:
        raise FreezeVerificationError(
            f"freeze.api_model_id ({api_model_id!r}) is not in DECLARED_MODELS "
            f"{tuple(DECLARED_MODELS)}"
        )

    model_snapshot = _require_nonempty_str(freeze, "model_snapshot")
    model_snapshot_env = _require_nonempty_str(freeze, "model_snapshot_env")
    reasoning_effort = _require_nonempty_str(freeze, "reasoning_effort")
    agent_effort = agent.get("reasoning_effort")
    if agent_effort != reasoning_effort:
        raise FreezeVerificationError(
            f"freeze.reasoning_effort ({reasoning_effort!r}) must match "
            f"agent.reasoning_effort ({agent_effort!r})"
        )

    sam3_asset_id = _require_nonempty_str(freeze, "sam3_asset_id")
    sam3_checkpoint_path = _require_nonempty_str(freeze, "sam3_checkpoint_path")
    sam3_checkpoint_sha256 = _require_nonempty_str(freeze, "sam3_checkpoint_sha256")
    if sam3_checkpoint_sha256 != PENDING_SHA256_SENTINEL and not is_valid_sha256_hex(
        sam3_checkpoint_sha256
    ):
        raise FreezeVerificationError(
            "freeze.sam3_checkpoint_sha256 must be either a 64-hex SHA-256 digest "
            f"or {PENDING_SHA256_SENTINEL!r}"
        )

    raw_required_env = freeze.get("required_env", ())
    if not isinstance(raw_required_env, (list, tuple)) or not all(
        isinstance(item, str) and item.strip() for item in raw_required_env
    ):
        raise FreezeVerificationError("freeze.required_env must be a list of nonempty strings")
    required_env = tuple(item.strip() for item in raw_required_env)

    raw_pinned_env = freeze.get("pinned_env", {})
    if not isinstance(raw_pinned_env, Mapping) or not all(
        isinstance(key, str) and key.strip() and isinstance(val, str)
        for key, val in raw_pinned_env.items()
    ):
        raise FreezeVerificationError("freeze.pinned_env must map nonempty string keys to strings")
    pinned_env = {key.strip(): val for key, val in raw_pinned_env.items()}

    policy_name_hygiene = _require_nonempty_str(freeze, "policy_name_hygiene")

    effective_env = os.environ if env is None else env
    resolved_snapshot = _resolve_snapshot_value(model_snapshot, model_snapshot_env, effective_env)
    digest_override = effective_env.get("SAM3_CHECKPOINT_SHA256", "").strip()
    effective_sha256 = digest_override or sam3_checkpoint_sha256
    ckpt_path = Path(effective_env.get("SAM3_CHECKPOINT_PATH", "").strip() or sam3_checkpoint_path)
    if not ckpt_path.is_absolute() and base_dir is not None:
        ckpt_path = base_dir / ckpt_path

    if require_locked:
        if resolved_snapshot is None:
            raise FreezeVerificationError(
                f"model snapshot is unpinned: set {model_snapshot_env} or pin a concrete "
                "freeze.model_snapshot before frozen evaluation"
            )
        if not is_valid_model_snapshot(api_model_id, resolved_snapshot):
            raise FreezeVerificationError(
                f"model snapshot must be {api_model_id!r} or a dated {api_model_id!r} ID"
            )
        if not is_valid_sha256_hex(effective_sha256):
            raise FreezeVerificationError(
                "SAM3 checkpoint SHA-256 is not locked; run "
                f"`{format_sha256_lock_command(sam3_checkpoint_path)}` and pin "
                "freeze.sam3_checkpoint_sha256 (or SAM3_CHECKPOINT_SHA256)"
            )
        if (
            sam3_checkpoint_sha256 != PENDING_SHA256_SENTINEL
            and effective_sha256.lower() != sam3_checkpoint_sha256.lower()
        ):
            raise FreezeVerificationError("SAM3_CHECKPOINT_SHA256 conflicts with the manifest")
        missing_env = [
            name for name in required_env
            if name != model_snapshot_env and not effective_env.get(name, "").strip()
        ]
        if missing_env:
            raise FreezeVerificationError(
                f"missing required freeze environment variables: {', '.join(missing_env)}"
            )
        for name, value in pinned_env.items():
            if effective_env.get(name) != value:
                raise FreezeVerificationError(
                    f"frozen environment mismatch: {name} must be {value!r}"
                )
        for override_name in (
            "LONGMECH_ADVISORY_GUARDS",
            "LONGMECH_RELEASE_GUARD",
            "LONGMECH_CALIB_LIFT_BAR_MM",
        ):
            if override_name not in pinned_env and effective_env.get(override_name, "").strip():
                raise FreezeVerificationError(
                    f"undeclared runtime override in frozen mode: {override_name} must be unset "
                    "or explicitly pinned in freeze.pinned_env"
                )

    if check_checkpoint_file:
        verify_checkpoint_sha256(ckpt_path, effective_sha256, strict=True)

    return FreezeManifest(
        profile_role=profile_role,
        policy_name=policy_name.strip(),
        api_model_id=api_model_id,
        model_snapshot=resolved_snapshot,
        model_snapshot_env=model_snapshot_env,
        reasoning_effort=reasoning_effort,
        sam3_asset_id=sam3_asset_id,
        sam3_checkpoint_path=(
            str(ckpt_path) if require_locked or check_checkpoint_file else sam3_checkpoint_path
        ),
        sam3_checkpoint_sha256=(
            effective_sha256 if require_locked or check_checkpoint_file else sam3_checkpoint_sha256
        ),
        required_env=required_env,
        pinned_env=pinned_env,
        policy_name_hygiene=policy_name_hygiene,
    )


def load_freeze_manifest(
    deploy_path: str | Path,
    *,
    require_locked: bool = False,
    check_checkpoint_file: bool = False,
    allow_undeclared_model: bool = True,
    env: Mapping[str, str] | None = None,
) -> FreezeManifest:
    """Load a deployment YAML file and validate its ``freeze`` contract."""
    import yaml

    resolved = Path(deploy_path).expanduser().resolve()
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise FreezeVerificationError(f"deployment YAML must contain a mapping: {resolved}")
    return validate_deployment_freeze(
        payload,
        require_locked=require_locked,
        check_checkpoint_file=check_checkpoint_file,
        allow_undeclared_model=allow_undeclared_model,
        base_dir=resolved.parent,
        env=env,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI utility for hashing SAM 3 checkpoints and checking freeze YAML contracts."""
    parser = argparse.ArgumentParser(
        prog="python -m longmech.runtime.freeze",
        description="Compute SAM 3 SHA-256 pins and verify frozen deployment manifests.",
    )
    parser.add_argument("--hash", dest="hash_path", type=Path, help="print SHA-256 of a file")
    parser.add_argument("--deploy", type=Path, help="validate a deploy*.yml freeze manifest")
    parser.add_argument(
        "--require-locked",
        action="store_true",
        help="fail unless model snapshot, SAM3 SHA-256, and required_env are all locked",
    )
    parser.add_argument(
        "--verify-checkpoint",
        action="store_true",
        help="verify the local SAM 3 checkpoint file matches the pinned SHA-256",
    )
    parser.add_argument(
        "--require-declared-model",
        action="store_true",
        help="fail unless freeze.api_model_id is registered in DECLARED_MODELS",
    )
    args = parser.parse_args(argv)

    if args.hash_path is not None:
        digest = compute_file_sha256(args.hash_path)
        print(f"{digest}  {args.hash_path}")
        return 0

    if args.deploy is None:
        parser.error("provide --hash PATH or --deploy YAML")

    manifest = load_freeze_manifest(
        args.deploy,
        require_locked=args.require_locked,
        check_checkpoint_file=args.verify_checkpoint,
        allow_undeclared_model=not args.require_declared_model,
    )
    print(
        json.dumps(
            {
                "profile_role": manifest.profile_role,
                "policy_name": manifest.policy_name,
                "api_model_id": manifest.api_model_id,
                "model_snapshot": manifest.model_snapshot,
                "model_snapshot_env": manifest.model_snapshot_env,
                "reasoning_effort": manifest.reasoning_effort,
                "sam3_asset_id": manifest.sam3_asset_id,
                "sam3_checkpoint_path": manifest.sam3_checkpoint_path,
                "sam3_checkpoint_sha256": manifest.sam3_checkpoint_sha256,
                "required_env": list(manifest.required_env),
                "pinned_env": dict(manifest.pinned_env),
                "policy_name_hygiene": manifest.policy_name_hygiene,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
