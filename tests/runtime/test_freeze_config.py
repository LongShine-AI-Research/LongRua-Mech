"""Tests for frozen deployment profiles, model/asset pinning, and SAM 3 SHA-256 checks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from importlib import import_module
from pathlib import Path

import pytest
import yaml

from longmech.agent import AgentConfig
from longmech.runtime.freeze import (
    DECLARED_MODELS,
    PENDING_SHA256_SENTINEL,
    FreezeVerificationError,
    compute_file_sha256,
    estimate_episode_cost_usd,
    format_sha256_lock_command,
    is_valid_sha256_hex,
    load_freeze_manifest,
    validate_deployment_freeze,
    verify_checkpoint_sha256,
)
from longmech.runtime.freeze import main as freeze_main

ADAPTER_DIR = Path(__file__).resolve().parents[2] / "integrations/xpolicylab/LongMech"
EXPECTED_PROFILES = (
    "deploy.yml",
    "deploy.none.yml",
    "deploy.strict.yml",
    "deploy.advisory.yml",
    "deploy.clean.yml",
    "deploy.high.yml",
    "deploy.v2.yml",
)


def test_sha256_checker_passes_on_match_and_fails_on_mismatch(tmp_path):
    checkpoint = tmp_path / "sam3.pt"
    payload = b"synthetic-sam3-weights-v1"
    checkpoint.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()

    assert compute_file_sha256(checkpoint) == expected
    assert is_valid_sha256_hex(expected)
    assert not is_valid_sha256_hex(PENDING_SHA256_SENTINEL)
    assert not is_valid_sha256_hex("deadbeef")

    ok = verify_checkpoint_sha256(checkpoint, expected.upper(), strict=True)
    assert ok.ok is True
    assert ok.actual_sha256 == expected
    assert ok.expected_sha256 == expected
    assert ok.reason == "verified"

    bad_digest = ("0" if expected[0] != "0" else "1") + expected[1:]
    with pytest.raises(FreezeVerificationError, match="SHA-256 mismatch"):
        verify_checkpoint_sha256(checkpoint, bad_digest, strict=True)

    non_strict = verify_checkpoint_sha256(checkpoint, bad_digest, strict=False)
    assert non_strict.ok is False
    assert non_strict.actual_sha256 == expected
    assert "mismatch" in non_strict.reason

    # Mutating even a single byte fails verification.
    checkpoint.write_bytes(payload + b"\x00")
    with pytest.raises(FreezeVerificationError, match="SHA-256 mismatch"):
        verify_checkpoint_sha256(checkpoint, expected, strict=True)


def test_sha256_checker_rejects_unpinned_sentinel_and_missing_file(tmp_path):
    checkpoint = tmp_path / "sam3.pt"
    checkpoint.write_bytes(b"weights")

    with pytest.raises(FreezeVerificationError, match="not a locked 64-hex"):
        verify_checkpoint_sha256(checkpoint, PENDING_SHA256_SENTINEL, strict=True)

    non_strict = verify_checkpoint_sha256(checkpoint, PENDING_SHA256_SENTINEL, strict=False)
    assert non_strict.ok is False
    assert "sha256sum" in non_strict.reason

    missing = tmp_path / "missing.pt"
    valid_digest = hashlib.sha256(b"weights").hexdigest()
    with pytest.raises(FileNotFoundError):
        verify_checkpoint_sha256(missing, valid_digest, strict=True)

    missing_result = verify_checkpoint_sha256(missing, valid_digest, strict=False)
    assert missing_result.ok is False
    assert missing_result.actual_sha256 is None


def test_all_deploy_profiles_have_valid_freeze_manifests():
    agent_field_names = {f.name for f in fields(AgentConfig)}
    has_fix04 = "enable_refinement" in agent_field_names

    for filename in EXPECTED_PROFILES:
        path = ADAPTER_DIR / filename
        assert path.is_file(), f"missing profile {filename}"
        manifest = load_freeze_manifest(path, require_locked=False)
        assert manifest.policy_name == "LongMech"
        assert manifest.api_model_id in DECLARED_MODELS
        assert manifest.sam3_asset_id == "facebook/sam3:sam3.pt"
        assert manifest.sam3_checkpoint_path == "checkpoints/sam3.pt"
        assert manifest.policy_name_hygiene
        assert "OPENAI_API_KEY" in manifest.required_env
        assert "LONGMECH_MODEL_SNAPSHOT" in manifest.required_env
        assert "LONGMECH_RESULT_DIR" in manifest.required_env
        assert manifest.pinned_env["EVAL_ENV_TYPE"] == "sim"
        assert manifest.pinned_env["LONGMECH_PICTURES_BEHIND"] == "0"

        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if has_fix04:
            cfg = AgentConfig.from_deployment(raw)
            assert cfg.model == manifest.api_model_id
            assert cfg.reasoning_effort == manifest.reasoning_effort


def test_submission_and_ablation_profile_flags():
    def load_agent(filename: str) -> dict:
        return yaml.safe_load((ADAPTER_DIR / filename).read_text(encoding="utf-8"))["agent"]

    assert load_agent("deploy.yml") == {
        "model": "gpt-6.3-astra",
        "reasoning_effort": "high",
        "runtime": "codex",
        "builtin_spine": True,
        "spine_policy": "preconditioned",
        "enable_servo_tools": True,
        "host_guards": False,
        "enable_refinement": True,
    }
    assert load_agent("deploy.none.yml") == {
        "model": "gpt-6.2-sol",
        "reasoning_effort": "xhigh",
        "runtime": "codex",
        "builtin_spine": False,
        "spine_policy": "none",
        "enable_servo_tools": True,
        "host_guards": False,
        "enable_refinement": True,
    }
    assert load_agent("deploy.strict.yml") == {
        "model": "gpt-6.2-sol",
        "reasoning_effort": "xhigh",
        "runtime": "codex",
        "builtin_spine": True,
        "spine_policy": "strict",
        "enable_servo_tools": True,
        "host_guards": False,
        "enable_refinement": True,
    }
    assert load_agent("deploy.advisory.yml") == {
        "model": "gpt-6.2-sol",
        "reasoning_effort": "xhigh",
        "runtime": "codex",
        "builtin_spine": True,
        "spine_policy": "preconditioned",
        "enable_servo_tools": True,
        "host_guards": False,
        "enable_refinement": False,
    }
    assert load_agent("deploy.high.yml")["reasoning_effort"] == "high"
    assert load_agent("deploy.high.yml")["spine_policy"] == "preconditioned"


def test_require_locked_and_checkpoint_file_verification(tmp_path):
    raw = yaml.safe_load((ADAPTER_DIR / "deploy.yml").read_text(encoding="utf-8"))
    assert is_valid_sha256_hex(raw["freeze"]["sam3_checkpoint_sha256"])
    unpinned = {
        **raw,
        "freeze": {**raw["freeze"], "sam3_checkpoint_sha256": PENDING_SHA256_SENTINEL},
    }

    # Unpinned sentinel + unset snapshot env must fail require_locked=True.
    with pytest.raises(FreezeVerificationError, match="model snapshot is unpinned"):
        validate_deployment_freeze(raw, require_locked=True, env={})

    with pytest.raises(FreezeVerificationError, match="SAM3 checkpoint SHA-256 is not locked"):
        validate_deployment_freeze(
            unpinned,
            require_locked=True,
            env={
                "OPENAI_API_KEY": "sk-test",
                "LONGMECH_MODEL_SNAPSHOT": "gpt-6.3-astra-2026-12-15",
                "LONGMECH_RESULT_DIR": str(tmp_path),
            },
        )

    ckpt = tmp_path / "checkpoints" / "sam3.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"real-sam3-checkpoint-bytes")
    digest = compute_file_sha256(ckpt)

    locked_env = {
        **raw["freeze"]["pinned_env"],
        "OPENAI_API_KEY": "sk-test",
        "LONGMECH_MODEL_SNAPSHOT": "gpt-6.3-astra-2026-12-15",
        "LONGMECH_RESULT_DIR": str(tmp_path),
        "SAM3_CHECKPOINT_PATH": str(ckpt),
        "SAM3_CHECKPOINT_SHA256": digest,
    }
    manifest = validate_deployment_freeze(
        unpinned,
        require_locked=True,
        check_checkpoint_file=True,
        base_dir=tmp_path,
        env=locked_env,
    )
    assert manifest.api_model_id == "gpt-6.3-astra"
    assert manifest.model_snapshot == locked_env["LONGMECH_MODEL_SNAPSHOT"]
    assert manifest.sam3_checkpoint_path == str(ckpt)
    assert manifest.sam3_checkpoint_sha256 == digest

    with pytest.raises(FreezeVerificationError, match="conflicts with the manifest"):
        validate_deployment_freeze(raw, require_locked=True, env=locked_env)

    # Tampering the checkpoint must fail check_checkpoint_file=True.
    ckpt.write_bytes(b"corrupted-sam3-checkpoint-bytes")
    with pytest.raises(FreezeVerificationError, match="SHA-256 mismatch"):
        validate_deployment_freeze(
            unpinned,
            require_locked=True,
            check_checkpoint_file=True,
            base_dir=tmp_path,
            env=locked_env,
        )


@pytest.mark.parametrize(
    ("snapshot", "valid"),
    [
        ("gpt-6.3-astra", True),
        ("gpt-6.3-astra-2026-12-15", True),
        ("gpt-6.2-sol", False),
        ("gpt-6.2-sol-2026-12-15", False),
        ("gpt-6.3-astra-2026-13-01", False),
        ("gpt-6.3-astra-latest", False),
    ],
)
def test_freeze_validates_canonical_or_dated_snapshot_of_declared_model(tmp_path, snapshot, valid):
    raw = yaml.safe_load((ADAPTER_DIR / "deploy.yml").read_text(encoding="utf-8"))
    env = {
        **raw["freeze"]["pinned_env"],
        "OPENAI_API_KEY": "sk-test",
        "LONGMECH_MODEL_SNAPSHOT": snapshot,
        "LONGMECH_RESULT_DIR": str(tmp_path),
        "SAM3_CHECKPOINT_SHA256": raw["freeze"]["sam3_checkpoint_sha256"],
    }
    if valid:
        manifest = validate_deployment_freeze(raw, require_locked=True, env=env)
        assert manifest.model_snapshot == snapshot
    else:
        with pytest.raises(FreezeVerificationError, match="model snapshot"):
            validate_deployment_freeze(raw, require_locked=True, env=env)


def test_adapter_uses_resolved_snapshot_and_checks_serving_weights(monkeypatch, tmp_path):
    module = import_module("integrations.xpolicylab.LongMech.model")
    remote = import_module("longmech.protocol.robodojo.sam3_remote")
    raw = yaml.safe_load((ADAPTER_DIR / "deploy.yml").read_text(encoding="utf-8"))
    digest = raw["freeze"]["sam3_checkpoint_sha256"]
    snapshot = "gpt-6.3-astra-2026-12-15"
    for key, value in {
        **raw["freeze"]["pinned_env"],
        "LONGMECH_REQUIRE_FREEZE": "1",
        "LONGMECH_MODEL_SNAPSHOT": snapshot,
        "LONGMECH_RESULT_DIR": str(tmp_path),
        "LONGMECH_SAM3_URL": "http://127.0.0.1:8766",
        "SAM3_CHECKPOINT_SHA256": digest,
        "OPENAI_API_KEY": "sk-test",
    }.items():
        monkeypatch.setenv(key, value)

    monkeypatch.setattr(remote.RemoteSam3, "health", lambda self: {"ready": True})
    with pytest.raises(FreezeVerificationError, match="attest the loaded checkpoint"):
        module.Model(raw)
    monkeypatch.setattr(
        remote.RemoteSam3, "health", lambda self: {"ready": True, "checkpoint_sha256": digest},
    )
    assert module.Model(raw)._config.model == snapshot
    with pytest.raises(FreezeVerificationError, match="agent overrides"):
        module.Model({**raw, "host_guards": True})
    monkeypatch.setenv("LONGMECH_PICTURES_BEHIND", "1")
    with pytest.raises(FreezeVerificationError, match="frozen environment mismatch"):
        module.Model(raw)
    monkeypatch.setenv("LONGMECH_PICTURES_BEHIND", "0")
    monkeypatch.setenv("LONGMECH_CALIB_LIFT_BAR_MM", "1.5")
    with pytest.raises(FreezeVerificationError, match="undeclared runtime override"):
        module.Model(raw)


def test_submission_profile_enforces_freeze_by_default_without_env(monkeypatch, tmp_path):
    module = import_module("integrations.xpolicylab.LongMech.model")
    remote = import_module("longmech.protocol.robodojo.sam3_remote")
    raw = yaml.safe_load((ADAPTER_DIR / "deploy.yml").read_text(encoding="utf-8"))
    digest = raw["freeze"]["sam3_checkpoint_sha256"]
    snapshot = "gpt-6.3-astra-2026-12-15"
    monkeypatch.delenv("LONGMECH_REQUIRE_FREEZE", raising=False)
    monkeypatch.delenv("LONGMECH_MODEL_SNAPSHOT", raising=False)
    for key, value in {
        **raw["freeze"]["pinned_env"],
        "LONGMECH_RESULT_DIR": str(tmp_path),
        "LONGMECH_SAM3_URL": "http://127.0.0.1:8766",
        "SAM3_CHECKPOINT_SHA256": digest,
        "OPENAI_API_KEY": "sk-test",
    }.items():
        monkeypatch.setenv(key, value)

    with pytest.raises(FreezeVerificationError, match="model snapshot is unpinned"):
        module.Model(raw)

    monkeypatch.setenv("LONGMECH_MODEL_SNAPSHOT", snapshot)
    monkeypatch.setattr(
        remote.RemoteSam3, "health", lambda self: {"ready": True, "checkpoint_sha256": digest},
    )
    assert module.Model(raw)._config.model == snapshot

    monkeypatch.setenv("LONGMECH_REQUIRE_FREEZE", "0")
    monkeypatch.delenv("LONGMECH_MODEL_SNAPSHOT", raising=False)
    assert module.Model(raw)._config.model == raw["agent"]["model"]


def test_freeze_manifest_rejects_model_or_effort_drift():
    raw = yaml.safe_load((ADAPTER_DIR / "deploy.yml").read_text(encoding="utf-8"))

    drifted_model = {**raw, "freeze": {**raw["freeze"], "api_model_id": "gpt-6.2-sol"}}
    with pytest.raises(FreezeVerificationError, match="must match agent.model"):
        validate_deployment_freeze(drifted_model)

    drifted_effort = {**raw, "freeze": {**raw["freeze"], "reasoning_effort": "xhigh"}}
    with pytest.raises(FreezeVerificationError, match="must match agent.reasoning_effort"):
        validate_deployment_freeze(drifted_effort)


def test_freeze_allows_arbitrary_future_model_by_default_and_supports_strict_opt_in(tmp_path):
    raw = yaml.safe_load((ADAPTER_DIR / "deploy.yml").read_text(encoding="utf-8"))
    future_raw = {
        **raw,
        "agent": {**raw["agent"], "model": "gpt-7.0-preview"},
        "freeze": {**raw["freeze"], "api_model_id": "gpt-7.0-preview"},
    }
    base_env = {
        **raw["freeze"]["pinned_env"],
        "OPENAI_API_KEY": "sk-test",
        "LONGMECH_RESULT_DIR": str(tmp_path),
    }

    manifest = validate_deployment_freeze(
        future_raw,
        require_locked=True,
        env={**base_env, "LONGMECH_MODEL_SNAPSHOT": "gpt-7.0-preview-2027-01-15"},
    )
    assert manifest.api_model_id == "gpt-7.0-preview"
    assert manifest.model_snapshot == "gpt-7.0-preview-2027-01-15"

    with pytest.raises(FreezeVerificationError, match="model snapshot"):
        validate_deployment_freeze(
            future_raw,
            require_locked=True,
            env={**base_env, "LONGMECH_MODEL_SNAPSHOT": "gpt-6.3-astra"},
        )

    with pytest.raises(FreezeVerificationError, match="not in DECLARED_MODELS"):
        validate_deployment_freeze(future_raw, allow_undeclared_model=False)


def test_declared_model_pricing_and_cost_formula():
    # gpt-6.2-sol: $2.00 input, $0.10 cached, $10.00 output per 1M tokens.
    sol_cost = estimate_episode_cost_usd(
        "gpt-6.2-sol", input_tokens=1_000_000, cached_input_tokens=500_000, output_tokens=100_000,
    )
    assert sol_cost == pytest.approx(0.5 * 2.0 + 0.5 * 0.10 + 0.1 * 10.0)

    # gpt-6.3-astra: $8.00 input, $0.40 cached, $40.00 output per 1M tokens.
    astra_cost = estimate_episode_cost_usd(
        "gpt-6.3-astra", input_tokens=1_000_000, cached_input_tokens=500_000, output_tokens=100_000,
    )
    assert astra_cost == pytest.approx(0.5 * 8.0 + 0.5 * 0.40 + 0.1 * 40.0)

    with pytest.raises(ValueError, match="cannot exceed"):
        estimate_episode_cost_usd(
            "gpt-6.2-sol", input_tokens=100, cached_input_tokens=200, output_tokens=10,
        )


def test_freeze_cli_hash_and_deploy_inspection(tmp_path, capsys):
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"cli-hash-test")
    expected = hashlib.sha256(b"cli-hash-test").hexdigest()

    assert freeze_main(["--hash", str(ckpt)]) == 0
    assert expected in capsys.readouterr().out

    assert freeze_main(["--deploy", str(ADAPTER_DIR / "deploy.yml")]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["profile_role"] == "submission"
    assert parsed["api_model_id"] == "gpt-6.3-astra"
    assert parsed["reasoning_effort"] == "high"
    assert "sha256sum" in format_sha256_lock_command()


def test_setup_eval_policy_server_exports_result_dir_and_pinned_env(tmp_path):
    import os
    import subprocess

    fake_xpl = tmp_path / "XPolicyLab"
    fake_xpl.mkdir()
    (fake_xpl / "setup_policy_server.py").write_text(
        "import json, os; print(json.dumps(dict(os.environ)))\n",
        encoding="utf-8",
    )
    script = ADAPTER_DIR / "setup_eval_policy_server.sh"
    base_env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "XPOLICYLAB_ROOT": str(fake_xpl),
    }

    out_default = subprocess.check_output(
        ["bash", str(script), "RoboDojo", "t", "c", "arx_x5", "joint", "0", "0", "current", "9999"],
        env=base_env,
        text=True,
    )
    env_default = json.loads(out_default)
    assert env_default["EVAL_ENV_TYPE"] == "sim"
    assert env_default["LONGMECH_REQUIRE_FREEZE"] == "1"
    assert env_default["LONGMECH_RESULT_DIR"] == str(ADAPTER_DIR / "results")
    assert env_default["LONGMECH_PICTURES_BEHIND"] == "0"

    out_adv = subprocess.check_output(
        ["bash", str(script), "RoboDojo", "t", "c", "arx_x5", "joint", "0", "0", "current", "9999"],
        env={**base_env, "LONGMECH_DEPLOY_CONFIG": str(ADAPTER_DIR / "deploy.advisory.yml")},
        text=True,
    )
    env_adv = json.loads(out_adv)
    assert env_adv["LONGMECH_ADVISORY_GUARDS"] == "1"
