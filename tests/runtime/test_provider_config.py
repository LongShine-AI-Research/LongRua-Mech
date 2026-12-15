from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from longmech.agent import AgentConfig
from longmech.agent.providers import make_provider
from longmech.agent.providers.claude_runtime import claude_payload
from longmech.agent.providers.codex_runtime import codex_argv
from longmech.agent.providers.openai_runtime import openai_payload
from longmech.agent.providers.provider_wire import Message


def test_reasoning_effort_is_forwarded_verbatim_to_codex_and_openai():
    codex = AgentConfig(runtime="codex", model="chosen-model", reasoning_effort="high")
    api = AgentConfig(runtime="openai", model="chosen-model", reasoning_effort="high")
    argv = codex_argv(codex)
    assert argv[argv.index("-m") + 1] == "chosen-model"
    assert 'model_reasoning_effort="high"' in argv
    assert not any("xhigh" in arg for arg in argv)
    payload = openai_payload(api, (Message("user", "Observe."),))
    assert payload["model"] == "chosen-model"
    assert payload["reasoning_effort"] == "high"


def test_profiles_share_the_agent_defaults():
    adapter = Path(__file__).resolve().parents[2] / "integrations/xpolicylab/LongMech"
    agent_field_names = {field.name for field in fields(AgentConfig)}
    has_fix04 = "enable_refinement" in agent_field_names

    expected_agent_maps = {
        "deploy.yml": {
            "model": "gpt-6.3-astra",
            "reasoning_effort": "high",
            "runtime": "codex",
            "builtin_spine": True,
            "spine_policy": "preconditioned",
            "enable_servo_tools": True,
            "host_guards": False,
            "enable_refinement": True,
        },
        "deploy.none.yml": {
            "model": "gpt-6.2-sol",
            "reasoning_effort": "xhigh",
            "runtime": "codex",
            "builtin_spine": False,
            "spine_policy": "none",
            "enable_servo_tools": True,
            "host_guards": False,
            "enable_refinement": True,
        },
        "deploy.strict.yml": {
            "model": "gpt-6.2-sol",
            "reasoning_effort": "xhigh",
            "runtime": "codex",
            "builtin_spine": True,
            "spine_policy": "strict",
            "enable_servo_tools": True,
            "host_guards": False,
            "enable_refinement": True,
        },
        "deploy.advisory.yml": {
            "model": "gpt-6.2-sol",
            "reasoning_effort": "xhigh",
            "runtime": "codex",
            "builtin_spine": True,
            "spine_policy": "preconditioned",
            "enable_servo_tools": True,
            "host_guards": False,
            "enable_refinement": False,
        },
        "deploy.clean.yml": {
            "model": "gpt-6.2-sol",
            "reasoning_effort": "xhigh",
            "runtime": "codex",
            "builtin_spine": False,
            "spine_policy": "none",
            "enable_servo_tools": False,
            "host_guards": False,
            "enable_refinement": False,
        },
        "deploy.high.yml": {
            "model": "gpt-6.2-sol",
            "reasoning_effort": "high",
            "runtime": "codex",
            "builtin_spine": True,
            "spine_policy": "preconditioned",
            "enable_servo_tools": True,
            "host_guards": False,
            "enable_refinement": True,
        },
        "deploy.v2.yml": {
            "model": "gpt-6.2-sol",
            "reasoning_effort": "xhigh",
            "runtime": "codex",
            "builtin_spine": True,
            "spine_policy": "preconditioned",
            "enable_servo_tools": True,
            "host_guards": False,
            "enable_refinement": True,
        },
    }

    assert AgentConfig().spine_policy in ("strict", "preconditioned")
    if has_fix04:
        assert AgentConfig().spine_policy == "preconditioned"
        assert AgentConfig().enable_refinement is True

    for filename, expected_map in expected_agent_maps.items():
        deployment = yaml.safe_load((adapter / filename).read_text(encoding="utf-8"))
        assert deployment["agent"] == expected_map
        if has_fix04:
            expected_cfg = AgentConfig(**expected_map)
            assert AgentConfig.from_deployment(deployment) == expected_cfg
            effective = AgentConfig.from_deployment({**deployment, "reasoning_effort": "ultra"})
            assert effective.reasoning_effort == "ultra"
        elif expected_map["spine_policy"] != "none":
            compat_agent = {k: v for k, v in expected_map.items() if k in agent_field_names}
            compat_deployment = {**deployment, "agent": compat_agent}
            expected_cfg = AgentConfig(**compat_agent)
            assert AgentConfig.from_deployment(compat_deployment) == expected_cfg
            effective = AgentConfig.from_deployment(
                {**compat_deployment, "reasoning_effort": "ultra"}
            )
            assert effective.reasoning_effort == "ultra"


def test_spine_policy_rejects_unknown_values():
    with pytest.raises(ValueError, match="spine_policy must be one of"):
        AgentConfig.from_deployment({"agent": {"spine_policy": "unknown"}})


def test_claude_and_dsh_use_the_shared_reasoning_settings(monkeypatch):
    history = (Message("user", "Observe."),)
    claude = AgentConfig(runtime="claude", model="chosen-claude", reasoning_effort="high")
    claude_runtime = make_provider(claude)
    assert claude_runtime.config is claude
    claude_request = claude_payload(claude, history)
    assert claude_request["model"] == "chosen-claude"
    assert claude_request["output_config"]["effort"] == "high"

    monkeypatch.setenv("DSH_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("DSH_API_KEY", "test-only")
    dsh = AgentConfig(runtime="dsh", model="chosen-dsh", reasoning_effort="high")
    dsh_runtime = make_provider(dsh)
    assert dsh_runtime.config is dsh
    sent = []

    def capture(url, payload, headers, timeout_s):
        sent.append((url, payload, headers, timeout_s))
        return {"choices": [{"message": {"content": '{"finish":"Done."}'}}]}

    dsh_runtime.transport = capture
    assert dsh_runtime.complete(history, timeout_s=1.0) == '{"finish":"Done."}'
    url, payload, headers, timeout_s = sent[0]
    assert url == "https://example.invalid/v1/chat/completions"
    assert payload["model"] == "chosen-dsh"
    assert payload["reasoning_effort"] == "high"
    assert headers == {"Authorization": "Bearer test-only"}
    assert timeout_s == 1.0
