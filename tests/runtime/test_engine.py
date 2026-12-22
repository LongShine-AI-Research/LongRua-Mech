import json

import pytest

from longmech.agent import AgentConfig
from longmech.protocol.robodojo.native import NativeBackend
from longmech.runtime.engine import EpisodeEngine


@pytest.fixture(autouse=True)
def result_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LONGMECH_RESULT_DIR", str(tmp_path))


class Station:
    def __init__(self, **scheduler):
        self.scheduler = scheduler
        self.actions = []

    def get_obs(self):
        return {
            **self.scheduler,
            "extra_info": {"detailed_instruction": "Open the left gripper."},
            "state": {
                f"{arm}_{channel}_joint_state": values
                for arm in ("left", "right")
                for channel, values in (("arm", [0.0] * 6), ("ee", [1.0]))
            },
        }

    def step(self, action):
        self.actions.append(action)
        return self.get_obs(), 0.0, False, {"hidden": "discard me"}


class ScriptedProvider:
    def __init__(self):
        self.seen = []

    def complete(self, messages, *, timeout_s):
        self.seen.append(messages)
        if len(messages) == 1:
            return '```python\nprint("fresh", robo.task)\nrobo.set_gripper("left", robo.OPEN)\n```'
        return '{"finish":"Opened the gripper."}'


def test_scheduling_metadata_cannot_change_prompts_or_candidates():
    config = AgentConfig(runtime="openai", builtin_spine=False, images="none")
    first = Station(task_name="one", eval_seed=1, layout="a")
    second = Station(task_name="two", eval_seed=2, layout="b")
    provider = ScriptedProvider()
    engine = EpisodeEngine(config, provider)
    assert engine.run(NativeBackend(first)).reason == "finished"
    assert engine.run(NativeBackend(second)).reason == "finished"
    assert provider.seen[0][0].text.encode() == provider.seen[2][0].text.encode()
    assert provider.seen[1] == provider.seen[3]
    assert first.actions == second.actions
    assert first.actions[0]["left_ee_joint_state"] == [1.0]


def test_episode_state_is_shared_by_cells_and_reset_between_episodes():
    class Provider:
        def complete(self, messages, *, timeout_s):
            if len(messages) == 1:
                return '```python\nprint(counter)\n```'
            if len(messages) == 3:
                assert "NameError" in messages[-1].text
                return '```python\ncounter = 42\n```'
            if len(messages) == 5:
                return '```python\nprint(counter)\n```'
            assert messages[-1].text.splitlines()[0] == "42"
            return '{"finish":"Done observing."}'

    engine = EpisodeEngine(AgentConfig(runtime="openai", builtin_spine=False), Provider())
    assert engine.run(NativeBackend(Station())).reason == "finished"
    assert engine.run(NativeBackend(Station())).reason == "finished"


def test_cells_cannot_read_or_replace_the_hosts_capability_map():
    class Provider:
        def complete(self, messages, *, timeout_s):
            if len(messages) == 1:
                return "```python\nprint(robo.members)\n```"
            assert "SandboxError: capability 'members' is unavailable" in messages[-1].text
            return '{"finish":"Done observing."}'

    config = AgentConfig(runtime="openai", builtin_spine=False, images="none")
    engine = EpisodeEngine(config, Provider())
    assert engine.run(NativeBackend(Station())).reason == "finished"


def test_device_startup_failure_is_audited(tmp_path):
    def open_device():
        raise RuntimeError("could not decode the initial observation")

    with pytest.raises(RuntimeError, match="could not decode"):
        EpisodeEngine(AgentConfig()).run(open_device)
    path, = tmp_path.glob("*/episode_record.json")
    record = json.loads(path.read_text())
    assert record["status"] == "infra_error"
    assert record["reason"] == "episode_startup_failed"
    assert record["env_steps"] is None
    assert record["calls"] == record["turns"] == 0


def test_engine_forwards_spine_policy_into_episode_prompt():
    class PromptCaptureProvider:
        def __init__(self):
            self.prompt = ""

        def complete(self, messages, *, timeout_s):
            self.prompt = messages[0].text
            return '{"finish":"Done."}'

    strict_provider = PromptCaptureProvider()
    precond_provider = PromptCaptureProvider()
    strict_cfg = AgentConfig(
        runtime="openai", builtin_spine=True, spine_policy="strict", images="none",
    )
    precond_cfg = AgentConfig(
        runtime="openai", builtin_spine=True, spine_policy="preconditioned", images="none",
    )
    strict_res = EpisodeEngine(strict_cfg, strict_provider).run(NativeBackend(Station()))
    precond_res = EpisodeEngine(precond_cfg, precond_provider).run(NativeBackend(Station()))
    assert strict_res.reason == "finished"
    assert precond_res.reason == "finished"
    strict_marker = "Do not substitute\na hand-written sequence for that first transfer."
    assert strict_marker in strict_provider.prompt
    assert "For rigid single-axis tabletop pick-and-place transfers" in precond_provider.prompt
    assert strict_marker not in precond_provider.prompt



def test_stepwise_mode_rejects_compound_cells_on_the_codex_entry(monkeypatch):
    from longmech.agent.providers.codex_runtime import CodexExit, CodexRuntime

    station = Station()

    def run(self, directory, images, *, execute_cell, finish_episode, stop, cancel):
        prompt = (directory / "prompt.txt").read_text()
        assert "## Step-wise control" in prompt and "## Built-in mechanism spine" not in prompt
        for code in (
            'robo.set_gripper("left", -1); robo.set_gripper("right", -1)',
            'print(robo.set_gripper("left", robo.set_gripper("right", -1)))',
            'release = robo.set_gripper',
        ):
            reply, _ = execute_cell(code)
            assert "one direct robo method call" in reply
            assert station.actions == []
        reply, _ = execute_cell('print(robo.set_gripper("left", -1))')
        assert "Gripper(" in reply
        assert station.actions
        finish_episode("reported", "Opened the left gripper.")
        return CodexExit(0, None)

    monkeypatch.setattr(CodexRuntime, "run", run)
    config = AgentConfig(spine_policy="none", stepwise=True, images="none")
    result = EpisodeEngine(config).run(NativeBackend(station))
    assert result.reason == "finished"
    assert not result.spine_active


@pytest.mark.parametrize(
    ("opening", "status", "enforce", "dispatched"),
    [(0.0, "provisional", True, True), (0.25, "pass", True, True),
     (0.25, "provisional", True, False), (0.25, "refused", True, False),
     (0.25, "refused", False, True)],
)
def test_opening_at_the_native_port(opening, status, enforce, dispatched):
    from types import SimpleNamespace

    from longmech.protocol.backend import ReleaseRefused

    station = Station()
    obs = station.get_obs()
    obs["state"]["left_ee_joint_state"] = [opening]
    station.get_obs = lambda: obs
    backend = NativeBackend(station)
    port = backend._env
    audit = []
    check = SimpleNamespace(
        enforce=enforce,
        check_release=lambda *args: {"status": status, "evidence_gap": status == "provisional"},
    )
    backend.pin_placement_guard(check, lambda *args, **kw: {}, audit.append)
    action = {key: list(value) for key, value in obs["state"].items()}
    action["left_ee_joint_state"] = [0.65]
    if dispatched:
        port.step(action)
        # The command continues while joints settle away from the initial reading.
        obs["state"]["left_arm_joint_state"][0] = 0.00001
        port.step(action)
    else:
        with pytest.raises(ReleaseRefused):
            port.step(action)
    assert len(station.actions) == (2 if dispatched else 0)
    assert len(audit) == int(opening > 0.0)
    if audit:
        assert (audit[0]["applied"], audit[0]["vetoed"]) == (dispatched, not dispatched)


def test_episode_engine_emits_budget_footer_and_low_time_budget_warning(monkeypatch):
    from time import monotonic as real_monotonic

    from longmech.runtime import engine as engine_mod

    class LimitedStation(Station):
        def get_obs(self):
            obs = super().get_obs()
            # Even if a raw obs includes an unwhitelisted step_limit, the policy must ignore it.
            obs["additional_info"] = {
                "longmech": {"step": len(self.actions), "step_limit": 10}
            }
            return obs

    clock = [real_monotonic()]
    monkeypatch.setattr(engine_mod, "monotonic", lambda: clock[0])

    seen_texts = []
    seen_prompts = []

    class CaptureProvider:
        def complete(self, messages, *, timeout_s):
            if len(messages) == 1:
                seen_prompts.append(messages[0].text)
                clock[0] += 500.0  # 100s left out of 600s (< 20%) triggers low time budget.
                return '```python\nrobo.set_gripper("left", robo.CLOSE)\n```'
            if len(messages) == 3:
                seen_texts.append(messages[-1].text)
                return '```python\nprint(robo.state().step)\n```'
            seen_texts.append(messages[-1].text)
            return '{"finish":"Done."}'

    res = EpisodeEngine(
        AgentConfig(runtime="openai", builtin_spine=False, images="none", budget_s=600.0),
        CaptureProvider(),
    ).run(NativeBackend(LimitedStation()))
    assert res.reason == "finished"
    assert len(seen_texts) == 2
    assert "## Cell pacing and visual gates" in seen_prompts[0]
    assert "step_limit" not in seen_prompts[0]
    assert "preview_move" in seen_prompts[0]
    assert "[pace: +2 steps (total 2), cell 1/100]" in seen_texts[0]
    assert "[pace: +0 steps (total 2), cell 2/100]" in seen_texts[1]
    assert "low time budget: consolidate free-space transit and complete any requested home()" in (
        seen_texts[0]
    )
    assert "2/10" not in seen_texts[0] and "8 left" not in seen_texts[0]

    stepwise_prompt = ""

    class StepwiseCapture:
        def complete(self, messages, *, timeout_s):
            nonlocal stepwise_prompt
            if len(messages) == 1:
                stepwise_prompt = messages[0].text
                clock[0] += 500.0
                return '```python\nprint(robo.set_gripper("left", -1))\n```'
            seen_texts.append(messages[-1].text)
            return '{"finish":"Done."}'

    sw_res = EpisodeEngine(
        AgentConfig(
            runtime="openai", spine_policy="none", stepwise=True, images="none", budget_s=600.0,
        ),
        StepwiseCapture(),
    ).run(NativeBackend(LimitedStation()))
    assert sw_res.reason == "finished"
    assert "## Cell pacing and visual gates" not in stepwise_prompt
    assert "into one cell" not in stepwise_prompt
    assert "low time budget: prioritize essential actions and complete any requested home()" in (
        seen_texts[2]
    )
