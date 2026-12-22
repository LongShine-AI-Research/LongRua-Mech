"""Exercise the evaluator and model entry points without a simulator or network."""

import json
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from integrations.xpolicylab.LongMech.deploy import eval_one_episode, eval_one_episode_batch
from integrations.xpolicylab.LongMech.model import Model
from longmech.protocol.robodojo.native import decode_image
from longmech.protocol.robodojo.xpolicylab_bridge import ActionBridge
from longmech.runtime import engine

HOLD = {
    f"{arm}_{channel}_joint_state": values
    for arm in ("left", "right")
    for channel, values in (("arm", [0.125] * 6), ("ee", [0.5]))
}
PIXELS = np.full((3, 4, 3), [12, 29, 60], dtype=np.uint8)


@pytest.fixture(autouse=True)
def result_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LONGMECH_RESULT_DIR", str(tmp_path))


def observation():
    file = BytesIO()
    Image.fromarray(PIXELS).save(file, format="PNG")
    return {
        "task_name": "hidden",
        "eval_seed": 123,
        "layout": "hidden",
        "success": True,
        "extra_info": {"detailed_instruction": "Hold position.", "solution": "hidden"},
        "state": {**HOLD, "actor_pose": [1, 2, 3]},
        "vision": {
            "cam_head": {"color": file.getvalue(), "depth": [[1]], "sim_pose": [0, 0, 0]},
            "cam_right_wrist": {"color": np.frombuffer(file.getvalue(), np.uint8)},
            "private_camera": {"color": PIXELS},
        },
        "additional_info": {"longmech": {"step": 100, "step_limit": 5000, "layout": 8}},
    }


class Env:
    _horizon = 4

    @property
    def step_lim(self):
        raise AssertionError("policy adapter must never read TASK_ENV.step_lim")

    @property
    def episode_step_limit(self):
        raise AssertionError("policy adapter must never read TASK_ENV.episode_step_limit")

    def __init__(self):
        self.actions = []
        self.success = False

    def get_obs(self):
        return observation()

    def is_episode_end(self):
        return self.success

    def take_action(self, action):
        self.actions.append(action)
        self.success = len(self.actions) == 2


class InProcessClient:
    def __init__(self, model):
        self.model = model
        self.calls = []

    def call(self, *, func_name, **payload):
        self.calls.append((func_name, payload))
        return getattr(self.model, func_name)(**payload)


def test_encoded_debug_round_trip_stops_at_official_termination(monkeypatch):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    model = Model({})
    client = InProcessClient(model)
    env = Env()
    eval_one_episode(env, client)

    assert env.actions == [HOLD, HOLD]
    assert env.success
    assert client.calls[-1] == ("close_episode", {})
    assert {name for name, _ in client.calls} == {
        "reset", "update_obs", "get_action", "close_episode",
    }
    for step, obs in enumerate(p["obs"] for name, p in client.calls if name == "update_obs"):
        assert set(obs) == {"extra_info", "state", "vision", "additional_info"}
        assert obs["extra_info"] == {"detailed_instruction": "Hold position."}
        assert obs["state"] == HOLD
        assert obs["additional_info"] == {
            "longmech": {"step": step, "pictures_behind": 0},
        }
        assert set(obs["vision"]) == {"cam_head", "cam_right_wrist"}
        for cam in obs["vision"].values():
            assert set(cam) == {"color"}
            np.testing.assert_array_equal(decode_image(cam["color"]), PIXELS)
    assert model.get_action() == []
    # The closed worker cannot consume observations or actions from the next episode.
    next_env = Env()
    eval_one_episode(next_env, client)
    assert next_env.actions == [HOLD, HOLD]


def test_policy_finishing_early_leaves_scoring_to_the_evaluator():
    class BudgetEnv(Env):
        def __init__(self):
            super().__init__()
            self.success = True  # RoboDojo's provisional initialization.

        def is_episode_end(self):
            if len(self.actions) == self._horizon:
                self.success = False
                return True
            return False

        def take_action(self, action):
            self.actions.append(action)

    class FinishedPolicy:
        def reset(self):
            pass

        def update_obs(self, obs):
            assert obs["additional_info"]["longmech"]["step"] == 0

        def get_action(self):
            return []

        def close_episode(self):
            return None

    env = BudgetEnv()
    client = InProcessClient(FinishedPolicy())
    eval_one_episode(env, client)
    assert env.actions == [HOLD] * env._horizon
    assert env.success is False
    assert [name for name, _ in client.calls] == [
        "reset", "update_obs", "get_action", "close_episode",
    ]


def test_batch_entry_point_requires_one_environment(monkeypatch):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    env = Env()
    client = InProcessClient(Model({"eval_batch": True, "num_envs": 1}))
    env.num_envs = 2
    with pytest.raises(ValueError, match="num_envs == 1"):
        eval_one_episode_batch(env, client)
    assert client.calls == []
    env.num_envs = 1
    eval_one_episode_batch(env, client)
    assert env.actions == [HOLD, HOLD]


def test_model_ingress_applies_the_whitelist_even_for_direct_rpc():
    port = ActionBridge()
    port.update_obs(observation())
    policy = port.get_obs()
    assert set(policy) == {"extra_info", "state", "vision", "additional_info"}
    assert policy["extra_info"] == {"detailed_instruction": "Hold position."}
    assert policy["state"] == HOLD
    assert policy["additional_info"] == {"longmech": {"step": 100}}
    assert {name: set(cam) for name, cam in policy["vision"].items()} == {
        "cam_head": {"color"}, "cam_right_wrist": {"color"},
    }


def test_policy_finish_does_not_set_the_evaluator_outcome(monkeypatch):
    monkeypatch.setenv("EVAL_ENV_TYPE", "sim")
    monkeypatch.setenv("LONGMECH_SAM3_URL", "")
    monkeypatch.setenv("SAM3_CHECKPOINT_PATH", "")
    seen = []

    class FinishProvider:
        def complete(self, messages, *, timeout_s):
            seen.append(messages[0].text)
            return '{"finish":"The robot is already holding position."}'

    monkeypatch.setattr(engine, "make_provider", lambda config: FinishProvider())
    env = Env()
    config = {"runtime": "openai", "images": "none", "builtin_spine": False}
    client = InProcessClient(Model({"agent": config}))
    eval_one_episode(env, client)
    assert len(seen) == 1
    assert "## Detail Description\nHold position." in seen[0]
    assert env.actions == [HOLD, HOLD]
    assert env.success is True  # The fake evaluator scores its second hold action.
    assert client.calls[-1] == ("close_episode", {})
    assert client.model.get_action() == []


def test_audit_counts_final_action_without_a_terminal_observation(monkeypatch, tmp_path):
    monkeypatch.setenv("EVAL_ENV_TYPE", "sim")
    monkeypatch.setenv("LONGMECH_SAM3_URL", "")
    monkeypatch.setenv("SAM3_CHECKPOINT_PATH", "")

    class ActionProvider:
        def complete(self, messages, *, timeout_s):
            return '```python\nrobo.set_gripper("left", robo.CLOSE)\n```'

    monkeypatch.setattr(engine, "make_provider", lambda config: ActionProvider())
    config = {"runtime": "openai", "images": "none", "builtin_spine": False}
    client = InProcessClient(Model({"agent": config}))
    env = Env()
    episode_id = eval_one_episode(env, client)

    assert len(env.actions) == 2
    assert client.calls[-1] == ("close_episode", {})
    record_file, = tmp_path.glob("*/episode_record.json")
    record = json.loads(record_file.read_text())
    assert (record["status"], record["reason"]) == ("completed", "action_port_closed")
    assert record["env_steps"] == len(env.actions)
    assert episode_id == record_file.parent.name
    custody = record["custody_summary"]
    assert custody["step_version"] == 2
    budget = custody["step_budget"]
    assert budget["env_steps"] == len(env.actions)
    assert "limit" not in budget and "remaining" not in budget
    assert budget["phases"][-1]["steps_used"] == 2


def test_budget_expiry_wakes_a_step_waiting_for_its_observation(monkeypatch):
    monkeypatch.setenv("EVAL_ENV_TYPE", "sim")
    monkeypatch.setenv("LONGMECH_SAM3_URL", "")
    monkeypatch.setenv("SAM3_CHECKPOINT_PATH", "")

    class ActionProvider:
        def complete(self, messages, *, timeout_s):
            return '```python\nrobo.set_gripper("left", robo.OPEN)\n```'

    monkeypatch.setattr(engine, "make_provider", lambda config: ActionProvider())
    config = {"runtime": "openai", "budget_s": 1, "images": "none", "builtin_spine": False}
    model = Model({"agent": config})
    model.update_obs(observation())
    try:
        actions = model.get_action()
        assert actions and actions[0]["left_ee_joint_state"] == [1.0]
        worker = model._worker
        assert worker is not None
        worker.join(timeout=3)
        assert not worker.is_alive()
        assert model.get_action() == []
        # The evaluator may still finish applying the outstanding action.
        model.update_obs(observation())
        assert model.get_action() == []
    finally:
        model.close_episode()


@pytest.mark.parametrize("debug", [False, True])
def test_only_debug_accepts_the_debug_client_instruction_alias(monkeypatch, debug):
    class DebugEnv(Env):
        def get_obs(self):
            raw = super().get_obs()
            raw["instruction"] = raw.pop("extra_info")["detailed_instruction"]
            return raw

    env = DebugEnv()
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug" if debug else "sim")
    client = InProcessClient(Model({}))
    if debug:
        eval_one_episode(env, client)
        assert env.actions == [HOLD, HOLD]
    else:
        with pytest.raises(ValueError, match="Detail Description is missing"):
            eval_one_episode(env, client)
        assert env.actions == []
    assert client.calls[-1] == ("close_episode", {})
