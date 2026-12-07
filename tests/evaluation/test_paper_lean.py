"""Exercise the paper baseline adapter without installing the third-party policy."""

import importlib.util
import json
import signal
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest

LAUNCH = Path(__file__).resolve().parents[2] / "launch/cluster"


@pytest.fixture
def lean(monkeypatch):
    modules = {
        name: ModuleType(name) for name in (
            "pyrualean", "pyrualean.hosts", "pyrualean.hosts.xpolicylab_bridge",
            "pyrualean.hosts.xpolicylab_robodojo_rgb",
        )
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    # The pinned Bridge's timing/observation behavior gets exercised on the evaluation host.
    modules["pyrualean.hosts.xpolicylab_bridge"].__dict__.update(
        Bridge=SimpleNamespace, WAIT=[{"pyrualean": "wait"}],
        STATUS_KEY="pyrualean", EpisodeOver=RuntimeError,
    )
    modules["pyrualean.hosts.xpolicylab_robodojo_rgb"].Cell = SimpleNamespace
    module_spec = importlib.util.spec_from_file_location(
        "test_lean_adapter", LAUNCH / "paper_lean_model.py",
    )
    module = importlib.util.module_from_spec(module_spec)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    module_spec.loader.exec_module(module)
    return module, modules["pyrualean"]


def test_evaluator_close_does_not_reclassify_already_failed_process(lean, monkeypatch):
    adapter, _ = lean
    bridge = adapter._ReceiptBridge()
    bridge.evaluator_closed = True
    process = SimpleNamespace(pid=314, poll=lambda: 1, wait=lambda **_: 1)
    signals = []
    monkeypatch.setattr(adapter.os, "killpg", lambda *_: signals.append(True))
    assert bridge.wait_for_agent(None, process, None, 30, 30) == 1
    assert not bridge.interrupted_planner
    assert not signals


def test_evaluator_close_preserves_provider_failure_in_episode_record(lean, monkeypatch, tmp_path):
    adapter, package = lean
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost.invalid")
    model = object.__new__(adapter.Model)
    model.config = adapter.AgentConfig(max_turns=5)
    model.records = tmp_path
    episode = uuid4()
    bridge = SimpleNamespace(interrupted_planner=True, finish=lambda: None)
    package.play = SimpleNamespace(
        _wait_with_idle_guard=None,
        play_episode=lambda *_args, **_kwargs: {
            "status": "completed", "codex_returncode": -signal.SIGTERM,
            "generation": {"turns": 1, "errors": ["provider disconnected"]},
        },
    )
    model._run(bridge, episode)
    record = json.loads((tmp_path / str(episode) / "episode_record.json").read_text())
    assert (record["status"], record["reason"], record["turns"]) == ("failed", "planner_error", 1)


def test_public_lean_commit_pin_and_managed_popen(monkeypatch, tmp_path):
    import hashlib
    import subprocess

    sys.path.insert(0, str(LAUNCH))
    try:
        import paper_lean_sources as pls
    finally:
        sys.path.remove(str(LAUNCH))

    assert pls.LEAN_COMMIT == "3cb319e34c3618e51f9c9e0e3d2e59dfc289c1e7"
    assert pls.LEAN_TREE_SHA256 == (
        "bdce582a27215b09effd343cb3629ca079baaa1a37584288b73a8dc563b0574f"
    )

    upstream = Path("/home/dp/workspace/PyRUA-Lean")
    if upstream.is_dir():
        files = subprocess.check_output(
            ["git", "-C", str(upstream), "ls-tree", "-r", "--name-only", pls.LEAN_COMMIT],
            text=True,
        ).splitlines()
        sources = {}
        for name in files:
            p = Path(name)
            if p in (Path("LICENSE"), Path("NOTICE")) or p.parts[:2] == ("src", "pyrualean"):
                sources[name] = subprocess.check_output(
                    ["git", "-C", str(upstream), "show", f"{pls.LEAN_COMMIT}:{name}"]
                )
        digest = hashlib.sha256()
        for name, content in sorted(sources.items()):
            digest.update(name.encode() + b"\0")
            digest.update(hashlib.sha256(content).digest())
        assert digest.hexdigest() == pls.LEAN_TREE_SHA256

    # Verify the 3cb319e subprocess.Popen interruption & sam3_local.shared injection path.
    modules = {
        name: ModuleType(name) for name in (
            "pyrualean", "pyrualean.hosts", "pyrualean.hosts.sam3_local",
            "pyrualean.hosts.xpolicylab_bridge", "pyrualean.hosts.xpolicylab_robodojo_rgb",
        )
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    modules["pyrualean.hosts.sam3_local"].shared = lambda **_kw: None
    modules["pyrualean.hosts.xpolicylab_bridge"].__dict__.update(
        Bridge=SimpleNamespace, WAIT=[{"pyrualean": "wait"}],
        STATUS_KEY="pyrualean", EpisodeOver=RuntimeError,
    )
    modules["pyrualean.hosts.xpolicylab_robodojo_rgb"].Cell = SimpleNamespace
    spec = importlib.util.spec_from_file_location("test_lean_3cb", LAUNCH / "paper_lean_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    observed = {}

    class FakePopen:
        pid = 99999

        def __init__(self, *_a, **_kw):
            pass

        def poll(self):
            return None

        @staticmethod
        def wait(_proc, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("codex", timeout)
            return -signal.SIGTERM

    fake_sub = SimpleNamespace(Popen=FakePopen)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost.invalid")
    monkeypatch.setattr(mod.os, "killpg", lambda *_a: None)
    model = object.__new__(mod.Model)
    model.config = mod.AgentConfig(max_turns=3)
    model.records = tmp_path
    model._endpoint = "http://127.0.0.1:18304"
    bridge = SimpleNamespace(evaluator_closed=True, interrupted_planner=False, finish=lambda: None)

    def _run_play(*_a, **_kw):
        observed["sam3"] = modules["pyrualean.hosts.sam3_local"].shared()
        proc = modules["pyrualean"].play.subprocess.Popen(["codex"])
        rc = proc.wait(timeout=5)
        return {"status": "completed", "codex_returncode": rc, "generation": {"turns": 1}}

    modules["pyrualean"].play = SimpleNamespace(subprocess=fake_sub, play_episode=_run_play)
    ep = uuid4()
    model._run(bridge, ep)
    rec = json.loads((tmp_path / str(ep) / "episode_record.json").read_text())
    assert observed["sam3"].base_url == "http://127.0.0.1:18304"
    assert bridge.interrupted_planner is True
    assert (rec["status"], rec["reason"]) == ("completed", "evaluator_closed")


def test_receipt_bridge_mirrors_whitelisted_detailed_instruction_for_3cb319e(
    monkeypatch, tmp_path
):
    import numpy as np

    modules = {
        name: ModuleType(name) for name in (
            "pyrualean", "pyrualean.hosts", "pyrualean.hosts.xpolicylab_bridge",
            "pyrualean.hosts.xpolicylab_robodojo_rgb",
        )
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    recorded = {}

    class _FakeBridge:
        def __init__(self, poll_s=1):
            import threading

            self._cv = threading.Condition()
            self._finished = False

        def update_obs(self, obs):
            recorded["obs"] = obs

    modules["pyrualean.hosts.xpolicylab_bridge"].__dict__.update(
        Bridge=_FakeBridge, WAIT=[{"pyrualean": "wait"}],
        STATUS_KEY="pyrualean", EpisodeOver=RuntimeError,
    )
    modules["pyrualean.hosts.xpolicylab_robodojo_rgb"].Cell = SimpleNamespace
    spec = importlib.util.spec_from_file_location(
        "stub_lean_adapter", LAUNCH / "paper_lean_model.py",
    )
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)

    bridge = adapter._ReceiptBridge()
    raw_obs = {
        "instruction": "WRONG_UNWHITELISTED_SHORTCUT",
        "task_name": "secret_task_leak",
        "extra_info": {"detailed_instruction": "Pick the brass key and insert it into the lock."},
        "state": {
            "left_arm_joint_state": [0.0] * 6,
            "right_arm_joint_state": [0.0] * 6,
            "left_ee_joint_state": [0.5, 0.5],
            "right_ee_joint_state": [0.5, 0.5],
        },
        "vision": {
            "cam_head": {"color": np.zeros((4, 4, 3), dtype=np.uint8)},
        },
        "additional_info": {"longmech": {"step": 0, "step_limit": 200, "pictures_behind": 0}},
    }
    bridge.update_obs(raw_obs)
    assert recorded["obs"]["instruction"] == "Pick the brass key and insert it into the lock."
    assert recorded["obs"]["extra_info"]["detailed_instruction"] == (
        "Pick the brass key and insert it into the lock."
    )
    assert "task_name" not in recorded["obs"]

    upstream = Path("/home/dp/workspace/PyRUA-Lean")
    if not upstream.is_dir():
        return

    import subprocess

    sys.path.insert(0, str(LAUNCH))
    try:
        from paper_lean_sources import LEAN_COMMIT, stage_lean_source
    finally:
        sys.path.remove(str(LAUNCH))

    files = subprocess.check_output(
        ["git", "-C", str(upstream), "ls-tree", "-r", "--name-only", LEAN_COMMIT],
        text=True,
    ).splitlines()
    sources = {}
    for name in files:
        p = Path(name)
        if p in (Path("LICENSE"), Path("NOTICE")) or p.parts[:2] == ("src", "pyrualean"):
            sources[name] = subprocess.check_output(
                ["git", "-C", str(upstream), "show", f"{LEAN_COMMIT}:{name}"]
            )
    staged_dir = tmp_path / "lean-source"
    stage_lean_source(staged_dir, sources)

    # Load real 3cb319e modules in an isolated sys.modules slice.
    for key in [k for k in sys.modules if k == "pyrualean" or k.startswith("pyrualean.")]:
        monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.syspath_prepend(str(staged_dir / "src"))
    monkeypatch.delitem(sys.modules, "test_lean_adapter", raising=False)

    real_spec = importlib.util.spec_from_file_location(
        "real_lean_adapter", LAUNCH / "paper_lean_model.py",
    )
    real_mod = importlib.util.module_from_spec(real_spec)
    real_spec.loader.exec_module(real_mod)
    from pyrualean.hosts.xpolicylab_robodojo_rgb import Cell, boot, dump_card

    real_bridge = real_mod._ReceiptBridge()
    real_bridge.update_obs(raw_obs)
    toolkit, _ = boot(
        Cell(suite="arx_x5", task="episode", seed=0),
        tmp_path / "out",
        env_only=True,
        bridge=real_bridge,
    )
    card = dump_card(toolkit, Cell(suite="arx_x5", task="episode", seed=0), tmp_path / "out")
    assert card.task_language == "Pick the brass key and insert it into the lock."
    rendered = card.render()
    assert "Pick the brass key and insert it into the lock." in rendered
    assert "WRONG_UNWHITELISTED_SHORTCUT" not in rendered
