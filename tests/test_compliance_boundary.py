import errno
import inspect
import json
import re
from hashlib import sha256
from pathlib import Path
from time import monotonic
from uuid import UUID

import pytest

from integrations.xpolicylab.LongMech.model import Model
from longmech.agent import AgentConfig
from longmech.agent.prompt import build_prompt
from longmech.agent.providers import codex_runtime
from longmech.evidence import Gate
from longmech.mechanisms.spine import spine_bindings
from longmech.protocol.robodojo.native import NativeBackend
from longmech.protocol.robodojo.robot import RoboDojoRobot
from longmech.protocol.types import ObservationEnvelope
from longmech.runtime import engine
from longmech.runtime.compliance_gate import check_boundary
from longmech.runtime.sandbox import Sandbox


def test_observation_whitelist_is_recursive_and_shape_checked():
    obs = {
        "task_name": "private",
        "eval_seed": 123,
        "layout": 456,
        "instruction": "alternate instruction",
        "extra_info": {"detailed_instruction": "Move the visible block.", "answer": "hidden"},
        "state": {
            "left_arm_joint_state": [0] * 6,
            "right_arm_joint_state": {"values": [0] * 6, "layout": 4},
            "actor_pose": [1, 2, 3],
        },
        "vision": {
            "cam_head": {
                "depth": [[1]],
                "intrinsic_matrix": [[2, 0, 1], [0, 2, 1], [0, 0, 1]],
                "checker": "secret",
            },
            "privileged_cam": {},
        },
        "additional_info": {"longmech": {"step": 5, "eval_seed": 123}},
    }
    assert ObservationEnvelope.from_raw(obs).to_wire() == {
        "extra_info": {"detailed_instruction": "Move the visible block."},
        "state": {"left_arm_joint_state": [0.0] * 6},
        "vision": {"cam_head": {"intrinsic_matrix": [[2, 0, 1], [0, 2, 1], [0, 0, 1]]}},
        "additional_info": {"longmech": {"step": 5}},
    }


@pytest.mark.parametrize(("file", "source", "expected"), [
    ("agent/prompt.py", 'PROMPT = "Return within 0.15 m and 20°."', "evaluator tolerance"),
    ("agent/dispatch.py", 'if obs["layout"] == 2: prepare()', "scheduling metadata"),
    ("agent/dispatch.py", 'CODE = "example_task"', "hardcoded RoboDojo task identifier"),
    ("agent/state.py", "env.success = True", "evaluator outcome"),
    ("agent/state.py", 'rpc(func_name="trial_end", obs=result)', "evaluator outcome"),
    ("agent/state.py", "from longmech.evaluation import summarize", "imports evaluator"),
    ("agent/state.py", "from launch.cluster import paper_campaign", "imports evaluator"),
    ("agent/backend.py", "from rpent import Device", "legacy dependency"),
    ("protocol/backend.py", "import pyrualean", "legacy dependency"),
    ("ctl/schedule.py", 'route("example_task")', "hardcoded RoboDojo task identifier"),
    ("ctl/doc.py", '"""Incident on example_task."""', "hardcoded RoboDojo task identifier"),
])
def test_source_gate_rejects_boundary_regressions(tmp_path, file, source, expected):
    path = Path("src/longmech") / file
    fixture = tmp_path / path
    fixture.parent.mkdir(parents=True)
    fixture.write_text(source + "\n", encoding="utf-8")
    violations = check_boundary(
        tmp_path, task_identifiers=("example_task",), forbidden_dependencies=("rpent", "pyrualean"),
    )
    assert any(item.path == path and expected in item.detail for item in violations)


@pytest.mark.parametrize("phrase", [
    "20 mm", "20mm", "pad reference", "pad\nreference", "digit", "glyph", "y polarity",
    "third arm", "opponent", "blue blobs", "row-axis",
])
def test_prompt_source_gate_rejects_task_specific_knowledge(tmp_path, phrase):
    manual = tmp_path / "src/longmech/agent/prompts/operating_manual.md"
    manual.parent.mkdir(parents=True)
    manual.write_text(f"Use {phrase} to choose the target.", encoding="utf-8")
    assert [item.path for item in check_boundary(tmp_path)] == [manual.relative_to(tmp_path)]


def test_source_gate_allows_only_exact_module_level_attribution(tmp_path):
    path = tmp_path / "src/longmech/protocol/robodojo/robot.py"
    path.parent.mkdir(parents=True)
    credit = (
        "# Portions adapted from PyRUA-Lean (Copyright 2026 PyRUA-Lean Contributors, licensed\n"
        "# under Apache-2.0); substantially refactored and extended by LongRua-Mech Contributors "
        "(2026).\n"
    )
    minimal_credit = (
        "# Portions adapted from PyRUA-Lean (Copyright 2026 PyRUA-Lean Contributors, licensed\n"
        "# under Apache-2.0); adapted with minimal interface modifications "
        "by LongRua-Mech Contributors.\n"
    )
    path.write_text(credit + '"""Robot API."""\n', encoding="utf-8")
    assert check_boundary(tmp_path) == []
    path.write_text(minimal_credit + '"""Robot API."""\n', encoding="utf-8")
    assert [item.line for item in check_boundary(tmp_path)] == [1]
    path.write_text(credit + "import pyrualean\n", encoding="utf-8")
    assert [item.line for item in check_boundary(tmp_path)] == [3]
    path.write_text(credit + 'UPSTREAM = "PyRUA-Lean"\n', encoding="utf-8")
    assert [item.line for item in check_boundary(tmp_path)] == [3]
    path.write_text("\n" + credit, encoding="utf-8")
    assert [item.line for item in check_boundary(tmp_path)] == [2]
    path.write_text(credit.replace("Copyright 2026", "Copyright 2025"), encoding="utf-8")
    assert [item.line for item in check_boundary(tmp_path)] == [1]
    path.unlink()
    for minimal_name in ("sam3_local.py", "sight.py", "kinematics.py"):
        minimal_path = path.with_name(minimal_name)
        minimal_path.write_text(minimal_credit + '"""Adapted helper."""\n', encoding="utf-8")
        assert check_boundary(tmp_path) == []
        minimal_path.write_text(credit + '"""Adapted helper."""\n', encoding="utf-8")
        assert [item.line for item in check_boundary(tmp_path)] == [1]
        minimal_path.unlink()
    path.with_name("another_module.py").write_text(credit, encoding="utf-8")
    assert [item.path.name for item in check_boundary(tmp_path)] == ["another_module.py"]


class Desk:
    def __init__(self, instruction="Observe the work surface.", **metadata):
        self.instruction = instruction
        self.metadata = metadata

    def get_obs(self):
        return {
            **self.metadata,
            "extra_info": {"detailed_instruction": self.instruction},
            "state": {
                f"{arm}_{channel}_joint_state": values
                for arm in ("left", "right")
                for channel, values in (("arm", [0.0] * 6), ("ee", [1.0]))
            },
        }


@pytest.mark.parametrize("with_spine", [False, True])
@pytest.mark.parametrize("spine_policy", ["strict", "preconditioned"])
def test_prompt_changes_only_in_official_detail_description(with_spine, spine_policy):
    first = Desk("Observe the left arm.", task_name="first_task", eval_seed=100, layout="A")
    second = Desk("Observe the right arm.", task_name="second_task", eval_seed=999, layout="B")
    spine = spine_bindings() if with_spine else {}

    def prompt(desk, **kwargs):
        backend = NativeBackend(desk)
        robot = RoboDojoRobot(backend, enable_servo_tools=spine_policy == "preconditioned")
        return build_prompt(
            backend.observation().spec, robot, robot.POLICY_MEMBERS, spine=spine, **kwargs,
        )

    first_render = prompt(first, spine_policy=spine_policy)
    first_prompt, _, first_detail = first_render.partition("## Detail Description\n")
    second_prompt, _, second_detail = prompt(second, spine_policy=spine_policy).partition(
        "## Detail Description\n"
    )
    assert first_prompt.encode() == second_prompt.encode()
    default_policy = inspect.signature(build_prompt).parameters["spine_policy"].default
    assert default_policy in ("strict", "preconditioned")
    if spine_policy == default_policy:
        assert first_render.encode() == prompt(first).encode()
    assert first_detail == first.instruction
    assert second_detail == second.instruction
    for text in ("first_task", "second_task", "eval_seed", "## Detail Description"):
        assert text not in first_prompt
    for text in ("TCP_OFFSET = 0.145 m", "width_m = 0.002 + 0.109 * opening", "views >= 2"):
        assert text in first_prompt
    assert RoboDojoRobot.__doc__.splitlines()[0] in first_prompt
    result_types = (
        "State", "ArmState", "Move", "Gripper", "Home", "ObjectSight", "Segment", "SeenPoint",
    )
    for name in result_types:
        assert re.search(rf"^{name}\(", first_prompt, re.M)
    assert ("## What to do first" in first_prompt) is with_spine
    if with_spine:
        directive = first_prompt.split("## What to do first\n", 1)[1].split(
            "## Built-in mechanism spine\n", 1,
        )[0]
        if spine_policy == "strict":
            assert "Main line: **pick_and_place**" in directive
            assert "as your first manipulation attempt" in " ".join(directive.split())
        else:
            assert "Main line:" not in directive
            for phrase in (
                "rigid single-axis tabletop pick-and-place transfers",
                "deformable or cloth manipulation",
                "non-prehensile pushing or sweeping",
                "in-hand multi-axis 3D reorientation into a constrained receptacle",
                "tight-clearance contact insertion or pressing",
                "`locate_with_relook`", "`acquire`", "`transfer`", "`move_to`",
                "`robo.serve`", "`Verdict`",
            ):
                assert phrase in directive
        assert len(spine) == 43
        for name in spine:
            assert re.search(rf"^{re.escape(name)}\(", first_prompt, re.M)
        assert "Detection.accept(" in first_prompt
        assert "Calibration.as_ke(" in first_prompt


@pytest.mark.parametrize("spine_policy", ["strict", "preconditioned"])
def test_static_prompt_is_byte_identical_across_diverse_tasks_and_metadata(spine_policy):
    cases = (
        Desk(
            "Place the visible part onto the flat support.",
            task_name="alpha_task", task_id=1, eval_seed=0, env_seed=11,
            layout="l0", case_id="c0", repeat_index=0, checker="hidden-a", success=True,
        ),
        Desk(
            "Insert the held peg into the aligned bore.",
            task_name="beta_task", task_id=2, eval_seed=42, env_seed=99,
            layout="l9", case_id="c9", repeat_index=3, checker="hidden-b", success=False,
        ),
        Desk(
            "Hang the handle onto the horizontal rod.",
            task_name="gamma_task", task_id=3, eval_seed=2026, env_seed=7,
            layout="random_3", case_id="c17", repeat_index=1, actor_pose=[1.0, 2.0, 3.0],
        ),
        Desk(
            "Deposit the small disc into the open slot.",
            task_name="delta_task", task_id=4, eval_seed=999, env_seed=55,
            layout="hidden_x", case_id="c99", repeat_index=2, privileged_state={"ok": 1},
        ),
    )
    spine = spine_bindings()
    static_prefixes: list[bytes] = []
    static_digests: set[str] = set()
    for desk in cases:
        backend = NativeBackend(desk)
        robot = RoboDojoRobot(backend, enable_servo_tools=spine_policy == "preconditioned")
        rendered = build_prompt(
            backend.observation().spec, robot, robot.POLICY_MEMBERS,
            spine=spine, spine_policy=spine_policy,
        )
        prefix, sep, detail = rendered.partition("## Detail Description\n")
        assert sep == "## Detail Description\n"
        assert detail == desk.instruction
        encoded = prefix.encode("utf-8")
        static_prefixes.append(encoded)
        static_digests.add(sha256(encoded).hexdigest())
        for leaked in (
            "alpha_task", "beta_task", "gamma_task", "delta_task",
            "hidden-a", "hidden-b", "random_3", "hidden_x", "privileged_state",
        ):
            assert leaked not in prefix

    assert len(static_digests) == 1
    assert all(prefix == static_prefixes[0] for prefix in static_prefixes[1:])


def test_repository_deploy_configs_and_freeze_module_pass_boundary_gate():
    repo_root = Path(__file__).resolve().parents[1]
    violations = check_boundary(
        repo_root,
        task_identifiers=("plug_in_charger", "insert_key", "hang_mugs", "pack_objects_into_box"),
        forbidden_dependencies=("rpent", "pyrualean"),
        adapter_only_terms=("pku dagroup", "pyrua", "2610.01939"),
    )
    assert violations == []


def test_model_reset_discards_query_height_and_custody_state(monkeypatch, tmp_path):
    monkeypatch.setenv("EVAL_ENV_TYPE", "sim")
    monkeypatch.setenv("LONGMECH_RESULT_DIR", str(tmp_path))
    monkeypatch.setenv("LONGMECH_SAM3_URL", "")
    monkeypatch.setenv("SAM3_CHECKPOINT_PATH", "")
    episodes = []

    class InstrumentedRobot(RoboDojoRobot):
        def __init__(self, backend, **kwargs):
            super().__init__(backend, **kwargs)
            assert self._locate_query_history == (None, [])
            assert backend._primitives._measured_heights == {}
            assert self.custody_summary()["sightings"] == []
            assert self.custody_summary()["step_version"] == 0
            episodes.append(self)

            def locate(**kwargs):
                # Stand in for an image measurement with a reusable height estimate.
                backend._primitives._measured_heights[kwargs["text_prompt"]] = (
                    0.1, "upright", 0.9,
                )
                return {"found": True, "centroid_rc": (1, 2), "height_m": 0.1}

            backend._tools["locate"] = locate

    class Provider:
        def complete(self, messages, *, timeout_s):
            if len(messages) == 1:
                return '''```python
assert robo.locate("visible part").same_centroid_queries == ()
assert robo.locate("upright part").same_centroid_queries == ("visible part", "upright part")
```'''
            assert messages[-1].text.splitlines()[0] == "Cell complete."
            return '{"finish":"Observed the object."}'

    monkeypatch.setattr(engine, "RoboDojoRobot", InstrumentedRobot)
    monkeypatch.setattr(engine, "make_provider", lambda config: Provider())
    model = Model({"agent": {"runtime": "openai", "images": "none", "builtin_spine": False}})
    raw = Desk().get_obs()
    for _ in range(2):
        model.reset()
        model.update_obs(raw)
        try:
            deadline = monotonic() + 4
            while (actions := model.get_action()) is None and monotonic() < deadline:
                pass
            assert actions == []
        finally:
            model.close_episode()

    assert len(episodes) == 2
    assert episodes[0]._backend is not episodes[1]._backend
    assert episodes[0]._custody is not episodes[1]._custody
    for robot in episodes:
        assert len(robot._locate_query_history[1]) == 2
        assert set(robot._backend._primitives._measured_heights) == {"visible part", "upright part"}
        assert len(robot.custody_summary()["sightings"]) == 2
    records = [json.loads(path.read_text()) for path in tmp_path.glob("*/episode_record.json")]
    assert len(records) == 2
    assert all(record["status"] == "completed" and record["reason"] == "finished"
               for record in records)


def test_sandbox_supports_evidence_and_recovery_cell_language():
    from longmech.runtime.sandbox import SandboxError

    robot = RoboDojoRobot(NativeBackend(Desk()))
    sandbox = Sandbox({**spine_bindings(), "Gate": Gate, "state": robot.state()}, lambda _: None)
    sandbox.execute(
        '''import numpy as np
cal = Calibration(0.765, camera_intrinsic=[[2]], camera_extrinsic=[[3]])
assert cal.as_ke() == ([[2.0]], [[3.0]])
det = Detection(True, center_xyz=(0, 0, 1), top_z=1.1, long_axis_deg=10)
assert det.accept() == (True, "") and det.complete()
assert Gate.all(Gate(True), Gate(True)).status == "true"
mem = EpisodeMemory()
assert mem.record("observe", "locate").stage == "observe"
assert state.arm("left").gripper == 1.0
assert isinstance(det, Detection) and callable(getattr(det, "accept"))
assert hasattr(det, "complete") and not hasattr(det, "__dict__")
assert getattr(det, "__class__", None) is None
try:
    raise LookupError("try a fresh view")
except LookupError as exc:
    print(repr(exc))
a, b = np.array([True, False]), np.array([True, True])
combine = lambda x, y: (x & y) | (~x ^ y)
assert (a & b).tolist() == [True, False]
assert combine(a, b).tolist() == [True, False]
idx = np.arange(4)
mat = np.column_stack([idx, np.repeat(2, 4)])
assert np.round(mat.astype(float).copy().mean(), 2) == 1.75
assert mat.repeat(2, axis=0).shape == (8, 2)
coef = np.linalg.lstsq(np.column_stack([idx, np.ones(4)]), idx * 2.0 + 1.0, rcond=None)[0]
assert round(float(coef[0]), 2) == 2.0 and round(float(coef[1]), 2) == 1.0
del combine
''', deadline=monotonic() + 2,
    )
    assert sandbox.take_output() == "LookupError('try a fresh view')"
    with pytest.raises(SandboxError, match="array exceeds the cell limit"):
        sandbox.execute("import numpy as np\nnp.zeros((10000, 10000))", deadline=monotonic() + 2)
    with pytest.raises(SandboxError, match="array exceeds the cell limit"):
        sandbox.execute("import numpy as np\nnp.identity(3000)", deadline=monotonic() + 2)
    with pytest.raises(SandboxError, match="capability 'members' is unavailable"):
        sandbox.execute("import numpy as np\nnp.members", deadline=monotonic() + 2)
    sandbox.execute(
        """import numpy as np
x, _, y = (1, 2, 3)
assert x == 1 and y == 3
assert list(map(lambda v: v + 1, [1, 2])) == [2, 3]
assert np.rint(2.6) == 3.0 and round(float(np.degrees(np.pi)), 1) == 180.0
assert np.identity(3).shape == (3, 3)
""",
        deadline=monotonic() + 2,
    )
    for bad in ("_a = 1", "def _():\n    return 1", "state._hidden"):
        with pytest.raises(SandboxError, match="unavailable"):
            sandbox.execute(bad, deadline=monotonic() + 2)
    sandbox.execute(
        """import math, numpy as np
val = 0
def bump():
    global val
    val += 1
bump()
assert val == 1 and math.isclose(1.0, 1.0 + 1e-12)
assert isinstance(np.zeros(2), np.ndarray) and np.isfinite(1.0) and np.isinf(np.inf)
""",
        deadline=monotonic() + 2,
    )
    with pytest.raises(SandboxError, match="unavailable name 'state'"):
        sandbox.execute("def bad():\n    global state", deadline=monotonic() + 2)


def test_frame_for_wire_compresses_rgb_and_preserves_masks():
    import io

    import numpy as np
    from PIL import Image

    from longmech.agent.providers.provider_wire import frame_for_wire

    rgb_arr = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    rgb_buf = io.BytesIO()
    Image.fromarray(rgb_arr, mode="RGB").save(rgb_buf, format="PNG")
    wire_bytes, fmt = frame_for_wire(rgb_buf.getvalue())
    assert fmt == "jpeg" and len(wire_bytes) < len(rgb_buf.getvalue())

    mask_buf = io.BytesIO()
    Image.fromarray(rgb_arr[:, :, 0], mode="L").save(mask_buf, format="PNG")
    mask_bytes, mask_fmt = frame_for_wire(mask_buf.getvalue())
    assert mask_fmt == "png" and mask_bytes == mask_buf.getvalue()


def test_prepare_release_exposed_when_host_guards_disabled_and_not_stepwise(monkeypatch, tmp_path):
    monkeypatch.setenv("LONGMECH_RESULT_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    desk = Desk("Move object.", task_name="t_rel", eval_seed=0, layout="l0")
    backend = NativeBackend(desk)
    robot = RoboDojoRobot(backend, enable_servo_tools=True)
    assert "prepare_release" not in robot.POLICY_MEMBERS
    config = AgentConfig(
        runtime="openai", builtin_spine=False, host_guards=False, stepwise=False, images="none",
    )

    class _FakeProvider:
        def __init__(self) -> None:
            self.turn = 0

        def complete(self, messages, **_):
            self.turn += 1
            if self.turn == 1:
                return '```python\nprint(robo.prepare_release("right", "cube", "table"))\n```'
            return '{"finish": "done"}'

    result = engine.EpisodeEngine(config, provider=_FakeProvider()).run(backend)
    assert result.reason == "finished"
    records = list(tmp_path.glob("*/cells.jsonl"))
    assert len(records) == 1
    assert "SandboxError" not in records[0].read_text()
    prompt_text = (records[0].parent / "prompt.txt").read_text()
    assert "prepare_release" not in prompt_text

    guarded_prompt = build_prompt(
        backend.observation().spec,
        robot,
        (*robot.POLICY_MEMBERS, "prepare_release"),
        spine=None,
    )
    assert "## Host release guard" in guarded_prompt
    assert "robo.prepare_release" in guarded_prompt


def test_sandbox_preloads_np_and_math_and_bounds_index_helpers():
    from time import monotonic

    from longmech.runtime.sandbox import Sandbox, SandboxError

    sandbox = Sandbox({}, lambda _val: None)
    sandbox.execute(
        "assert 'ABC'.isupper()\n"
        "a = np.array([1.0, 2.0, 3.0])\n"
        "g = np.r_[0:4]\n"
        "m = np.mgrid[0:2, 0:2]\n"
        "c = np.cov(a, a * 2.0)\n"
        "mv = np.moveaxis(np.zeros((2, 3, 4)), 0, -1)\n"
        "assert abs(math.sqrt(9) - 3.0) < 1e-9\n"
        "print(int(g.sum()), m.shape, c.shape, mv.shape)",
        deadline=monotonic() + 2,
    )
    assert sandbox.take_output() == "6 (2, 2, 2) (2, 2) (3, 4, 2)"

    # Explicit imports still work alongside preloaded names.
    sandbox.execute(
        "import numpy as np\nimport math\nprint(int(np.sum([1, 2])))",
        deadline=monotonic() + 2,
    )
    assert sandbox.take_output() == "3"

    sandbox.execute(
        "cols = np.c_[0:2000, 0:2000]\n"
        "p = 2 ** np.int64(3)\n"
        "assert p == 8\n"
        "assert 1 < p < 16\n"
        "cnt = 0\n"
        "for i in range(10_000):\n"
        "    if 0 <= i < 10_000:\n"
        "        cnt += 1\n"
        "assert cnt == 10_000\n"
        "frame = np.zeros((480, 640, 3), dtype=np.uint8)\n"
        "strip = np.hstack([frame, frame, frame, frame])\n"
        "assert strip.shape == (480, 2560, 3)\n"
        "assert (strip - strip).shape == (480, 2560, 3)\n"
        "obs = np.zeros((2000, 2))\n"
        "obs[0, 0] = 1.0\n"
        "assert np.cov(obs, rowvar=False).shape == (2, 2)\n"
        "print(cols.shape)",
        deadline=monotonic() + 2,
    )
    assert sandbox.take_output() == "(2000, 2)"

    for bad_expr in (
        "bad = np.r_[0:5_000_000]",
        "bad = np.r_[0:1_500_000, 0:1_500_000]",
        "bad = np.c_[0:1_500_000, 0:1_500_000]",
        "bad = np.mgrid[0:3000, 0:3000]",
        "bad = np.zeros(np.int64(5_000_000))",
        "bad = np.zeros((2000, 1)) + np.zeros((1, 2000))",
        "bad = np.zeros((2000, 1)) == np.zeros((1, 2000))",
        "bad = np.zeros((2000, 1)) < np.zeros((1, 2000))",
        "bad = np.zeros((2000, 1)) @ np.zeros((1, 2000))",
        "bad = np.outer(np.zeros(2000), np.zeros(2000))",
        "f = np.zeros((480, 640, 3), dtype=np.uint8)\nbad = np.hstack([f] * 10)",
        "bad = np.cov(np.zeros((2000, 2)), rowvar=True)",
    ):
        with pytest.raises(SandboxError, match="exceeds the cell limit"):
            sandbox.execute(bad_expr, deadline=monotonic() + 2)
    with pytest.raises(SandboxError, match="split sections exceed the cell limit"):
        sandbox.execute("bad = np.array_split(np.zeros(10), 10_000)", deadline=monotonic() + 2)
    with pytest.raises(SandboxError, match="capability 'random' is unavailable"):
        sandbox.execute("bad = np.random", deadline=monotonic() + 2)


def test_sandbox_ndarray_reductions_work_in_cold_process():
    import os
    import subprocess
    import sys

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    script = (
        "from time import monotonic\n"
        "from longmech.runtime.sandbox import Sandbox\n"
        "sb = Sandbox({}, lambda _v: None)\n"
        "sb.execute(\n"
        "    'a = np.array([[1.0, 2.0], [3.0, 5.0]])\\n'\n"
        "    'assert a.sum() == 11.0 and a.min() == 1.0 and a.max() == 5.0\\n'\n"
        "    'assert a.any() and a.all() and a.mean() == 2.75 and a.std() > 0\\n'\n"
        "    'assert a.clip(0.0, 4.0).max() == 4.0 and a.round(1).sum() == 11.0\\n',\n"
        "    deadline=monotonic() + 5,\n"
        ")\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_codex_startup_enospc_records_infrastructure_error(monkeypatch, tmp_path):
    monkeypatch.setenv("LONGMECH_RESULT_DIR", str(tmp_path))

    def no_space(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(codex_runtime, "TemporaryDirectory", no_space)
    config = AgentConfig(builtin_spine=False, images="none")
    desk = Desk(task_name="private", eval_seed=123, layout="private")
    with pytest.raises(OSError, match="No space left on device") as failure:
        engine.EpisodeEngine(config).run(NativeBackend(desk))
    assert failure.value.errno == errno.ENOSPC
    directory, = tmp_path.iterdir()
    assert UUID(directory.name).version == 4
    assert {path.name for path in directory.iterdir()} == {
        "episode_record.json", "prompt.txt", "cells.jsonl", "codex_events.jsonl",
        "codex_stderr.txt",
    }
    record = json.loads((directory / "episode_record.json").read_text())
    assert record["status"] == "infra_error"
    assert record["reason"] == "codex_startup_failed"
    assert record["turns"] == record["calls"] == record["env_steps"] == 0
    assert record["elapsed_s"] >= 0
    assert record["prompt_sha256"] == sha256((directory / "prompt.txt").read_bytes()).hexdigest()
    assert record["config"]["runtime"] == "codex"
    assert record["custody_summary"]["step_version"] == 0
    assert "No space left on device" in record["error"]


def test_fixed_prompt_prefix_across_all_54_scored_ledgers():
    from longmech.protocol.robodojo.xpolicylab_robodojo import action_receipt, policy_observation

    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "launch/cluster/paper-layouts.json").read_text())
    assert len(manifest["ledgers"]) == 54
    assert sum(len(row["files"]) for row in manifest["ledgers"].values()) == 2100
    spine = spine_bindings()
    prefixes = set()
    for index, ledger in enumerate(manifest["ledgers"]):
        detail = f"Official instruction fixture for ledger {index}."
        desk = Desk(detail, task_name=ledger, task_id=index, eval_seed=index, layout=index + 100)
        desk.step_lim = 400
        wire = policy_observation(desk.get_obs(), action_receipt(step=0, pictures_behind=0))
        assert wire["additional_info"]["longmech"] == {
            "step": 0, "pictures_behind": 0,
        }
        assert {"task_name", "task_id", "eval_seed", "layout"}.isdisjoint(wire)
        desk.get_obs = lambda wire=wire: wire
        backend = NativeBackend(desk)
        robot = RoboDojoRobot(backend, enable_servo_tools=True)
        rendered = build_prompt(
            backend.observation().spec, robot, robot.POLICY_MEMBERS, spine=spine,
        )
        assert "step_limit" not in rendered and "step_lim" not in rendered
        prefix, separator, actual = rendered.encode().partition(b"## Detail Description\n")
        assert separator and actual == detail.encode()
        prefixes.add(prefix)
    assert len(prefixes) == 1


def test_step_limit_is_never_read_or_forwarded_from_evaluator():
    from longmech.protocol.robodojo.xpolicylab_robodojo import action_receipt, policy_observation
    from longmech.runtime.compliance_gate import inspect_source

    for ledger in ("plug_in_charger", "unfamiliar_task"):
        desk = Desk(task_name=ledger)
        desk.step_lim = 400
        obs = policy_observation(
            desk.get_obs() | {"additional_info": {"longmech": {"step_limit": 999}}},
            action_receipt(step=0, pictures_behind=0),
        )
        receipt = obs["additional_info"]["longmech"]
        assert receipt == {"step": 0, "pictures_behind": 0}
        assert "step_limit" not in receipt

    for forbidden in (
        "limit = env.step_lim\n",
        "limit = env.episode_step_limit\n",
        "cfg = {'step_limit': 400}\n",
        "rem = backend.remaining_episode_steps()\n",
        "cnt = env.take_action_cnt\n",
        "step = env.episode_step\n",
    ):
        assert inspect_source(Path("src/longmech/protocol/demo.py"), forbidden)
    assert inspect_source(
        Path("integrations/xpolicylab/LongMech/deploy.py"), "n = TASK_ENV.step_lim\n"
    )
    assert inspect_source(
        Path("src/longmech/agent/prompts/operating_manual.md"), "Reserve before step_limit.\n"
    )


def test_repository_contains_no_machine_ids_or_personal_paths():
    root = Path(__file__).resolve().parents[1]
    forbidden = re.compile(
        r"s136|liudongping|/home/dp|hexashell|PyRUA_Mech|RUA1_Clean|RUA2_Spine",
        re.I,
    )
    hits: list[str] = []
    targets: list[Path] = []
    for folder in ("src", "integrations", "launch", "docs", "tools"):
        base = root / folder
        if base.is_dir():
            targets.extend(
                p for p in sorted(base.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts
            )
    for top in ("README.md", "PROVENANCE.md"):
        candidate = root / top
        if candidate.is_file():
            targets.append(candidate)
    for path in targets:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for match in forbidden.finditer(text):
            line_no = text.count("\n", 0, match.start()) + 1
            hits.append(f"{path.relative_to(root)}:{line_no}:{match.group()}")
    assert hits == []
