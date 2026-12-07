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
            assert messages[-1].text == "Cell complete."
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
del combine
''', deadline=monotonic() + 2,
    )
    assert sandbox.take_output() == "LookupError('try a fresh view')"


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
        wire = policy_observation(desk.get_obs(), action_receipt(desk, step=0, pictures_behind=0))
        assert wire["additional_info"]["longmech"] == {
            "step": 0, "step_limit": 400, "pictures_behind": 0,
        }
        assert {"task_name", "task_id", "eval_seed", "layout"}.isdisjoint(wire)
        desk.get_obs = lambda wire=wire: wire
        backend = NativeBackend(desk)
        robot = RoboDojoRobot(backend, enable_servo_tools=True)
        rendered = build_prompt(
            backend.observation().spec, robot, robot.POLICY_MEMBERS, spine=spine,
        )
        prefix, separator, actual = rendered.encode().partition(b"## Detail Description\n")
        assert separator and actual == detail.encode()
        prefixes.add(prefix)
    assert len(prefixes) == 1


def test_step_limit_is_read_from_the_live_evaluator_without_a_task_lookup():
    from longmech.protocol.robodojo.xpolicylab_robodojo import action_receipt, policy_observation

    for ledger in ("plug_in_charger", "unfamiliar_task"):
        desk = Desk(task_name=ledger)
        for limit in (17, 65, 0, None, True, "50", -1):
            desk.step_lim = limit
            obs = policy_observation(
                desk.get_obs() | {"additional_info": {"longmech": {"step_limit": 999}}},
                action_receipt(desk, step=0, pictures_behind=0),
            )
            receipt = obs["additional_info"]["longmech"]
            if type(limit) is int and limit >= 0:
                assert receipt["step_limit"] == limit
            else:
                assert "step_limit" not in receipt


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
