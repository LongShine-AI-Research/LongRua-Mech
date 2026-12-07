"""Profile -> Campaign.

The profile is the existing ``mech-profile.yml``; this module only reads the
fields the control plane needs and refuses to invent defaults for the bench
root (a wrong bench silently plans against the wrong tree).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_POLICY = "LongMech"
DEFAULT_KEY_FILE = "/tmp/.k"
DEFAULT_RUNS_ROOT = Path("/tmp/longmech/runs")
CLUSTER_LAUNCH_DIR = Path(__file__).resolve().parents[3] / "launch" / "cluster"
# Mirrors the additional_info the runner has used since 2026-11-21; it is the
# ``<seed>_<additional_info>`` directory component the summariser matches with
# ``^(\d+)_``.
DEFAULT_ADDITIONAL_INFO = "ckpt_name=none,action_type=joint"


def default_profile() -> Path:
    if override := os.environ.get("MECH_PROFILE") or os.environ.get("PROFILE"):
        return Path(override)
    path = CLUSTER_LAUNCH_DIR / "mech-profile.yml"
    return path if path.is_file() else Path("launch/cluster/mech-profile.yml")


def read_yaml(path: Path) -> Any:
    # The installed entry points and JSON ledger helpers need no YAML parser.
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise SystemExit("mechctl: PyYAML is required (pip install pyyaml)") from exc
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Campaign:
    """Everything needed to locate one campaign's input and output trees."""

    bench: Path
    benchmark: str = "RoboDojo"
    env_cfg: str = "arx_x5"
    seed: int = 0
    policy: str = DEFAULT_POLICY
    additional_info: str = DEFAULT_ADDITIONAL_INFO
    key_file: str = DEFAULT_KEY_FILE
    runs_root: Path = DEFAULT_RUNS_ROOT
    exact_layouts: bool = False
    exact_targets: dict[str, int] | None = None

    # ---- derived locations -------------------------------------------------
    @property
    def eval_root(self) -> Path:
        return self.bench / "eval_result" / self.benchmark

    @property
    def layout_root(self) -> Path:
        return (
            self.bench
            / "Assets"
            / "Eval_Layout"
            / self.benchmark
            / self.env_cfg
            / str(self.seed)
        )

    @property
    def task_yml(self) -> Path:
        return self.bench / "task" / self.benchmark / "config" / "_task.yml"

    @property
    def summarizer(self) -> Path:
        return self.bench / "scripts" / "internal" / "summarize_result.py"

    @property
    def state_dir(self) -> Path:
        return Path(
            os.environ.get("MECH_STATE", "/tmp/longmech/launch")
        )

    @property
    def policy_records(self) -> Path | None:
        root = os.environ.get("MECH_POLICY_RECORDS")
        return Path(root) if root else None

    def seed_component(self) -> str:
        return f"{self.seed}_{self.additional_info}"

    def seed_dir_for(self, task: str) -> Path:
        return (
            self.eval_root
            / task
            / self.policy
            / self.env_cfg
            / self.seed_component()
        )

    def bench_relative(self, path: Path) -> str:
        """Path as the evaluator records it (relative to the bench root)."""
        return str(Path(path).resolve().relative_to(Path(self.bench).resolve()))

    # ---- construction ------------------------------------------------------
    @classmethod
    def from_profile(cls, profile_path: os.PathLike[str] | str) -> Campaign:
        data = read_yaml(Path(profile_path))
        if not isinstance(data, dict):
            raise ValueError(f"profile {profile_path} is not a mapping")
        bench = os.environ.get("MECH_BENCH") or data.get("bench")
        if not bench:
            raise ValueError(f"profile {profile_path} has no 'bench'")
        exact_layouts = data.get("exact_layouts", False)
        if type(exact_layouts) is not bool:
            raise ValueError("exact_layouts must be a boolean")
        exact_targets = (data.get("tasks") or {}).get("per_task_layouts") if exact_layouts else None
        if exact_targets is not None and (
            not isinstance(exact_targets, dict) or not exact_targets
            or any(type(count) is not int or count <= 0 for count in exact_targets.values())
        ):
            raise ValueError("exact layout targets must specify positive episode counts")
        return cls(
            bench=Path(bench),
            exact_layouts=exact_layouts,
            exact_targets=exact_targets,
            benchmark=str(data.get("benchmark", cls.benchmark)),
            env_cfg=str(data.get("env_cfg", cls.env_cfg)),
            seed=int(data.get("seed", cls.seed)),
            policy=os.environ.get("MECH_POLICY") or str(data.get("policy", DEFAULT_POLICY)),
            additional_info=str(
                data.get("additional_info", DEFAULT_ADDITIONAL_INFO)
            ),
            key_file=os.environ.get("MECH_KEY_FILE") or str(data.get("key_file", DEFAULT_KEY_FILE)),
            runs_root=Path(
                os.environ.get("MECH_RUNS") or data.get("mechruns") or DEFAULT_RUNS_ROOT
            ),
        )

    def check(self) -> list[str]:
        """Return human-readable problems; empty means usable."""
        problems: list[str] = []
        if not Path(self.bench).is_dir():
            problems.append(f"bench not found: {self.bench}")
        if not self.layout_root.is_dir():
            problems.append(f"layout_root not found: {self.layout_root}")
        if not self.summarizer.is_file():
            problems.append(f"summarizer not found: {self.summarizer}")
        return problems
