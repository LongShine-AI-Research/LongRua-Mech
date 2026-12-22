"""Runtime boundary and source checks for the RoboDojo Agent Track."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..protocol.types import ObservationEnvelope


class _EpisodeBackend(Protocol):
    def claim_episode(self) -> None: ...


class ComplianceGate:
    """Claim a fresh device session and rebuild observations from a positive schema."""

    def __init__(self, backend: _EpisodeBackend) -> None:
        backend.claim_episode()

    @staticmethod
    def observation(raw: Mapping[str, Any]) -> ObservationEnvelope:
        return ObservationEnvelope.from_raw(raw)


_SCHEDULING = frozenset({
    "task_name", "task_id", "eval_seed", "env_seed", "env_seeds", "seed", "layout",
    "action_case_id", "trial_id", "case_id", "repeat_index",
})
_OUTCOME_HOOKS = frozenset({"trial_end", "on_trial_end", "_judge_as_it_stands"})
_FORBIDDEN_EVALUATOR_BUDGET = frozenset({
    "step_lim", "step_limit", "episode_step_limit", "remaining_episode_steps",
    "take_action_cnt", "episode_step",
})
_FORBIDDEN_EVALUATOR_BUDGET_RE = re.compile(
    r"\b(?:step_lim|step_limit|episode_step_limit|remaining_episode_steps"
    r"|take_action_cnt|episode_step)\b",
    re.I,
)
_TOLERANCE = re.compile(
    r"\b0\.150*[\s-]*(?:m\b|met(?:re|er)s?\b)|\b15[\s-]*cm\b"
    r"|\b20(?:\.0+)?[\s-]*(?:°|deg(?:ree)?s?\b|mm\b)"
    r"|\b(?:evaluator|checker|scoring)\s+(?:tolerance|threshold|implementation)\b"
    r"|\b20\s*mm\b|\bpad\s+reference\b|\bdigits?\b|\bglyphs?\b"
    r"|\by\s+polarity\b|\bthird\s+arm\b|\bopponents?\b"
    r"|\bblue\s+blobs?\b|\brow[\s-]+axis\b|\bonly\s+0\s+permits\b",
    re.I,
)


_LEGACY_NAME = "PyRUA-" "Lean"
_LEGACY_IDENTIFIER = "pyrua" "lean"
_REFACTORED_ADAPTED_MODULES = {
    Path("src/longmech/protocol/robodojo") / f"{name}.py"
    for name in ("tools", "robot")
}
_MINIMAL_ADAPTED_MODULES = {
    Path("src/longmech/protocol/robodojo") / f"{name}.py"
    for name in ("kinematics", "sight", "sam3_local")
}
_ATTRIBUTION_START = (
    f"# Portions adapted from {_LEGACY_NAME} (Copyright 2026 {_LEGACY_NAME} Contributors, licensed"
)
_ATTRIBUTION_SUFFIX = (
    "under Apache-2.0); substantially refactored and extended by LongRua-Mech Contributors (2026)."
)
_MINIMAL_ATTRIBUTION_SUFFIX = (
    "under Apache-2.0); adapted with minimal interface modifications "
    "by LongRua-Mech Contributors."
)


@dataclass(frozen=True, slots=True)
class Violation:
    path: Path
    line: int
    detail: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.detail}"


def _selectors(node: ast.AST):
    """Collect the identifiers by which Python code can select a field."""
    if isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, ast.Attribute):
        yield node.attr
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, ast.arg):
        yield node.arg
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        yield node.name
    elif isinstance(node, ast.keyword) and node.arg:
        yield node.arg
    elif isinstance(node, ast.alias):
        yield node.asname or node.name


def _mutates_outcome(node: ast.AST) -> bool:
    if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
        targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else (node.target,)
        return any(
            isinstance(part, (ast.Attribute, ast.Constant)) and "success" in _selectors(part)
            for target in targets for part in ast.walk(target)
        )
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in {"setattr", "delattr"}:
            return len(node.args) > 1 and "success" in _selectors(node.args[1])
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"fill", "update", "clear"}:
            return any("success" in _selectors(part) for part in ast.walk(node))
    return False


def _imports_evaluator(node: ast.AST) -> bool:
    if isinstance(node, ast.ImportFrom):
        modules = [f"{node.module or ''}.{alias.name}" for alias in node.names]
    elif isinstance(node, ast.Import):
        modules = [alias.name for alias in node.names]
    else:
        return False
    return any({"evaluation", "ctl", "launch"} & set(module.split(".")) for module in modules)


def _docstring_lines(text: str) -> set[int]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set()
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                doc = node.body[0]
                lines.update(range(doc.lineno, (doc.end_lineno or doc.lineno) + 1))
    return lines


def inspect_source(
    path: Path, text: str, *, tasks: re.Pattern[str] | None = None,
    forbidden_dependencies: tuple[str, ...] = (), adapter_only_terms: tuple[str, ...] = (),
) -> list[Violation]:
    """Check one source file. Paths are relative to the repository root."""
    violations = []

    def add(line: int, detail: str) -> None:
        violations.append(Violation(path, line, detail))

    is_adapter = path.parts[:3] == ("integrations", "xpolicylab", "LongMech")
    is_audit = path == Path("src/longmech/runtime/compliance_gate.py")
    is_policy = (path.parts[:2] == ("src", "longmech") or is_adapter) and not (
        path.parts[2:3] in (("evaluation",), ("ctl",))
        or is_audit
    )
    lines = text.splitlines()
    forbidden = (*forbidden_dependencies, _LEGACY_NAME.lower(), _LEGACY_IDENTIFIER)
    for number, line in enumerate(lines, 1):
        lower = line.lower()
        if any(token in lower for token in forbidden):
            suffix = (
                _REFACTORED_ADAPTED_MODULES if path in _REFACTORED_ADAPTED_MODULES else
                _MINIMAL_ADAPTED_MODULES
            )
            expected = (
                _ATTRIBUTION_SUFFIX if path in _REFACTORED_ADAPTED_MODULES
                else _MINIMAL_ATTRIBUTION_SUFFIX
            )
            credit = number == 1 and path in suffix and (
                line == f"{_ATTRIBUTION_START} {expected}"
                or (line == _ATTRIBUTION_START and lines[1:2] == [f"# {expected}"])
            )
            if not credit:
                add(number, "forbidden legacy dependency")
        if is_adapter and any(token in lower for token in adapter_only_terms):
            add(number, "forbidden legacy adapter reference")
        if tasks is not None and (match := tasks.search(line)):
            add(number, f"hardcoded RoboDojo task identifier {match.group()!r}")
    if not is_policy:
        return violations
    for number, line in enumerate(lines, 1):
        if match := _FORBIDDEN_EVALUATOR_BUDGET_RE.search(line):
            add(number, f"forbidden evaluator step limit reference {match.group()!r}")
    if path.suffix in {".md", ".txt"} and path.parts[2:3] == ("agent",):
        for match in _TOLERANCE.finditer(text):
            add(text.count("\n", 0, match.start()) + 1,
                "possible evaluator tolerance in prompt material")
    if path.suffix != ".py":
        return violations
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        add(exc.lineno or 1, "cannot audit invalid Python")
        return violations
    prompt_material = path.name == "robot.py" or path.parts[2:3] in {
        ("agent",), ("evidence",), ("mechanisms",),
    }
    for node in ast.walk(tree):
        identifiers = set(_selectors(node))
        line = getattr(node, "lineno", 1)
        if identifiers & _SCHEDULING:
            add(line, "scheduling metadata in policy code")
        if identifiers & _OUTCOME_HOOKS or _mutates_outcome(node):
            add(line, "evaluator outcome crossing or mutation")
        if identifiers & _FORBIDDEN_EVALUATOR_BUDGET:
            add(line, "forbidden evaluator step limit in policy code")
        if path != Path("src/longmech/cli.py") and _imports_evaluator(node):
            add(line, "policy imports evaluator or scheduler code")
        if prompt_material and isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _TOLERANCE.search(node.value):
                add(line, "possible evaluator tolerance in prompt material")
    return sorted(set(violations), key=lambda violation: (violation.line, violation.detail))


def check_boundary(
    root: Path, *, task_identifiers: Iterable[str] = (),
    forbidden_dependencies: tuple[str, ...] = (), adapter_only_terms: tuple[str, ...] = (),
) -> list[Violation]:
    choices = "|".join(map(re.escape, task_identifiers))
    tasks = re.compile(rf"\b(?:{choices})\b", re.I) if choices else None
    violations = []
    for directory in ("src", "integrations"):
        for file in sorted((root / directory).rglob("*")):
            if not file.is_file() or {"__pycache__", ".git"} & set(file.parts):
                continue
            try:
                text = file.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            violations.extend(inspect_source(
                file.relative_to(root), text, tasks=tasks,
                forbidden_dependencies=forbidden_dependencies,
                adapter_only_terms=adapter_only_terms,
            ))
    return violations
