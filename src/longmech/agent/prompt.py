"""Fixed runtime instructions, live capabilities, and the official Detail Description."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from importlib.resources import files
from typing import Any, Literal

from ..protocol.types import EpisodeSpec

CONTRACT = """You control a dual-arm robot through a Python cell interface.
Use only the current episode's official description, live RGB, proprioception, camera
calibration, and observed action effects. Act through the listed robot API. Variables
persist between cells in this episode. Use tool errors and uncertain estimates to choose
what to observe or recover next. The evaluator independently determines the outcome.
Print intermediate results you need. Use `robo.show(camera)` or `display(image)` to
request RGB feedback. You can use basic Python and selected functions from `math` and `numpy`.
"""

CODEX_INTERFACE = """Call the `python(code)` MCP tool to execute each cell and inspect its result.
When you have verified the requested state or cannot continue, report what you observed
with `finish(status, summary)` and end the turn. Use `success`, `failure`, or `stuck` for status.
"""

TEXT_INTERFACE = """Return a single Python code block for the next cell, or a JSON object
with one key `finish` and a short string describing your observed outcome.
"""

STEPWISE_DIRECTIVE = """## Step-wise control

Send one direct call to a live robot API method per cell. Use only literal arguments
(numbers, strings and containers). Use -1 for OPEN, 1 for CLOSE, and 0 for KEEP.
Wrap the call in `print(...)` to view its result. Use `robo.show(...)` directly for
image evidence. Keep any intermediate calculations in the conversation and send
the resulting literal values next.
"""

SPINE_DIRECTIVE = """## What to do first

Main line: **pick_and_place**

To move one object to one place, call `pick_and_place(...)` as your first manipulation
attempt. Collect the live observations needed for the call. Use the routine's verified
approach, descend, close, lift, carry, and release stages as a unit. Do not substitute
a hand-written sequence for that first transfer.

- Describe the target with prompts from the current image. Supply the destination
  `target_xy` from observation and build `Calibration` using the table height, reach
  envelope, and arm base positions in the operating manual. Pass measured values where
  available.
- Read the returned `Verdict`. A true `placed` means a fresh sighting confirmed that
  transfer. If it failed, `reason` and `evidence` identify the failed phase and its evidence.
- Call `pick_and_place` again with corrected parameters, use `acquire` or `transfer`
  to repair the affected stage, or stop and report what you observed. Use the supplied
  geometry, projection, verification, and recovery functions to preserve their checks.
- Confirm placement with a fresh observation after release. The evaluator judges the
  requested outcome independently of a skill's return value.
- The routine reserves steps for its phases and limits retries by the available budget.
  Decide when to change strategy or stop. Treat `State.truncated` as the end of the
  action port and report what you observed.
"""

PRECONDITIONED_SPINE_DIRECTIVE = """## What to do first

For rigid single-axis tabletop pick-and-place transfers, use `pick_and_place(...)`
as the default spine. Estimate `target_xy` from live observations and build
`Calibration` from the operating manual and measured values.

Compose stage and contact primitives directly when the observed geometry calls for
any of these motions:

- deformable or cloth manipulation
- non-prehensile pushing or sweeping
- in-hand multi-axis 3D reorientation into a constrained receptacle
- tight-clearance contact insertion or pressing

Use `locate_with_relook` to refresh the measured geometry, `acquire` and `transfer`
for applicable grasp and carry stages, `move_to` for free-space positioning, and
`robo.serve` for contact when available. Read the returned `Verdict` where provided
and verify the resulting state with a fresh observation. Treat `State.truncated`
as the end of the action port and report what you observed.
"""


def _signature(value: Any) -> str:
    try:
        return str(inspect.signature(value, eval_str=True))
    except (NameError, TypeError, ValueError):
        try:
            return str(inspect.signature(value))
        except (TypeError, ValueError):
            return "(...)"


def _describe(name: str, value: Any) -> str:
    doc = inspect.getdoc(value) or ""
    lines = [f"{name}{_signature(value)}", doc]
    if isinstance(value, type):
        for member, attr in vars(value).items():
            if member.startswith("_"):
                continue
            if isinstance(attr, property):
                lines.append(f"{name}.{member}: {inspect.getdoc(attr) or 'read-only property'}")
            elif callable(attr) or isinstance(attr, (classmethod, staticmethod)):
                method = getattr(value, member)
                lines.append(f"{name}.{member}{_signature(method)}")
                if method_doc := inspect.getdoc(method):
                    lines.append(method_doc)
    return "\n".join(lines)


def render_api(robot: Any, members: Sequence[str]) -> str:
    lines = [inspect.getdoc(type(robot)) or ""]
    for name in members:
        doc_owner = getattr(type(robot), name)
        if isinstance(doc_owner, property):
            lines.append(f"robo.{name}: {inspect.getdoc(doc_owner) or ''}")
            continue
        value = getattr(robot, name)
        lines.append(_describe(f"robo.{name}", value) if callable(value)
                     else f"robo.{name} = {value!r}")
    lines.append("### Robot result schemas")
    lines.extend(_describe(value.__name__, value) for value in robot.RESULT_TYPES)
    return "\n\n".join(lines)


def build_prompt(
    spec: EpisodeSpec,
    robot: Any,
    members: Sequence[str],
    *,
    spine: Mapping[str, Any] | None = None,
    runtime: str = "codex",
    max_turns: int = 100,
    stepwise: bool = False,
    spine_policy: Literal["none", "strict", "preconditioned"] = "preconditioned",
) -> str:
    manual = (files(__package__) / "prompts" / "operating_manual.md").read_text("utf-8")
    sections = [
        CONTRACT.strip(),
        (
            CODEX_INTERFACE.strip() + f"\nYou can execute up to {max_turns} Python cells. "
            "Observation and computation cells also count."
            if runtime == "codex" else TEXT_INTERFACE.strip()
        ),
        manual.strip(),
        "## Live robot API\n" + render_api(robot, members),
    ]
    if stepwise:
        sections.append(STEPWISE_DIRECTIVE.strip())
    if spine and spine_policy != "none":
        from ..evidence import Gate

        directive = (
            PRECONDITIONED_SPINE_DIRECTIVE if spine_policy == "preconditioned" else SPINE_DIRECTIVE
        )
        sections.extend((
            directive.strip(),
            "## Built-in mechanism spine\n" + "\n\n".join(
                _describe(name, value) for name, value in spine.items()
            ),
            "### Supporting evidence type\n" + _describe("Gate", Gate),
        ))
    sections.append(f"## Detail Description\n{spec.detailed_instruction}")
    return "\n\n".join(sections)
