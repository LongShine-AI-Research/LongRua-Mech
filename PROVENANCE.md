# Provenance & Independence Inventory (`LongRua-Mech`)

This document provides a transparent, module-by-module provenance record for **LongRua-Mech** (`longmech`), in accordance with Apache License 2.0 §4 and RoboDojo Agent Track disclosure requirements.

## 1. Independent Team & Architectural Separation

- **Project & Maintainers**: LongRua-Mech is independently developed, architected, and maintained by the LongRua-Mech team (distinct from the PyRUA-Lean team).
- **Architectural Thesis (RUA 2.0 — Contract-Governed RUA)**:
  Rather than treating an LLM as an unverified Python script author against raw simulator primitives, LongRua-Mech separates **policy agency** (high-level program orchestration) from **physical accountability** (typed evidence verification, non-overridable host guards, calibrated multi-view measurement, contact-gated servoing, and ledger-verified evaluation).

## 2. Module-by-Module Boundary Table

| Package / Directory | Origin Status | Architectural Role & Originality |
|---|---|---|
| `src/longmech/evidence/` | **Original (LongRua-Mech)** | First-class 4-layer judge algebra (`Calibration`, `Sighting`, `Gate`, `Verdict`, `Outcome`, `EpisodeMemory`), calibration verification, and typed custody. |
| `src/longmech/mechanisms/` | **Original (LongRua-Mech)** | Built-in task-agnostic manipulation spine (`pick_and_place`/`acquire`/`transfer`), benchmark-agnostic 8-op contact contract (`contact/`), and host-side contact-gated servo (`serve`). Zero task constants. |
| `src/longmech/runtime/` | **Substantially Re-architected** | Contract-governed execution engine, AST sandbox, non-overridable host guards (env/policy pinned, removed from agent tool schema), budgeted recovery with phase reserve, and static compliance boundary gate. |
| `src/longmech/protocol/robodojo/` | **Refactored + Original Upgrades** | Typed RoboDojo device backend with original sub-millimeter multi-view localization fixes (independent ray triangulation, wrist camera mapping, visual-hull z-bias elimination, plane/covariance modules). Low-level IK/projection conventions adapted from Apache-2.0 open-source utilities. |
| `src/longmech/agent/` | **Re-architected** | Unified single-source-of-truth `AgentConfig` (eliminating silent `reasoning_effort` divergence), zero-leak prompt assembly (Detail Description only), and provider wire adapters. |
| `src/longmech/ctl/` | **Original (LongRua-Mech)** | Verifiable distributed evaluation control plane (`MechCtl`) enforcing ledger invariants (`I1–I4, I9, V5–V7`): atomic container leases, single-ledger truth, manifest counter reconstruction, safe per-run cache cleanup, and NDC mitigation. |
| `integrations/xpolicylab/LongMech/` | **Rebuilt Clean** | Strict Agent Track compliant XPolicyLab adapter: whitelisted observation envelope (no `task_name`/`eval_seed`/`layout` leakage to policy), no evaluator `success` mutation, and one-way evaluation logging. |

## 3. Module-Level Attribution

The following modules contain portions adapted from PyRUA-Lean (Copyright 2026
PyRUA-Lean Contributors, Apache-2.0). LongRua-Mech Contributors adapted
`kinematics.py`, `sight.py`, and `sam3_local.py` with minimal packaging/interface
modifications, and substantially refactored and extended `tools.py` and `robot.py`
in 2026. Each module retains explicit attribution in its source header.

| Module in `src/longmech/protocol/robodojo/` | Modification Level | Adapted material |
|---|---|---|
| `kinematics.py` | Minimal interface adaptation | ARX-X5 forward and inverse kinematics and tool frame conventions |
| `sight.py` | Minimal interface adaptation | Camera projection and RGB geometry conventions |
| `sam3_local.py` | Minimal interface adaptation | Local SAM 3 RGB mask segmentation wrapper |
| `tools.py` | Substantially refactored & extended | RGB primitives, motion sequencing, and measured gripper feedback (low-level ARX-X5 jaw-aperture affine fit `GRIP_ZERO_M`/`GRIP_SPAN_M`/`HOLD_MIN_OPENING`, `OPEN_FOR_HALF_TURN`, and coaxial slice completion constants `ROUND_*`/`ROUGH_MATCH` are inherited unchanged from `DAGroup-PKU/PyRUA-Lean@3cb319e` with zero evaluation-replay retuning) |
| `robot.py` | Substantially refactored & extended | Robot-facing primitive signatures, custody ledger, and servo integration |

The following modules inside `src/longmech/protocol/robodojo/` are original to
LongRua-Mech (not derived from PyRUA-Lean): `refine.py` (multi-view wrist local
feature refiner), `measure.py`, `covariance.py`, `plane.py`, `vh.py`, `servo.py`
(`RoboDojoContactBackend`), `sam3_remote.py` (loopback PNG/JSON SAM 3 HTTP client
compatible with `sam3_local.Segmented`), and rebuilt XPolicyLab/native bridges
(`native.py`, `xpolicylab_bridge.py`, `xpolicylab_robodojo.py`,
`xpolicylab_robodojo_rgb.py`).

The operating manual distils generic robot and camera conventions from the
upstream RoboDojo RGB guide. The spine prompt adapts the generic execution
directive from the upstream harness manifest. LongRua-Mech implements the MCP
and episode lifecycle against its own action port, sandbox, and custody ledger.

## 4. Removed Legacy Components (Zero-Carryover Policy)

- **Zero `rpent` coupling**: All `rpent_*` backends, `--rpent-root`, and `evaluation/rpent.py` are excluded (`grep -ri rpent src/ == 0`).
- **Zero unrelated simulator robot classes**: Per-simulator legacy classes (`libero.py`, `robocasa.py`, `robotwin.py`) are excluded from core runtime.
- **Zero task-specific knowledge / external distilled harnesses**: No per-task prompts, no checker tolerances, no offline single-task scripts, and no external `research/` experience-harness mounts.
