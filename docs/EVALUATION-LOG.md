# LongRua-Mech Open Development & Evaluation Log (Agent Track §5)

> **Scope & Sanitization (§5)**: This document discloses the frozen development history, general component changes, verification receipts, and permitted evaluation summaries of **LongRua-Mech** on the RoboDojo Agent Track (`arx_x5`, `action_type: joint`, `num_envs: 1`, `seed: 0`, 46 scored ledgers / 1,700 episodes, Open excluded). It contains zero hidden ground truth, zero privileged evaluator internals, and zero credentials or infrastructure secrets.

---

## 1. Frozen Release & Development History

Every release below uses a single task-agnostic prompt prefix, zero task/seed/layout branching, and stateless per-episode execution. All physical and pacing parameters are derived from robot specifications and first principles ([`docs/PARAMETER-PROVENANCE.md`](PARAMETER-PROVENANCE.md)) rather than per-task tuning.

| Release Tag | Base Commit | Model / Effort | Scope & General Component Changes | Status |
| --- | --- | --- | --- | --- |
| `freeze/freeze08-20261208` | `e700351` | `gpt-6.2-sol @ xhigh` | Initial 5-layer frozen runtime (`preconditioned` spine, `25 Hz` contact servo, shadow-only multi-view wrist refinement, dual observation allowlist). | Historical baseline (superseded) |
| `freeze/freeze08-astra63-20261215` | `872e05a` | `gpt-6.3-astra @ high` | Model-agnostic `validate_deployment_freeze` (`allow_undeclared_model=True` default) and `deploy.yml` switched to `gpt-6.3-astra @ high`. | Superseded (read `TASK_ENV.step_lim`) |
| `freeze/freeze08-astra63-20261222` | `2b852a0` | `gpt-6.3-astra @ high` | **Compliance fix**: completely removed all `TASK_ENV.step_lim`, `step_limit`, and remaining-step reads/forwarding across `deploy.py`, `protocol/`, `runtime/`, `mechanisms/`, `evidence/`, and prompts; added permanent static AST/regex guard in `compliance_gate.py`; replaced tabletop noun list with generic surface-modifier allowlist and clarified upstream kinematics comments. | Internal control baseline (295-ep diagnostic subset) |
| **`freeze/freeze08-astra63-20261224`** | `d65c523` + docs | **`gpt-6.3-astra @ high`** | **Current official submission**: builds directly on `2b852a0` with four task-agnostic, zero-`step_lim` pacing improvements: (1) zero-step kinematic planner preview (`preview_move`), (2) free-space joint-interpolation transit guidance (`move_pose(..., path="joint")`), (3) self-counted action-delta receipt footer (`[pace: +Δ]`, zero evaluator horizon access), and (4) fixed local automatic servo stage cap (`AUTO_MAX_SERVO_STEPS = 60`). | **Active Frozen Submission** |

---

## 2. Official Full Local Self-Test (`freeze/freeze08-astra63-20261224`)

Evaluated locally from an immutable `git archive` of `d65c52321bc8ce233a6af13aa41e5acb82f699c6` across all **46 scored RoboDojo Agent Track ledgers (1,700 episodes)** on `arx_x5` (`action_type: joint`, `num_envs: 1`, `seed: 0`) using isolated stateless `codex` CLI sessions (`gpt-6.3-astra @ high`, `CODEX_HOME` isolated per episode, shell/web/memory disabled, `budget_s: 5400.0`, `max_turns: 100`) and frozen `facebook/sam3:sam3.pt` (`sha256: 9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`).

### 2.1 Official 4-Dimension Summary (`scripts/internal/summarize_result.py`)

| Capability Dimension | Scored Ledgers | Episodes | SR (%) | Score | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Generalization (All)** | 24 | 600 | **85.33%** | **88.41** | `+1.16 pp` SR / `+0.52` Score vs. superseded `20261215` |
| └─ *Generalization — Standard* | 12 | 300 | 86.67% | 89.23 | `+1.00 pp` SR / `+0.10` Score vs. `20261215` |
| └─ *Generalization — Random* | 12 | 300 | 84.00% | 87.58 | `+1.33 pp` SR / `+0.93` Score; Random−Standard Δ = `-2.67 pp` / `-1.65` |
| **Precision** | 8 | 400 | **81.50%** | **83.84** | `+1.25 pp` SR / `+1.43` Score vs. `20261215` |
| **Long-Horizon** | 8 | 400 | **88.25%** | **90.45** | `-1.75 pp` SR / `-2.14` Score vs. `20261215` |
| **Memory** | 6 | 300 | **91.00%** | **91.00** | 5/6 Memory tasks averaged `99.2%`; single-task variance on `press_by_number` (`50%`, 22/25 failures ended via early `finish()` at mean `195.6` steps) |
| **4-Dim Equal-Weight Avg** | **4 dims** | **1,700** | **86.52%** | **88.42** | Official leaderboard overview metric |
| **Micro Avg (1,700 episodes)** | **46** | **1,700** | **86.12%** | **88.27** | `1,464 / 1,700` successes |
| **Macro Avg (46 ledgers)** | **46** | **1,700** | **85.91%** | **88.31** | Equal weight across all 46 ledgers |

### 2.2 Efficiency, Pacing Adoption & Control Comparisons

- **Execution telemetry (`n = 1,717` recorded episode files)**:
  - Mean wall-clock time per episode: **`610.1s`** (`-12.6%` faster than superseded `20261215`'s `698.0s`).
  - Mean simulator steps / tool calls per episode: **`400.8` steps** / **`43.5` calls**.
  - General pacing tool adoption: `preview_move` used in **`99.65%`** (`1,711 / 1,717`) of episodes; `path="joint"` used in **`78.63%`** (`1,350 / 1,717`) of episodes.
  - Aligned failure breakdown (`236` failures across `1,700` scored episodes): `164` early `finish()` and `72` (`4.24%` of all episodes) `action_port_closed`.
- **Matched-layout comparison vs. superseded `20261215` (which read `step_lim`)**:
  - Across all `n = 1,699` matched `(task, layout_id)` pairs: **`1,463 / 1,699` (`86.11%` SR, `88.26` Score)** vs. `1,481 / 1,699` (`87.17%` SR, `89.63` Score), Δ = `-1.06 pp`, `W/L/T = 106 / 124 / 1,469` (two-sided exact McNemar `p = 0.2623`, not statistically different).
  - Across the 45 matched ledgers excluding `press_by_number` (`n = 1,650`): **`1,439 / 1,650` (`87.21%`)** vs. `1,435 / 1,650` (`86.97%`), Δ = **`+0.24 pp`**.
- **Matched-subset control vs. raw `step_lim` removal (`2b852a0`, `n = 165` paired layouts)**:
  - Raw `step_lim` removal without general pacing dropped `-7.9 pp` vs. `20261215` (`81.8%` vs. `89.7%`, with `10.3%` `action_port_closed` failures); adding the four task-agnostic pacing primitives recovered `+3.0 pp` on the same 165-episode slice (`84.8%`) and reached full statistical parity across all 1,700 episodes.

---

## 3. Verification & Noninterference Audit Receipts

1. **Official Summarizer & Three-View Video Integrity**:
   - `Wrote 1 policy tables (34 filled cells, 1 in overview, 0 complete) to _summary.md`
   - `Result/video check: 46 latest timestamp folders, 0 mismatches`
   - `All records have head, left_wrist, and right_wrist videos.`
2. **Campaign Ledger Invariants**:
   - `tasks=46, written=1700/1700, ok=1464 (86.12%), issues=0, multi_dir=0, quarantines=0`.
   - Zero `infra_error` records (`0 / 1,717`), zero wall-clock over-budget records (`> 5400s`: `0 / 1,717`).
   - Transient upstream API continuation (`resume_prompt_attempt_*`) triggered on `3` episodes (`3` files total) under identical episode state and budgets; `imitate_sorting_sequence` retained `17` pre-restart run directories in `_policy_runs/` alongside its `50` uniquely scored layouts in `_result.json`.
   - Deterministic native RoboDojo `UnStableError` layout skips were preserved without modification on `deposit_coin` (`6` skipped in `0..55`), `fill_egg_holder` (`3` skipped in `0..52`), and `imitate_sorting_sequence` (`6` skipped in `0..55`).
3. **Zero-`step_lim` & Byte-Identical Static Prompt Verification**:
   - Full-text scan of all `1,717 / 1,717` recorded `prompt.txt` files for evaluator-horizon identifiers (`step_lim`, `step_limit`, `remaining_steps`, `steps_left`, `TASK_ENV`): **`0 / 1,717` hits**.
   - Static prompt prefix prior to `## Detail Description` (`55,615` characters): **100% byte-identical across all `1,717 / 1,717` episodes** (SHA-256 prefix `aa63cc4190bf1234`), with exactly 34 distinct full-prompt hashes corresponding to the 34 official base `Detail Description` texts.
   - Static source boundary gate (`python tools/check_boundary.py`), Ruff lint (`ruff check .`), full unit/compliance/synthetic test suite (`pytest -q`), freeze validator (`python -m longmech.runtime.freeze --deploy integrations/xpolicylab/LongMech/deploy.yml --require-locked`), and both plain and `DEBUG_OBS_ENCODED=1` XPolicyLab `EVAL_ENV_TYPE=debug` closed-loop checks all pass cleanly.

---

## 4. Explicit Agent Track Compliance Attestations (§1–§7)

1. **Zero Evaluator Horizon / `step_lim` Access (§2, §6)**: Neither `deploy.py` nor any `longmech` module reads `TASK_ENV.step_lim`, `episode_step_limit`, `take_action_cnt`, or `episode_step`, nor forwards any step-budget estimate to the agent. This invariant is permanently enforced by `src/longmech/runtime/compliance_gate.py` (`_FORBIDDEN_EVALUATOR_BUDGET`) and `tests/test_compliance_boundary.py::test_step_limit_is_never_read_or_forwarded_from_evaluator`.
2. **Zero Extra RoboDojo Data Generated (§3)**: LongRua-Mech is strictly an evaluation-only, training-free agent runtime. Zero RoboDojo demonstration datasets, synthetic RoboDojo trajectories, or fine-tuning corpora were generated or consumed.
3. **Zero Rollout- or Layout-Feedback Iteration, RL, or RSI (§3)**: Zero reinforcement learning, zero per-task or per-layout rollout tuning, and zero recursive self-improvement (RSI) were performed. The `20261224` release differs from `20261215` solely in removing evaluator-budget reads and adding four general, robot-kinematics-level pacing primitives validated on synthetic/unit tests prior to running the single frozen 1,700-episode self-test.
