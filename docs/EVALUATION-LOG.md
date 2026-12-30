# LongRua-Mech Open Development & Evaluation Log (Agent Track §5)

> **Scope & Sanitization (§5)**: This document discloses the frozen development history, compliance remediation, voluntary §3 withdrawal of `d65c523`, verification receipts, and archived evaluation logs of **LongRua-Mech** on the RoboDojo Agent Track (`arx_x5`, `action_type: joint`, `num_envs: 1`, `seed: 0`, 46 scored ledgers / 1,700 episodes, Open excluded). Complete git history is preserved without rewriting. It contains zero hidden ground truth, zero privileged evaluator internals, and zero credentials or infrastructure secrets.

---

## 1. Frozen Release & Development History

Every release below uses a single task-agnostic prompt prefix, zero task/seed/layout branching, and stateless per-episode execution. All physical parameters are derived from robot specifications and first principles ([`docs/PARAMETER-PROVENANCE.md`](PARAMETER-PROVENANCE.md)) rather than per-task tuning.

| Release Tag | Base Commit | Model / Effort | Scope & General Component Changes | Status |
| --- | --- | --- | --- | --- |
| `freeze/freeze08-20261208` | `e700351` | `gpt-6.2-sol @ xhigh` | Initial 5-layer frozen runtime (`preconditioned` spine, `25 Hz` contact servo, shadow-only multi-view wrist refinement, dual observation allowlist). | Historical baseline (superseded) |
| `freeze/freeze08-astra63-20261215` | `872e05a` | `gpt-6.3-astra @ high` | Model-agnostic `validate_deployment_freeze` (`allow_undeclared_model=True` default) and `deploy.yml` configured with `gpt-6.3-astra @ high` (initial submission default prior to any `xhigh` comparison). | Superseded (read `TASK_ENV.step_lim`) |
| **`freeze/freeze08-astra63-20261222`** | **`2b852a0`** | **`gpt-6.3-astra @ high`** | **Active Official Submission (pure compliance remediation)**: committed `2026-12-22 15:09 +0800` strictly prior to any post-`step_lim` RoboDojo rollout. Completely removes all `TASK_ENV.step_lim`, `step_limit`, and remaining-step reads/forwarding across `deploy.py`, `protocol/`, `runtime/`, `mechanisms/`, `evidence/`, and prompts; adds permanent static AST/regex bans in `compliance_gate.py`; replaces tabletop noun list with generic surface-modifier allowlist and clarifies inherited upstream kinematics comments. Retains existing self-counted `[budget: step N]` odometer and existing `path="joint"` support with zero rollout-feedback modifications. | **Active Frozen Submission** |
| `freeze/freeze08-astra63-20261224` | `d65c523` / `2cd10d2` | `gpt-6.3-astra @ high` | Added four task-agnostic pacing modifications (`preview_move`, expanded `path="joint"` guidance, `[pace: +Δ]` footer, `AUTO_MAX_SERVO_STEPS = 60`) after running a 295-episode local diagnostic on `2b852a0`. | **Withdrawn from Official Submission (§3)** |

---

## 2. Voluntary Withdrawal of `d65c523` / `20261224` under Agent Track §3

1. **What occurred**: After committing `2b852a0` (`freeze/freeze08-astra63-20261222`) to remove all `TASK_ENV.step_lim` reads, we ran a 295-episode local RoboDojo check (which was also confounded by intermittent mixed-model routing on an internal relay) and observed elevated `action_port_closed` failures. On `2026-12-22 17:37 +0800`, we committed `d65c523` adding four task-agnostic step-pacing modifications (`preview_move`, `path="joint"` guidance, `[pace: +Δ]` footer, `AUTO_MAX_SERVO_STEPS = 60`) and ran a 1,700-episode local self-test (`2cd10d2`).
2. **Compliance review outcome**: Although `d65c523` contained zero task/layout branching, RoboDojo Agent Track §3 prohibits modifying prompts, harnesses, tools, or parameters based on local rollout feedback, explicitly noting that *"aggregating feedback across multiple tasks or layouts does not create an exception."*
3. **Remediation executed (Option 2, confirmed with Committee)**:
   - Preserved complete public git history without rewriting or force-pushing (§5);
   - Reverted all runtime code, prompts, tests, `docs/PARAMETER-PROVENANCE.md`, and `integrations/xpolicylab/LongMech/` on `main` **byte-for-byte** to pre-rollout commit **`2b852a0`** (`git diff 2b852a0 -- src tests docs/PARAMETER-PROVENANCE.md integrations/xpolicylab/LongMech` is empty);
   - Pinned `integrations/xpolicylab/LongMech/install.sh` and XPolicyLab PR #292 strictly to annotated tag **`freeze/freeze08-astra63-20261222`** (exact commit `2b852a04d11ea54c4794cda3d2e433af2cd320e8`);
   - Frozen `2b852a0` without any further rollout-feedback tuning to proceed directly to official RoboDojo evaluation.

---

## 3. Active Submission Verification Receipts (`freeze/freeze08-astra63-20261222` / `2b852a0`)

- **Immutable commit & tag**: `2b852a04d11ea54c4794cda3d2e433af2cd320e8` (`freeze/freeze08-astra63-20261222`), committed `2026-12-22 15:09:49 +0800` strictly before any post-`step_lim` RoboDojo evaluation rollout.
- **Exact diff from prior queued submission (`872e05a..2b852a0`)**: strictly limited to removing `TASK_ENV.step_lim` / `step_limit` / remaining-step forwarding, adding permanent AST/regex bans in `compliance_gate.py`, replacing the tabletop noun list with generic surface modifiers, and clarifying inherited upstream comments.
- **Automated compliance & verification gates passing on `2b852a0`**:
  - `ruff check .` — clean;
  - `PYTHONPATH=src python tools/check_boundary.py` — `Agent Track boundary OK`;
  - `PYTHONPATH=src python -m longmech.runtime.freeze --deploy integrations/xpolicylab/LongMech/deploy.yml --require-locked` — locked (`gpt-6.3-astra`, `high`, SAM 3 SHA-256 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`);
  - `PYTHONPATH=src python -m pytest -q` — full unit, compliance, freeze, evidence, and synthetic test suite passing;
  - XPolicyLab `EVAL_ENV_TYPE=debug` (both plain and `DEBUG_OBS_ENCODED=1`) closed-loop wiring checks passing.

---

## 4. Archived Historical Self-Test Logs (§5 Transparency Only — Not Submitted)

The following local self-test records from superseded (`20261215`) and withdrawn (`20261224`) revisions are retained solely for open development transparency under §5 and do **not** represent the active submitted artifact (`freeze/freeze08-astra63-20261222` / `2b852a0`):

- **`freeze/freeze08-astra63-20261215` (`872e05a`, superseded — read `TASK_ENV.step_lim`)**: `gpt-6.3-astra @ high` achieved `88.27%` 4-Dim Avg SR / `90.43` Score (`698.0s`/ep) across 1,700 local episodes; a subsequent exploratory `xhigh` run achieved `88.44%` / `90.41` (`833.8s`/ep). The submission profile `deploy.yml` kept its original `2026-12-15` default `high` unchanged.
- **`freeze/freeze08-astra63-20261224` (`d65c523` / `2cd10d2`, withdrawn under §3)**: `gpt-6.3-astra @ high` achieved `86.52%` 4-Dim Avg SR / `88.42` Score (`610.1s`/ep; Micro `86.12%` / `88.27`, `1,464 / 1,700`; `0 / 1,717` forbidden horizon tokens; `46 latest timestamp folders, 0 mismatches`). Withdrawn from official submission due to post-rollout §3 timing of `d65c523`.

---

## 5. Explicit Agent Track Compliance Attestations (§1–§7) for Active Submission `2b852a0`

1. **Zero Evaluator Horizon / `step_lim` Access (§2, §6)**: Neither `deploy.py` nor any `longmech` module reads `TASK_ENV.step_lim`, `episode_step_limit`, `take_action_cnt`, or `episode_step`, nor forwards any step-budget estimate to the agent. Permanently enforced by `src/longmech/runtime/compliance_gate.py` (`_FORBIDDEN_EVALUATOR_BUDGET`) and `tests/test_compliance_boundary.py::test_step_limit_is_never_read_or_forwarded_from_evaluator`.
2. **Zero Extra RoboDojo Data Generated (§3)**: LongRua-Mech is strictly an evaluation-only, training-free, zero-demonstration agent runtime. Zero RoboDojo demonstration datasets, synthetic RoboDojo trajectories, or fine-tuning corpora were generated or consumed.
3. **Zero Post-`step_lim` Rollout-Feedback Iteration, RL, or RSI (§3)**: Commit `2b852a0` (`freeze/freeze08-astra63-20261222`) contains solely the requested `step_lim` removal and static compliance cleanup committed prior to any post-`step_lim` RoboDojo rollout. All post-rollout pacing edits (`d65c523`) have been completely reverted and withdrawn from the official submission.
