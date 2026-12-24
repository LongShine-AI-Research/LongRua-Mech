# LongRua-Mech Official Compliance Audit Dossier (RoboDojo Agent Track)

> **Scope & Separation**: This document is the code-repository compliance and audit dossier for RoboDojo Agent Track submission and XPolicyLab PR review. It is physically separated from the academic technical report (`paper/`). Every claim below maps directly to verifiable source files, static boundary gates, and automated tests in this repository.

---

## 1. Submission Identity & Evaluation Scope

- **System & Official Leaderboard Entry**: `LongRua-Mech` (Python package `longmech` `0.1.0`; XPolicyLab adapter path `integrations/xpolicylab/LongMech/` with `policy_name: LongMech`).
- **Embodiment & Protocol**: Dual-arm `arx_x5`, joint-space control (`action_type: joint`), single-environment websocket server (`protocol: ws`, `num_envs: 1`, `eval_batch: false`).
- **Official Benchmark Scope**:
  - **Scored Agent Track dimensions (4 dimensions)**: Generalization (`Standard` + `Random`, 24 ledgers / 600 episodes), Precision (8 ledgers / 400 episodes), Long-Horizon (8 ledgers / 400 episodes), and Memory (6 ledgers / 300 episodes) — **34 official tasks / 46 scored ledgers / 1,700 episodes**.
  - **Excluded dimension**: Open (8 tasks / 400 episodes) is not scored on the RoboDojo Agent Track leaderboard and is excluded from the frozen full-evaluation queue.
- **License & Upstream Provenance**: Licensed under Apache-2.0. Modules partially adapted from upstream Apache-2.0 robot kinematics/perception utilities carry exact module-level attribution headers (`src/longmech/protocol/robodojo/{kinematics,sight,sam3_local,tools,robot}.py`), enforced by `src/longmech/runtime/compliance_gate.py`.

---

## 2. RoboDojo Committee Agent Track §1–§7 Compliance Mapping

| Provision | Committee Requirement | LongRua-Mech Mechanism & Evidence | Automated Verification |
| --- | --- | --- | --- |
| **§1. Official Task Specification** | Only task-conditioned natural language is the official `Detail Description` (`obs["extra_info"]["detailed_instruction"]`); generic system/runtime instructions must be identical across tasks with zero evaluator tolerances, checker logic, RSI summaries, or task hints. | `ObservationEnvelope.from_raw` (`src/longmech/protocol/types.py`) forwards only `extra_info.detailed_instruction`. `build_prompt` (`src/longmech/agent/prompt.py`) assembles a fixed static prompt (`CONTRACT`, interface contract, `operating_manual.md`, live robot API, and generic spine documentation) followed by `## Detail Description\n{spec.detailed_instruction}`. Every episode hashes the rendered prompt into `prompt_sha256` inside `episode_record.json`. | `tests/test_compliance_boundary.py::test_prompt_changes_only_in_official_detail_description`, `test_static_prompt_is_byte_identical_across_diverse_tasks_and_metadata`, and `python tools/check_boundary.py` (`_TOLERANCE` regex + AST string scan). |
| **§2. Permitted Information** | Positive allowlist across the entire system (agent, harness, tools, VLM, perception): official Detail Description, RGB images, robot proprioception, permitted camera intrinsics/extrinsics, action receipts, and general skill library/harness. No depth, hidden masks, actor poses, or scheduling metadata. | Positive-schema recursive allowlist in `ObservationEnvelope.from_raw` is applied symmetrically at **both** evaluator egress (`integrations/xpolicylab/LongMech/deploy.py` via `policy_observation`) and model ingress (`ComplianceGate.observation`). Whitelisted cameras are strictly `cam_head`, `cam_left_wrist`, and `cam_right_wrist` (color + intrinsics/extrinsics only). Multi-view wrist refinement (`refine_target`) uses exclusively those whitelisted cameras. | `tests/test_compliance_boundary.py::test_observation_whitelist_is_recursive_and_shape_checked` and `python tools/check_boundary.py`. |
| **§3. No RL or Evaluation-Feedback Iteration** | Zero RL or per-task iterative optimization from evaluation scores, failures, or trajectories; every episode starts from the same frozen artifact with empty episode-local memory; zero cross-episode leakage including concurrent episodes. | Single frozen deployment profile (`integrations/xpolicylab/LongMech/deploy.yml`) used identically across all 46 scored ledgers. `Model.reset()` (`integrations/xpolicylab/LongMech/model.py`) destroys and recreates `ActionBridge`, `NativeBackend`, `RoboDojoRobot`, `HostCustodyLedger`, `_locate_query_history`, and `_measured_heights`. Each Codex episode runs in a fresh `TemporaryDirectory` `CODEX_HOME` with `--ignore-user-config --ignore-rules --disable shell_snapshot --disable memories --disable external_agent_memory_import` (`src/longmech/agent/providers/codex_runtime.py`). All physical constants are derived from robot specs/first principles (`docs/PARAMETER-PROVENANCE.md`) and validated on clean-room synthetic geometry fixtures (`tests/synthetic/`). | `tests/test_compliance_boundary.py::test_model_reset_discards_query_height_and_custody_state`, `tests/synthetic/`, and `tests/runtime/test_freeze_config.py`. |
| **§4. General Skill Library, Harness, VLA, and VLM Use** | Reusable task-agnostic components only; task identity may select only the official Detail Description, never a workflow, memory, code path, or trajectory. | 43 generic built-in spine bindings (`src/longmech/mechanisms/spine.py`), unified `ContactBackend`-driven native-action-rate contact servo (`25 Hz` under RoboDojo sim; `src/longmech/mechanisms/contact/` + `src/longmech/protocol/robodojo/servo.py`), generic multi-view wrist local feature refiner (`src/longmech/protocol/robodojo/refine.py`, bound to generic `insert`/`press`), and geometry-typed `PlacementGuard` (`src/longmech/runtime/guards.py`, `SupportGeometry`: `planar`, `container`, `hanging`, `seated_insertion`). The `preconditioned` spine policy provides a generic prompt-level routing directive conditioned solely on observed physical geometry (not a host-side hard router). Zero task-name, `task_id`, `seed`, `layout`, or object-name branches exist anywhere in `src/` or `integrations/`. | `python tools/check_boundary.py` (scans all 54 official RoboDojo task identifiers, scheduling selectors `_SCHEDULING`, and forbidden legacy tokens across `src/` and `integrations/`). |
| **§5. Open Development and Evaluation Logs** | Publicly disclose versions of harness/model/API/code/config, general component changes, parameter provenance, and permitted evaluation execution records without hidden ground truth or privileged metadata. | Repository exposes full source, `docs/EVALUATION-LOG.md`, `docs/PARAMETER-PROVENANCE.md`, `docs/SUBMISSION-DOSSIER.md`, frozen `deploy*.yml` profiles, and per-episode UUID audit folders (`episode_record.json`, `prompt.txt`, `cells.jsonl`, `codex_events.jsonl`, `codex_stderr.txt`) under `LONGMECH_RESULT_DIR`. Records contain only permitted telemetry (`prompt_sha256`, `config`, `custody_summary`, `turns`, `calls`, `env_steps`, `elapsed_s`, `status`, `reason`). | `tests/test_compliance_boundary.py::test_codex_startup_enospc_records_infrastructure_error` and `tests/runtime/test_freeze_config.py`. |
| **§6. Observation and Execution Boundaries** | Actions execute only through official interface and consume evaluation steps normally; evaluator exclusively owns termination and scoring; policy cannot reset env, expand budgets, mutate `success`, or bypass host safety/custody guards. | Evaluator (`integrations/xpolicylab/LongMech/deploy.py`) exclusively drives `TASK_ENV.is_episode_end()` and `TASK_ENV.take_action(joint_action(...))`. `close_episode` transmits no payload. Sandboxed Python cells run with restricted builtins (`src/longmech/runtime/sandbox.py`), read-only spine bindings, and cannot override `HostCustodyLedger` or host-bound `PlacementGuard` (evaluated under strong Kleene `KLEENE_ORDER`: `false (refused) ≺ provisional ≺ true (pass)`). Static AST gate forbids `_OUTCOME_HOOKS`, mutating `success`, or importing `evaluation`/`ctl` in policy modules. | `python tools/check_boundary.py`, `tests/test_compliance_boundary.py::test_source_gate_rejects_boundary_regressions`, `tests/test_compliance_boundary.py::test_sandbox_supports_evidence_and_recovery_cell_language`, `tests/evidence/`, `tests/test_guards.py`, and `tests/synthetic/test_synthetic_guards.py`. |
| **§7. Submission and Disclosure Requirements** | Disclose callable API/model snapshot/checkpoint, source code & configs, dependency environment, reproducible commands, general skill inventory, external assets, and `3 × 8 × 1` concurrency readiness. | Full disclosure in Sections 3–7 below: exact model IDs, snapshot env contract, pricing table, SAM 3 asset source + SHA-256 verification CLI (`python -m longmech.runtime.freeze`), `install.sh` / `download_assets.sh` / `eval.sh` scripts, and independent per-episode stateless workers compatible with `3 × 8 × 1` concurrent evaluation. | `python -m longmech.runtime.freeze --deploy integrations/xpolicylab/LongMech/deploy.yml --require-locked --verify-checkpoint` and `tests/runtime/test_freeze_config.py`. |

---

## 3. External Model Snapshot, Effort & API Pricing Declaration

All policy evaluations use stateless per-episode sessions over the Responses API (`wire_api="responses"`) via the isolated Codex CLI runtime (`runtime: codex`) or compatible OpenAI Responses/Chat gateway. Cross-episode memory, shell execution, browser/computer use, web search, user configs, and external memory imports are explicitly disabled (`src/longmech/agent/providers/codex_runtime.py`).

| Model ID (`api_model_id`) | Role | Snapshot Pinning Contract | Reasoning Effort Settings | Input USD / 1M | Cached Input USD / 1M | Output USD / 1M |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `gpt-6.3-astra` | Primary frozen submission (`deploy.yml`) & ablations | `freeze.api_model_id: gpt-6.3-astra`, `freeze.model_snapshot` (`${LONGMECH_MODEL_SNAPSHOT}`) | `high` (submission default); `low`, `medium`, `high`, `xhigh` | per provider tariff | per provider tariff | per provider tariff |
| `gpt-6.2-sol` | Historical frozen baseline & Exp-4 Pareto comparison | `freeze.api_model_id: gpt-6.2-sol`, `freeze.model_snapshot` (concrete dated snapshot string or `${LONGMECH_MODEL_SNAPSHOT}`) | `xhigh` (baseline default); `medium`, `high`, `xhigh` | `$2.00` | `$0.10` | `$10.00` |

**Direct USD Cost Formula** (implemented in `longmech.runtime.freeze.estimate_episode_cost_usd`):

$$\text{Cost}_{\text{USD}} = \frac{(N_{\text{in}} - N_{\text{cached}}) \cdot r_{\text{in}} + N_{\text{cached}} \cdot r_{\text{cached}} + N_{\text{out}} \cdot r_{\text{out}}}{10^6}$$

where $N_{\text{in}}$ is total input tokens reported by the Responses API (`usage.input_tokens`), $N_{\text{cached}} \le N_{\text{in}}$ is cached input tokens (`usage.input_tokens_details.cached_tokens`), and $N_{\text{out}}$ is total output tokens including reasoning tokens (`usage.output_tokens`).

**Snapshot Pinning Rule**: Before any official frozen run, the exact server-side model snapshot string (or canonical API model ID when the gateway does not expose dated sub-versions, e.g. `gpt-6.2-sol` paired with live `probe_model` request `response_id` receipts and UTC episode timestamps) MUST be locked in `freeze.model_snapshot` or exported via `LONGMECH_MODEL_SNAPSHOT`. Mutable tags without exact matching attestation are rejected by `python -m longmech.runtime.freeze --require-locked`.

**Exp-4 Cost Accounting Rule**: Every Exp-4 point requires complete 240/240 verified token usage receipts (`input_tokens`, `cached_input_tokens`, `output_tokens`, `reasoning_output_tokens`). Official provider billing exports (`--billing`) are reconciled against token receipts and used whenever available (`provider_billing`); when a gateway provides token receipts without a per-episode billing export (as for `gpt-6.2-sol`), verified episode cost is computed deterministically via `estimate_episode_cost_usd` (`verified_token_tariff`). Exp-4 `xhigh` is sliced strictly on the pre-registered 240 matched `(task, layout_id)` pairs from frozen `Exp-1` (`full`).

---

## 4. SAM 3 External Perception Asset & SHA-256 Pinning Procedure

LongRua-Mech uses a single frozen open-weights segmentation model (**SAM 3**, `facebook/sam3`, checkpoint file `sam3.pt`) for RGB mask segmentation on whitelisted cameras (`cam_head`, `cam_left_wrist`, `cam_right_wrist`). It runs either in-process (`SAM3_CHECKPOINT_PATH`) or via a local loopback service (`LONGMECH_SAM3_URL`) hosting the exact same pinned weight file.

- **Asset Provenance**: Hugging Face repository `facebook/sam3`, artifact `sam3.pt`, retrieved via `integrations/xpolicylab/LongMech/download_assets.sh`:
  ```bash
  hf download facebook/sam3 sam3.pt --local-dir integrations/xpolicylab/LongMech/checkpoints
  ```
- **Honest Unpinned Sentinel Policy**: If a repository checkout is prepared on a workstation that does not hold the multi-gigabyte `sam3.pt` weight file locally, `freeze.sam3_checkpoint_sha256` MUST contain the explicit sentinel `UNPINNED_RUN_LOCK_BEFORE_FREEZE` — **never a fabricated or placeholder hex string**.
- **Attested Bridge Service (`launch/cluster/sam3_attested.py`)**: When using an external SAM 3 service, the evaluation harness connects to the attested SAM 3 loopback bridge (`http://127.0.0.1:18304`), which verifies `/proc/<pid>` binary/script immutability and exposes the running checkpoint SHA-256 via `/health` prior to every frozen launch.
- **Pre-Launch Hash Lock Procedure (Mandatory Before Official Freeze)**:
  1. Download or locate the exact `sam3.pt` weight file on the evaluation host:
     ```bash
     bash integrations/xpolicylab/LongMech/download_assets.sh
     ```
  2. Compute the true 64-character lowercase SHA-256 digest:
     ```bash
     sha256sum integrations/xpolicylab/LongMech/checkpoints/sam3.pt
     # or via the built-in verifier:
     python -m longmech.runtime.freeze --hash integrations/xpolicylab/LongMech/checkpoints/sam3.pt
     ```
  3. Record the resulting 64-hex digest in `freeze.sam3_checkpoint_sha256` across `integrations/xpolicylab/LongMech/deploy*.yml` (or export `SAM3_CHECKPOINT_SHA256=<64-hex>` in the immutable launch manifest).
  4. Verify both lock completeness and on-disk byte integrity before starting the policy server:
     ```bash
     python -m longmech.runtime.freeze \
       --deploy integrations/xpolicylab/LongMech/deploy.yml \
       --require-locked \
       --verify-checkpoint
     ```
     Any digest mismatch, missing checkpoint, or remaining `UNPINNED_RUN_LOCK_BEFORE_FREEZE` sentinel terminates immediately with a non-zero exit code (`FreezeVerificationError`).

---

## 5. Deployment Profiles, Environment Contract & `policy_name` Hygiene

All deployment profiles under `integrations/xpolicylab/LongMech/` execute the exact same `longmech` package and `Model` entrypoint, differing only in explicit configuration flags under `agent:` and corresponding freeze pins under `freeze:`.

### 5.1 Profile Matrix

| Profile File | Role | Model & Effort | `spine_policy` | `builtin_spine` | `host_guards` | `enable_servo_tools` | `enable_refinement` | Purpose |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `deploy.yml` | **Official Submission** | `gpt-6.3-astra` / `high` | `preconditioned` | `true` | `false` | `true` | `true` | Full frozen `freeze/freeze08-astra63-20261224` LongRua-Mech submission (preconditioned spine directive, host custody & self-counted `[pace: +Δ]` step accounting with zero evaluator horizon/`step_lim` access, zero-step `preview_move` & `path="joint"` transit guidance, native-action-rate contact servo [25 Hz in RoboDojo sim, `AUTO_MAX_SERVO_STEPS = 60`], shadow-only multi-view wrist refinement telemetry; opt-in binding `PlacementGuard` via `host_guards: true` or `LONGMECH_RELEASE_GUARD=1`; SAM 3 SHA-256 locked to `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`). |
| `deploy.none.yml` | Ablation | `gpt-6.2-sol` / `xhigh` | `none` | `false` | `false` | `true` | `true` | No-spine ablation (Exp-2 `No-Spine` arm; spine disabled, host & refinement held fixed). |
| `deploy.strict.yml` | Ablation | `gpt-6.2-sol` / `xhigh` | `strict` | `true` | `false` | `true` | `true` | Mandatory-spine ablation (Exp-2 `Mandatory Spine` arm; tests geometry bifurcation vs `preconditioned`). |
| `deploy.advisory.yml` | Ablation | `gpt-6.2-sol` / `xhigh` | `preconditioned` | `true` | `false` | `true` | `false` | Advisory-only guard ablation (`LONGMECH_ADVISORY_GUARDS="1"` in `pinned_env` vs `guards-only`, both with `enable_refinement: false`). |
| `deploy.clean.yml` | Compat alias | `gpt-6.2-sol` / `xhigh` | `none` | `false` | `false` | `false` | `false` | Legacy no-spine parity alias (`builtin_spine: false`). |
| `deploy.high.yml` | Ablation | `gpt-6.2-sol` / `high` | `preconditioned` | `true` | `false` | `true` | `true` | `reasoning_effort: high` compute-amortization & wrist-refinement arm (Exp-2/3/4 shared point). |
| `deploy.v2.yml` | Compat alias | `gpt-6.2-sol` / `xhigh` | `preconditioned` | `true` | `false` | `true` | `true` | Pre-freeze v2 alias mirroring `deploy.yml`. |

### 5.2 Deterministic Runtime Environment Contract

Every profile declares `freeze.required_env` and `freeze.pinned_env` for reproducible frozen runs:

- **Required caller environment variables (`required_env`)**:
  - `OPENAI_API_KEY` (or the variable named in `LONGMECH_API_KEY_ENV`) — provider authentication.
  - `LONGMECH_MODEL_SNAPSHOT` — concrete provider model snapshot ID when `freeze.model_snapshot` uses `${LONGMECH_MODEL_SNAPSHOT}`.
  - `LONGMECH_RESULT_DIR` — writable directory for per-episode UUID audit records.
- **Deterministic pinned runtime defaults (`pinned_env`)**:
  - `EVAL_ENV_TYPE="sim"` — production simulation mode (not debug hold).
  - `LONGMECH_PICTURES_BEHIND="0"` — frame-to-proprioception alignment (set `"1"` only if evaluator specifies 1-step delayed RGB).
  - `PYTHONHASHSEED="0"` — deterministic Python hash ordering within episode cells.
  - `TOKENIZERS_PARALLELISM="false"` — deterministic single-threaded tokenizer behavior.
  - `CUBLAS_WORKSPACE_CONFIG=":4096:8"` — deterministic cuBLAS workspace for local SAM 3 inference.
  - `LONGMECH_API_KEY_ENV="OPENAI_API_KEY"` — explicit credential env binding.

### 5.3 `policy_name` Hygiene Rules for XPolicyLab

1. **Official submission directory**: `XPolicyLab/policy/LongMech/` MUST keep `policy_name: LongMech` in `deploy.yml` and MUST launch exclusively with `deploy.yml` (default of `setup_eval_policy_server.sh`).
2. **Ablation isolation**: `eval.sh` derives `policy_name="$(basename "$script_dir")"` when registering the server with XPolicyLab. When running ablation profiles (`deploy.none.yml`, `deploy.strict.yml`, `deploy.advisory.yml`, `deploy.high.yml`), either:
   - pass `LONGMECH_DEPLOY_CONFIG=/path/to/deploy.<arm>.yml` with a distinct `LONGMECH_RESULT_DIR` per arm (keeping `policy_name: LongMech` matching the `LongMech/` directory), **or**
   - copy the adapter into an isolated directory named `XPolicyLab/policy/LongMech_<arm>/` and update `policy_name: LongMech_<arm>` in that isolated copy's YAML so XPolicyLab never collides or overwrites ledgers between arms.
3. **Zero cross-contamination**: Never mix ablation logs into the official submission `LONGMECH_RESULT_DIR` or official XPolicyLab evaluation ledger directory.

---

## 6. Clean Freeze Commit Protocol

Before opening the official XPolicyLab submission PR or launching a frozen evaluation campaign, execute these steps in exact order:

1. **Lock external assets & model snapshots**:
   - Compute the real `sam3.pt` SHA-256 on the target evaluation host (`python -m longmech.runtime.freeze --hash integrations/xpolicylab/LongMech/checkpoints/sam3.pt`) and pin `freeze.sam3_checkpoint_sha256`.
   - Record the concrete provider snapshot ID in `freeze.model_snapshot` (or verify `LONGMECH_MODEL_SNAPSHOT` in the signed launch manifest).
2. **Run all static, boundary, freeze, and unit verification gates**:
   ```bash
   ruff check src tests tools
   python tools/check_boundary.py
   python -m longmech.runtime.freeze \
     --deploy integrations/xpolicylab/LongMech/deploy.yml \
     --require-locked \
     --verify-checkpoint
   python -m pytest -q tests/test_compliance_boundary.py tests/runtime/test_freeze_config.py tests/runtime/test_provider_config.py
   python -m pytest -q tests/evidence/ tests/synthetic/
   python -m pytest -q
   ```
3. **Verify clean working tree & record immutable digests**:
   ```bash
   test -z "$(git status --porcelain)"
   git rev-parse HEAD
   sha256sum integrations/xpolicylab/LongMech/deploy.yml
   python -m longmech config --deploy integrations/xpolicylab/LongMech/deploy.yml
   ```
4. **Create annotated freeze tag**:
   ```bash
   git tag -a "freeze/robodojo-agent-track-$(date -u +%Y%m%d)" -m "Frozen LongRua-Mech submission"
   ```
5. **Freeze invariance**: From the tagged commit onward, perform **zero** edits to prompts, configs, mechanisms, guards, or model parameters for the duration of official evaluation. All results are archived read-only and summarized with official `robodojo.sh summarize` / `longmech metrics`.

---

## 7. Noninterference Audit Checklist for XPolicyLab PR Review

Reviewers auditing the XPolicyLab PR (`integrations/xpolicylab/LongMech/`) can verify compliance directly with the following checklist:

- [ ] **Ingress Observation Allowlist**: Confirm `integrations/xpolicylab/LongMech/deploy.py` passes every `TASK_ENV.get_obs()` through `policy_observation(...)` (`ObservationEnvelope.from_raw`) before `model_client.call(func_name="update_obs", ...)`, stripping `task_name`, `eval_seed`, `layout`, depth, masks, actor poses, and non-whitelisted cameras.
- [ ] **Symmetrical Model-Side Gate**: Confirm `ComplianceGate.observation` re-applies `ObservationEnvelope.from_raw` inside the policy process so privileged fields cannot enter even if an external caller injects them.
- [ ] **Byte-Identical Static Prompt Noninterference**: Run `pytest -q tests/test_compliance_boundary.py` and confirm the static prompt prefix before `## Detail Description` is 100% byte-identical across distinct tasks, seeds, layouts, and injected privileged metadata.
- [ ] **Zero Task/Object Branching & Zero Evaluator Leakage**: Run `python tools/check_boundary.py` and confirm exit code `0` (`Agent Track boundary OK`) with zero task identifiers, zero `_SCHEDULING` selectors, zero `_OUTCOME_HOOKS`, zero evaluator imports, and zero prohibited tolerance phrases across `src/` and `integrations/`.
- [ ] **Egress & Termination Noninterference**: Confirm `deploy.py` exclusively calls `TASK_ENV.is_episode_end()` and `TASK_ENV.take_action(joint_action(...))`, never reads internal evaluator attributes (`step_lim`, `episode_step_limit`, `take_action_cnt`, `episode_step`), and `close_episode` carries zero payload (no evaluator success/score feedback crosses to the policy server).
- [ ] **Episode Isolation & Cold Start**: Confirm `Model.reset()` reconstructs `ActionBridge`, backend, robot, custody ledger, and query/height caches from scratch, and `CodexRuntime` isolates every episode in a fresh temporary `CODEX_HOME` with memory/snapshot/shell/web tools disabled.
- [ ] **Non-Overridable Host Custody & Guards**: Confirm `EpisodeEngine` binds `HostCustodyLedger` outside sandboxed Python cell reach and binds `PlacementGuard` non-overridably whenever enabled via `host_guards: true` or `LONGMECH_RELEASE_GUARD=1` (with `freeze08` `deploy.yml` pinning `host_guards: false` by default).
- [ ] **Frozen Asset & Model Pinning**: Run `python -m longmech.runtime.freeze --deploy integrations/xpolicylab/LongMech/deploy.yml --require-locked --verify-checkpoint` on the evaluation host and confirm `api_model_id`, `model_snapshot`, `reasoning_effort`, `sam3_checkpoint_sha256`, and `required_env` all pass.
- [ ] **First-Principles Parameter Provenance**: Cross-check all numerical thresholds in `src/longmech/{evidence,mechanisms,runtime,protocol/robodojo}/` against `docs/PARAMETER-PROVENANCE.md` to verify published robot-spec / physics derivation and zero task-specific tuning.
- [ ] **Debug Smoke Verification**: Confirm encoded debug WebSocket smoke check (`EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh ...`) passes cleanly without GPU or external API calls.
