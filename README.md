# LongRua-Mech

**LongRua-Mech** is a **Contract-Governed Robot-Use Agent (RUA 2.0)** runtime for general-purpose robotic manipulation, developed by **[LongShine AI Research](https://github.com/LongShine-AI-Research)** for the **RoboDojo Agent Track** (dual-arm `arx_x5`, joint-space control, RGB-only perception).

Existing Code-as-Policy / RUA 1.0 agents delegate both high-level program orchestration and physical verification to free-form LLM scripts. **LongRua-Mech** cleanly separates **Policy Agency** from **Physical Accountability** across a 5-layer task-agnostic runtime and a ledger-verified evaluation control plane, with zero task-specific prompts, zero evaluator leakage, and zero external simulator hard dependencies in the core package.

---

## Active Official RoboDojo Agent Track Submission (`freeze/freeze08-astra63-20261222`)

- **Active Frozen Tag & Commit**: **`freeze/freeze08-astra63-20261222`** (`2b852a04d11ea54c4794cda3d2e433af2cd320e8`, [XPolicyLab #292](https://github.com/XPolicyLab/XPolicyLab/pull/292)), zero-demonstration pure RGB (`gpt-6.3-astra @ high`, unchanged initial submission default since `2026-12-15`, stateless per-episode `codex` CLI, frozen `facebook/sam3:sam3.pt`, zero `TASK_ENV.step_lim` or evaluator-budget access).
- **§3 Compliance Remediation Note**: Upon Committee review under Agent Track §3, the later `freeze/freeze08-astra63-20261224` (`d65c523` / `2cd10d2`) pacing commit — authored after an internal 295-episode local check on `2b852a0` — was **voluntarily withdrawn** from official submission. All runtime code, prompts, tests, and the XPolicyLab adapter (`install.sh`) are reverted byte-for-byte to pre-rollout commit **`2b852a0`** (`freeze/freeze08-astra63-20261222`), while complete git history and archived local logs are retained openly per §5 (see [`docs/EVALUATION-LOG.md`](docs/EVALUATION-LOG.md)). Official RoboDojo evaluation of `freeze/freeze08-astra63-20261222` is pending.

### Archived Historical Local Self-Test Records (§5 Transparency Only — Not Active Submission)

| Archived Release / Model / Effort | Status | Generalization (600) | Precision (400) | Long-Horizon (400) | Memory (300) | **4-Dim Avg** | Micro (1,700) | Mean Time / Ep |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Withdrawn `freeze/freeze08-astra63-20261224` (`d65c523`) — `gpt-6.3-astra @ high`* | Withdrawn (§3) | `85.33%` / `88.41` | `81.50%` / `83.84` | `88.25%` / `90.45` | `91.00%` / `91.00` | `86.52%` / `88.42` | `86.12%` / `88.27` | `610.1s` |
| *Superseded `freeze/freeze08-astra63-20261215` (`872e05a`) — `gpt-6.3-astra @ high`* | Superseded (`step_lim`) | `84.17%` / `87.89` | `80.25%` / `82.41` | `90.00%` / `92.59` | `98.67%` / `98.83` | `88.27%` / `90.43` | `87.18%` / `89.64` | `698.0s` |
| *Superseded `freeze/freeze08-astra63-20261215` (`872e05a`) — `gpt-6.3-astra @ xhigh`* | Exploratory log | `84.00%` / `87.44` | `80.00%` / `82.19` | `90.75%` / `93.03` | `99.00%` / `99.00` | `88.44%` / `90.41` | `87.29%` / `89.56` | `833.8s` |

- **Cells report `SR (%) / Score`** on `RoboDojo` (`arx_x5`, `action_type: joint`, `num_envs: 1`, `seed: 0`, 46 scored ledgers / 1,700 episodes, Open excluded). The active submission profile `deploy.yml` has retained **`gpt-6.3-astra @ high`** unchanged since `freeze/freeze08-astra63-20261215` (`872e05a`) and installs **`freeze/freeze08-astra63-20261222` (`2b852a0`)**. Full §5 disclosure is documented in [`docs/EVALUATION-LOG.md`](docs/EVALUATION-LOG.md).

---

## Architecture (5-Layer Runtime & Control Plane)

| Layer | Package | Responsibility |
| --- | --- | --- |
| **L0–L1 Protocol** | `src/longmech/protocol/` | Recursive `ObservationEnvelope` allowlist (`cam_head`, `cam_left_wrist`, `cam_right_wrist` RGB + intrinsics/extrinsics, proprioception, official `Detail Description`, action receipts), ARX-X5 kinematics, calibrated multi-view wrist local feature refiner (`refine.py`), and `RoboDojoContactBackend` (`servo.py`). |
| **L2 Evidence** | `src/longmech/evidence/` | First-class typed judge algebra over strong Kleene truth values (`false ≺ provisional ≺ true`): `Calibration`, `Sighting`, `Gate`, `Verdict`, `Outcome`, and `EpisodeMemory`. |
| **L3 Mechanisms** | `src/longmech/mechanisms/` | Task-agnostic `preconditioned` manipulation spine (`pick_and_place`, `acquire`, `transfer`) and native-action-rate (`25 Hz`) contact-admittance `ContactServo` (`insert`, `press`, `pull`, `slide`, `turn`) with zero task constants. |
| **L4 Runtime** | `src/longmech/runtime/` | Capability-sealed AST Python cell sandbox, non-overridable host-enforced `HostCustodyLedger` and geometry-typed `PlacementGuard` (`planar`, `container`, `hanging`, `seated_insertion`), freeze verifier (`longmech.runtime.freeze`), and static compliance gate (`compliance_gate.py`). |
| **L5 Agent** | `src/longmech/agent/` | Unified single-source-of-truth `AgentConfig`, byte-identical static prompt assembly forwarding only the official `Detail Description`, and stateless per-episode provider adapters (`codex`, `openai`, `claude`, `dsh`). |
| **Control Plane** | `src/longmech/ctl/` | Ledger-verified distributed evaluation control plane (`mechctl`) enforcing campaign invariants `I1–I4`, `I9`, and `V5–V7`. |

---

## RoboDojo Agent Track Compliance (§1–§7)

- **Symmetrical Dual-Ingress Allowlist (§2, §6)**: Both evaluator egress (`integrations/xpolicylab/LongMech/deploy.py` via `policy_observation`) and policy ingress (`ComplianceGate`) enforce the recursive `ObservationEnvelope` allowlist. Depth images, ground-truth poses, privileged simulator states, `task_name`, `eval_seed`, and `layout` metadata are stripped before entering the policy server.
- **Prompt, Budget & Termination Noninterference (§1, §6)**: The static prompt prefix before `## Detail Description` is byte-identical across all tasks. The adapter never reads `TASK_ENV.step_lim`, `episode_step_limit`, `take_action_cnt`, or `episode_step`; per-cell status reports only host-counted `[budget: step N, cell k/M]` actions dispatched by the policy itself. The evaluator exclusively drives `TASK_ENV.is_episode_end()` and `TASK_ENV.take_action(...)`, and `close_episode` carries no payload.
- **Episode Isolation & Zero Rollout Feedback (§3, §4)**: Zero RL, zero rollout-feedback tuning, and zero task/seed/layout branching. Every episode cold-starts from the same frozen state, reconstructing runtime objects and running Codex in an isolated temporary `CODEX_HOME` with memory, shell, web, and user configs disabled.
- **Benchmark Scope & Frozen Artifact (§7)**: Scoped to the **46 scored RoboDojo Agent Track ledgers / 1,700 episodes** across Generalization, Precision, Long-Horizon, and Memory (Open excluded). Uses the single frozen profile (`deploy.yml`: `gpt-6.3-astra`, `reasoning_effort: high`, `host_guards: false` default in `freeze08` with opt-in binding `PlacementGuard` via `host_guards: true` / `LONGMECH_RELEASE_GUARD=1`, frozen open-weights `facebook/sam3:sam3.pt` SHA-256 pinned).

---

## Repository Structure

```text
LongRua-Mech/
├── src/longmech/                # Core 5-layer runtime (zero simulator/GPU hard deps)
├── integrations/xpolicylab/LongMech/  # Strict Agent Track XPolicyLab adapter & profiles
├── docs/                        # Submission dossier, parameter provenance & mechctl docs
├── launch/cluster/              # Campaign staging & attested SAM 3 bridge utilities
├── tools/check_boundary.py      # Static Agent Track §1–§7 boundary & leakage gate
├── tests/                       # Core, compliance, freeze, evidence & synthetic suites
├── PROVENANCE.md                # Module-level attribution & independence inventory
├── LICENSE                      # Apache License 2.0
└── NOTICE                       # Upstream notices & attributions
```

---

## Installation & Zero-GPU Verification

Requires Python `>=3.10`. Install the package with development dependencies:

```bash
pip install -e ".[dev]"
```

Run all static, boundary, and unit verification gates locally without a GPU or simulator:

```bash
ruff check .
PYTHONPATH=src python tools/check_boundary.py
PYTHONPATH=src python -m pytest -q
```

---

## RoboDojo / XPolicyLab Deployment & Freeze Verification

> **Naming Note**: The official RoboDojo Agent Track leaderboard entry is **`LongRua-Mech`**. The Python package is named `longmech` and the XPolicyLab adapter directory is `integrations/xpolicylab/LongMech/` (using valid Python identifiers for XPolicyLab imports).

1. **Install the XPolicyLab adapter** (with your RoboDojo/policy environment active):

   ```bash
   export XPOLICYLAB_ROOT=/path/to/XPolicyLab
   bash integrations/xpolicylab/LongMech/install.sh "$XPOLICYLAB_ROOT"
   ```

2. **Download SAM 3 weights and verify the freeze lock**:

   ```bash
   cd integrations/xpolicylab/LongMech
   bash download_assets.sh
   python -m longmech.runtime.freeze \
     --deploy deploy.yml \
     --require-locked \
     --verify-checkpoint
   ```

3. **Run the encoded CPU debug smoke check**:

   ```bash
   EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 \
     bash eval.sh RoboDojo debug no-checkpoint arx_x5 joint 0 0 0 current current
   ```

   For official simulation evaluation, launch with `EVAL_ENV_TYPE=sim` and the evaluator's target task, seed, device, and environment arguments (see [`integrations/xpolicylab/LongMech/README.md`](integrations/xpolicylab/LongMech/README.md)).

### Deployment Profiles

| Profile | Role | Spine Policy | Host Guards | Contact Servo | Refinement | Reasoning Effort |
| --- | --- | --- | --- | --- | --- | --- |
| `deploy.yml` | **Official Frozen Submission** | `preconditioned` | `false` (opt-in `true` / `LONGMECH_RELEASE_GUARD=1`) | `true` | `true` | `high` |
| `deploy.none.yml` | No-Spine Ablation | `none` (`builtin_spine: false`) | `false` | `true` | `true` | `xhigh` |
| `deploy.strict.yml` | Mandatory-Spine Ablation | `strict` | `false` | `true` | `true` | `xhigh` |
| `deploy.advisory.yml` | Advisory-Guard Ablation | `preconditioned` | `false` (`LONGMECH_ADVISORY_GUARDS=1`) | `true` | `false` | `xhigh` |
| `deploy.high.yml` | Effort / Refinement Ablation | `preconditioned` | `false` | `true` | `true` | `high` |

---

## Documentation & Provenance

- **Compliance Audit Dossier**: [`docs/SUBMISSION-DOSSIER.md`](docs/SUBMISSION-DOSSIER.md)
- **Open Development & Evaluation Log (§5)**: [`docs/EVALUATION-LOG.md`](docs/EVALUATION-LOG.md)
- **First-Principles Parameter Provenance**: [`docs/PARAMETER-PROVENANCE.md`](docs/PARAMETER-PROVENANCE.md)
- **Control Plane (`mechctl`) Specification**: [`docs/MECHCTL.md`](docs/MECHCTL.md)
- **XPolicyLab Adapter Guide**: [`integrations/xpolicylab/LongMech/README.md`](integrations/xpolicylab/LongMech/README.md)
- **Module Provenance & Attribution**: [`PROVENANCE.md`](PROVENANCE.md)
- **License & Notices**: [`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)

Developed and maintained by **[LongShine AI Research](https://github.com/LongShine-AI-Research)** under the Apache License 2.0. Low-level ARX-X5 kinematics, projection, and SAM 3 wrapper utilities adapted from Apache-2.0 open-source robotics utilities carry explicit module-level attribution in [`PROVENANCE.md`](PROVENANCE.md).

---

## Authors & Maintainers

- **Dongping Liu** ([@dpdp5592](https://github.com/dpdp5592)) — Lead Author & Primary Maintainer
- **Wei Xiong**, **Chao Hua**, **Fei Huang** (Corresponding Author) — LongShine AI Research

## Acknowledgments

Architecture design, physical contract specification, experimental evaluation, and final verification are owned by the human authors. We thank AI engineering assistants (including Antigravity, Codex, and DeepSeek) for assistance with code auditing, regression test authoring, and refactoring.
