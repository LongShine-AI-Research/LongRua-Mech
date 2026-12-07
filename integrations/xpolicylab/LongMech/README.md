# LongMech for RoboDojo

LongMech runs one episode per XPolicyLab websocket model with the `arx_x5`
embodiment and joint actions. Install XPolicyLab and its dependencies in the
policy and environment Python environments. For simulation, install the
official RoboDojo environment on the evaluator side.

## Install

From the LongRua-Mech checkout, with the policy Python environment active:

```bash
export XPOLICYLAB_ROOT=/path/to/XPolicyLab
bash integrations/xpolicylab/LongMech/install.sh "$XPOLICYLAB_ROOT"
```

The environment client imports the evaluator adapter, so install `longmech`,
NumPy, and Pillow in the environment Python environment as well. The XPolicyLab
simulator launcher expects its checkout directory to be named `XPolicyLab`.

## Profiles and providers

The profiles use the same binary and `AgentConfig`. `deploy.yml` is the default
frozen submission profile, enabling the `preconditioned` built-in spine, unified
`serve` contact tools, `host_guards`, and multi-view local refinement at `xhigh`
effort. `deploy.none.yml` (`deploy.clean.yml`) disables the spine, `deploy.strict.yml`
enforces the mandatory spine, `deploy.advisory.yml` logs guard decisions without
halting, and `deploy.high.yml` lowers effort to `high`. Check the effective
settings before launch.

```bash
cd "$XPOLICYLAB_ROOT/policy/LongMech"
python -m longmech config --deploy deploy.yml
python -m longmech config --deploy deploy.clean.yml
```

Use `LONGMECH_DEPLOY_CONFIG` to point the launch scripts to a specific YAML
file. Set `model`, `runtime`, and `reasoning_effort` under `agent`. The shared
effort default is `xhigh`. Select a model and effort supported by the provider.

| Runtime | Setup |
| --- | --- |
| `codex` | Codex CLI on `PATH`, CLI login or `OPENAI_API_KEY`, and writable temporary storage. `LONGMECH_CODEX_SCRATCH` overrides the system temporary directory. |
| `openai` | `OPENAI_API_KEY`, with optional `OPENAI_BASE_URL` ending in `/v1` for a compatible Chat Completions endpoint. |
| `claude` | `ANTHROPIC_API_KEY`, with a Claude model that supports adaptive thinking. Optional `ANTHROPIC_BASE_URL` is the API origin. |
| `dsh` | Chat Completions gateway in `DSH_BASE_URL`, with optional `DSH_API_KEY`. |

Codex launches once per episode with an isolated `CODEX_HOME` and uses the
loopback MCP `python` and `finish` tools. `max_turns` limits Python cell calls
for Codex and model responses for the other providers. To use a Responses
API gateway, set `LONGMECH_BASE_URL` (or `OPENAI_BASE_URL`) to its base URL
including the API prefix. The key comes from the environment variable named
in `LONGMECH_API_KEY_ENV`, defaulting to `OPENAI_API_KEY`.

Each policy episode writes `episode_record.json`, `prompt.txt`, `cells.jsonl`,
`codex_events.jsonl`, and `codex_stderr.txt` under a UUID in
`LONGMECH_RESULT_DIR` (default `results/`). The record summarizes the host's
sighting freshness, grasp evidence, and step budget. In XPolicyLab, `env_steps`
counts actions handed off to the evaluator, including the final action if the
port closes before a new observation. Codex startup and process errors are
recorded as `infra_error`.

For RGB segmentation in simulation, point `LONGMECH_SAM3_URL` to a loopback
SAM3 service, or install SAM3 in the policy environment and set
`SAM3_CHECKPOINT_PATH`. With the Hugging Face CLI installed and authenticated,
`bash download_assets.sh` places the checkpoint in `checkpoints/` for the
policy launcher.

## Encoded debug smoke test

Run this from the installed adapter directory in an environment with
XPolicyLab and `longmech` installed. Place the official ARX embodiment config
at `../env_cfg/robot/_robot_info.json` relative to the XPolicyLab root.
`current` selects the active Python environment for the client and server.
Debug runs use deterministic joint holds and need only CPU dependencies.

```bash
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 \
  bash eval.sh RoboDojo debug no-checkpoint arx_x5 joint 0 0 0 current current
```

For an official simulation run, use `EVAL_ENV_TYPE=sim` and pass the evaluator's
case, seed, devices, and Conda environment names to `eval.sh`. If the evaluator
delivers the previous step's camera image with current joint state, set
`LONGMECH_PICTURES_BEHIND=1` to align the wrist frame with its capture state.

## Policy boundary

The evaluator and model ingress both project observations onto the same
allowlist. The model receives the official Detail Description, RGB,
proprioception, permitted camera calibration, and action receipts. The
evaluator owns termination and judgment. `close_episode` carries no payload
and releases any pending action wait.

The engine creates a fresh robot facade and cell namespace each episode.
With the built-in spine enabled, `longmech.mechanisms.spine.spine_bindings()`
provides the functions exposed to cells. For guarded operation, the trusted
host can pass `EpisodeEngine(config, placement_guard=guard)` a
`longmech.runtime.guards.PlacementGuard`. Its observer takes
`(stage, arm, release_xyz)` and returns `GuardObservation` derived from
permitted runtime inputs. The engine shares the pinned guard between the
joint action port and the built-in transfer mechanism. With `host_guards: true`
or `LONGMECH_RELEASE_GUARD=1`, missing release evidence blocks opening.
