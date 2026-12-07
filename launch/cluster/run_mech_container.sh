#!/usr/bin/env bash
# LongMech episode runner for containerized evaluation.
#   FIX B1) --runtime=nvidia + NVIDIA_VISIBLE_DEVICES=N  (with --gpus, /etc/vulkan/icd.d is EMPTY
#           -> VkResult ERROR_INCOMPATIBLE_DRIVER -> carb::graphics::createInstance failed)
#   FIX B2) --shm-size=16g            (Isaac Sim container: ShmSize=16GiB; default 64MB is far too small)
#   FIX B3) --ext-folder /mnt/robodojo/ov-seed/exts/v2 (URDF importer ext)
#   FIX A ) Assets mounted from a symlinked view that adds the generated curobo.yml
#           (RoboDojo ships only curobo_tmp.yml).  Built by build_assets_view.py.
# Host paths come from the cluster profile or the corresponding MECH_* override.
set -uo pipefail
GPU="${1:?gpu}"; TASK="${2:?task}"; LAYOUT="${3:-1}"; SEED="${4:-0}"
EVAL_NUM="${EVAL_NUM:-1}"
DRY_RUN="${MECH_CONTAINER_DRY_RUN:-0}"
source "$(dirname "${BASH_SOURCE[0]}")/profile_env.sh"
load_profile_env || exit 2

B="${MECH_BENCH:?set bench in the profile or MECH_BENCH}"
C="${MECH_CONDA:?set conda in the profile or MECH_CONDA}"
CU="${MECH_CUROBO:?set curobo in the profile or MECH_CUROBO}"
X11="${MECH_X11:?set x11 in the profile or MECH_X11}"
ASSETS_OFF="${MECH_ASSETS_OFFICIAL:?set assets_official in the profile or MECH_ASSETS_OFFICIAL}"
ASSETS_MOUNT="${MECH_ASSETS_MOUNT:-$ASSETS_OFF}"
ASSETS_VIEW="${MECH_ASSETS_VIEW:-$ASSETS_OFF}"
ASSETS_ALIAS="${MECH_ASSETS_ALIAS:-/run/mech-assets/Assets}"
OV_SEED="${MECH_OV_SEED:?set ov_seed in the profile or MECH_OV_SEED}"
CODEXBIN="${MECH_CODEX_BIN:?set codex_bin in the profile or MECH_CODEX_BIN}"
RUNS_ROOT="${MECH_RUNS:-/tmp/longmech/runs}"
POLICY="${MECH_POLICY:-LongMech}"
POLICY_DIR="${MECH_POLICY_DIR:-$B/XPolicyLab/policy/$POLICY}"
CONTAINER_POLICY_DIR="$B/XPolicyLab/policy/$POLICY"

L=$B/third_party/IsaacLab/source
KIT=/run/robodojo/conda/lib/python3.11/site-packages/isaacsim/kit
FFMPEG=$C/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
IMAGE="${MECH_IMAGE:?set image in the profile or MECH_IMAGE}"
KEY="${MECH_KEY:-}"
if [[ -z "$KEY" && -r "${MECH_KEY_FILE:-/tmp/.k}" ]]; then
  KEY=$(< "${MECH_KEY_FILE:-/tmp/.k}")
fi
if [[ "$DRY_RUN" != 1 ]]; then
  : "${KEY:?set MECH_KEY or provide a key_file}"
fi

# The evaluator uses the policy directory name in the result path.
if [[ "$(basename -- "$POLICY_DIR")" != "$POLICY" ]]; then
  echo "[fatal] policy directory name must match the profile policy ($POLICY)" >&2
  exit 2
fi
for component in "$TASK" "$LAYOUT" "$SEED" "$GPU"; do
  if [[ "$component" == */* ]]; then
    echo "[fatal] runner arguments must be path components" >&2
    exit 2
  fi
done

for spec in "bench:$B" "conda:$C" "curobo:$CU" "x11:$X11" \
            "assets_official:$ASSETS_OFF" "codex_bin:$CODEXBIN" "policy:$POLICY_DIR" \
            "ov_seed:$OV_SEED"; do
  name=${spec%%:*}; path=${spec#*:}
  [[ -e "$path" ]] || { echo "[fatal] $name=$path does not exist" >&2; exit 2; }
done
case "$ASSETS_VIEW" in
  "$ASSETS_OFF") ;;
  *) [[ -e "$ASSETS_VIEW" ]] || {
       echo "[fatal] assets_view=$ASSETS_VIEW does not exist;" >&2
       echo "        build it with: python3 $HERE/build_assets_view.py \\" >&2
       echo "          --official $ASSETS_OFF --view $ASSETS_VIEW --link-root $ASSETS_ALIAS" >&2
       exit 2; }
     [[ "$ASSETS_VIEW" == "$ASSETS_ALIAS" ]] && {
       echo "[fatal] assets_view and assets_alias are both $ASSETS_VIEW;" >&2
       echo "        every symlink in the view would resolve to itself (ELOOP)." >&2
       exit 2; } ;;
esac

# Validate before creating the run cache or claiming a GPU process.
FROZEN_ENV=()
if [[ -n "${MECH_PAPER_MANIFEST:-}" && "${MECH_REQUIRE_FREEZE:-}" != 1 ]]; then
  echo "[fatal] paper runs require frozen deployment" >&2
  exit 2
fi
if [[ "${MECH_REQUIRE_FREEZE:-}" == 1 ]]; then
  frozen_env=$(MECH_KEY="$KEY" "$PY" - "$PROFILE" "$POLICY_DIR" "$HERE" "$DRY_RUN" <<'PYTHON'
import os
import sys
from pathlib import Path

from longmech.ctl.config import read_yaml

profile, policy_dir = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, sys.argv[3])
launch = read_yaml(profile)
if "paper_manifest" in launch:
    from paper_campaign import verify_deployment
    from paper_freeze import probe_model

    deployment = verify_deployment(launch, policy_dir, check_host=True)
    freeze = deployment["freeze"]
    if sys.argv[4] != "1":
        receipt = probe_model(
            launch["base_url"], os.environ["MECH_KEY"], freeze["model_snapshot"],
            freeze["reasoning_effort"],
        )
        print(f"[freeze] gateway probe {receipt}", file=sys.stderr)
    print(launch["paper_image_id"])
    print(f"LONGMECH_PAPER_RUN_SHA256={launch['paper_run_sha256']}")
else:
    deployment = read_yaml(policy_dir / "deploy.yml")
    print(launch["image"])
for name, value in deployment["freeze"]["pinned_env"].items():
    print(f"{name}={value}")
PYTHON
  ) || exit 2
  mapfile -t locked <<< "$frozen_env"
  if [[ -n "${MECH_PAPER_MANIFEST:-}" ]]; then IMAGE="${locked[0]}"; fi
  FROZEN_ENV=(-e LONGMECH_REQUIRE_FREEZE=1)
  for entry in "${locked[@]:1}"; do FROZEN_ENV+=(-e "$entry"); done
fi

OUTPUT_PATHS=("$RUNS_ROOT" "$B/eval_result/RoboDojo/$TASK/$POLICY/arx_x5/${SEED}_ckpt_name=none,action_type=joint")
RECORDS="${LONGMECH_RESULT_DIR:-}"
if [[ -n "$RECORDS" ]]; then
  RECORDS=$(realpath -m -- "$RECORDS") || exit 2
  OUTPUT_PATHS+=("$RECORDS")
fi
"$PY" -m longmech.ctl disk-preflight --min-free-gb "${MECH_MIN_FREE_GB:-80}" -- \
  "${OUTPUT_PATHS[@]}" || exit $?
mkdir -p "$RUNS_ROOT" || exit 2
RUN=$(mktemp -d "$RUNS_ROOT/${TASK}_l${LAYOUT}_s${SEED}_g${GPU}_$(date +%s).XXXXXX") || exit 2
mkdir -p "$RUN"/{home,cache,data,config,xdg,gl} "$RUN/cache/kit" "$RUN/data/kit-logs" || exit 2
RECORDS="${RECORDS:-$RUN/data/policy-records}"
mkdir -p "$RECORDS" || exit 2

# run_id names both the episode record and the resume manifest
# (_resume_<run_id>.json), and eval_env.py reads it from ROBODOJO_RUN_ID.  Passing
# an existing id back in continues that evaluation from its last persisted
# layout instead of starting the task over; without one, a fresh timestamp makes
# a new run.  MECH_RESUME_RUN_ID is the only way to reach an older manifest,
# since the timestamp cannot be recomputed.
RID="${MECH_RESUME_RUN_ID:-mech-${TASK}-l${LAYOUT}-s${SEED}-g${GPU}-$(date +%s)}"
# The control plane passes a name it owns so it can stop exactly this container.
# Anything else keeps the historical name, so a hand-run is unchanged.
NAME="${MECH_CONTAINER_NAME:-mech-${TASK}-l${LAYOUT}-g${GPU}-$(date +%s)}"

# Ownership is a label, never a name prefix.  containers.owned() selects on
# mechctl.campaign, so renaming or re-prefixing a container cannot silently make
# it invisible to --stop / --clean / --status / the driver's drain wait.  The
# label tokens are produced by the module that owns them, not repeated here.
label_tokens=$("$PY" -m longmech.ctl --profile "$PROFILE" \
  containers --label-args --run-id "$RID") || exit 2
mapfile -t LABEL_ARGS <<< "$label_tokens"

# When a view is in use it is mounted at the official path, and the official tree
# is mounted at the alias its symlinks name.  The view must not sit at both.
if [[ "$ASSETS_VIEW" == "$ASSETS_OFF" ]]; then
  ASSETS_MOUNTS=(-v "$ASSETS_OFF:$ASSETS_MOUNT:ro")
else
  # One tree, two paths.  The simulator opens the official path (curobo.yml and
  # other assets name it absolutely); the view must also resolve at the alias so
  # its own internal links do not dangle.  Both point at the view, so planner and
  # container can never disagree about which layouts exist.
  ASSETS_MOUNTS=(-v "$ASSETS_VIEW:$ASSETS_OFF:ro" -v "$ASSETS_VIEW:$ASSETS_VIEW:ro" -v "$ASSETS_OFF:$ASSETS_ALIAS:ro")
fi

echo "[runner] RUN=$RUN policy=$POLICY eval_num=$EVAL_NUM assets=$ASSETS_MOUNT"
# Machine-readable, printed before anything can fail: this directory is the
# runner's own, so the cleanup below needs no coordination with the slot.
echo "[runner] RUN_DIR=$RUN"
# Mitigation only -- OFF by default.  Set MECH_KIT_NDC to these values to
# suppress the capture exception when something else has left RTX half
# initialised.
#
# The chain that actually produces it: a slot's cache sweep deleted a live run
# directory, the container aborted (rc=134), eval_policy.sh restarted python
# against the now-empty mount, `Failed to create local file data store` /
# `shaderdb` initialisation failed, and RTX therefore never published
# /rtx/dataWindowNDC/{0..3}.  omni.replicator's _resize_data_for_overscan guards
# with `value != 0`, which is True for None, and then computes None - None.
#
# The runner owns its run directory and removes its caches after Docker exits.

MODEL_ENV=()
if [[ -n "${LONGMECH_MODEL:-}" ]]; then
  MODEL_ENV+=(-e "LONGMECH_MODEL=$LONGMECH_MODEL")
fi
if [[ -n "${MECH_BASE_URL:-}" ]]; then
  MODEL_ENV+=(-e "OPENAI_BASE_URL=$MECH_BASE_URL")
fi
if [[ -n "${MECH_SAM3_URL:-}" ]]; then
  MODEL_ENV+=(-e "LONGMECH_SAM3_URL=$MECH_SAM3_URL")
fi

docker run --rm \
  -e "ROBODOJO_KIT_ARGS=--ext-folder /mnt/robodojo/ov-seed/exts/v2 ${MECH_KIT_NDC-}" \
  --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES="$GPU" \
  --network host --init --shm-size=16g \
  --user "$(id -u):$(id -g)" \
  -e ISAACSIM_ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES -e ACCEPT_EULA=Y \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
  -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json \
  -e "HOME=$RUN/home" -e "XDG_CACHE_HOME=$RUN/cache/xdg" \
  -e "XDG_CONFIG_HOME=$RUN/config" -e "XDG_DATA_HOME=$RUN/data/xdg" \
  -e "CUDA_CACHE_PATH=$RUN/cache/cuda" -e "__GL_SHADER_DISK_CACHE_PATH=$RUN/cache/gl" \
  -e SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt -e PYTHONDONTWRITEBYTECODE=1 \
  -e "ROBODOJO_RUN_ID=$RID" -e ROBODOJO_MAX_BASH_RETRIES=1 -e "EVAL_NUM=$EVAL_NUM" \
  -e LONGMECH_RESULT_DIR=/run/longmech-policy-records \
  -e "OPENAI_API_KEY=$KEY" "${MODEL_ENV[@]}" "${FROZEN_ENV[@]}" \
  -e PYTHONPATH="/longmech/src:$L/isaaclab:$L/isaaclab_assets:$L/isaaclab_tasks:/run/robodojo/sim-curobo:$B:$B/XPolicyLab" \
  -e LD_LIBRARY_PATH=/run/robodojo/sim-x11:/usr/local/cuda/lib64 \
  -v "$B:$B:rw" -v "$C:/run/robodojo/conda:ro" -v "$CU:/run/robodojo/sim-curobo:ro" \
  -v "$X11:/run/robodojo/sim-x11:ro" -v "$FFMPEG:/usr/local/bin/ffmpeg:ro" \
  -v "$CODEXBIN:$CODEXBIN:ro" \
  -v "$REPO_DIR:/longmech:ro" -v "$POLICY_DIR:$CONTAINER_POLICY_DIR:ro" \
  -v "$OV_SEED:/mnt/robodojo/ov-seed:ro" \
  "${ASSETS_MOUNTS[@]}" \
  -v "$RUN:$RUN:rw" -v "$RECORDS:/run/longmech-policy-records:rw" \
  -v "$RUN/cache/kit:$KIT/cache:rw" -v "$RUN/data:$KIT/data:rw" \
  -v "$RUN/data/kit-logs:$KIT/logs:rw" \
  "${LABEL_ARGS[@]}" --name "$NAME" -w "$B" "$IMAGE" \
  bash -c '
    export PATH="$1:/run/robodojo/conda/bin:$PATH"
    EVAL_ARGS=()
    if [[ "$6" == 1 ]]; then
      test -r "$2/deploy.yml" && test -r "$7/Robots/x5/curobo.yml" || exit 2
      python - "$2" <<'PYTHON' || exit 2
from importlib import import_module
from pathlib import Path
import sys

import yaml

policy_dir = Path(sys.argv[1])
policy = yaml.safe_load((policy_dir / "deploy.yml").read_text())["policy_name"]
assert policy == policy_dir.name, (policy, policy_dir)
package = f"XPolicyLab.policy.{policy}"
assert callable(import_module(f"{package}.model").Model)
assert callable(import_module(f"{package}.deploy").eval_one_episode)
print(f"[container-check] imported {package} model and evaluator adapter")
PYTHON
      EVAL_ARGS+=(--dry-run)
    fi
    exec bash scripts/robodojo.sh eval --policy-dir "$2" --task "$3" \
      --ckpt none --policy-env /run/robodojo/conda --eval-env /run/robodojo/conda \
      --action-type joint --eval-num "$4" --seed "$5" "${EVAL_ARGS[@]}"
  ' _ "$CODEXBIN" "$CONTAINER_POLICY_DIR" "$TASK" "$EVAL_NUM" "$SEED" "$DRY_RUN" "$ASSETS_MOUNT"
rc=$?

# This process created $RUN, so this process removes its regenerable caches:
# xdg/, kit/ (shader cache + DerivedDataCache) and cuda/.  Nothing is shared,
# nothing is guessed, and no other slot's directory can be touched.
#
# That is the whole point.  A previous revision had the *slot* diff RUNS_ROOT
# before and after the run and delete every directory that appeared -- i.e. every
# live directory the other 23 slots had just created.  Removing a running
# container's <run>/cache/kit mount target made Isaac abort in
# std::filesystem::space() ("cannot get free space ... DerivedDataCache"), the
# in-container restart then failed "Failed to create local file data store" and
# rtx::shaderdb initialisation, and half-initialised RTX never publishes
# /rtx/dataWindowNDC/* -- so every capture raised
# "unsupported operand type(s) for -: 'NoneType'".
#
# Only caches go: home/ is the agent transcript, data/ and config/ are the
# episode record.
for _sub in xdg kit cuda gl; do
  [[ -d "$RUN/cache/$_sub" && ! -L "$RUN/cache" ]] && rm -rf "$RUN/cache/$_sub" 2>/dev/null
done
echo "[runner] CLEANED $RUN"
exit "$rc"
