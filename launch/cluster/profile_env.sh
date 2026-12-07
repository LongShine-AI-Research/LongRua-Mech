# Shared setup for scripts in launch/cluster. Source from Bash.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$HERE/../.." && pwd)"
PY="${MECH_PYTHON:-python3}"
PROFILE="$(realpath -m -- "${MECH_PROFILE:-${PROFILE:-$HERE/mech-profile.yml}}")"
STATE="${MECH_STATE:-/tmp/longmech/launch}"
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

PROFILE_ENV=(
  "bench=MECH_BENCH"
  "policy=MECH_POLICY"
  "policy_dir=MECH_POLICY_DIR"
  "conda=MECH_CONDA"
  "curobo=MECH_CUROBO"
  "x11=MECH_X11"
  "assets_official=MECH_ASSETS_OFFICIAL"
  "assets_view=MECH_ASSETS_VIEW"
  "assets_alias=MECH_ASSETS_ALIAS"
  "ov_seed=MECH_OV_SEED"
  "codex_bin=MECH_CODEX_BIN"
  "mechruns=MECH_RUNS"
  "image=MECH_IMAGE"
  "sam3_url=MECH_SAM3_URL"
  "base_url=MECH_BASE_URL"
  "model=LONGMECH_MODEL"
  "key_file=MECH_KEY_FILE"
  "min_free_gb=MECH_MIN_FREE_GB"
  "kit_ndc=MECH_KIT_NDC"
  "require_freeze=MECH_REQUIRE_FREEZE"
  "paper_manifest=MECH_PAPER_MANIFEST"
)

load_profile_env() {
  local resolved env_name value
  resolved=$("$PY" - "$PROFILE" "$HERE/run_mech_container.sh" "${PROFILE_ENV[@]}" <<'PYTHON'
import os
import sys
from pathlib import Path

from longmech.ctl.config import read_yaml

profile = read_yaml(Path(sys.argv[1]))
if not isinstance(profile, dict):
    sys.exit(f"profile {sys.argv[1]} is not a mapping")
paper = "paper_manifest" in profile
if paper:
    if os.environ.get("MECH_RUNNER", sys.argv[2]) != sys.argv[2] or os.environ.get("LONGMECH_MODEL"):
        sys.exit("paper runs use the registered runner and deployment model")
    if os.environ.get("MECH_ASSETS_MOUNT", profile["assets_official"]) != profile["assets_official"]:
        sys.exit("MECH_ASSETS_MOUNT conflicts with the paper profile")
for mapping in sys.argv[3:]:
    field, env_name = mapping.split("=", 1)
    value = profile.get(field)
    if value is not None:
        override = os.environ.get(env_name)
        # Output locations and credentials are operator inputs. Hardware, execution
        # settings, and evaluator identity must come from the prepared profile.
        if paper and field not in {"mechruns", "key_file", "min_free_gb"}:
            if override and override != str(value):
                sys.exit(f"{env_name} conflicts with the paper profile")
        print(f"{env_name}={value}")
PYTHON
  ) || return
  while IFS='=' read -r env_name value; do
    [[ -z "$env_name" || -n "${!env_name:-}" ]] || export "$env_name=$value"
  done <<< "$resolved"
}
