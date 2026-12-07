#!/usr/bin/env bash
# ===========================================================================
# launch_mech.sh -- LongMech cluster launcher.  Edit mech-profile.yml beside this file.
#
# Unit of work = ONE TASK (all of its layouts) in ONE container.  RoboDojo's
# SeedManager walks layout files from the first one, so "which layouts" means
# "how many, from the start": plan_jobs.py resolves the profile against the
# layout files on disk and _task.yml's eval_nums, and refuses to launch when a
# request would be silently trimmed.
#
# Each slot is a transient systemd --user unit: it survives the ssh channel
# closing, which a bare nohup does NOT (docker run dies with the session).
#
#   launch/cluster/launch_mech.sh --dry-run
#   launch/cluster/launch_mech.sh
#   launch/cluster/launch_mech.sh --status
#   launch/cluster/launch_mech.sh --stop
# ===========================================================================
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/profile_env.sh"
load_profile_env || exit 2
PLANNER="$HERE/plan_jobs.py"
mkdir -p "$STATE/logs" || exit 2

# ---- what to run ----------------------------------------------------------
SEED=$("$PY" -c 'import sys,yaml;print((yaml.safe_load(open(sys.argv[1])) or {}).get("seed",0))' "$PROFILE")
SLOTS=$("$PY" -c 'import sys,yaml;print((yaml.safe_load(open(sys.argv[1])) or {}).get("slots_per_gpu",1))' "$PROFILE")
GPUCSV=$("$PY" -c 'import sys,yaml;c=yaml.safe_load(open(sys.argv[1])) or {};print(",".join(map(str,c.get("gpus",[0]))))' "$PROFILE")
BENCH="${MECH_BENCH:-}"

case "${1:-}" in
  --stop)
    for u in $(systemctl --user list-units 'mech-slot*' --no-legend 2>/dev/null | awk '{print $1}'); do
      systemctl --user stop "$u" 2>/dev/null && echo "stopped $u"; done
    "$PY" -m longmech.ctl --profile "$PROFILE" containers --stop
    exit $? ;;
  --status)
    echo "--- slot units ---"
    systemctl --user list-units 'mech-slot*' --no-legend --state=running 2>/dev/null | awk '{print "  "$1}' || echo "  (none)"
    echo "--- containers ---"
    "$PY" -m longmech.ctl --profile "$PROFILE" containers 2>/dev/null || echo "  (unknown)"
    [[ -f "$STATE/next.idx" ]] && echo "--- claimed $(cat "$STATE/next.idx") / $(wc -l < "$STATE/jobs.txt") tasks ---"
    echo "--- _result.json (last 12h) ---"
    find "$BENCH/eval_result/RoboDojo" -name _result.json -newermt "-12 hours" 2>/dev/null | wc -l
    echo "--- live stream bytes (real frames if > 500KB) ---"
    find "$BENCH/eval_result/RoboDojo" -name '*.tmp.mp4' -newermt "-2 hours" -size +500k 2>/dev/null | wc -l
    exit 0 ;;
  --clean)
    # The sweep itself lives in mechctl, where it can be tested and where the
    # protection set is the container's mount table rather than an epoch guessed
    # from a run id.  Both earlier versions of this block deleted live caches:
    # one diffed RUNS_ROOT and removed every directory another slot had just
    # created, the other matched the ledger's epoch against an invocation's
    # directory name.  Removing a live <run>/cache/kit makes Isaac abort in
    # std::filesystem::space() and every capture afterwards raises
    # "unsupported operand type(s) for -: 'NoneType'".
    echo "--- before ---"; df -h /mnt | tail -1
    "$PY" -m longmech.ctl --profile "$PROFILE" clean \
      --runs-root "${MECH_RUNS:-/tmp/longmech/runs}" | tail -3
    rc=$?
    echo "--- after  ---"; df -h /mnt | tail -1
    exit "$rc" ;;
esac

JOBS="$STATE/jobs.txt"
echo "[plan] seed=$SEED slots=$(awk -F, '{print NF}' <<< "$GPUCSV") x $SLOTS"
# --jobs-from-file trusts the jobs.txt already in $STATE and skips planning
# entirely.  Without it the launcher re-plans on every start, so anything a caller
# wrote by hand -- a deliberately narrowed task set, a target the profile does not
# express -- is silently replaced.  That is how a 44-task plan became 26.
#
# --skip-complete forwards to plan_jobs.py: tasks that already met their target in
# the evaluator's own records are dropped from jobs.txt.  --all-layouts targets
# the official ledger target per task.  Both are ignored under --jobs-from-file.
USE_EXISTING=0
PLAN_ARGS=(--profile "$PROFILE" --out "$JOBS" --strict)
for arg in "$@"; do
  case "$arg" in
    --jobs-from-file) USE_EXISTING=1 ;;
    --skip-complete)  PLAN_ARGS+=(--skip-complete) ;;
    --all-layouts)    PLAN_ARGS+=(--all-layouts) ;;
  esac
done
if [[ "$USE_EXISTING" == "1" ]]; then
  if [[ ! -s "$JOBS" ]]; then
    echo "[plan] --jobs-from-file but $JOBS is missing or empty" >&2
    exit 3
  fi
  echo "[plan] using existing $JOBS as written ($(wc -l < "$JOBS") tasks)"
else
  if ! "$PY" "$PLANNER" "${PLAN_ARGS[@]}"; then
    echo "[plan] refusing to launch: the profile asks for more than this bench can run." >&2
    echo "       Lower tasks.layouts/per_task_layouts, or add layout files / raise" >&2
    echo "       _task.yml eval_nums.  Plan written to $JOBS for inspection." >&2
    exit 3
  fi
fi
if [[ -n "${MECH_PAPER_MANIFEST:-}" ]]; then
  "$PY" "$HERE/paper_campaign.py" --profile "$PROFILE" --manifest "$MECH_PAPER_MANIFEST" \
    --verify-launch "$JOBS" || exit 3
fi
TOTAL=$(wc -l < "$JOBS")
IFS=',' read -r -a GPUARR <<< "$GPUCSV"
if [[ ! "$SLOTS" =~ ^[1-3]$ ]]; then
  echo "[fatal] slots_per_gpu must be in [1,3]" >&2
  exit 2
fi
if [[ -n "${MECH_SLOTS:-}" ]]; then
  IFS=',' read -r -a SELECTED <<< "$MECH_SLOTS"
  declare -A CLAIMED=()
  for selected in "${SELECTED[@]}"; do
    if [[ ! "$selected" =~ ^[0-9]+:[1-3]$ || ",$GPUCSV," != *",${selected%:*},"* ||
          "${selected#*:}" -gt "$SLOTS" || -n "${CLAIMED[$selected]:-}" ]]; then
      echo "[fatal] invalid or repeated MECH_SLOTS entry: $selected" >&2
      exit 2
    fi
    CLAIMED[$selected]=1
  done
else
  if [[ -n "${MECH_PAPER_MANIFEST:-}" ]]; then
    echo "[fatal] set MECH_SLOTS to the verified free slots, e.g. 4:2,6:2" >&2
    exit 2
  fi
  SELECTED=()
  for g in "${GPUARR[@]}"; do
    for ((sl=1; sl<=SLOTS; sl++)); do SELECTED+=("$g:$sl"); done
  done
fi
NSLOT=${#SELECTED[@]}
# Scan every argument, not just $1: --skip-complete may come before --dry-run,
# and a rehearsal that silently launches 24 slots is the opposite of a rehearsal.
for arg in "$@"; do
  [[ "$arg" == "--dry-run" ]] && { echo; echo "[dry-run] would start $NSLOT slots; jobs.txt written, nothing launched"; exit 0; }
done

# Reset vs keep the claim counter.
#
# This used to be an unconditional `echo 0 > next.idx`, which is correct for a
# first launch and destructive for a relaunch: once every task had been claimed
# (next.idx == TOTAL) a plain restart re-ran all of them from layout 0 and threw
# away every episode already scored.  Measured twice this week.
#
# Default now rewinds to 0 only when the previous pass finished claiming, which
# is the same thing for a fresh campaign and the safe thing for a rerun, since
# the per-task resume manifests decide what is actually left.  --fresh discards
# progress deliberately; any other invocation keeps a partial counter as it is.
WANT_FRESH=0
for arg in "$@"; do
  [[ "$arg" == "--fresh" ]] && WANT_FRESH=1
done
if [[ "$WANT_FRESH" == "1" ]]; then
  echo 0 > "$STATE/next.idx"
  echo "[launch] --fresh: next.idx reset to 0 (progress discarded on purpose)"
else
  cur="$(cat "$STATE/next.idx" 2>/dev/null)"
  case "$cur" in ""|*[!0-9]*) cur=0 ;; esac
  if [[ "$cur" -ge "$TOTAL" ]]; then
    echo "[launch] next.idx=$cur == TOTAL ($TOTAL); rewinding to 0 so slots revisit"
    echo "[launch] tasks and resume from their manifests. Use --fresh to discard."
    echo 0 > "$STATE/next.idx"
  else
    echo "[launch] keeping next.idx=$cur / $TOTAL (partial pass in progress)"
  fi
fi
: > "$STATE/lock"
# Keep executable files in their checkout and campaign state under $STATE.
worker="$HERE/slot_worker.sh"
runner="${MECH_RUNNER:-$HERE/run_mech_container.sh}"
for f in "$worker" "$runner"; do
  [[ -x "$f" ]] || { echo "[fatal] $f is missing or not executable" >&2; exit 2; }
done

# systemd-run workers need the same profile and host overrides as the launcher.
worker_env=(
  --setenv="MECH_PROFILE=$PROFILE"
  --setenv="MECH_STATE=$STATE"
  --setenv="MECH_PYTHON=$PY"
  --setenv="MECH_RUNNER=$runner"
  --setenv="MECH_KIT_NDC=${MECH_KIT_NDC-}"
)
for name in "${PROFILE_ENV[@]#*=}" MECH_ASSETS_MOUNT MECH_EVAL_DELTA \
            MECH_INIT_RETRY_CAP MECH_POLICY_RECORDS; do
  [[ -z "${!name:-}" ]] || worker_env+=(--setenv="$name=${!name}")
done

started=0
for selected in "${SELECTED[@]}"; do
  IFS=: read -r g sl <<< "$selected"
  unit="mech-slot-${g}-${sl}"
  systemctl --user reset-failed "$unit" 2>/dev/null
  if systemd-run --user --unit="$unit" --collect "${worker_env[@]}" \
    "$worker" "$g" "$sl" "$TOTAL" "$SEED" >/dev/null 2>&1; then
    echo "  launched $unit (gpu=$g slot=$sl)"
    ((started+=1))
  else
    echo "  FAILED $unit" >&2
  fi
  sleep 1
done
echo "[launch] $started/$NSLOT slots started -> launch/cluster/launch_mech.sh --status"
[[ "$started" -eq "$NSLOT" ]]
