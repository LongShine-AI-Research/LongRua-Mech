#!/usr/bin/env bash
# One slot: claim the next task from jobs.txt, run its layouts, claim again.
#
# jobs.txt holds "<task> <episodes>" lines produced by plan_jobs.py, so the
# episode count is already resolved against the layout files and _task.yml.
set -uo pipefail
GPU="$1"; SLOT="$2"; TOTAL="$3"
source "$(dirname "${BASH_SOURCE[0]}")/profile_env.sh"
load_profile_env || exit 2
RUNNER="${MECH_RUNNER:-$HERE/run_mech_container.sh}"
KEYFILE="${MECH_KEY_FILE:-/tmp/.k}"
NAME="g${GPU}s${SLOT}"; LOG="$STATE/logs/$NAME.log"
mkdir -p "$STATE/logs" || exit 2
if [[ ! -x "$RUNNER" ]]; then
  echo "[$NAME] FATAL no runner at $RUNNER" >> "$LOG"
  exit 2
fi
echo "[$NAME] worker start gpu=$GPU $(date -Is)" >> "$LOG"

# ---- key pool -------------------------------------------------------------
# The upstream gateway meters concurrency per account, not per key, so a second
# key from an account already in the pool buys nothing -- what raises the ceiling
# is the number of distinct accounts.  The pool therefore holds one key per
# account, and the point of using it is to stop all 24 slots from queueing on a
# single account: an 8-way probe went from ~1 s per request serial to 5.8 s,
# enough to turn a 28-minute episode into one that hits the 90-minute wall.
#
# The index is (GPU + SLOT - 1) mod N.  Multiplying the GPU by the slot count
# instead would alias whenever the multiplier and N share a factor, which is how
# an earlier version produced 8/4/8/4 across four keys rather than 6 each.
#
# The pool lives beside the other mutable state rather than in /tmp, which holds
# the single-key file that workers already running still read on every claim.  A
# slot keeps its key for the whole campaign: rotating mid-run would make a result
# impossible to attribute to a fixed configuration.
POOL="$STATE/keys.txt"
KEYS=()
if [ -s "$POOL" ]; then
  mapfile -t KEYS < <(grep -v '^[[:space:]]*$' "$POOL")
else
  mapfile -t KEYS < <(grep -v '^[[:space:]]*$' "$KEYFILE" 2>/dev/null)
fi
NKEYS=${#KEYS[@]}
if [ "$NKEYS" -eq 0 ]; then
  echo "[$NAME] $(date -Is) FATAL no key in $POOL or $KEYFILE" >> "$LOG"
  exit 2
fi
KEY_I=$(( (GPU + SLOT - 1) % NKEYS ))
SLOT_KEY="${KEYS[$KEY_I]}"
echo "[$NAME] $(date -Is) key $((KEY_I+1))/$NKEYS selected" >> "$LOG"
while :; do
  # An empty or unreadable counter must mean "nothing claimed yet", never "the
  # queue is drained": `[ "" -ge N ]` is an error, its failure used to make the
  # whole flock body print nothing, and every slot read that as a drained queue
  # and exited.  A truncated next.idx (one interrupted launch wrote 0 bytes) then
  # silently cost 23 of 24 slots.  Default to 0 and let the bounds check decide.
  idx=$(flock "$STATE/lock" bash -c '
    i=$(cat "'"$STATE"'/next.idx" 2>/dev/null)
    case "$i" in
      ""|*[!0-9]*) i=0 ;;
    esac
    if [ "$i" -ge '"$TOTAL"' ]; then echo ""; else echo "$i"; echo $((i+1)) > "'"$STATE"'/next.idx"; fi')
  [ -z "$idx" ] && break
  line=$(sed -n "$((idx+1))p" "$STATE/jobs.txt"); task=${line%% *}; episodes=${line##* }
  # A claim past the end of jobs.txt (TOTAL and the file drifted apart) has no
  # task name; running the runner with an empty one would burn a container slot
  # on a task that does not exist.
  if [[ -z "$task" || ! "$episodes" =~ ^[1-9][0-9]*$ ]]; then
    echo "[$NAME] $(date -Is) SKIP  idx=$idx (invalid line in jobs.txt)" >> "$LOG"
    continue
  fi
  echo "[$NAME] $(date -Is) START idx=$idx $task (episodes=$episodes)" >> "$LOG"
  # Everything about "how many", "which directory" and "what to delete" belongs
  # to the process that owns it: mechctl pins the ledger and rebuilds the
  # manifest, and run_mech_container.sh removes the caches of the run directory it
  # created, once the container exits.  A slot only claims a task.
  #
  # The sweep that used to live here diffed RUNS_ROOT and deleted other slots'
  # live directories; see the cleanup comment in run_mech_container.sh.
  # mechctl owns the persistent boot budget for this task. Only a retryable
  # initialization failure gets another container in this claim.
  while :; do
    mechctl_rc=0
    MECH_KEY="$SLOT_KEY" "$PY" -m longmech.ctl --profile "$PROFILE" run-one \
        --runner "$RUNNER" \
        --task "$task" --gpu "$GPU" --slot "$SLOT" --episodes "$episodes" \
        --log "$LOG" --key-file "$KEYFILE" --delta "${MECH_EVAL_DELTA:-0}" --execute >> "$LOG" 2>&1 || mechctl_rc=$?
    echo "[$NAME] $(date -Is) END   idx=$idx $task rc=$mechctl_rc" >> "$LOG"
    case "$mechctl_rc" in
      0) break ;;
      75) echo "[$NAME] $(date -Is) STOP $task (insufficient disk headroom)" >> "$LOG"
          exit "$mechctl_rc" ;;
      79) echo "[$NAME] $(date -Is) STOP $task (container or runner exit unconfirmed)" >> "$LOG"
          exit "$mechctl_rc" ;;
      77) echo "[$NAME] $(date -Is) RETRY $task (initialization failure)" >> "$LOG"
          continue ;;
      76|78) echo "[$NAME] $(date -Is) QUARANTINED $task (rc=$mechctl_rc)" >> "$LOG" ;;
      *) echo "[$NAME] $(date -Is) REFUSED $task (mechctl rc=$mechctl_rc)" >> "$LOG" ;;
    esac
    break
  done
done
echo "[$NAME] queue drained $(date -Is)" >> "$LOG"
