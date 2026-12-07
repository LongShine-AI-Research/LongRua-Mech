#!/usr/bin/env bash
# Drive a campaign to completion by repeating passes until every task meets its
# target, then stop.
#
# Why this exists
# ---------------
# The bench ships with a sticky camera failure.  A Replicator annotator dies with
# "TypeError: unsupported operand type(s) for -: 'NoneType'" inside the overscan
# resize, and from then on every capture raises.  The evaluator's handler does
# not treat that as fatal: it falls through to `env.seed_manager.eval_step()`,
# retires the layout and moves on, so the layout is spent with no episode
# recorded.  On 2026-11-25 that abandoned 604 layouts against 348 completed.
#
# The tempting fix is to patch bench/ -- tag the exception, restart the process,
# stop deleting the resume manifest.  That is editing the evaluator, which Agent
# Track §6 forbids and which cannot be talked around afterwards.  So this stays
# outside: a layout the evaluator skipped never enters the resume manifest, which
# means a second pass simply offers it again.  Repeat until the target is met.
#
# A layout that fails forever would spin here, so a task that stays scheduled but
# makes no progress for STALL_HOURS is dropped with a loud report.  The clock is
# wall-clock time, not pass count: one pass can be shorter than a single episode.
#
# Usage:
#   drive_to_completion.sh [--max-passes N] [--stall-hours N] [--dry-run]
#
# Env: MECH_STATE (default /tmp/longmech/launch)
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/profile_env.sh"
ATTEMPTS="$STATE/attempts.txt"
MAX_PASSES=20
STALL_HOURS=2
STALL_SECONDS=$((STALL_HOURS * 3600))
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-passes)   MAX_PASSES="$2"; shift 2 ;;
    --stall-hours)  STALL_HOURS="$2"; STALL_SECONDS=$((STALL_HOURS * 3600)); shift 2 ;;
    --dry-run)      DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$STATE" && : > "$ATTEMPTS" || exit 2

shortfall() {
  # tasks that have not reached their target: <task> <have> <target>
  # mechctl computes the target and excludes I9 results from progress.
  local rows
  rows=$("$PY" -m longmech.ctl --profile "$PROFILE" shortfall) || return
  GAPS=()
  if [[ -n "$rows" ]]; then
    mapfile -t GAPS <<< "$rows"
  fi
}

echo "=== drive_to_completion: max_passes=$MAX_PASSES stall=${STALL_HOURS}h ==="
[[ "$DRY_RUN" == "1" ]] && echo "    (dry run: nothing will be launched)"

pass=0
while [[ "$pass" -lt "$MAX_PASSES" ]]; do
  pass=$((pass + 1))
  echo
  echo "=== pass $pass / $MAX_PASSES ==="

  shortfall || exit 2
  if [[ "${#GAPS[@]}" -eq 0 ]]; then
    if ! "$PY" -m longmech.ctl --profile "$PROFILE" verify --quiet; then
      echo "[stop] unresolved ledger violations prevent campaign completion."
      exit 1
    fi
    echo "[done] every task reached its target."
    exit 0
  fi

  echo "[gap] ${#GAPS[@]} task(s) short:"
  printf '  %-38s %5s/%-5s\n' "task" "have" "target"
  for row in "${GAPS[@]}"; do
    # shellcheck disable=SC2086
    set -- $row
    printf '  %-38s %5s/%-5s\n' "$1" "$2" "$3"
  done

  # Drop a task only when it has genuinely stalled.
  #
  # Two earlier rules were wrong:
  #   * counting consecutive passes -- a pass can be shorter than one episode
  #     (25-90 min), so a task that was still working looked "stuck";
  #   * counting a pass the task was never scheduled in -- a task absent from the
  #     plan makes no progress by construction.
  #
  # So: remember the last recorded count and the wall-clock time it was first
  # seen unchanged, and only advance that clock when the task was in the previous
  # plan AND its completed count did not move.  Stall is then measured in hours,
  # not in passes.
  keep=(); dropped=()
  now=$(date +%s)
  for row in "${GAPS[@]}"; do
    set -- $row
    task=$1; have=$2
    prev_have=$(awk -v t="$task" '$1==t {print $2}' "$ATTEMPTS" | tail -1)
    stall_since=$(awk -v t="$task" '$1==t {print $3}' "$ATTEMPTS" | tail -1)
    ran_last=$(awk -v t="$task" '$1==t {print $4}' "$ATTEMPTS" | tail -1)

    if [[ -z "$prev_have" ]]; then
      # First sighting: baseline only.
      printf '%s %s %s %s\n' "$task" "$have" 0 0 >> "$ATTEMPTS"
      keep+=("$task")
      continue
    fi

    if [[ "$have" -gt "$prev_have" ]]; then
      # Progress: clear the stall clock.
      printf '%s %s %s %s\n' "$task" "$have" 0 0 >> "$ATTEMPTS"
      keep+=("$task")
      continue
    fi

    # No progress.  Only let the clock run if this task was actually part of the
    # previous pass; otherwise it simply was not attempted.
    if [[ "${ran_last:-0}" == "1" ]]; then
      [[ "${stall_since:-0}" == "0" ]] && stall_since=$now
    fi
    stalled=$(( now - ${stall_since:-0} ))
    printf '%s %s %s %s\n' "$task" "$have" "$stall_since" 1 >> "$ATTEMPTS"

    if [[ "${stall_since:-0}" != "0" ]] && [[ "$stalled" -ge "$STALL_SECONDS" ]]; then
      dropped+=("$task")
    else
      keep+=("$task")
    fi
  done

  if [[ "${#dropped[@]}" -gt 0 ]]; then
    echo
    echo "[WARN] no progress for ${STALL_HOURS}h while being scheduled, dropping:"
    printf '  %s\n' "${dropped[@]}"
    echo "[WARN] these are reported, not silently retried forever. Investigate the"
    echo "[WARN] task or the GPU before adding it back to jobs.txt."
  fi

  if [[ "${#keep[@]}" -eq 0 ]]; then
    echo
    echo "[stop] campaign incomplete. Every remaining task has stalled."
    exit 1
  fi

  # jobs.txt is regenerated from the ledger for the tasks that survived the stall
  # filter. mechctl also excludes quarantined tasks from this queue.
  tmp_all="$STATE/jobs.short"
  tmp="$STATE/jobs.txt.drive"
  "$PY" -m longmech.ctl --profile "$PROFILE" shortfall \
    --write-jobs "$tmp_all" > /dev/null || exit 2
  : > "$tmp"
  for t in "${keep[@]}"; do
    awk -v t="$t" '$1==t {print $1, $2}' "$tmp_all" >> "$tmp"
  done
  mv "$tmp" "$STATE/jobs.txt"
  rm -f "$tmp_all"
  scheduled=$(wc -l < "$STATE/jobs.txt")
  if [[ "$scheduled" -eq 0 ]]; then
    echo "[stop] campaign incomplete. No runnable tasks remain after quarantine filtering."
    exit 1
  fi
  echo "[plan] jobs.txt = $scheduled task(s), targets from mechctl"

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[dry-run] would launch a pass for $scheduled task(s)."
    exit 0
  fi

  echo 0 > "$STATE/next.idx"
  MECH_PROFILE="$PROFILE" bash "$HERE/launch_mech.sh" --jobs-from-file \
    >> "$STATE/drive.log" 2>&1 || exit 2

  # A worker can be active without a container while claiming or retrying a task.
  # Wait for both before overwriting its queue for the next pass.
  while :; do
    running=$("$PY" -m longmech.ctl --profile "$PROFILE" containers) || exit 2
    workers=$(systemctl --user list-units 'mech-slot-*' --no-legend \
      --state=active,activating,deactivating) || exit 2
    [[ "$running" -eq 0 && -z "$workers" ]] && break
    sleep 60
  done
  echo "[pass $pass] drained"
done

echo
echo "[stop] hit max_passes=$MAX_PASSES with work remaining:"
shortfall || exit 2
for row in "${GAPS[@]}"; do
  set -- $row
  printf '  %-38s %5s/%-5s\n' "$1" "$2" "$3"
done
exit 1
