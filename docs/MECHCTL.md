# mechctl — single-ledger control plane

The bench's `scripts/internal/summarize_result.py` scores by reading **one**
`_result.json`: the lexicographically largest direct child of `<seed>_<info>/`
that contains one. The campaign previously tracked progress with a union across
views reported **469 / 343 / 241** episodes for the same 44 tasks, and
`resume_map.txt` disagreed with the scorer's directory for all 44 tasks.

`longmech.ctl` uses the scorer's ledger as the source of progress.

## Invariants

```
I1  len(details) == success_nums + fail_nums == eval_time
I2  len(details) == planner.have == scorer.count
I3  exactly one directory under <seed>_<info>/ carries _result.json, and it is
    the one latest_timestamp_dir() returns
I4  details keys stay 0..n-1 (the scorer sorts by key and takes the first N)
I5  target == min(layout files, _task.yml eval_nums, 25 if paired else 50)
I6  one writer per (task, seed) at a time
I7  the resume manifest is rebuilt from the ledger before every launch
I8  a run stops on unstable-count / no-ledger-growth, independent of log parsing
I9  launch requires disk headroom, infrastructure failures stop the attempt,
    and poisoned results are ineligible for progress, resume, or adoption
```

`python3 -m longmech.ctl verify` fails closed on I1–I3, V5 (manifest counters),
V7 (renumbered keys), and `I9_INFRA_POISON`. It reports a held lease (I6) as a
warning.

## Modules

| module | owns |
|---|---|
| `config.py` | profile → `Campaign` (bench, benchmark, env_cfg, seed, policy) |
| `target.py` | **the only** implementation of I5 |
| `oracle.py` | imports the bench summariser; conformance by construction |
| `ledger.py` | poison-aware ledger selection, archive, manifest rebuild, lease |
| `plan.py` | immutable `plan.json`, refused when it no longer matches the tree |
| `journal.py` | per-layout attempts and task initialization failures |
| `health.py` | I8 and I9 stopping rules |
| `runner.py` | container invocation and disk headroom preflight |
| `supervise.py` | monitor the container, run log, and policy records |
| `containers.py` | **the only** answer to "which containers are ours" |
| `clean.py` | cache sweep protected by Docker mount sources |
| `drive.py` | ledger-based pass loop and per-task initialization retry budget |
| `verify.py` | the gates |

## What changed in the campaign scripts

The shell scripts delegate target calculation, directory selection and progress
reporting to `longmech.ctl`.

* `slot_worker.sh` claims `(task, episodes)` from `jobs.txt` and calls

  ```bash
  python3 -m longmech.ctl run-one --task T --gpu G --slot S --execute
  ```

  `run-one` takes the write lease, pins the ledger, rebuilds the manifest, runs
  the container with `EVAL_NUM=<target>`, supervises it, refreshes the manifest,
  and journals the attempt.

* `drive_to_completion.sh` calls `python3 -m longmech.ctl shortfall` to regenerate
  `jobs.txt` each pass. `--jobs-from-file` tells the launcher to use those rows
  as written. The driver reports `[done]` when every task meets its target and
  verification passes. It reports an incomplete campaign if quarantine leaves
  no runnable tasks.

* `plan_jobs.py` uses `longmech.ctl.target.effective_target` (I5) for
  `--all-layouts` and `ledger.inspect` for `--skip-complete`. The profile still
  selects the initial tasks and requested counts used by `--strict` preflight.
  `run-one` resolves its own target against the bench.

## Container ownership is a label, not a name

Four shell sites used to match `^mech-` on `docker ps`. When the control plane
started naming its containers `mechctl-*` so that `supervise` could stop exactly
its own, all four stopped seeing them -- and two of those sites were harmful: the
driver's drain wait would start the next pass while the current one ran, and the
cache sweep would delete a running container's shader cache.

Patching the pattern in four places would have left the same trap for the next
rename, so ownership moved to the container:

* `run_mech_container.sh` attaches `mechctl.campaign`, `mechctl.run-id` and
  `mechctl.role` labels using `python3 -m longmech.ctl containers --label-args`.
* `python3 -m longmech.ctl containers [--count|--names|--run-epochs|--stop]`
  selects campaign containers by label.
* `LEGACY_PREFIXES` exists for containers started before labels, and is defined
  once, in that module.

`tests/ctl/test_containers.py` fails if any `*.sh` file reintroduces a name match,
so the trap cannot come back quietly.

## How a run is stopped

`run-one` passes `MECH_CONTAINER_NAME=mechctl-<task>-<pid>` to the runner and
records the name when it takes the lease. The supervisor stops that exact name
and checks the `mechctl-` prefix before calling Docker. The lease protects the
owner during manifest writes and the runner and container if the owner exits.
Supervision renews the lease timestamp while polling. If `--wait-timeout`
expires, `run-one` keeps the lease and skips the post-run manifest rebuild.

The supervisor polls every `--poll-interval` (default 2 s). I9 failures take
effect on detection. I8 uses the following rules.

1. `unstable_nums >= --max-unstable` (default 8) — the evaluator's own count of
   retired envs, read from the resume manifest;
2. no ledger or log activity for `--max-quiet` (default 900 s). The supervisor
   uses `--first-result-timeout` (default 7200 s) until this run lands a batch;
3. a capture-failure marker in the log, acted on only once the in-flight batch
   has landed (`_result.json` mtime moved) or `--settle` (300 s) elapsed, so the
   batch that was already evaluated is not thrown away.

## I9 infrastructure quarantine

`run-one --execute` checks the filesystems for the ledger, run scratch, campaign
state, and log before launching. `run_mech_container.sh` also checks its scratch,
evaluator output, and any supplied policy-record destination before Docker.
`runner.check_disk_headroom(path, min_free_gb=80.0)` returns available GiB or
raises `DiskHeadroomError`. For a new path it checks the closest existing
parent. Set `MECH_MIN_FREE_GB` or pass `--min-free-gb` to `run-one` or
`disk-preflight PATH...`. The default is 80 GiB on each checked filesystem.

The supervised runner mounts a fresh `<ledger>/_policy_runs/attempt-*/` as
`LONGMECH_RESULT_DIR` for the policy. The watcher accepts per-episode
`episode_record.json` and `result.json` files there and tails the slot log from
the launch offset. A policy `status: infra_error`, an ENOSPC diagnostic such as
`No space left on device (os error 28)`, or two consecutive finished episodes
with both `env_steps` and `calls` equal to zero triggers an immediate stop.
The structured records and finished log summaries can each establish a streak.
On I9 aborts the supervisor calls `docker stop --time 0` for the named container
and falls back to `docker kill` if needed. It allows 30 s for the runner to exit
by default, configurable with `--wait-timeout`.

Before launch, `run-one` writes `_infra_quarantine.json` with the previous result
file's identity. A changed result stays in quarantine if an infrastructure
failure or supervisor interruption prevents validation. The prewritten guard
also works if ENOSPC prevents writing a crash reason later. If the attempt
left the previous result untouched, that result remains eligible.

For existing runs, place correlated records or `_infra_quarantine.json` markers
under the ledger directory or in `MECH_POLICY_RECORDS/<run-or-window-id>/`.
The ID can be the ledger directory name, its `_result.json` `run_id`, or its
`window_id` or `window`. The optional `MECH_POLICY_RECORDS/<run-or-window-id>.log`
must contain only that run or window's log. A correlated structured error or
quarantine marker is sufficient evidence. The log heuristic requires at least
five distinct zero-score layouts plus a correlated ENOSPC, `infra_error`, or
zero-step/zero-call log entry. A zero score alone remains eligible.

`ledger.choose(candidates, policy_root=...)` returns the largest eligible ledger
or `None`. `mechctl verify` reports `I9_INFRA_POISON` as blocking and shows the
scorer's raw count. The progress report and queue exclude the poisoned scores.
`adopt` previews which candidates it will archive and `adopt --apply --yes`
performs the moves under the write lease. It keeps the best eligible ledger
even if it has fewer episodes than the poisoned one. If every candidate is
poisoned, the next launch starts a new ledger after adoption.

The journal counts failed simulator boots per task until scored progress or an
operator reset. A slot retries an initialization failure up to the default cap
of three failed boots, shared across slots and passes. Set `MECH_INIT_RETRY_CAP`
or pass `run-one --init-retry-cap N`. After correcting the boot failure, use
`reset-init --task T` to clear the budget. `shortfall --write-jobs` omits tasks
with poisoned ledgers or an exhausted boot budget.

| Exit code | Meaning | Slot behavior |
|---|---|---|
| `75` | Insufficient disk headroom | Stop the slot |
| `76` | `infra_quarantine` | Continue to the next task |
| `77` | Initialization failure with retries remaining | Retry the task |
| `78` | `soft_oom_quarantined` | Continue to the next task |
| `79` | I9 stop or runner exit could not be confirmed | Stop the slot and retain the lease and result guard |

## Why the target changed from 2015 to 1700

`sum(min(disk, 50))` = 2015, but `sum(min(disk, 50, _task.yml))` = 1700. The 315
difference is 24 tasks (12 paired halves) that `--all-layouts` asked to run at
30/50 while `eval_client/main.py` clamps `eval_num = min(EVAL_NUM, eval_nums)` to
25. No driver could ever satisfy those targets; with the new rule the plan is
reachable by construction.

## Use

From the repository root, put `src` on `PYTHONPATH` or install the project to get
the `mechctl` console script. Campaign commands require PyYAML, which is in the
`dev` extra. Both entry points accept `--profile PATH` before the subcommand.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python3 -m longmech.ctl report      # target / have / gap
python3 -m longmech.ctl verify      # exits 1 on blocking violations
python3 -m longmech.ctl shortfall   # <task> <have> <target>
python3 -m longmech.ctl plan --out /tmp/plan.json
python3 -m longmech.ctl adopt      # preview archive and manifest changes
python3 -m longmech.ctl disk-preflight --min-free-gb 80 "$MECH_STATE"
python3 -m longmech.ctl run-one --task T --gpu 0            # prepares a run
python3 -m longmech.ctl run-one --task T --gpu 0 --execute  # starts a container
python3 -m longmech.ctl reset-init --task T                 # clears boot quarantine
```

`adopt --apply --yes` archives other candidates in `<seed>_<info>/_archive/` and
rebuilds each resume manifest from its ledger. A dry `run-one` writes its
preparation state, including the manifest and journal.

## Migration order

1. Stop the campaign and confirm its writers have exited.
2. Run `python3 -m longmech.ctl verify` and record the blocking violations.
3. Review `python3 -m longmech.ctl adopt`, then run it with `--apply --yes` to
   archive shadowed directories and rebuild manifests.
4. Rerun `verify` and compare the `report` official total with the adopted ledgers.
5. Run `python3 -m longmech.ctl shortfall --write-jobs "$MECH_STATE/jobs.txt"`
   and `launch/cluster/launch_mech.sh --jobs-from-file`. `drive_to_completion.sh`
   also generates the queue from the ledger.

## Cluster configuration

* `launch/cluster/mech-profile.yml` supplies the site defaults. Set `MECH_PROFILE`
  or use `--profile` to choose another profile. `MECH_BENCH` overrides `bench`
  and `MECH_POLICY` overrides `policy`, whose default is `LongMech`. Existing
  result trees can be inspected by selecting their original policy label.
* Deploy the LongMech policy adapter at `<bench>/XPolicyLab/policy/LongMech` or
  set `MECH_POLICY_DIR` to an absolute path whose basename matches `policy`.
  The bundled runner targets `RoboDojo`, `arx_x5`, and
  `ckpt_name=none,action_type=joint`. Use `--runner` or `MECH_RUNNER` for other
  evaluator configurations. The profile's optional `model` is forwarded via
  `LONGMECH_MODEL` for the adapter to resolve through `AgentConfig`.
* The state directory defaults to `$MECH_STATE` (`/tmp/longmech/launch`). All slots
  writing one campaign must share `MECH_STATE`. Workers read the key pool from
  `$MECH_STATE/keys.txt` and fall back to profile `key_file` or `MECH_KEY_FILE`.
  For direct `run-one` invocations, `MECH_KEY` takes precedence over the file.
* `run_mech_container.sh` allocates its own `RUN_DIR` and removes only its
  `cache/{xdg,kit,cuda}` after Docker exits. It retains `home/`, `data/`, and
  `config/`. For recovery, preview `python3 -m longmech.ctl clean --dry-run`
  between launches. The sweep protects live caches using `docker inspect`
  mount sources and aborts if it cannot read them.
* A prior sweep removed shader caches from active containers. The simulator
  aborted, RTX failed to publish `/rtx/dataWindowNDC/{0..3}`, and Replicator's
  overscan resize failed when it tried to subtract those missing values.
  `MECH_KIT_NDC` remains an opt-in mitigation. Leave it unset for normal runs.
* Validate the adapter, real scorer, and live container lifecycle on the target
  cluster. The local suite uses a fixture bench and simulated Docker interactions.
