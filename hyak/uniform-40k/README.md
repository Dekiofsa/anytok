# Uniform run from update 20,000 to 40,000 on one Tillicum H200

The upstream Uniform run (`qingy2024/anytok-pool-smollm2-20k`: one of the 1,000 pool tokenizers drawn uniformly per
update, trainer `runtime/anytok_pool_20k/scripts/train_joint_smollm_input.py`, SHA-256 `c6406d26...`) stopped at update
20,000 of its 190,000-update schedule on one Modal B300. This kit continues it from its step-20,000 full restart to
update 40,000 on one H200, as the comparison for the online run.

**Every submission (`submit_uniform_40k.sh submit ...`) needs the user's explicit yes first, given for that one job.**
A yes for one job is not a yes for the next. Deleting anything (the smoke copies, old saves) also needs the user's yes.
The staging and submit scripts delete nothing. The wrapper deletes only what the Modal run deleted: the trainer prunes
off-grid stop saves, and the wrapper compacts grid saves to their weights. Its pre-flight also repairs what a killed job
left behind, but only in a job that a person submitted after the user's yes (see "When a job does not end cleanly"):
the job file sets `--no-requeue`, so Slurm never starts a job a second time on its own.

## How the run was actually done (2026-12-06 to 07)

The gated procedure in the Runbook below (`stage_uniform_40k.sh`, `uniform_40k.sbatch`, `submit_uniform_40k.sh`) was
written and tested against a fake cluster, but it was **not used** for this run. The run was staged by hand and
submitted with plain `sbatch`. The wrapper `resume_uniform_40k.py` is the one part both paths share, and it ran
unchanged (SHA-256 `0043ac083983a7602f6646881cb8943998e46ee014a3adbbde3487bad870f771`). The scripts as they ran are in
`as-run/`.

**Where.** `W=/gpfs/scrubbed/$USER/anytok-uniform-40k`: `code/` (the 17 pinned code files), `run/` (the run folder),
`kit/` (the scripts as used) and `logs/`. The inputs and the Python environment are in
`/gpfs/projects/stf/$USER/anytok-data/`. `run/step-020000/` holds hard links to the step-20,000 weights and optimizer
state that the online run had downloaded, and `state.pt` fetched from the pinned revision of the source repository.

**Jobs.** All on `gpu-h200` with one GPU and account `stf`. Unless noted they ran `as-run/job_uniform40k.sh`
(`--no-requeue`, `--signal=B:TERM@300`), which `exec`s the wrapper with `--code $W/code --inputs
/gpfs/projects/stf/$USER/anytok-data/input --run $W/run` and passes its own arguments on.

| Job | What | Outcome |
| --- | --- | --- |
| 572061 | Step 20,000 scored on the H200 without training (`--mode eval20000`), debug queue | Exit 1: the largest difference from the values the source run logged is 0.000764 BPB, above the wrapper's tolerance of 0.0005. Examples, bytes and truncated forms equal the logged counts. |
| 572068 | The same without the memory fix (`as-run/job_eval_nofix.sh`, `as-run/eval_nofix.py`), debug queue | Exit 1 with the same numbers to every digit, so the memory fix does not change this evaluation; the GPU type is the remaining known difference from the source run. The run was started after these two checks. |
| 572737 | Stop-and-resume test on a scratch copy of the run folder (`as-run/job_smoke.sh`), debug queue | Completed: a timed stop at update 20,244, a resume, and 40 more updates. Against the real run over updates 20,001 to 20,284, the tokenizer draws, scored tokens, truncated forms and learning rates are identical in all 284 updates; the losses are identical through update 20,033 and differ by at most 0.009 after it. |
| 572725 | Training from update 20,000: `sbatch --qos=normal --time=24:00:00 --job-name=uniform40k --output=$W/logs/seg-%j.out $W/kit/job_uniform40k.sh --stop-at-update 40000 --stop-after-seconds 85500` | Completed. It started on 2026-12-06 at 02:52 PST and stopped itself on its timer at update 37,670 after 23:45:40, with a full restart there. |
| 572878 | The rest: the same line with `--time=06:00:00 --dependency=afterok:572725 --kill-on-invalid-dep=yes` and `--stop-after-seconds 20700`, submitted while 572725 was running | Completed. It started on 2026-12-07 at 02:38 PST, 24 seconds after 572725 ended, resumed from the full restart at update 37,670, reached update 40,000 and ended after 03:13:06, at 05:51 PST. `status.json` says `complete`. |

**What was seen.** The largest vocabulary (128,000 entries, first drawn at update 20,116) peaked at 115.87 GiB of
allocated GPU memory, so every draw fits the H200 with the memory fix. The two training
jobs ran for 97,126 seconds together (26 hours 59 minutes), 4.86 seconds per update with the checks and saves every
500 updates included, and the five jobs used 27.47 GPU-hours. In the trainer's own check on the two held-out check
tokenizers, generated BPB went from 1.0490 and 1.0188 at update 20,000 (the values the source run logged) to 1.0287
and 0.9917 at update 40,000, and canonical BPB from 1.0022 and 1.0026 to 0.9810 and 0.9823.

**Publishing.** The saves went to the Hugging Face Hub from about four hours before the run ended until a few minutes
after it (2026-12-07, 01:40 to 05:55 PST), into
[`uniform-40k/` of Dekiofsa/RLtokenizers](https://huggingface.co/Dekiofsa/RLtokenizers/tree/main/uniform-40k).
`start_upload_uniform_40k.sh` ran `scripts/upload_online_run_checkpoints.py` in a tmux session on a login node with
`--full-multiple 2000 --first-step 20500 --no-records --step-offset 0`, because in this run only the full restarts at
multiples of 2,000 stay full: every other save is stripped to its weights or deleted later, and must not be published
while it is full. After the run, `stage_hub_records_uniform_40k.sh` built the folder of small files (the folder's
README, `SOURCE.json`, the run's records, the job logs, the scripts as run and the upload receipts), and
`scripts/publish_online_run_tail.py` published it with `--extra`, then the repository's root README with
`--root-readme`. Step 20,000 itself is not copied: it stays in the source repository.

**How this differs from the Runbook below.** The code, the kit, the run folder and the logs live under one folder on
scrubbed storage instead of being split between project and scrubbed storage. The job file sends TERM 300 seconds before
the limit, not 600. There was one test job with two parts on one scratch copy (`smoke/run`), not two smoke jobs on
numbered copies. Staging wrote no receipts, no submit gate was used, and the job logs are `logs/seg-<job>.out` for the
training jobs and `logs/eval-<job>.out`, `logs/eval-nofix-<job>.out` and `logs/smoke-<job>.out` for the three test jobs.
The second training job was queued behind the first with `afterok`, so Slurm itself made sure the first had ended
cleanly before the second started.

## Files

| File | What it is |
| --- | --- |
| `resume_uniform_40k.py` | The wrapper. It checks the 17 staged code files against its pins (`CODE_SHA256`) and the inputs, and loads the unchanged trainer in-process, as the Modal launcher did. It also replaces the trainer's resume check with one that accepts exactly the move at step 20,000, applies the GPU-only memory fix to the hypernetwork, writes `manifest.json` for every save and compacts older grid saves, keeps `status.json` up to date and stops itself after `--stop-after-seconds`. `--mode eval20000` only evaluates the step-20,000 weights and compares them with the logged values. Its tests: `tests/test_uniform_40k_resume.py`. |
| `stage_uniform_40k.sh` | Staging, one step per call: `code CLONE`, `inputs [BUNDLE_MANIFEST]`, `run`, `smoke`. It never overwrites (receipts included: a step whose receipt exists refuses before any work), never deletes and never prints a token, and it writes a JSON receipt to `setup/` after each step. |
| `uniform_40k.sbatch` | The one job file for the evaluation-only check, the smoke segments and the long run: `gpu-h200`, one GPU, account `stf`, no CPU or memory request, `--signal=B:TERM@600`, `--no-requeue`, `--open-mode=append`. It puts only `$ENV/hyak-libpython` (the link to libpython3.12) on `LD_LIBRARY_PATH` and `exec`s the wrapper with `--code` and `--inputs` set by itself; every other argument comes from the submit script. |
| `submit_uniform_40k.sh` | The gated submission: `check` and `submit` for the kinds `eval`, `smoke` and `run`, `release JOB` after a clean end, and `release JOB failed "NOTE"` after a failure the user has seen. One submission per lock. |
| `test_submit_mock.py` | Runs the three scripts above against a fake cluster (fake `squeue`, `sacct`, `sbatch`, `scontrol`, `mmlsquota`, `hf`, `timeout`, package metadata, folders): `python test_submit_mock.py [SCRATCH_DIR]`. |
| `as-run/` | The four scripts exactly as they ran on the cluster: `job_uniform40k.sh` (the job file of both training jobs and of the step-20,000 check), `job_smoke.sh` (the stop-and-resume test), `job_eval_nofix.sh` and `eval_nofix.py` (the step-20,000 check without the memory fix). |
| `start_upload_uniform_40k.sh` | Starts the checkpoint uploader (`scripts/upload_online_run_checkpoints.py`) on a login node with this run's options. It reads the run folder and never writes into it. |
| `stage_hub_records_uniform_40k.sh` | After the run: builds the folder of small files for the Hub (texts, records, job logs, scripts as run, upload receipts) with the account name replaced by `<user>`, and checks the run's records and the new root README first. It uploads nothing. |
| `test_stage_hub_records_mock.py` | Runs `stage_hub_records_uniform_40k.sh` against a fake cluster: `python test_stage_hub_records_mock.py [SCRATCH_DIR]`. |

## Places of the gated procedure (not used for this run)

This run kept its code, kit, run folder and logs in one folder on scrubbed storage instead (see "Where" above); it used
the same inputs and environment under `$P/anytok-data/` and the same step-20,000 download as in the last row.
`<netid>` is the cluster account. On the cluster, set these first in every shell:

```bash
P=/gpfs/projects/stf/$USER        # project storage: code, kit, receipts, job records
S=/gpfs/scrubbed/$USER            # scrubbed storage: checkpoints and logs
K=$P/anytok-uniform-40k/kit       # the staged kit (after step 1)
```

| Path | What |
| --- | --- |
| `$P/anytok-uniform-40k/code/` | the 17 staged code files, read-only |
| `$P/anytok-uniform-40k/kit/` | this kit's five files, read-only |
| `$P/anytok-uniform-40k/setup/` | `stage-*.json` receipts, `submissions.jsonl`, `submit-calls.jsonl`, `failed-jobs.jsonl`, `submit-<kind>-<n>-<utc>.err`, `.submit.lock/`, `locks-used/` |
| `$P/anytok-data/input/` | the input bundle (1,062 files); `$P/anytok-data/env/train` the train environment |
| `$S/anytok-uniform-40k/run/` | the real run folder |
| `$S/anytok-uniform-40k/smoke-run-N/` | the smoke copies (a number is never used twice) |
| `$S/anytok-uniform-40k/run.interrupted/<utc>/` | step folders that the wrapper's pre-flight moved out of `run/` in a job after a failure |
| `$S/anytok-uniform-40k/logs/anytok-u40k-<kind>-<job>.log` | job logs |
| `$S/anytok-online-20k/uniform-init/checkpoints/step-020000/` | the online run's earlier download of the step-20,000 weights, hard-linked into `run/` |

## Runbook of the gated procedure (not used for this run)

This is the procedure the kit was built for. The run itself was done as described in "How the run was actually done"
above. The steps are kept because the kit and its mock test are complete and could drive a later run.

Run every command on a Tillicum login node, in this order. Each step names what must be seen before the next one.
When a step shows something else, stop and report it to the user. Do not work around a refusal.

### 0. Copy the kit to the cluster

From the repository root on the Mac. The target folder must not exist yet:

```bash
ssh <netid>@tillicum.hyak.uw.edu 'test ! -e /gpfs/projects/stf/<netid>/anytok-uniform-40k-upload'
scp -r hyak/uniform-40k <netid>@tillicum.hyak.uw.edu:/gpfs/projects/stf/<netid>/anytok-uniform-40k-upload
shasum -a 256 hyak/uniform-40k/{resume_uniform_40k.py,stage_uniform_40k.sh,submit_uniform_40k.sh,uniform_40k.sbatch,README.md}
```

The last line prints the five hashes that step 1 records.

### 1. Stage the code and the kit

```bash
bash $P/anytok-uniform-40k-upload/stage_uniform_40k.sh code $P/anytok
```

Must show: `OK: the 17 code files equal the wrapper's pins -> .../anytok-uniform-40k/code; kit (5 files, the wrapper
<12 hex>) -> .../anytok-uniform-40k/kit`. `setup/stage-code.json` must list the same five kit hashes as the Mac
printed in step 0. If the clone refuses (lines `wrong ...`), use the other clone, `$P/anytok-online-regret`, which
also holds all 17 files. A refused call puts nothing in place and leaves its `.code-building-*` folder for
inspection.

### 2. Verify the input bundle

```bash
bash $K/stage_uniform_40k.sh inputs
```

It hashes 13.4 GB, which takes minutes. Must show: `OK: all 1062 input files equal the bundle manifest`. If
`$P/anytok-data/BUNDLE_MANIFEST.json` is missing, give the clone's copy, which is the same file:
`bash $K/stage_uniform_40k.sh inputs $P/anytok/docs/raw-bpb-handoff/BUNDLE_MANIFEST.json`. The step runs once: while
`setup/stage-inputs.json` exists, it refuses (the same holds for every step and its receipt).

### 3. Build the run folder

```bash
bash $K/stage_uniform_40k.sh run
```

The step does the following:
- It checks the bundle's `uniform_run_config.json` (`794c45ad...`, 1,712 bytes) and `uniform_heldout_tokenizers.json` (`f2731fdd...`).
- It hashes the earlier copy's `lm.pt`, `optimizer.pt`, `hypernet/config.json` and `hypernet/model.safetensors` against the pinned `manifest.json` (`cb56dc79...`). This is 23.5 GB and takes minutes.
- It runs one anonymous `hf download` of `checkpoints/step-020000/state.pt` and `run/initial_eval.json` at revision `3392c838...`.
- It checks `state.pt` against `e6079237...` (5,988,373 bytes), the value the manifest also lists.

Must show: one `hf download ...` line, then `OK: .../run holds step-020000 (five files hard-linked and state.pt
downloaded, each equal to the pinned manifest) and the three run files`. `run/` then holds exactly `step-020000/`
(read-only), `run_config.json`, `heldout_tokenizers.json` and `initial_eval.json`. The hard links cost no space while
the online run's copy exists.

### 4. The evaluation-only check (debug queue, 1 hour, at most 0.90 USD)

```bash
bash $K/submit_uniform_40k.sh check eval        # must end: RESULT: every gate passed; nothing was submitted
# after the user's yes for this job:
bash $K/submit_uniform_40k.sh submit eval       # RESULT: submitted eval job <JOB> ...
```

`check` also asks the train environment for the versions the wrapper pins (Python 3.12, torch 2.15.0, transformers
5.15.1, tokenizers 0.22.2, numpy 2.3.5, safetensors 0.8.0, accelerate 1.14.0; a local suffix such as `+cu132` is
allowed) and looks for `$P/anytok-data/env/train/hyak-libpython/libpython3.12.so.1.0`. The jobs of this run
logged exactly these versions; if either check refuses, report it to the user, since a job would exit 1 within minutes.

The job loads step 20,000 the way a resume does, with the memory fix, runs the trainer's own held-out evaluation and
writes nothing into `run/`. While it runs: `squeue -u $USER`. When it has ended:

```bash
sacct -j <JOB> -X -o JobID,State,ExitCode,Elapsed        # must be COMPLETED 0:0
tail -n 3 $S/anytok-uniform-40k/logs/anytok-u40k-eval-<JOB>.log
```

The last line must be `{"stage": "eval20000_check", ..., "passed": true}`. Its rows give the H200 values next to the
values logged on the B300 (`reports/rl-tokenizer-selection-20k/data/training/sanity.csv`, rows `uniform,20000`):

- T1: generated 1.0489674, canonical 1.0021876, with 92 examples, 10,452 bytes and 596 truncated forms.
- T2: generated 1.0187582, canonical 1.0025872, with 92 examples, 10,610 bytes and 88 truncated forms.

The tolerance is 5e-4 BPB, and the three counts must be equal. Report `max_abs_difference` to the user. If `passed`
is false, or the job did not end `COMPLETED 0:0`, stop here and see "When a job does not end cleanly".

```bash
bash $K/submit_uniform_40k.sh release <JOB>     # RESULT: the used lock of job <JOB> was moved to ...
```

### 5. Make the smoke copy

```bash
bash $K/stage_uniform_40k.sh smoke
```

Must show `OK: .../smoke-run-1: step-020000 hard-linked from run/ (no extra space), the three run files copied`. The
step first hashes `run/` again. Every smoke job trains in the newest copy, never in `run/`. If a smoke job fails, the
copy it ran in is finished: after the user has seen the failure, release the job as failed (see "When a job does not
end cleanly") and stage a new copy, `smoke-run-2`. The next smoke job then starts there from update 20,000. In the
commands below, `SMOKE` is the newest copy:

```bash
SMOKE=$(ls -d $S/anytok-uniform-40k/smoke-run-* | sort -t- -k3,3n | tail -n 1); echo $SMOKE
```

### 6. Smoke segment 1: a timed stop (debug queue, 1 hour, at most 0.90 USD)

```bash
bash $K/submit_uniform_40k.sh check smoke       # defaults: 300 updates at most, timed stop 1,200 s after the wrapper starts
# after the user's yes:
bash $K/submit_uniform_40k.sh submit smoke
```

This segment checks that the wrapper's own timer stops the trainer cleanly before it reaches its update limit. After
the job ends, check `sacct` for `COMPLETED 0:0`. The log `logs/anytok-u40k-smoke-<JOB>.log` must hold, in this order:
- `verified_restart` at step 20000;
- `environment` (Python 3.12 and the pinned torch, transformers, tokenizers, numpy, safetensors and accelerate; the GPU an H200);
- `stop_timer` with `"seconds": 1200.0`;
- `execution_migration` (the guard's record: `model`, `protected_steps` and `warmup_checkpoint` changed, `memory_execution` `optimized`);
- `memory_fix_installed`;
- train rows from step 20001;
- `stop_timer_fired`, then `{"stage": "stop_requested", "signal": 15}`;
- an `eval` row, `checkpoint_manifest` and a `checkpoint` row for the stop update L;
- `{"stage": "paused_at", "step": L}`;
- `segment_end` with `"ended": "stopped"`.

The log must hold no `Traceback`. `$SMOKE/step-<L as six digits>/` (for example `step-020061/`) must hold the five
files and `manifest.json`, and `$SMOKE/status.json` must say `"stage": "stopped"`. If L equals 20,300, the update limit
stopped the job before the timer fired: report this, and give the next segment an early stop (fourth argument).

```bash
bash $K/submit_uniform_40k.sh release <JOB>
```

### 7. Smoke segment 2: resume until past update 20,116 (debug queue, 1 hour, at most 0.90 USD)

```bash
bash $K/submit_uniform_40k.sh check smoke       # defaults: 400 updates at most, stop 2,100 s after the wrapper starts
# after the user's yes:
bash $K/submit_uniform_40k.sh submit smoke
```

Update 20,005 draws 108,000 entries, 20,007 draws 124,000, and 20,116 is the first draw of 128,000. The gate refuses a
segment that could not reach 20,116. After the job (`COMPLETED 0:0`):
- The log must resume at L+1 and train past 20,116, and its train row for step 20116 must have `"tokenizer_vocab_size": 128000`.
- The log must end with `paused_at` and `segment_end`, with no `Traceback` and no CUDA out-of-memory error.

Then `release <JOB>`. If the job failed with an out-of-memory error, the long run cannot go ahead as built. Report
this to the user.

### 8. Read the memory and the pace before the long run

```bash
PY=$P/anytok-data/env/train/bin/python
$PY -c "
import json
rows = [json.loads(l) for l in open('$SMOKE/events.jsonl')]
train = [r for r in rows if r.get('stage') == 'train']
top = max(train, key=lambda r: r['peak_gib'])
print('allocated peak', top['peak_gib'], 'GiB at update', top['step'], 'with', top['tokenizer_vocab_size'], 'entries')
print('seconds per update, median', sorted(r['seconds'] for r in train)[len(train) // 2], 'over', len(train), 'updates')
for r in train:
    if r['tokenizer_vocab_size'] >= 120000: print(r['step'], r['tokenizer_vocab_size'], r['peak_gib'], r['seconds'])
"
$PY -c "import json; print(json.load(open('$SMOKE/status.json'))['job_peak'])"
```

The memory criterion is the allocated peak, the trainer's own `peak_gib` in `events.jsonl`, which decides whether a
draw fits:
- Read it at update 20,116, the first draw of 128,000 entries, and take the largest over every draw of 120,000 entries
  or more. `check run` prints both, with the headroom below the H200's 139.81 GiB.
- For comparison, the H200 handoff trainer with this memory fix allocated 115.87 GiB at 128,000 entries. That trainer
  also used an optimized embedding backward, which this run does not; this run allocated 115.87 GiB at 128,000 entries
  as well, first at update 20,116.
- Report the two peaks and their headroom to the user. Whether the headroom is enough for 20,000 updates is the
  user's decision; no gate sets a threshold.
- `job_peak.peak_reserved_gib` in `status.json` is for information only. Under expandable segments the reserved
  memory sits near the ceiling on every update, so it cannot show a shortage (the handoff trainer reserved 136.19 GiB).
- The `seconds` column gives the pace, which sets how many 24-hour jobs the long run needs.

Report all of these to the user, together with step 4's result, before asking to start the long run. The
`submit run` gate requires all of the following on the newest smoke copy:
- at least two smoke jobs, each ended with `paused_at`, the last one `COMPLETED 0:0`;
- one of them stopped by the wrapper's timer (`stop_timer_fired` and `stop_requested` in its log);
- update 20,116 trained, with a draw of 128,000 entries.

### 9. Before the first run job: the dashboard and the budget

- **Dashboard.** AGENTS.md asks for every long job in `plans/run-dashboard.json`. Add an entry like the earlier
  Tillicum ones (for example `rawbpb-heldout-pool`):
  - `adapter` `progress_json`, `platform` `Tillicum · H200`, `total` 40000, `unit` `updates`;
  - `status`: a local copy of `$S/anytok-uniform-40k/run/status.json` that an observer on the Mac fetches (it is
    in the dashboard's `progress_json` shape, with `completed` and `total` counting absolute updates);
  - `logs`: `$S/anytok-uniform-40k/logs/anytok-u40k-run-<job>.log` and `run/events.jsonl`.

  The kit does not write this file.
- **Budget.** Run `hyakusage` and read what is left on `stf`. A 24-hour job costs at most 21.60 USD. The number of
  jobs follows from the pace of step 8: 20,000 updates times the median seconds per update, divided by the 84,900 s a
  24-hour job trains, plus the start-up and the saves. Report the estimate and the balance to the user with the
  request for the first run job.

### 10. The long run, as consecutive jobs (normal queue, 24 hours each, at most 21.60 USD per job)

```bash
bash $K/submit_uniform_40k.sh check run                 # default limit 24:00:00
# after the user's yes for this job:
bash $K/submit_uniform_40k.sh submit run [HH:MM:SS]
```

Each job runs `--stop-at-update 40000` with `--stop-after-seconds` set to its limit minus 1,500 s. At that point the
trainer finishes the update, evaluates, writes a full restart at that update and logs `paused_at`, and the job ends
`COMPLETED 0:0`.

The maintenance reservation from 2026-12-08 09:00 to 2026-12-09 09:00 holds any job whose limit would cross it. The
gate reads `scontrol show res`, refuses such a job and names a shorter limit that fits, for example `check run
20:50:00`, or says to wait until the reservation ends.

After each job:
1. Check that `sacct` shows `COMPLETED 0:0`.
2. Check that the log ends with `{"stage": "paused_at", "step": L}` and `segment_end`, with no `Traceback`.
3. Check that `run/status.json` says `"stage": "stopped"` with `latest_restart` L.
4. Run `bash $K/submit_uniform_40k.sh release <JOB>`, then `check run` again.
5. Ask the user, then run `submit run`.

Never queue a job before the previous one has stopped cleanly and been released: the lock refuses a second submission
until `release`, and `release` refuses anything but `COMPLETED 0:0` with `paused_at`. A job that was killed, failed or
timed out leaves the lock and refuses every gate until a person, after the user's yes, releases it as failed (next
section).

The run is complete when the trainer logs `{"stage": "paused_at", "step": 40000}` and `status.json` says `"stage":
"complete"`. After that, `check run` says `the run is complete`.

`status.json` in each folder follows the dashboard's `progress_json` shape. It includes `step`, `completed`,
`total` 40000, `platform` `Tillicum · H200`, `profiles` and `workers`, plus `last_update`, `last_eval`, `job_peak`
and `eta_seconds` (step 9 registers it).

## When a job does not end cleanly

A job that fails, times out or is killed keeps the lock, and every gate refuses. Slurm does not run it again on its
own (`--no-requeue`). Read the job's log and `sacct -j <JOB> -o JobID,State,ExitCode,Elapsed`, and report both to the
user. Only after the user has seen why and said yes to going on, release it as failed:

```bash
bash $K/submit_uniform_40k.sh release <JOB> failed "user's yes 2026-12-07 14:10: resume after the node failure"
```

The note is what the user said yes to, and when: 8 to 300 letters, digits, spaces and `.,:;()/'_+-`. The release
takes the same checks as a plain release:
- the lock's note is that of the submission of `<JOB>`;
- `<JOB>` is the last job submitted and the newest in Slurm's records;
- no job of this run is queued, and Slurm ran the job once.

It then also requires that the job ended in a way other than `COMPLETED 0:0`. It moves the lock to
`setup/locks-used/job-<JOB>-failed` and adds a row to `setup/failed-jobs.jsonl`. What may follow depends on the kind:

- **A failed evaluation-only check:** if the job never got to its comparison (for example the environment refused,
  or the node failed), the release lets one more `submit eval` pass. If the comparison ran and differs from the logged
  values (`"passed": false`), the release refuses: that result stops the runbook, and what follows is the user's
  decision outside this kit.
- **A failed smoke job:** its copy is finished, and a smoke job on it stays refused. Stage a new copy (step 5); the
  next smoke job starts there from update 20,000. Copy numbers are never reused, so the old copy's jobs never count
  for the new one.
- **A failed run job:** `check run` now treats `run/` as `recover`. The next job resumes from the newest full
  restart: the newest step folder with `state.pt` whose manifest does not already say weights-only. That restart must
  hold a `manifest.json` that every file matches by size and SHA-256. The gate lists what the wrapper's pre-flight
  (`preflight()` in `resume_uniform_40k.py`) will repair on its own:
  - unfinished saves (`.writing-*`), which it deletes;
  - step folders newer than the restart, which it moves to `run.interrupted/<utc>/`;
  - an interrupted compaction or prune between the saves, which it finishes.

  The gate refuses what needs a person:
  - a newest restart without `manifest.json` (the pre-flight would write one for a save of the right five files, but
    whether such a save is whole is for a person to judge);
  - a pending `.run-config-*`;
  - a damaged `events.jsonl`;
  - any other check of the clean state.

  The submission row records the job as `after_failure`, and its restart as a recovery point. From then on,
  `events.jsonl` may hold the updates after that point twice. The later rows stand, and the gates check that the
  rows that stand are 20,001 to L once each.

  If the job failed on something that will happen again at the same update (an out-of-memory error, a traceback in
  the trainer), a recovery repeats the failure: tell the user so before asking.

## What is and is not identical to the original run

**The same as on Modal:**
- The code and the trainer's arguments:
  - The trainer, its `hf_hypernet` helpers and the Rust sampler are the same files, byte for byte (17 pinned files, the trainer `c6406d26...`).
  - The trainer runs in-process from `main()` with the Modal launcher's own arguments: micro-batch 32, `--save-every 500`, `--eval-every 500`, seed 42, `--resume`.
- The inputs:
  - The recipe, the corpus and the pool are pinned through the hashes in `run_config.json`, which the trainer recomputes and the guard requires to be equal.
  - The model and the warmup hypernetwork are pinned in the wrapper.
- The starting state is the published step-20,000 full restart: the LM and hypernetwork weights, the optimizer, the Python, NumPy, torch and CUDA random states, the corpus position and the tokenizer queue.
- The schedule and the data continue from there:
  - The learning-rate schedule is still the one for 190,000 updates, so update 20,001 gets the rate it would have had on Modal.
  - The data stream continues from the saved position, and the pool draws follow from the restored seed state.
- The save layout is unchanged: a save every 500 updates, with a full restart kept every 2,000 and the others compacted to weights only, as the Modal launcher did. A `manifest.json` is written for every save.
- The held-out sanity evaluation is unchanged: the same two tokenizers and the same data, every 500 updates and at every stop.

**Not the same:**
- **GPU.** One H200 (139.81 GiB usable) instead of one B300. Kernels differ, so the numbers are not bitwise equal. The evaluation-only check measures this difference at step 20,000.
- **The memory fix.** Without it, the unmodified trainer peaks at about 28 GiB plus 1.35 GiB per 1,000 entries (200.5 GiB at 128,000), so every draw of 83,000 entries or more would fail on an H200. The hypernetwork therefore runs with the upstream GPU-only memory execution (`scripts/pool_training_memory.py`, `apply_gpu_memory_fix`, with its four helper files), applied after the trainer sets its activation-checkpointing flags. The trainer's own embedding backward (around line 577) is kept, unlike in the H200 handoff trainer. This combination first trained in the jobs of this run (572737, 572725 and 572878), where the largest allocated peak was 115.87 GiB.
- **Recorded changes.** The input paths (`model`, `warmup_checkpoint`) and the protected saves (500 to 40,000 instead of 500 to 20,000) differ. Without the protected saves, the trainer would delete each new save before writing the next. The guard accepts exactly these changes and records them as `execution_migration` in `events.jsonl`. It keeps the configuration as it was on Modal in `run_config.modal.json`.
- **Job boundaries.** Jobs stop on a timer instead of on Modal's segment schedule, so each boundary leaves a full restart at an update off the 500 grid. The trainer deletes it before its next save. A resume restores every random state and the data position, the same mechanism the Modal run used between its own segments.
- **After a failed run job (only with the user's yes).** The updates after the restart are trained again from the restored state. They need not repeat the first pass exactly: the online run's two passes over updates 18,001 to 19,187 first differed at 18,026. The first pass's rows stay in `events.jsonl`, and its step folders newer than the restart go to `run.interrupted/`.
- **Compaction.** One difference, in the safe direction: a stop save off the grid does not count as the newer restart, so the last grid restart stays full until the next grid save.
- **Allocator setting.** `PYTORCH_ALLOC_CONF=expandable_segments:True` is set. It changes no numerics.
- **Where the run ends.** The run ends at update 40,000 of the 190,000-update schedule, mid-schedule, as the original ended at 20,000.

## Storage

- A full restart is 23.47 GB and a weights-only save is 8.63 GB.
- **At the end, `run/` holds:**
  - `step-020000`, hard-linked: no new space while the online run's copy exists, 23.47 GB if that copy is removed;
  - 10 full restarts at 22,000, 24,000, ..., 40,000: 234.7 GB;
  - 30 weights-only saves on the remaining 500-update steps: 258.8 GB;
  - in all, 493.4 GB of new data (the sizes in the 40 published manifests).
- **While running:** add up to three full restarts in flight (about 70 GB): the newest grid save before compaction, a stop save and one being written.
- **After a failed run job:** the step folders that the pre-flight moved to `run.interrupted/` stay on scrubbed storage (`check run` prints their size). Delete them only with the user's yes.
- **Smoke copies:** about 23.5 GB each beyond the hard links. Delete one only with the user's yes.
- **Space gate:** `check` refuses unless the scrubbed fileset and the user's scrubbed quota both have room for the saves still to come plus three full restarts, with no grace period running.
- **The 60-day purge:** scrubbed storage deletes files not accessed for 60 days. Finish within that window, and copy the saves that are kept to persistent storage (the Hugging Face Hub, as for the earlier runs). Publishing is a separate step that needs the user's yes. For this run, the 40 saves from 20,500 to 40,000 are on the Hub (`uniform-40k/`).

## Testing the kit

```bash
.venv/bin/python hyak/uniform-40k/test_submit_mock.py      # on the Mac; prints "<n> checks, 0 failed"
.venv/bin/python hyak/uniform-40k/test_stage_hub_records_mock.py   # the staging of the Hub records
.venv/bin/python -m pytest -q tests/test_uniform_40k_resume.py
```
