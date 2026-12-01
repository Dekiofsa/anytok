# Online tokenizer training with the gap reward, from Uniform 20k

The upstream author's on-the-fly adversarial tokenizer training
(`qingy1337/anytok`, branch `online-tokenizer-training-20k`, commit
`384350b`) was planned to continue the Uniform 20k run for 20,000 updates
(student steps 20,001-40,000) on one H200.
Every update a policy proposes tokenizer settings, a new byte-level Unigram
tokenizer is built from a 200 MB sample with those settings, and the model
trains once on 128 examples whose prefixes are read through it. On 2026-11-27
the owner chose to run it on Tillicum, with one change to the reward
(below), which the owner approved before the run.

This is a record of what was done. The run is complete: it reached update
20,000, in five jobs. The first job was killed at its time limit after update
19,187. On 2026-11-30 four jobs with a one-hour limit continued from its full
restart at update 18,000, each from the full restart the one before it wrote,
and trained updates 18,001 to 20,000, so updates 18,001 to 19,187 were
trained twice. The report analyses the completed run and compares
the two passes over those updates.

## What must not change

- **Code.** `384350b` plus one patch, `online-regret.patch` (SHA-256
  `fbf6ec2a8c3d026b358327659a7e8532ce97a8dcc09685ca2c0f7f8f3202306a`),
  which changes four files: `scripts/online_tokenizer_training.py`,
  `scripts/run_online_tokenizer_training.py`,
  `tests/test_online_tokenizer_training.py` and
  `docs/online-tokenizer-handoff/README.md`. The patched launcher has SHA-256
  `bec4c5926daf66d8d6de297004fc375de4c927c009e7196246363bb1ddfe129e`; the
  run identity (`run-config.json`) records it with the trainer, generator and
  source hashes, and a resume refuses a different identity. The patched copy
  is not on this branch: it is the local worktree
  `modal_results/worktrees/online-regret` (gitignored), at commit `d60ee75` of
  this fork's branch `online-tokenizer-regret-20k`.
- **The one change.** The policy is rewarded with the paired transfer gap:
  continuation BPB of the training pass minus the canonical BPB of a
  no-gradient pass on the same continuations, both divided by the scored
  bytes. In `384350b` the reward was the raw transferred BPB. "Highest reward
  so far", the tokenizer the held-out checks score, became the highest gap.
  Reason: in a 410-update rehearsal of `384350b` on Tillicum the raw-BPB
  reward had a correlation of 0.90 with the canonical BPB of the same batches
  (81% of its variance was the difficulty of the text batch).
- **Inputs.** `cminst/anytok-training-inputs` at revision
  `c2421b0c046967a7eb05fa628546c5058f69d035`; the launcher checks the corpus,
  recipe and base model against its pinned digest (`c33c871a...`).
- **Settings.** Seed 42, action seed 43, generation seed 45; context-free
  REINFORCE with an EMA baseline (decay 0.99), Adam at 0.001, entropy weight 0;
  weights every 500 updates, full restart every 2,000 and at the update a job
  is told to stop after; held-out checks at updates 100, 250, 500 and every
  1,000 (23 in all, the last at 20,000). No git pull, rebuild or package
  install in the run's clone or environment while the run lasts (the identity
  hashes the generator's Python file and native library). The run identity
  did not change across the five jobs: the `run-config.json` copied after the
  last job is byte-identical to the one copied after the first.

## Starting point

The LM, hypernetwork and AdamW state of Uniform 20k:
`qingy2024/anytok-pool-smollm2-20k` at revision
`6043d83785fd40293bef0a94d588f525f153ec2f`, `checkpoints/step-020000/`
(manifest digest `badfeb74959db03947ade9023c94bd6b8e5565a22086f20a17b7f7aba4f0e35e`,
checked by the launcher). It was copied from Hugging Face straight to
Tillicum scrubbed storage. The tokenizer policy starts fresh (80 parameters
at zero). The text stream starts again from the beginning with seed 42.

## Checks before the run

All on 2026-11-27, debug QoS, one H200 each, chained `afterok`:

- `384350b` as published: smoke test 535394 (one update at vocabulary
  128,000; peak 136.19 GiB reserved), rehearsal 535395 (`--stop-after 101`:
  check at 100, full save at 101) and 535396 (`--resume`; resumed at 102,
  crossed the check at 250, caught the stop signal about five minutes before
  its 30-minute limit and stopped at 410 with a full save). Updates 1-410
  were contiguous, and the generator seeds, baseline, advantages, learning
  rates and best-so-far carried across the resume exactly. Comparing its
  rewards with the canonical BPB of the same batches gave the correlation of
  0.90 above.
- With the gap reward: smoke test 535993, rehearsal 535994
  (`--stop-after 60`) and 535995 (`--resume --stop-after 120`). The logged
  advantages replay from the gap, not from raw BPB; text hashes, seeds and
  learning rates equal the raw-reward rehearsal's; updates 1 and 2 have the
  same raw BPB as there, so the control pass leaves the training pass alone.
  The control costs about 0.27 s per update and leaves peak memory unchanged.
- The large files of the rehearsal's step-120 save (`lm.pt`, `optimizer.pt`,
  `hypernet/model.safetensors`) hold neither the account name nor a
  filesystem path (`setup/privacy-scan.txt`).

## Allocations and approvals

The owner approved, on 2026-11-27: the reward change; the smoke and rehearsal
jobs; one 24-hour normal-QoS training job; uploads to their Hugging
Face repository `Dekiofsa/RLtokenizers`, folder `online-regret-20k/`; and a
working folder on scrubbed storage. Each job asked for one H200 on gpu-h200
and no explicit CPU or memory; the scheduler gave 4 CPUs and 120G.

Job 536061 (normal QoS, 24 h) was submitted 2026-11-27 21:47 PST, started
22:00:48 on g001 and ended 2026-11-28 22:01:17 PST with state TIMEOUT. It
should have received SIGUSR1 five minutes before its limit, finished the
update, written a full restart and reported "stopped". It reacted neither to
that signal nor to the same signal sent by hand
(`scancel --batch --signal=USR1`) at 21:58:09; the cause is not known. About
30 seconds after the 22:00:48 limit Slurm ended the job; the launcher took two
more updates and began a full save, and Slurm killed the batch step about 30
seconds later
(CANCELLED, exit 0:9), before the save was finished. The last logged update
is 19,187.

The owner had also approved a short `--resume` job for the remainder; on
2026-11-28 at 20:48 PST they put it on hold, and nothing was submitted then.

## Finishing the run

On 2026-11-30 the owner lifted the hold and approved four submissions: four
jobs on the debug queue with a one-hour limit each, one after another (a job
of a few hours on the normal queue would have waited more than a day, by
Slurm's own estimate at the time; that output was not saved). Each was given
one H200, 4 CPUs and 120G, like the first job (`sacct`). Each was submitted
with the guarded resume step (`hyak/online-tokenizer-run/` holds a later
version of it; see below), `check` with the same arguments first: job 545539 with
`resume_regret_run.sh submit 01:00:00 536061 timeout debug 18500`, the others,
after `release` of the job before, with `submit 01:00:00 J clean debug N`,
N = 19000, 19500 and 20000. The first three were told to stop after 500
updates (`--stop-after`); at that update each wrote a full restart and the
status "stopped", and the next job resumed from that restart. The last was
submitted without `--stop-after` (20,000 is the end of the run): it ran the
held-out check at 20,000, wrote a full restart and the status "complete".

The four jobs were submitted with an earlier version of
`resume_regret_run.sh` and `resume_regret_gates.py`, kept in
`tillicum-complete/setup/resume-candidate/` and published under
`online-regret-20k/records/code/` (SHA-256 `9556105c93d5…` and
`85dcd79693b7…`). The copies in this branch add four refusals that the
version used lacks: `release` requires the lock's note to be two lines,
"sbatch called ..." and "submitted job JOB"; an empty time-limit or
previous-job argument is wrong usage; `release` requires the status to read
"stopped at update" followed by a number; a pace under 1 s per update gives
no estimate. On those four
points the records show: the four lock notes
(`setup/resume-locks-used/job-*/attempt` and
`setup/resume-submit.lock/attempt`) each hold exactly the two lines of a
successful submission; each submission ran with the limit 01:00:00 (not the
default 04:00:00) and with the job before it as the previous job; each release
refused nothing, and the check run right after it read the status "stopped"
at update 18,500, 19,000 or 19,500 (`setup/resume-regret-run.jsonl`); the
estimates recorded at the four submissions correspond to 3.56 to 3.73 s per
update.

| Job | Started (PST) | Ended (PST) | Elapsed | Resumed from | Updates | Ended with |
| --- | --- | --- | --- | ---: | --- | --- |
| 545539 | 2026-11-30 19:38:03 | 20:12:34 | 34:31 | 18,000 | 18,001-18,500 | "stopped" |
| 545655 | 20:14:51 | 20:49:23 | 34:32 | 18,500 | 18,501-19,000 (held-out check at 19,000) | "stopped" |
| 545788 | 20:51:22 | 21:24:43 | 33:21 | 19,000 | 19,001-19,500 | "stopped" |
| 545935 | 21:27:08 | 22:00:01 | 32:53 | 19,500 | 19,501-20,000 (held-out check at 20,000) | "complete" |

All four ended `COMPLETED 0:0`, well inside their one-hour limit. From first
to last logged update they took 3.51 to 3.73 s per update, against 4.50 s
for the first job. That difference is mostly which updates each job ran:
over the same updates 18,001 to 19,187 the logged update times
(`step_seconds`) average 3.65 s in the first job and 3.71 s in the finishing
jobs, against 4.46 s over all the first job's updates. The run's last updates
were its fastest: in the completed run the logged update times rose from
4.48 s on average in updates 1 to 2,000 to 4.77 s in 8,001 to 10,000, then
fell to 3.63 s in 18,001 to 20,000.

The first resume moved the first job's `step-018500`, `step-019000` and its
whole `events.jsonl` (42,284,595 bytes, SHA-256 `02a4323f893c…`) into
`superseded/after-018000-it45s6q6/` in the run folder and cut `events.jsonl`
back to update 18,000; its first 18,001 lines (the start row and updates 1 to
18,000) are byte-identical to the first job's. The later resumes moved
nothing: `superseded/` holds that one folder. The first job's unfinished save
was left where it was. The final `events.jsonl` (43,972,712 bytes, SHA-256
`4505716f1daf…`) holds 20,000 training rows (updates 1 to 20,000 once each),
five start rows, three "stopped" rows and a last "complete" row.

**The two passes.** Updates 18,001 to 19,187 were trained twice from the
same state: by job 536061, which wrote the full restart at 18,000 and went on
from memory (the first pass), and by jobs 545539, 545655 and 545788, the first
of which loaded that restart (the second pass, which the completed run
keeps). The report compares them. The first 25 updates after the restart
repeated the first pass exactly: for
updates 18,001 to 18,025 every logged field except timing, memory and the
job's name is equal. The first difference is in the training pass of update
18,026; the logs do not show why. The proposed settings first differ at
18,028, while the text batch drawn for each update (the same windows) is the
same in both passes. How much of each window is scored depends on the
proposed tokenizer; the scored bytes and tokens are equal in both passes at
every update through 18,306 and on 391 of the 1,187 updates in all. None of the
18 block-mean differences the report compares reaches two standard errors,
and the held-out gap at 19,000 was +0.0910 in the first pass and +0.0883 in
the second. The second pass is not an independent repeat: it draws the same
text batches and many of its proposals line up with the first pass's, so
these differences likely understate how much an independent run would
differ.

Cost at $0.90 per H200-hour, from `sacct`: the five training jobs 26.26
H200-hours, $23.64 (job 536061 24.01, $21.61; the four finishing jobs 2.25,
$2.03); all eleven jobs, with the smoke tests and rehearsals, 27.19
H200-hours, $24.47, as `hyakusage` lists. The account's budget use went from
$105.63 before the finishing jobs to $107.66 after them (of $250).

## Checkpoints and uploads

The completed run has 40 step folders, one every 500 updates from 500 to
20,000, each with weights (`lm.pt`, `hypernet/`, `policy.pt`) and a
`manifest.json`. Thirteen are full restarts with `optimizer.pt` and
`state.pt`: the nine at 2,000, 4,000 ... 18,000 and the four the finishing
jobs wrote at 18,500, 19,000, 19,500 and 20,000. The other 27 are
weights-only. The first job's own weights-only saves at 18,500 and 19,000 are
in `superseded/after-018000-it45s6q6/`. The kill left an unfinished save of
update 19,187 (`.writing-rjcb8v5w`, no manifest); it is still in the run
folder, was not validated and is not published.

An uploader on a Tillicum login node, outside the job, publishes finished
step folders to `Dekiofsa/RLtokenizers`, `online-regret-20k/step-NNNNNN/`.
It reads the run folder and never writes into it. A full restart goes up as
soon as it exists, a weights-only folder only after a later full restart is
verified on the Hub. Every file is searched for the account name and home
path and compared with the manifest's SHA-256 before upload; after the
commit the Hub copy is compared with the manifest and a receipt is written.
The record files (`events.jsonl`, `milestones.json`, `run-config.json`,
`status.json`) go up when the run reports "stopped" or "complete".

The first job never reported either, and 18,500 and 19,000 are newer than
its newest full restart, so the uploader stopped after the 36 folders through
18,000. After the job ended, the uploader's own checks were run once more,
by hand (`publish_online_run_tail.py`), for what was left: the first pass's
`step-018500` and `step-019000` (commits `d0b3277a`, `d64bced1`), the record
files as of update 19,187 (receipt `records-ended-019187`, commit `ecf3a549`)
and the setup code, job logs and upload logs under `records/` (receipt
`extra-5f7acb1e54fd`), all on 2026-11-28 PST. The uploader stopped on its
`STOP` file at 22:07 PST that night; its log, copied after the last job,
shows no later run.

The completed run was published on 2026-11-30 between 22:02 and 22:15 PST
(2026-12-01 06:02 to 06:15 UTC) with `hyak/online-tokenizer-run/publish_final_run.sh`
and `stage_final_extras.sh`, nothing deleted. The receipts show, in order:

- the first pass's tail at `online-regret-20k/first-pass-tail/`: its
  `step-018500` and `step-019000` (receipts verified 06:02:57 and 06:03:17
  UTC) and its four record files (06:03:19 UTC), each receipt listing the same
  files, sizes and SHA-256 as the first pass's original receipt;
- the completed run's full restarts `step-018500`, `step-019000`,
  `step-019500` and `step-020000` at `online-regret-20k/` (06:08:48 to
  06:13:05 UTC), the first two replacing the first pass's folders of the same
  names, and its four record files at `online-regret-20k/` (receipt
  `records-ended-020000`, stage "complete" at update 20,000, 06:13:11 UTC),
  replacing the first pass's. The replaced copies remain in the repository's
  history at the commits above;
- 17 small files at `online-regret-20k/` (receipt `extra-d94fb052857a`,
  06:14:38 UTC): the folder README, `first-pass-tail/README.md`, the four
  finishing jobs' logs and `sacct.txt`, the submit and resume records, the
  resume and publish scripts as run, the publish logs and `receipts.json`;
- the repository's root README (receipt `root-readme-4679671e6989`, 06:14:39
  UTC).

All 40 step folders of the completed run have receipts; only the unfinished
save is not published. The receipts before this publish are kept in
`tillicum-complete/receipts-before-publish/`. Copies of the first pass's
three original receipts are kept in `tillicum-complete/first-pass-receipts/`:
the publish wrote new `step-018500.json` and `step-019000.json` over two of
them in the receipts folder, while `records-ended-019187.json` kept its name
and content. A listing of the repository taken afterwards
(`tillicum-resume-2026-11-30/hf-check/tree-after-extras.json`) has 842
files, 1,377.0 GB; `online-regret-20k/` has 277 files, 555.3 GB, including
`first-pass-tail/` (15 files, 17.3 GB). The report's checkpoint table and
its publishing paragraph are built from the receipts the extract script is
given, and it checks the sizes and SHA-256 that each records receipt
recorded from the Hub against the copy of each record file it reads.

## Where everything is

- Hugging Face `Dekiofsa/RLtokenizers`, folder `online-regret-20k/` (the
  completed run) and `online-regret-20k/first-pass-tail/` (the first pass's
  saves at 18,500 and 19,000 and its records).
- Cluster: `/gpfs/scrubbed/<user>/anytok-online-20k/regret-run` (the run
  folder, with `superseded/after-018000-it45s6q6/` and the unfinished save)
  with `logs/` and `upload-receipts/` beside it; setup records in
  `/gpfs/projects/<account>/<user>/anytok-online-setup`. Scrubbed storage is purged
  after 60 days without access.
- Local copies (gitignored), under
  `modal_results/archive/2026-11-scratch/d9a7a0b1-online-handoff-check/`:
  `tillicum-complete/` (the completed run, copied after the last job: `run/`
  with `events.jsonl`, `milestones.json`, `status.json`, `run-config.json`,
  the folder listing and the policy parameters read from every save;
  `manifests/`; `receipts/` as they are after the publish,
  `receipts-before-publish/`, `receipts-first-pass-tail/`,
  `first-pass-receipts/`; `first-pass/`, what the cluster kept of the first
  pass's tail; `publish/`, the publish logs and scripts as run; `setup/`, the
  submission and resume records and the resume helper as used; `slurm/`),
  `tillicum-final/` (the first pass's records as copied on 2026-11-28, same
  layout), `tillicum-rehearsal/` and `tillicum-regret-rehearsal/`.
- The code as run: branch `online-tokenizer-regret-20k` of this fork, commit
  `d60ee75` (`384350b` plus the reward change, nothing else).
- Helpers in this branch: `scripts/observe_online_tokenizer_run.py` (the live
  mirror), `scripts/upload_online_run_checkpoints.py` and
  `scripts/publish_online_run_tail.py` (the uploads), and
  `hyak/online-tokenizer-run/` (the guarded resume step, a later version of
  the one that submitted the four finishing jobs, and the scripts that
  published the first pass's tail and the completed run).
- Live mirror: `modal_results/online_tokenizer_regret_20k/` (`status.json`,
  `events.jsonl`, `observer.log`); it holds the completed run's log, and
  `events.before-2026-12-01T033941Z.jsonl` there is the first pass's whole
  log (the same SHA-256). Dashboard entry: `online-tokenizer-regret-20k`,
  category Training.

## Results

The report is `reports/online-tokenizer-regret-20k/`. To rebuild it from the
local copies, from the repository root:

```bash
R=modal_results/archive/2026-11-scratch/d9a7a0b1-online-handoff-check
C=$R/tillicum-complete
.venv/bin/python -B -E -s scripts/extract_online_tokenizer_regret.py \
    --run $C/run --receipts $C/receipts --manifests $C/manifests --setup $C/setup \
    --sacct $R/tillicum-rehearsal/sacct.txt $R/tillicum-regret-rehearsal/sacct.txt \
            $C/slurm/sacct-536061.txt $C/slurm/sacct-resume.txt \
    --scontrol $C/slurm/scontrol-545655.txt $C/slurm/scontrol-545788.txt $C/slurm/scontrol-545935.txt \
    --hyakusage $C/slurm/hyakusage.txt \
    --preliminary modal_results/worktrees/online-regret/docs/online-tokenizer-handoff/preliminary-results.json \
    --first-pass $R/tillicum-final --archived $C/first-pass \
    --tail-receipts $C/receipts-first-pass-tail
.venv/bin/python -B -E -s scripts/report_online_tokenizer_regret.py
.venv/bin/python -B -E -s scripts/report_online_tokenizer_regret.py --check
.venv/bin/python -B -E -s -m pytest -q tests/test_online_tokenizer_regret_report.py
```

The first command writes `data/` (and refuses to write if a private string
would survive). It reads the completed run's records from `tillicum-complete/`
and the first pass's from `tillicum-final/` (`--first-pass`), checks the
first pass's log against the size and SHA-256 of the copy the cluster
archived (`--archived`), and writes the first pass's updates 18,001 to 19,187
to `data/first_pass_updates.csv.gz` and `data/first_pass.json`, apart from
the completed run's 20,000 updates in `data/updates.csv.gz`. `--scontrol`
gives the saved `scontrol show job` texts of three finishing jobs; their
submit lines show the `--stop-after` each was given (545539's is not among
them, and its stop follows the resume helper's rule: the flag only before the
last planned update, read from the helper as run in
`$C/setup/resume-candidate/`; without it the script refuses). The second
command builds everything else from `data/` alone, with no network; `--check`
rebuilds in a temporary folder and compares every file. Run on 2026-12-01
into a scratch folder, the first command gave `data/` byte for byte as it is
in the report. After new receipts arrive, copy them into `$C/receipts` (or
`$C/receipts-first-pass-tail` for `first-pass-tail/`) and run all four
again.
