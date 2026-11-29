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

This is a record of what was done. The run ended at its time limit after
update 19,187 of 20,000; it is not complete.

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
  `modal_results/worktrees/online-regret` (gitignored).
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
  weights every 500 updates, full restart every 2,000; held-out checks at
  updates 100, 250, 500 and every 1,000. No git pull, rebuild or package
  install in the run's clone or environment while the run lasts (the identity
  hashes the generator's Python file and native library).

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
2026-11-28 at 20:48 PST they put it on hold, and nothing was submitted. A
resume would restart from the full restart at 18,000. Cost at $0.90 per
H200-hour: job 536061 24.01 H200-hours, $21.61; all seven jobs 24.93
H200-hours, $22.44, as `hyakusage` lists.

## Checkpoints and uploads

38 step folders: weights (`lm.pt`, `hypernet/`, `policy.pt`) every 500
updates from 500 to 19,000; the nine at 2,000, 4,000 ... 18,000 are full
restarts with `optimizer.pt` and `state.pt`. Each has a `manifest.json`.
The kill left an unfinished save of update 19,187 (`.writing-*`, no
manifest); it was not validated and is not published.

An uploader on a Tillicum login node, outside the job, publishes finished
step folders to `Dekiofsa/RLtokenizers`, `online-regret-20k/step-NNNNNN/`.
It reads the run folder and never writes into it. A full restart goes up as
soon as it exists, a weights-only folder only after a later full restart is
verified on the Hub. Every file is searched for the account name and home
path and compared with the manifest's SHA-256 before upload; after the
commit the Hub copy is compared with the manifest and a receipt is written.
The record files (`events.jsonl`, `milestones.json`, `run-config.json`,
`status.json`) go up when the run reports "stopped" or "complete".

The run never reported either, and 18,500 and 19,000 are newer than the
newest full restart, so the uploader stopped after the 36 folders through
18,000. After the job ended, the uploader's own checks were run once more,
by hand (`publish_online_run_tail.py`), for what was left: `step-018500`,
`step-019000`, the record files as of update 19,187 (receipt
`records-ended-019187`) and the setup code, job logs and upload logs under
`records/` (receipt `extra-5f7acb1e54fd`). All 38 step folders now have
receipts; only the unfinished save is not published. The report's checkpoint
table is built from whatever receipts the extract script is given, and it
checks the sizes and SHA-256 that the receipt recorded from the Hub against
the copy of each record file it reads.

## Where everything is

- Hugging Face `Dekiofsa/RLtokenizers`, folder `online-regret-20k/`.
- Cluster: `/gpfs/scrubbed/<user>/anytok-online-20k/regret-run` (the run
  folder) with `logs/` and `upload-receipts/` beside it; setup records in
  `/gpfs/projects/<account>/<user>/anytok-online-setup`. Scrubbed storage is purged
  after 60 days without access.
- Local copies (gitignored), under
  `modal_results/archive/2026-11-scratch/d9a7a0b1-online-handoff-check/`:
  `tillicum-final/` (`run/` with `events.jsonl`, `milestones.json`,
  `status.json`, `run-config.json`, the folder listing and the policy
  parameters read from every save; `manifests/`, `receipts/`, `setup/`,
  `slurm/`), `tillicum-rehearsal/` and `tillicum-regret-rehearsal/`.
- The code as run: branch `online-tokenizer-regret-20k` of this fork, commit
  `d60ee75` (`384350b` plus the reward change, nothing else).
- Helpers in this branch: `scripts/observe_online_tokenizer_run.py` (the live
  mirror), `scripts/upload_online_run_checkpoints.py` and
  `scripts/publish_online_run_tail.py` (the uploads), and
  `hyak/online-tokenizer-run/` (the guarded resume step, which was only run in
  check mode, and how the last upload was run on the cluster).
- Live mirror while the run trained: `modal_results/online_tokenizer_regret_20k/`
  (`status.json`, `events.jsonl`, `observer.log`). Dashboard entry:
  `online-tokenizer-regret-20k`, category Training.

## Results

The report is `reports/online-tokenizer-regret-20k/`. To rebuild it from the
local copies, from the repository root:

```bash
R=modal_results/archive/2026-11-scratch/d9a7a0b1-online-handoff-check
.venv/bin/python -B -E -s scripts/extract_online_tokenizer_regret.py \
    --run $R/tillicum-final/run --receipts $R/tillicum-final/receipts \
    --manifests $R/tillicum-final/manifests --setup $R/tillicum-final/setup \
    --sacct $R/tillicum-rehearsal/sacct.txt $R/tillicum-regret-rehearsal/sacct.txt \
            $R/tillicum-final/slurm/sacct-536061.txt \
    --hyakusage $R/tillicum-final/slurm/hyakusage.txt \
    --preliminary modal_results/worktrees/online-regret/docs/online-tokenizer-handoff/preliminary-results.json
.venv/bin/python -B -E -s scripts/report_online_tokenizer_regret.py
.venv/bin/python -B -E -s scripts/report_online_tokenizer_regret.py --check
.venv/bin/python -B -E -s -m pytest -q tests/test_online_tokenizer_regret_report.py
```

The first command writes `data/` (and refuses to write if a private string
would survive); the second builds everything else from `data/` alone, with
no network; `--check` rebuilds in a temporary folder and compares every file.
After new receipts arrive, copy them into `$R/tillicum-final/receipts` and
run all four again.
