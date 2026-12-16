# online-tuning-regret-20k: Online-RL with a different pay for the policy

Same as Online-RL, but the policy is paid for how much the model can still learn from a kind of tokenizer, not
for how badly it does on it.

At every update a policy picks the settings of a new tokenizer (what text it is built from, how large its
vocabulary is, how it splits text), the tokenizer is built, and the model trains on it. Online-RL paid the policy
for picking tokenizers the model does badly on. This run pays it for picking tokenizers the model can still get
better at. To measure that, a throwaway copy of the hypernetwork (the part that adapts the model to a new
tokenizer) is tuned for 10 to 25 steps on the tokenizer just picked, and its improvement on held-back text is the
pay. That improvement is the "regret" in the run's name. It is not measured at every update: the value is stored
for the tokenizer's kind (defined below), and every pick of that kind is paid it until the kind is measured again.
Everything else is the same as Online-RL.

**It is not from scratch.** Like Online-RL (Hugging Face folder `online-regret-20k/`), it starts from the model and
the optimizer state that the Uniform run saved at its update 20,000, and trains 20,000 more updates. Its training
text and random streams start anew, as Online-RL's did. The run's records call update u "student step" 20,000 + u.
BPB below is bits per byte of text; lower is better.

| | Online-RL | this run |
|---|---|---|
| start | Uniform's saved model and optimizer at update 20,000 | the same |
| launcher, trainer, tokenizer generator | as published | the same files, checked by SHA-256 |
| training text and random seeds | seeds 42, 43 and 45 | the same |
| updates and learning rates | 20,000; schedule positions 20,000 to 39,999 | the same |
| how the policy picks and learns | REINFORCE | the same code |
| saves | every 500 updates; every 2,000 a full save, from which a run can resume | the same, plus a full save where a job stops itself |
| the pay | the gap: BPB through the new tokenizer minus BPB through the model's own, on the training batch | the stored value of the pick's kind (below); the gap is still logged |
| extra work | none | a measurement when a kind is due |

## How the pay is measured

1. **The kind.** Each pick gets a short label from its text mix and its splitting rule (`regex`, `no-regex` or
   `line256`), for example `web:en|regex` or `multi:0|no-regex`. Web or Wikipedia text only: its top language when
   that language holds at least 90% of the bytes, otherwise "mixed" and how many scripts are missing. One other
   domain (code, legal, ...): its name. Several domains: "multi" and how many scripts are missing. The scripts are
   Arabic, Hindi, Japanese and Chinese; one is missing when it holds under 0.1% of the bytes, and the count is
   written 0, 1-2, 3 or 4. Vocabulary size is not part of the kind (`fine_kind` in `tuning_regret.py`). Online-RL's
   picks fall into 79 kinds.
2. **The throwaway copy.** Before the update trains, the pick's tokenizer is rebuilt from its settings and checked
   against the one the update will train with. The hypernetwork's weights are set aside, and it is tuned with a
   separate AdamW that starts from copies of the run's hypernetwork moments. Afterwards the weights that were set
   aside are put back. The language model is frozen.
3. **Tuning and reading.** BPB is read on 2,048 held-back examples, then the hypernetwork is tuned for 10 steps of
   128 examples each and BPB is read again. Tuning step i at update u uses the run's learning rate at schedule
   position 20,000 + u + i - 2, and dropout seed 3,000,000 + u. If the drop (BPB before minus BPB after) at 10
   steps is at least 0.001 BPB, the measurement stops there. Otherwise it goes on to 25 steps and reads again.
4. **The value.** Stopped at 10: the drop at 10. Went on to 25: the drop at 25, capped at 0.001 BPB, so a kind
   that needed 25 steps is never paid more than one that stopped at 10. A negative value stays negative.
5. **Stored per kind.** The value goes into a table with one entry per kind, and every pick is paid its kind's
   stored value, never anything else (a failed measurement fails the job). A kind is measured, on the tokenizer
   just picked, when it is new, when 50 picks have been paid from its value (the measured pick counts as the
   first), or when its value is older than 500 updates (2,000 after update 4,000). The table is saved in every
   full save.

## Where the tuning text comes from

From a second copy of the text stream, started at the text position saved in Uniform's update-20,000 state, so it
begins with text Uniform had not reached. The held-back text is drawn first: the same 2,048 examples at every
measurement (a window a tokenizer cannot pair is replaced from a fixed bank). The tuning batches follow as one
fixed sequence, and each measurement goes on where the last one stopped. The second stream leaves out `wiki-ja` and
`wiki-zh` (Japanese and Chinese Wikipedia), which had no unread text left at that position. A language or domain
that runs out later starts over from the beginning of its file, as in the training stream; from then on its tuning
text is text the model has already read. Each measurement records which ones had started over.

The run's own text is never touched: at every update its bucket names and generator seed are checked against
copies of the run's random streams, and its text batch is compared with Online-RL's.

## Proof that the copy never changes the run

Before every measurement the wrapper records the hypernetwork's parameters and buffers (a copy in CPU memory)
and exact integer checksums of the raw bits of the run optimizer's moments and the language model's weights.
After it, the hypernetwork is compared bit for bit and the checksums must be equal; so must the optimizer's
settings, the gradients (all empty), the torch, Python and NumPy random states, the policy's seed stream, the
run's text position and the train/eval modes. Any difference fails the job before the update trains, so nothing
changed can reach a save; each measured row records the proof. The run checker also requires update 1, which
trains right after the first measurement, to give exactly Online-RL's numbers.

## Where it stands (2026-12-15)

Training on UW Hyak Tillicum, one NVIDIA H200 per job, in three jobs: 627810 (updates 1 to 6,000, ended
2026-12-14), 627811 (6,001 to 14,000, ended 2026-12-15 at 08:50 PST) and 630116 (14,001 to 20,000, started
2026-12-15 at 08:51 PST, still running; expected to end in the night of 2026-12-15 to 16). The saves go to Hugging
Face while the run trains, into Dekiofsa/RLtokenizers,
[`online-tuning-regret-20k/`](https://huggingface.co/Dekiofsa/RLtokenizers/tree/main/online-tuning-regret-20k).
The run's record files (`run-config.json`, `events.jsonl`, `milestones.json`, `status.json`) and the results are
added after it ends. The model has not been scored on held-out tokenizers yet. The rehearsal on 2026-12-13 (debug
jobs 627640, 627662, 627663, 627696 and 627772: 286 updates, 28 measurements, three resumes) reproduced an earlier
pilot's values exactly and passed the run checker.

## The files

| File | What it does |
|---|---|
| `run_online_tuning_regret.py` | The wrapper. Loads Online-RL's launcher unchanged (SHA-256 checked), measures and pays. It puts in its own scorer, two file helpers, and a subclass of the policy that learns through the launcher's own code, refuses any pay but the stored value, and saves the table. `--preflight` checks everything that can be checked before a job. |
| `tuning_regret.py` | The logic without torch: the kind, the refresh rule, the value, the table, the second text stream, the text check, the fields added to `run-config.json`. |
| `measure.py` | One measurement: tunes the throwaway copy and reads held-back BPB. |
| `tune_probe.py` | The earlier pilot's tool; only its two text classes (`BucketView`, `FrozenShared`) are used. |
| `online-run-config.json` | Online-RL's `run-config.json`, byte for byte. This run's must equal it apart from the pay and the added fields. |
| `online-rl-text.json` | One entry per update of Online-RL: the SHA-256 of its raw text batch, the number of windows it replaced, the SHA-256 of its tokenizer. Used by the text check. |
| `online_tuning_regret.sbatch` | The batch file: one H200, no CPU or memory request. In the smoke job it runs `check_pilot_values.py` first. |
| `submit_tuning_regret.sh` | Checks or submits one job (every gate is listed at its top). |
| `check_pilot_values.py` | The smoke job's check: measures two of the pilot's tokenizers and requires the pilot's recorded values. |
| `check_tuning_regret_run.py` | Checks a run folder: one row per update, the pays replayed from the rows, the proofs, the saves, and with `--replay` the policy's draws. |
| `start_upload_tuning_regret.sh` | Uploads the saves to Hugging Face while the run trains (a full save once it is written, the others once the next full save is verified there); holds back the record files. |

`measure.py` and `tune_probe.py` are pinned byte copies from two earlier kits that are not in the repository
(`hyak/cheap-regret/` and `hyak/paired-pilot/`). On the cluster the kit folder also holds a copy of
`scripts/upload_online_run_checkpoints.py` for the upload script.

## Submit, check and upload (on Tillicum)

    H=/gpfs/projects/stf/$USER/anytok-online-tuning-regret; W=/gpfs/scrubbed/$USER/anytok-online-20k
    bash $H/submit_tuning_regret.sh check|submit FOLDER fresh|resume|recover STOP QOS LIMIT [AFTER_JOB] [--guard-test SECONDS]

FOLDER is `smoke`, `rehearsal` or `run` (output folder `$W/tuning-regret-FOLDER`). `check` runs every gate and
asks Slurm with `sbatch --test-only`; `submit` runs the same gates and submits. The run's three jobs, as submitted:

    bash $H/submit_tuning_regret.sh submit run fresh 6000 normal 24:00:00
    bash $H/submit_tuning_regret.sh submit run resume 14000 normal 24:00:00 627810
    bash $H/submit_tuning_regret.sh submit run resume 20000 normal 20:25:00 627811

A job that has not reached STOP 1,500 s before its limit stops itself with a full save there, and the next job
resumes from it. Check a folder (`--replay` and `--weights` need torch):

    python $H/check_tuning_regret_run.py --run $W/tuning-regret-run --expect-last 20000 \
        --online-events $W/regret-run/events.jsonl \
        --replay /gpfs/projects/stf/$USER/anytok-online-regret/scripts/run_online_tokenizer_training.py --weights

Upload while the run trains, and stop the uploader:

    tmux new-session -d -s tuning-regret-upload "bash $H/start_upload_tuning_regret.sh"
    touch $W/upload-receipts/tuning-regret-run/STOP

## Tests (from the repository root)

    .venv/bin/python -B -m pytest tests/test_online_tuning_regret.py tests/test_online_tuning_regret_jobs.py -p no:cacheprovider
    .venv/bin/python -B -m pytest tests/test_online_tuning_regret_torch.py -p no:cacheprovider

The first line needs no torch: the wrapper, the table, the text stream, and the shell scripts against stand-in
Slurm commands. The second runs the measurement and the proof with torch on the CPU, on the small stand-in in
`tests/cheap_regret_fakes.py`. Tests whose inputs are missing here (torch, Online-RL's log, the pilot's files)
are skipped and say so.
