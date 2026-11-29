# Helpers for the on-the-fly tokenizer run on Tillicum

These belong to the run reported in `reports/online-tokenizer-regret-20k` (plan: `plans/online-tokenizer-regret-20k.md`). The paths inside them are the cluster's, built from `$USER`.

| File | What it is |
| --- | --- |
| `resume_regret_run.sh`, `resume_regret_gates.py` | The guarded resume step. `check` runs every gate and asks Slurm with `sbatch --test-only`; it submits nothing. `submit` runs the same gates and then submits the first job's command plus `--resume`, once: a lock folder stops a second submission. The gates expect a clean stop: status "stopped", a full restart at the stopped update, a whole log, and the same code and environment as the first job. |
| `test_resume_mock.py` | Runs both scripts against a stand-in cluster (fake `squeue`, `sacct`, `sbatch`, `git` and quota tools): `python test_resume_mock.py [SCRATCH_DIR]`. 107 checks. Nothing real is submitted. |
| `run_publish_tail.sh` | How `scripts/publish_online_run_tail.py` was run on the cluster, after the run had ended. |

The resume step was only ever run in `check` mode. The run ended at its job's time limit at update 19,187 without a clean stop, so the gates refuse, and no resume was submitted.
