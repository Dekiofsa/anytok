#!/bin/bash
#SBATCH --account=stf
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --signal=B:TERM@600
#SBATCH --job-name=anytok-u40k
#SBATCH --no-requeue
#SBATCH --open-mode=append
#
# --no-requeue: Slurm's default may requeue a batch job after a node failure, under the same job id and without
# anyone's yes; the rerun's wrapper would then repair the run folder by itself (its pre-flight) and could end
# COMPLETED 0:0, hiding the failure from release and the next check. --open-mode=append keeps a first attempt's log
# should a job ever run twice all the same.
# One job of the Uniform continuation (updates 20,001 to 40,000) on one H200: resume_uniform_40k.py runs the
# unchanged Uniform trainer in-process from the newest full restart in the folder, or (--mode eval20000) only
# evaluates the step-20,000 weights. The evaluation-only check, the smoke segments and the long run all use this file.
# Submit it only with submit_uniform_40k.sh, which adds --qos, --time, --job-name and --output and passes the
# wrapper's own arguments:
#   --run DIR --mode train|eval20000 [--stop-at-update 40000 | --max-updates-this-run N] --stop-after-seconds S
# This file adds --code and --inputs, so a job can only use the staged, hash-checked code and the bundle.
#
# Stopping: the wrapper's own timer sends SIGTERM to its process S seconds after it started (the submit script sets S
# to the time limit minus MARGIN, or earlier for a smoke's timed stop), and Slurm sends TERM to this shell 10 minutes
# before the limit as a second chance. The shell execs Python, so Slurm's TERM reaches the trainer itself and not a
# shell waiting on it. Either way the trainer finishes the update in progress, evaluates, writes a full restart and
# logs paused_at; the wrapper then writes the save's manifest and the job ends 0. The online run's first job (536061)
# did not stop on Slurm's signal and was killed at its limit, hence the timer.
# No CPU or memory request (the user's rule for this experiment): the cluster default of 4 CPUs and 120 GB.

set -euo pipefail
USER=${USER:-$(id -un)}
P=/gpfs/projects/stf/$USER
S=/gpfs/scrubbed/$USER
W=$S/anytok-uniform-40k
HOME_RUN=$P/anytok-uniform-40k
CODE=$HOME_RUN/code
KIT=$HOME_RUN/kit
IN=$P/anytok-data/input
ENV=$P/anytok-data/env/train
MARGIN=1500            # seconds; the submit script uses the same (test_submit_mock.py checks that they are equal)

# Refuse before loading anything when the arguments could not have come from the submit script: a folder that is
# neither the run nor a smoke copy, or a stop that leaves less than MARGIN before the limit (the last update, its
# evaluation, a 23.5 GB save and the hashing of its manifest must fit in it).
run="" stop="" previous=""
for arg in "$@"; do
  case "$previous" in --run) run=$arg;; --stop-after-seconds) stop=$arg;; esac
  case "$arg" in --code|--inputs) echo "this job sets $arg itself" >&2; exit 2;; esac
  previous=$arg
done
if [ "$run" != "$W/run" ] && ! [[ "$run" =~ ^"$W"/smoke-run-[1-9][0-9]*$ ]]; then
  echo "--run must be $W/run or $W/smoke-run-N, not '$run'" >&2; exit 2
fi
[[ "$stop" =~ ^[1-9][0-9]*$ ]] || { echo "--stop-after-seconds must be a positive number of seconds, not '$stop'" >&2; exit 2; }
limit=""
# The controller can be busy for a moment; a job that cannot read its limit stops here. Each try is bounded, because
# the wrapper's timer counts from its own start, so a slow answer here would come out of MARGIN.
for attempt in 1 2 3; do
  limit=$(timeout 20 squeue -h -j "${SLURM_JOB_ID:-}" -o %l 2>/dev/null | head -n 1) && [ -n "$limit" ] && break
  sleep 10
done
seconds=-1
if [[ "$limit" =~ ^(([0-9]+)-)?(([0-9]+):)?([0-9]+):([0-9][0-9])$ ]]; then
  seconds=$(( 10#${BASH_REMATCH[2]:-0} * 86400 + 10#${BASH_REMATCH[4]:-0} * 3600 + 10#${BASH_REMATCH[5]} * 60 + 10#${BASH_REMATCH[6]} ))
fi
if [ "$seconds" -lt 0 ] || [ $((stop + MARGIN)) -gt "$seconds" ]; then
  echo "the stop after $stop s must come at least $MARGIN s before the time limit ('$limit' from squeue)" >&2
  exit 2
fi

# As the earlier Tillicum training jobs ran: no login-shell Python or numerics overrides, no token in the job.
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE PYTHONOPTIMIZE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE LD_PRELOAD
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_HOME=$W/.hf-home
# librust_utils.so needs libpython3.12. hyak-libpython holds only the link to it (hyak/slurm/lib.sh), so none of the
# conda prefix's other libraries can shadow the system's or CUDA's; scripts/continue_regret_rl.sbatch ran this same
# environment that way to the end (2026-11-22). The environment's whole LIBDIR, as the online run's job file used,
# also worked, but puts every library of the prefix first.
LIBPYTHON=$ENV/hyak-libpython
[ -f "$LIBPYTHON/libpython3.12.so.1.0" ] || { echo "$LIBPYTHON/libpython3.12.so.1.0 does not lead to a file" >&2; exit 2; }
export LD_LIBRARY_PATH="$LIBPYTHON:${LD_LIBRARY_PATH:-}"

echo "pid $$ on $(hostname), job ${SLURM_JOB_ID:-none}, limit $limit, stop after $stop s, $(date -u +%Y-%m-%dT%H:%M:%SZ)"
nvidia-smi -L
cd "$W"
exec "$ENV/bin/python" -u "$KIT/resume_uniform_40k.py" --code "$CODE" --inputs "$IN" "$@"
