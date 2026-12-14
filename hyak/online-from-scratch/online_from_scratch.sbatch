#!/bin/bash
#SBATCH --partition=gpu-h200
#SBATCH --job-name=anytok-scratch
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@300

# The online run's batch file (scripts/online_tokenizer_training.sbatch in the clone) with two changes: it starts
# the from-scratch wrapper, which loads the same launcher, and at a job that starts from the start (a fresh start,
# or a recover with no restart save) it first runs the start check, in its own process, and stops the job unless
# that check passed. Submit it from the clone Online-RL used, so that scripts/run_online_tokenizer_training.py
# resolves; submit_from_scratch.sh does that, sets the variables and puts --policy on the line.
# No CPU or memory request, as for every job of this project.
set -euo pipefail
runner=${ANYTOK_PYTHON:-python}
wrapper=${ANYTOK_SCRATCH_WRAPPER:?set ANYTOK_SCRATCH_WRAPPER to the path of run_online_from_scratch.py}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH="$("$runner" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))'):${LD_LIBRARY_PATH:-}"
if [ "${ANYTOK_START_CHECK:-0}" = 1 ]; then
  uniform=()
  [ -z "${ANYTOK_UNIFORM:-}" ] || uniform=(--uniform "$ANYTOK_UNIFORM")
  status=0
  "$runner" -u "$(dirname "$wrapper")/check_scratch_start.py" --inputs "${ANYTOK_INPUTS:?}" --checkpoint "${ANYTOK_START:?}" \
      --staged "${ANYTOK_STAGED:?}" --launcher scripts/run_online_tokenizer_training.py \
      --report "${ANYTOK_START_REPORT:?}-${SLURM_JOB_ID:-nojob}.json" --run "${ANYTOK_RUN:?}" ${uniform[@]+"${uniform[@]}"} || status=$?
  if [ "$status" != 0 ]; then
    echo "the start check did not pass (exit $status); the run was not started" >&2
    exit "$status"
  fi
fi
exec "$runner" -u "$wrapper" --launcher scripts/run_online_tokenizer_training.py "$@"
