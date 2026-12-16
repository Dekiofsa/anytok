#!/bin/bash
#SBATCH --partition=gpu-h200
#SBATCH --job-name=anytok-tuning-regret
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@300

# The online run's batch file (scripts/online_tokenizer_training.sbatch in the clone) with two changes: it starts
# the tuning-regret wrapper, which loads the same launcher, and in the first rehearsal job (ANYTOK_PILOT_CHECK=1)
# it first runs the pilot-value check, in its own process, and stops the job unless that check passed. Submit it
# from the clone Online-RL used, so that scripts/run_online_tokenizer_training.py resolves; submit_tuning_regret.sh
# does that and sets the variables. No CPU or memory request, as for every job of this project.
set -euo pipefail
runner=${ANYTOK_PYTHON:-python}
wrapper=${ANYTOK_TUNING_REGRET_WRAPPER:?set ANYTOK_TUNING_REGRET_WRAPPER to the path of run_online_tuning_regret.py}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH="$("$runner" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))'):${LD_LIBRARY_PATH:-}"
if [ "${ANYTOK_PILOT_CHECK:-0}" = 1 ]; then
  status=0
  "$runner" -u "$(dirname "$wrapper")/check_pilot_values.py" --launcher scripts/run_online_tokenizer_training.py \
      --inputs "${ANYTOK_INPUTS:?}" --checkpoint "${ANYTOK_START:?}" --text-state "${ANYTOK_TEXT_STATE:?}" \
      --units "${ANYTOK_PILOT_UNITS:?}" --staged "${ANYTOK_STAGED:?}" \
      --report "${ANYTOK_PILOT_REPORT:?}-${SLURM_JOB_ID:-nojob}.json" || status=$?
  if [ "$status" != 0 ]; then
    echo "the pilot-value check did not pass (exit $status); nothing was trained" >&2
    exit "$status"
  fi
fi
exec "$runner" -u "$wrapper" --launcher scripts/run_online_tokenizer_training.py "$@"
