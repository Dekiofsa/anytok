#!/bin/bash
#SBATCH --partition=gpu-h200
#SBATCH --job-name=anytok-online-no-policy
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@300

# The online run's batch file (scripts/online_tokenizer_training.sbatch in the clone) with one change: it starts
# the no-policy wrapper, which loads the same launcher. Submit it from the clone the online run used, so that
# scripts/run_online_tokenizer_training.py resolves; submit_no_policy.sh does that and sets the two variables.
# No CPU or memory request, as for every job of this project.
set -euo pipefail
runner=${ANYTOK_PYTHON:-python}
wrapper=${ANYTOK_NO_POLICY_WRAPPER:?set ANYTOK_NO_POLICY_WRAPPER to the path of run_online_no_policy.py}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH="$("$runner" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))'):${LD_LIBRARY_PATH:-}"
exec "$runner" -u "$wrapper" --launcher scripts/run_online_tokenizer_training.py "$@"
