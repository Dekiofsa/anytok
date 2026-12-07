#!/bin/bash
#SBATCH --partition=gpu-h200
#SBATCH --account=stf
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@300
# One job of the Uniform continuation (20,000 to 40,000). Arguments are passed to the resume wrapper.
# exec, so that Slurm's TERM reaches Python and the trainer stops itself cleanly.
set -euo pipefail
P=/gpfs/projects/stf/$USER
W=/gpfs/scrubbed/$USER/anytok-uniform-40k
runner=$P/anytok-data/env/train/bin/python
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH="$("$runner" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))'):${LD_LIBRARY_PATH:-}"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -u +%FT%TZ): $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec "$runner" -u "$W/kit/resume_uniform_40k.py" --code "$W/code" --inputs "$P/anytok-data/input" --run "$W/run" "$@"
