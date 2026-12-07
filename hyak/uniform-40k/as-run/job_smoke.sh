#!/bin/bash
#SBATCH --partition=gpu-h200
#SBATCH --account=stf
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
# Stop-and-resume test of the Uniform continuation on a scratch copy of the run folder.
# The real run folder ($W/run) is not touched.
#   Part 1 trains from update 20,000 past the first largest-vocabulary update (20,116) and stops on
#          the wrapper's own timer, as the long job will.
#   Part 2 resumes from that stop and trains 40 more updates.
set -uo pipefail
P=/gpfs/projects/stf/$USER
W=/gpfs/scrubbed/$USER/anytok-uniform-40k
T=$W/smoke/run
runner=$P/anytok-data/env/train/bin/python
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH="$("$runner" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))'):${LD_LIBRARY_PATH:-}"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() { "$runner" -u "$W/kit/resume_uniform_40k.py" --code "$W/code" --inputs "$P/anytok-data/input" --run "$T" "$@"; }

echo "== part 1 starts $(date -u +%FT%TZ): train from 20,000, stop on the timer"
run --stop-at-update 40000 --stop-after-seconds 1260; a=$?
echo "== part 1 exit $a at $(date -u +%FT%TZ)"; ls -la "$T"
[ "$a" -eq 0 ] || exit "$a"

echo "== part 2 starts $(date -u +%FT%TZ): resume, 40 more updates"
run --max-updates-this-run 40; b=$?
echo "== part 2 exit $b at $(date -u +%FT%TZ)"; ls -la "$T"
exit "$b"
