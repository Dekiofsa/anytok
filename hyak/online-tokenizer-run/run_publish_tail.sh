#!/bin/bash
# One-off: publishes what the looping uploader holds back after the run has ended (see publish_online_run_tail.py).
# Usage: bash run_publish_tail.sh LABEL [publisher options...]   e.g.  bash run_publish_tail.sh steps --steps 18500 19000 --records
# The output goes to publish-tail-LABEL.out in this folder; its last line is "exit=N at TIME".
W=/gpfs/scrubbed/$USER/anytok-online-20k
SETUP=/gpfs/projects/stf/$USER/anytok-online-setup
PY=/gpfs/projects/stf/$USER/anytok-data/env/train/bin/python
export HF_HOME=$W/.hf-upload-home HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_XET_CACHE=$W/.hf-upload-home/xet
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset HF_HUB_OFFLINE HF_TOKEN HUGGING_FACE_HUB_TOKEN
label=$1; shift
out=$SETUP/publish-tail-$label.out
nice -n 10 $PY $SETUP/publish_online_run_tail.py --run $W/regret-run --repo Dekiofsa/RLtokenizers --prefix online-regret-20k \
    --receipts $W/upload-receipts/regret-run --log $SETUP/publish-tail-regret-run.log "$@" > $out 2>&1
echo "exit=$? at $(date -u +%FT%TZ)" >> $out
