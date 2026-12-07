#!/bin/bash
# Uploads the finished saves of the Uniform continuation (updates 20,500 to 40,000) to Hugging Face,
# folder uniform-40k/ of the repository below, from the cluster, while the run trains.
# It reads the run folder and never writes into it; receipts and logs live outside it.
#
# In this run only the full restarts at multiples of 2,000 stay full. The newest save on the 500 grid
# is a full restart for about 40 minutes and is then stripped to its weights, and a job stopped on
# time leaves a full restart between grid steps that the trainer deletes. --full-multiple 2000 keeps
# both from being published. step-020000 is the upstream author's starting checkpoint, published in
# his own repository, and is left out (--first-step 20500). The record files are published by hand
# after the run, with the account name masked (--no-records). Folder numbers count updates from the
# start of training (--step-offset 0).
#
# Start: tmux new-session -d -s uniform40k-upload "bash /gpfs/scrubbed/$USER/anytok-uniform-40k/kit/start_upload_uniform_40k.sh"
# Stop:  touch /gpfs/scrubbed/$USER/anytok-uniform-40k/upload-receipts/uniform-40k/STOP   (it ends within one interval)
# The options are recorded in the receipts folder (options.json) at the first start; a start with
# other options is refused.
W=/gpfs/scrubbed/$USER/anytok-uniform-40k
PY=/gpfs/projects/stf/$USER/anytok-data/env/train/bin/python
REPO=${REPO:-Dekiofsa/RLtokenizers}
NAME=upload-uniform-40k
export HF_HOME=$W/.hf-upload-home HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_XET_CACHE=$W/.hf-upload-home/xet
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset HF_HUB_OFFLINE HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$W/logs"
echo "running since $(date -u +%FT%TZ) on $(hostname -s), pid $$, script $(sha256sum "$W/kit/upload_online_run_checkpoints.py" | cut -c1-16)" > "$W/logs/$NAME.state"
nice -n 10 "$PY" "$W/kit/upload_online_run_checkpoints.py" --run "$W/run" --repo "$REPO" --prefix uniform-40k \
    --receipts "$W/upload-receipts/uniform-40k" --log "$W/logs/$NAME.log" --interval 300 \
    --total 40000 --full-multiple 2000 --first-step 20500 --no-records --step-offset 0 >> "$W/logs/$NAME.out" 2>&1
echo "exit=$? at $(date -u +%FT%TZ)" > "$W/logs/$NAME.state"
