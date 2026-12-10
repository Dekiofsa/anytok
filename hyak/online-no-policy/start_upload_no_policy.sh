#!/bin/bash
# Uploads the finished saves of the no-policy online run to Hugging Face (folder online-no-policy-20k/ of the
# repository below), from the cluster, while the run trains. The two runs save alike: a full restart goes up as soon
# as it exists, and a weights-only save once a later full restart is verified on the Hub. Every file is searched
# for the account name and the home path and compared with its manifest's SHA-256 before it goes up, and the Hub's
# copy is checked afterwards. It reads the run folder and never writes into it; receipts and logs live outside it.
# It waits while the run folder does not exist yet.
#
# The run's record files (run-config.json, milestones.json, status.json, events.jsonl) are NOT uploaded
# (--no-records): their rows name the Slurm account that paid for the jobs. They are published by hand after the
# run, with that name masked. The option is recorded in the receipts folder (options.json) at the first start, and
# a start without it is refused from then on.
#
# Start: tmux new-session -d -s no-policy-upload "bash /gpfs/projects/stf/$USER/anytok-online-no-policy/start_upload_no_policy.sh"
# Stop:  touch /gpfs/scrubbed/$USER/anytok-online-20k/upload-receipts/no-policy-run/STOP   (it ends within one interval)
W=/gpfs/scrubbed/$USER/anytok-online-20k
H=/gpfs/projects/stf/$USER/anytok-online-no-policy
PY=/gpfs/projects/stf/$USER/anytok-data/env/train/bin/python
REPO=${REPO:-Dekiofsa/RLtokenizers}
NAME=upload-no-policy-run
export HF_HOME=$W/.hf-upload-home HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_XET_CACHE=$W/.hf-upload-home/xet
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset HF_HUB_OFFLINE HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$W/logs"
echo "running since $(date -u +%FT%TZ) on $(hostname -s), pid $$, script $(sha256sum "$H/upload_online_run_checkpoints.py" | cut -c1-16)" > "$W/logs/$NAME.state"
nice -n 10 "$PY" "$H/upload_online_run_checkpoints.py" --run "$W/no-policy-run" --repo "$REPO" --prefix online-no-policy-20k \
    --receipts "$W/upload-receipts/no-policy-run" --log "$W/logs/$NAME.log" --interval 300 --no-records >> "$W/logs/$NAME.out" 2>&1
echo "exit=$? at $(date -u +%FT%TZ)" > "$W/logs/$NAME.state"
