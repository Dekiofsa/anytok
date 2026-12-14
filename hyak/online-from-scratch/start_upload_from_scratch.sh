#!/bin/bash
# usage: start_upload_from_scratch.sh no-policy|policy
#
# Uploads the finished saves of one from-scratch run to Hugging Face, from the cluster, while the run trains:
# no-policy (run A, folder scratch-no-policy-run) goes to online-no-policy-scratch-20k/, policy (run B, folder
# scratch-policy-run) to online-regret-scratch-20k/ of the repository below. A full restart goes up as soon as it
# exists, and a weights-only save once a later full restart is verified on Hugging Face. Every file is searched for
# the account name and the home path and compared with its manifest's SHA-256 before it goes up, and the uploaded
# copy is checked afterwards. It reads the run folder and never writes into it; receipts and logs live outside it.
# It waits while the run folder does not exist yet. Commit titles count updates from 0 (--step-offset 0), since
# these runs start from scratch.
#
# The run's record files (run-config.json, milestones.json, status.json, events.jsonl) are NOT uploaded
# (--no-records): their rows name the Slurm account that paid for the jobs. They are published by hand after the
# run, with that name masked. The options are recorded in the receipts folder (options.json) at the first start,
# and a start with other options is refused from then on.
#
# The uploader is the repository's scripts/upload_online_run_checkpoints.py, copied next to this file; it is
# refused unless it has the pinned SHA-256.
#
# Start: tmux new-session -d -s scratch-no-policy-upload "bash /gpfs/projects/stf/$USER/anytok-online-from-scratch/start_upload_from_scratch.sh no-policy"
#        tmux new-session -d -s scratch-policy-upload "bash /gpfs/projects/stf/$USER/anytok-online-from-scratch/start_upload_from_scratch.sh policy"
# Stop:  touch /gpfs/scrubbed/$USER/anytok-online-20k/upload-receipts/scratch-POLICY-run/STOP   (it ends within one interval)
POLICY=${1:-}
case $POLICY in
  no-policy) PREFIX=online-no-policy-scratch-20k;;
  policy) PREFIX=online-regret-scratch-20k;;
  *) sed -n '2p' "${0}" | sed 's/^# //' >&2; exit 2;;
esac
# The roots and the interpreter can be redirected for the stand-in test only (tests/test_online_from_scratch_jobs.py).
P=${SCRATCH_P:-/gpfs/projects/stf/$USER}
S=${SCRATCH_S:-/gpfs/scrubbed/$USER}
W=$S/anytok-online-20k
H=$P/anytok-online-from-scratch
PY=${SCRATCH_UPLOAD_PYTHON:-$P/anytok-data/env/train/bin/python}
REPO=Dekiofsa/RLtokenizers          # pinned: a REPO inherited from the environment (tmux, shell) is ignored
UPLOADER=$H/upload_online_run_checkpoints.py
UPLOADER_SHA256=e016e30ee3d8430655c7ab1cac8e2728f5b4d93fe1f1ff16553c37433f56d849
NAME=upload-scratch-$POLICY-run
found=$(sha256sum "$UPLOADER" 2>/dev/null | cut -c1-64)
if [ "$found" != "$UPLOADER_SHA256" ]; then
  echo "REFUSED: $UPLOADER is missing or is not the pinned uploader" >&2
  exit 1
fi
export HF_HOME=$W/.hf-upload-home HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_XET_CACHE=$W/.hf-upload-home/xet
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset HF_HUB_OFFLINE HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$W/logs"
echo "running since $(date -u +%FT%TZ) on $(hostname -s), pid $$, script $(echo "$found" | cut -c1-16)" > "$W/logs/$NAME.state"
nice -n 10 "$PY" "$UPLOADER" --run "$W/scratch-$POLICY-run" --repo "$REPO" --prefix "$PREFIX" \
    --receipts "$W/upload-receipts/scratch-$POLICY-run" --log "$W/logs/$NAME.log" --interval 300 --total 20000 \
    --step-offset 0 --no-records >> "$W/logs/$NAME.out" 2>&1
echo "exit=$? at $(date -u +%FT%TZ)" > "$W/logs/$NAME.state"
