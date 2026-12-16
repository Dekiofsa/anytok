#!/bin/bash
# usage: start_upload_tuning_regret.sh [run|run-SUFFIX]
#
# Uploads the finished saves of the tuning-regret run to Hugging Face, from the cluster, while the run trains:
# the run folder tuning-regret-run (or tuning-regret-run-SUFFIX, when the run had to be started again in a new
# folder) goes to online-tuning-regret-20k/ of the repository below; a start is refused while another run folder
# has receipts there (two runs would mix under one name). A full restart goes up as soon as it exists
# (off-grid stop saves of the time guard included), and a weights-only save once a later full restart is verified
# on Hugging Face. Every file is searched for the account name and the home path and compared with its manifest's
# SHA-256 before it goes up, and the uploaded copy is checked afterwards. It reads the run folder and never writes
# into it; receipts and logs live outside it. It waits while the run folder does not exist yet. Commit titles
# count student steps from Uniform's 20,000 (the uploader's default --step-offset 20000), as for the no-policy run.
#
# The run's record files (run-config.json, milestones.json, status.json, events.jsonl) are NOT uploaded
# (--no-records): their rows name the Slurm account that paid for the jobs. They are published by hand after the
# run, with that name masked. The options are recorded in the receipts folder (options.json) at the first start,
# and a start with other options is refused from then on.
#
# The uploader is the repository's scripts/upload_online_run_checkpoints.py, copied next to this file; it is
# refused unless it has the pinned SHA-256.
#
# Start: tmux new-session -d -s tuning-regret-upload "bash /gpfs/projects/stf/$USER/anytok-online-tuning-regret/start_upload_tuning_regret.sh"
# Stop:  touch /gpfs/scrubbed/$USER/anytok-online-20k/upload-receipts/tuning-regret-run/STOP   (it ends within one interval)
FOLDER=${1:-run}
case $FOLDER in
  run|run-[a-z0-9]*) ;;
  *) sed -n '2p' "${0}" | sed 's/^# //' >&2; exit 2;;
esac
case ${FOLDER#run} in *[!a-z0-9-]*) sed -n '2p' "${0}" | sed 's/^# //' >&2; exit 2;; esac
PREFIX=online-tuning-regret-20k
# The roots and the interpreter can be redirected for the stand-in test only (tests/test_online_tuning_regret_jobs.py).
P=${SCRATCH_P:-/gpfs/projects/stf/$USER}
S=${SCRATCH_S:-/gpfs/scrubbed/$USER}
W=$S/anytok-online-20k
H=$P/anytok-online-tuning-regret
PY=${SCRATCH_UPLOAD_PYTHON:-$P/anytok-data/env/train/bin/python}
REPO=Dekiofsa/RLtokenizers          # pinned: a REPO inherited from the environment (tmux, shell) is ignored
UPLOADER=$H/upload_online_run_checkpoints.py
UPLOADER_SHA256=e016e30ee3d8430655c7ab1cac8e2728f5b4d93fe1f1ff16553c37433f56d849
NAME=upload-tuning-regret-$FOLDER
found=$(sha256sum "$UPLOADER" 2>/dev/null | cut -c1-64)
if [ "$found" != "$UPLOADER_SHA256" ]; then
  echo "REFUSED: $UPLOADER is missing or is not the pinned uploader" >&2
  exit 1
fi
# Every run folder uploads into the same $PREFIX/. Once another run folder has receipts there, a second one would
# mix two runs' step folders under one name: that needs the user's word on the Hugging Face folder first.
for other in "$W"/upload-receipts/tuning-regret-run*; do
  [ -d "$other" ] || continue
  [ "$other" != "$W/upload-receipts/tuning-regret-$FOLDER" ] || continue
  if [ -n "$(ls -A "$other" 2>/dev/null)" ]; then
    echo "REFUSED: $other holds receipts of another run folder uploaded to $PREFIX/; a restarted run needs the user's word on the Hugging Face folder" >&2
    exit 1
  fi
done
export HF_HOME=$W/.hf-upload-home HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_XET_CACHE=$W/.hf-upload-home/xet
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset HF_HUB_OFFLINE HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$W/logs"
echo "running since $(date -u +%FT%TZ) on $(hostname -s), pid $$, script $(echo "$found" | cut -c1-16)" > "$W/logs/$NAME.state"
nice -n 10 "$PY" "$UPLOADER" --run "$W/tuning-regret-$FOLDER" --repo "$REPO" --prefix "$PREFIX" \
    --receipts "$W/upload-receipts/tuning-regret-$FOLDER" --log "$W/logs/$NAME.log" --interval 300 --total 20000 \
    --no-records >> "$W/logs/$NAME.out" 2>&1
echo "exit=$? at $(date -u +%FT%TZ)" > "$W/logs/$NAME.state"
