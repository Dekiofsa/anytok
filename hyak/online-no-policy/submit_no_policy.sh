#!/bin/bash
# Run ON Tillicum, only after the user has said yes to the job. Checks or submits ONE job of the no-policy run.
#
# usage: submit_no_policy.sh check|submit ACCOUNT FOLDER fresh|resume|recover STOP QOS LIMIT [AFTER_JOB]
#   ACCOUNT    the Slurm account the job is billed to (stf or another of the user's). It decides billing only:
#              every file stays in the stf project folder and on scrubbed, never in another group's project folder.
#   FOLDER     rehearsal or run: the output folder no-policy-rehearsal or no-policy-run
#   fresh      start from Uniform's step 20,000 in an empty folder
#   resume     continue a folder whose last job stopped itself (status "stopped")
#   recover    continue from the newest full save after a job was killed or failed (status "train", "failed" or
#              "Loading ..."); with no full save yet the launcher redoes the run from the start. Read the job's
#              log first: the helper cannot know why it ended.
#   STOP       the update the job stops after (the launcher's --stop-after), 1 to 20000. In the run folder it
#              must be a multiple of 500, the save grid. 20000 is the end of the run.
#   QOS LIMIT  debug (at most 01:00:00) or normal, and the time limit as HH:MM:SS
#   AFTER_JOB  resume only: queue this job to start once job AFTER_JOB has ended with exit 0 (afterok)
#
# check runs every gate and asks Slurm when the job could start (sbatch --test-only). It submits nothing.
# submit runs the same gates, submits, prints the job id, appends one line to submissions.jsonl and copies the
# files as submitted to scrubbed (anytok-online-20k/logs/no-policy-code/JOB/).
#
# The job is the online run's job with the no-policy wrapper in front: same clone, same inputs, same Uniform
# step-20,000 checkpoint, same environment variables. The gates refuse a job when the clone, the Python packages
# or the tokenizer generator differ from what the online run used, when scrubbed has too little room,
# and when the job's updates do not fit its time limit with room to spare. That last gate matters because the
# launcher is stopped only by its own --stop-after: its stop signal did not work at the online run's 24-hour
# limit.
#
# Things the gates cannot do for you:
#   - Do not edit the files in anytok-online-no-policy/ while a run is stopped or running: run-config.json
#     records the wrapper's hash and a resume with another version is refused.
#   - Never point the plain launcher or the online run's helper (resume_regret_run.sh) at a no-policy folder.
#     It refuses, but first rewrites the folder's status.json as "failed".
#   - If a fresh job is refused after it started (its log says why), the folder is left with .run.lock,
#     status.json and events.jsonl. A new fresh start needs it empty; emptying it is a deletion, so ask first.
#   - If "submit" ends after sbatch was called without writing its line (exit 3 or 4), the folder .submit.lock
#     stays and every later submit refuses: look at squeue, read the note in the lock, then remove it by hand.
#
# Exit status: 0 done; 1 a gate refused, nothing submitted; 2 usage; 3 sbatch failed or answered oddly;
# 4 the job was submitted but its line could not be written.
set -euo pipefail

usage() { sed -n '4,17p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
[ $# -ge 7 ] && [ $# -le 8 ] || usage
MODE=$1; ACCOUNT=$2; FOLDER=$3; KIND=$4; STOP=$5; QOS=$6; LIMIT=$7; AFTER=${8:-}
refuse() { echo "REFUSED: $*" >&2; exit 1; }

case $MODE in check|submit) ;; *) usage;; esac
case $ACCOUNT in ''|*[!a-z0-9_-]*) usage;; esac
case $FOLDER in rehearsal|run) ;; *) usage;; esac
case $KIND in fresh|resume|recover) ;; *) usage;; esac
case $QOS in debug|normal) ;; *) usage;; esac
case $STOP in ''|*[!0-9]*) usage;; esac
case $AFTER in *[!0-9]*) usage;; esac
echo "$LIMIT" | grep -Eq '^[0-9]{2}:[0-5][0-9]:[0-5][0-9]$' || usage
STOP=$((10#$STOP))
[ "$STOP" -ge 1 ] && [ "$STOP" -le 20000 ] || refuse "STOP must be between 1 and 20000"
[ "$FOLDER" != run ] || [ $((STOP % 500)) -eq 0 ] || refuse "in the run folder STOP must be a multiple of 500 (the save grid)"
[ -z "$AFTER" ] || [ "$KIND" = resume ] || refuse "AFTER_JOB goes with resume only"
SECONDS_LIMIT=$(echo "$LIMIT" | awk -F: '{print $1*3600+$2*60+$3}')
[ "$QOS" != debug ] || [ "$SECONDS_LIMIT" -le 3600 ] || refuse "the debug queue allows at most 01:00:00"
[ "$SECONDS_LIMIT" -le 86400 ] || refuse "the normal queue allows at most 24:00:00"

# The roots and the quota tool can be redirected for the stand-in test only (tests/test_online_no_policy.py).
P=${NO_POLICY_P:-/gpfs/projects/stf/$USER}
S=${NO_POLICY_S:-/gpfs/scrubbed/$USER}
JSONPY=${NO_POLICY_JSON_PYTHON:-python3}
MMLSQUOTA=${NO_POLICY_MMLSQUOTA:-/usr/lpp/mmfs/bin/mmlsquota}
W=$S/anytok-online-20k
CLONE=$P/anytok-online-regret
SETUP=$P/anytok-online-setup
H=$P/anytok-online-no-policy
IN=$P/anytok-data/input
CK=$W/uniform-init/checkpoints/step-020000
PY=$P/anytok-data/env/train/bin/python
RUN=$W/no-policy-$FOLDER
LAUNCHER=$CLONE/scripts/run_online_tokenizer_training.py
COMMIT=384350b4bb1f9dcd7b299ae81fec8d592236d34f        # the clone's commit; the gap-reward patch changes four files on top
JOB_NAME=anytok-online-no-policy
LOCK=$H/.submit.lock
CODE_FILES="run_online_no_policy.py online-run-config.json online_no_policy.sbatch submit_no_policy.sh check_no_policy_run.py"

# Billing and storage are separate. Whatever account pays, no path of this job may lie in another group's project
# folder (under /gpfs/projects only stf is allowed), and neither may anything the job would inherit from this
# shell's environment.
for path in "$P" "$S" "$H" "$RUN"; do
  case $path in /gpfs/projects/stf|/gpfs/projects/stf/*) ;; /gpfs/projects/*) refuse "$path is in another group's project folder";; esac
done
pointing=$(env | sed -E 's#/gpfs/projects/stf(/|:|$)#\1#g' | grep '/gpfs/projects/' | cut -d= -f1 | tr '\n' ' ' || true)
[ -z "$pointing" ] || refuse "these environment variables point into another group's project folder: $pointing"

for file in $CODE_FILES; do [ -f "$H/$file" ] || refuse "missing $H/$file"; done
for file in "$LAUNCHER" "$CK/manifest.json" "$IN/recipe.json" "$SETUP/pip-freeze-regret-run.txt" "$SETUP/online-regret.sha256"; do
  [ -f "$file" ] || refuse "missing $file"
done
[ -x "$PY" ] || refuse "missing interpreter $PY"

hash_of() {       # prints the sha256 of a file, or nothing
  local answer
  answer=$(sha256sum "$1" 2>/dev/null | cut -c1-64) || true
  case $answer in *[!0-9a-f]*) answer=;; esac
  [ ${#answer} -eq 64 ] && echo "$answer" || true
}
pin=$(sed -n "s/^LAUNCHER_SHA256 = '\([0-9a-f]\{64\}\)'\$/\1/p" "$H/run_online_no_policy.py")
[ -n "$pin" ] || refuse "no LAUNCHER_SHA256 in $H/run_online_no_policy.py"
[ "$(hash_of "$LAUNCHER")" = "$pin" ] || refuse "the clone's launcher is not the one the online run used"
WRAPPER_SHA=$(hash_of "$H/run_online_no_policy.py")
[ -n "$WRAPPER_SHA" ] || refuse "cannot hash $H/run_online_no_policy.py"

# The clone as the online run used it: its commit, the four patched files, and nothing else changed or added.
[ "$(git -C "$CLONE" rev-parse HEAD 2>/dev/null || true)" = "$COMMIT" ] || refuse "the clone is not at commit $COMMIT"
(cd "$CLONE" && sha256sum --quiet -c "$SETUP/online-regret.sha256" >/dev/null 2>&1) || refuse "a patched file in the clone differs from the reviewed patch"
changes=$(git -C "$CLONE" --no-optional-locks status --short 2>/dev/null | wc -l | tr -d '[:space:]') || true
[ "${changes:-}" = 4 ] || refuse "git status in the clone shows ${changes:-no} changed or new files, not the 4 patched ones"
echo "-- the clone is at the online run's commit with its four patched files and no other change"

# The same packages as the online run. The list was recorded before PYTHONNOUSERSITE was set, so it is read the
# same way here.
if env -u PYTHONNOUSERSITE "$PY" -m pip freeze --all 2>/dev/null | cmp -s - "$SETUP/pip-freeze-regret-run.txt"; then
  echo "-- the Python packages equal the list recorded at the online run's first submission"
else
  refuse "the Python environment's packages differ from the list recorded at the online run's first submission"
fi
# The same code and tokenizer generator as the online run, file by file (the wrapper's --preflight).
if ! answer=$(PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "$PY" "$H/run_online_no_policy.py" --preflight --launcher "$LAUNCHER" --staged "$W" 2>&1); then
  echo "$answer" | sed 's/^/   /' >&2
  refuse "the code or the tokenizer generator differs from what the online run used"
fi
echo "-- the launcher, its sources, the tokenizer generator and the trainer's files are the online run's"

# Storage. Everything is written to scrubbed, one fileset shared by all users; when it is full every write is
# refused, a save fails and the run stops. The run writes about 500 GiB and a rehearsal about 45 GiB.
reading=$("$MMLSQUOTA" -j scrubbed --block-size G mmfs1 2>/dev/null | awk '$2 == "FILESET" {print $3, $4, $6, $7}') || true
read -r f_used f_quota f_doubt f_grace <<EOF
${reading:-}
EOF
case "${f_used:-x}${f_quota:-x}${f_doubt:-x}" in *[!0-9]*) refuse "cannot read the scrubbed fileset's quota (got '${reading:-}')";; esac
[ "${f_grace:-}" = none ] || refuse "the scrubbed fileset is over its quota (grace '${f_grace:-}')"
FREE=$((f_quota - f_used - f_doubt))
if [ "$FOLDER" = run ] && [ "$KIND" = fresh ]; then NEED=1000; MINE=600; elif [ "$FOLDER" = run ]; then NEED=300; MINE=300; else NEED=100; MINE=100; fi
echo "-- scrubbed, all users together: $f_used of $f_quota GiB used, $FREE GiB free (this job is refused under $NEED)"
[ "$FREE" -ge "$NEED" ] || refuse "only $FREE GiB are free in the shared scrubbed space; this job is not submitted under $NEED"
reading=$("$MMLSQUOTA" -u "$USER" --block-size G mmfs1 2>/dev/null | awk '$2 == "scrubbed" && $3 == "USR" {print $4, $5, $8}') || true
read -r u_used u_quota u_grace <<EOF
${reading:-}
EOF
case "${u_used:-x}${u_quota:-x}" in *[!0-9]*) refuse "cannot read my own scrubbed quota (got '${reading:-}')";; esac
[ "${u_grace:-}" = none ] || refuse "my own scrubbed quota is exceeded (grace '${u_grace:-}')"
[ "$u_quota" -eq 0 ] || [ $((u_quota - u_used)) -ge "$MINE" ] || refuse "only $((u_quota - u_used)) GiB are left of my own scrubbed quota; this job is not submitted under $MINE"

# One job of this run at a time, except a follow-up that waits for the job named as AFTER_JOB.
queue() { squeue --noheader --user="$USER" --name="$JOB_NAME" --format=%i | tr '\n' ' ' | sed 's/^ *//; s/ *$//'; }
queue_gate() {
  local queued
  queued=$(queue) || refuse "squeue failed, so the queue is not known"
  if [ -z "$AFTER" ]; then
    [ -z "$queued" ] || refuse "a job of this run is already queued or running: $queued"
  else
    [ "$queued" = "$AFTER" ] || refuse "AFTER_JOB $AFTER is not the one job of this run that is queued or running (found: ${queued:-none})"
  fi
}
queue_gate

stored_wrapper() { "$JSONPY" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("no_policy_wrapper", ""))' "$RUN/run-config.json" 2>/dev/null || true; }
status_of() { "$JSONPY" -c 'import json, sys; row = json.load(open(sys.argv[1])); print(row["stage"].replace(" ", "_"), int(row["step"]))' "$RUN/status.json" 2>/dev/null || true; }

if [ "$KIND" = fresh ]; then
  START=0
  if [ -e "$RUN" ] && [ -n "$(ls -A "$RUN")" ]; then refuse "$RUN is not empty"; fi
elif [ -n "$AFTER" ]; then
  # The job to wait for must be this folder's last submission, made with this wrapper, and must stop before the end.
  [ -f "$H/submissions.jsonl" ] || refuse "no submissions.jsonl, so job $AFTER is not known"
  previous=$("$JSONPY" -c '
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
rows = [row for row in rows if row["folder"] == sys.argv[2]]
if rows and str(rows[-1]["job"]) == sys.argv[3]:
    print(rows[-1]["stop"], rows[-1].get("wrapper", ""))' "$H/submissions.jsonl" "$FOLDER" "$AFTER" 2>/dev/null) || true
  read -r START previous_wrapper <<EOF
${previous:-}
EOF
  case "${START:-x}" in *[!0-9]*) refuse "job $AFTER is not the last submission for the $FOLDER folder";; esac
  [ "${previous_wrapper:-}" = "$WRAPPER_SHA" ] || refuse "job $AFTER was submitted with another version of the wrapper"
  [ "$START" -lt 20000 ] || refuse "job $AFTER runs to the end, so nothing may be queued after it"
else
  [ -f "$RUN/status.json" ] || refuse "nothing to continue: no $RUN/status.json"
  read -r stage START <<EOF
$(status_of)
EOF
  case "${START:-x}" in *[!0-9]*) refuse "cannot read $RUN/status.json";; esac
  if [ "$KIND" = resume ]; then
    [ "$stage" = stopped ] || refuse "the folder's status is '$stage', not 'stopped' (after a killed or failed job read its log, then use recover; never continue a complete run)"
    [ -f "$RUN/step-$(printf %06d "$START")/state.pt" ] || refuse "no full save at update $START"
  else
    case $stage in train|failed|Loading*) ;; *) refuse "the folder's status is '$stage'; recover is for a killed job ('train' or 'Loading ...') or a failed one";; esac
    [ -f "$RUN/run-config.json" ] || refuse "nothing to recover: $RUN has no run-config.json (a job that never got that far leaves a folder that must be emptied before a fresh start)"
    was=$START
    newest=$(ls -d "$RUN"/step-*/state.pt 2>/dev/null | sort | tail -n 1 || true)
    if [ -n "$newest" ]; then
      newest=$(basename "$(dirname "$newest")")
      case ${newest#step-} in ''|*[!0-9]*) refuse "cannot read the update of $newest";; esac
      START=$((10#${newest#step-}))
      echo "-- recovering from the full save at update $START (the folder's status is '$stage' at update $was)"
    else
      START=0
      echo "-- recovering from the start: the folder has no full save, so the launcher redoes the run from Uniform's step 20,000 and moves what the folder holds to superseded/ (its status is '$stage' at update $was)"
    fi
  fi
  [ "$(stored_wrapper)" = "$WRAPPER_SHA" ] || refuse "the folder was started with another version of the wrapper than $H/run_online_no_policy.py"
fi
[ "$START" -lt "$STOP" ] || refuse "update $STOP is not after update $START, where this job would start"

# 4.65 s per update is the high end of the online run's pace at the starting mix of vocabulary sizes (its first
# 18,000 updates averaged 4.52 s); 900 s cover loading the model and the saves. A job that cannot finish inside
# its limit is not submitted.
NEEDED=$(awk -v n=$((STOP - START)) 'BEGIN {printf "%d", n * 4.65 + 900}')
[ "$NEEDED" -le "$SECONDS_LIMIT" ] || refuse "$((STOP - START)) updates need about $NEEDED s, more than the limit of $SECONDS_LIMIT s"

SBATCH_ARGS=(--account="$ACCOUNT" --qos="$QOS" --time="$LIMIT" --job-name="$JOB_NAME" --output="$W/logs/no-policy-$FOLDER-%j.log")
[ -z "$AFTER" ] || SBATCH_ARGS+=(--dependency="afterok:$AFTER" --kill-on-invalid-dep=yes)
SBATCH_ARGS+=("$H/online_no_policy.sbatch" --inputs "$IN" --checkpoint "$CK" --output "$RUN")
[ "$KIND" = fresh ] || SBATCH_ARGS+=(--resume)
[ "$STOP" = 20000 ] || SBATCH_ARGS+=(--stop-after "$STOP")     # the launcher's default is 20000, the end of the run
export ANYTOK_PYTHON=$PY ANYTOK_NO_POLICY_WRAPPER=$H/run_online_no_policy.py
export HF_HUB_OFFLINE=1 HF_HOME=$W/.hf-home PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
echo "-- updates $((START + 1)) to $STOP in $RUN, billed to $ACCOUNT, about $NEEDED s of the $SECONDS_LIMIT s limit"
echo "-- the line: sbatch --parsable ${SBATCH_ARGS[*]}"
echo "   with ANYTOK_PYTHON=$PY ANYTOK_NO_POLICY_WRAPPER=$H/run_online_no_policy.py HF_HUB_OFFLINE=1 HF_HOME=$W/.hf-home PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1, from $CLONE"
mkdir -p "$W/logs"
cd "$CLONE"

if [ "$MODE" = check ]; then
  echo "-- sbatch --test-only (asks Slurm whether it accepts the line and when it could start; submits nothing)"
  if ! answer=$(sbatch --test-only "${SBATCH_ARGS[@]}" 2>&1); then
    echo "$answer" | sed 's/^/   /'
    refuse "sbatch --test-only did not accept the line"
  fi
  echo "$answer" | sed 's/^/   /'
  echo "RESULT: every gate passed; nothing was submitted"
  exit 0
fi

mkdir "$LOCK" 2>/dev/null || refuse "another submit is in progress, or one ended after calling sbatch: read $LOCK/note, look at squeue, then remove $LOCK"
trap 'rm -f "$LOCK/note"; rmdir "$LOCK" 2>/dev/null' EXIT
queue_gate                                         # again, now that no other submit can run beside this one
echo "sbatch called $(date -u +%Y-%m-%dT%H:%M:%SZ) for $FOLDER $KIND to $STOP, billed to $ACCOUNT" > "$LOCK/note"
trap - EXIT                                        # from here on the lock stays unless the line is written
if ! job=$(sbatch --parsable "${SBATCH_ARGS[@]}"); then
  echo "sbatch failed; it answered '$job'" >> "$LOCK/note"
  echo "RESULT: sbatch failed. $LOCK stays: look at squeue, then remove it by hand." >&2
  exit 3
fi
job=${job%%;*}
case $job in ''|*[!0-9]*)
  echo "sbatch answered '$job'" >> "$LOCK/note"
  echo "RESULT: sbatch answered '$job', not a job id. $LOCK stays: look at squeue, then remove it by hand." >&2
  exit 3;;
esac
if ! printf '{"at":"%s","job":"%s","account":"%s","folder":"%s","kind":"%s","start":%s,"stop":%s,"qos":"%s","limit":"%s","after":"%s","wrapper":"%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$job" "$ACCOUNT" "$FOLDER" "$KIND" "$START" "$STOP" "$QOS" "$LIMIT" "$AFTER" "$WRAPPER_SHA" >> "$H/submissions.jsonl"; then
  echo "submitted job $job, but its line could not be written" >> "$LOCK/note"
  echo "RESULT: job $job is submitted but $H/submissions.jsonl could not be written. $LOCK stays." >&2
  exit 4
fi
rm -f "$LOCK/note"; rmdir "$LOCK"
# A copy of the files as submitted, next to the logs: the run's own record holds only the wrapper's hash.
if mkdir -p "$W/logs/no-policy-code/$job"; then
  for file in $CODE_FILES; do cp "$H/$file" "$W/logs/no-policy-code/$job/" || echo "note: could not copy $file" >&2; done
fi
echo "RESULT: submitted job $job"
echo "$job"
