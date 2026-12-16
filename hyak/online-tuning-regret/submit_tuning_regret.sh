#!/bin/bash
# Run ON Tillicum, only after the user has said yes to the job. Checks or submits ONE job of the tuning-regret run.
#
# usage: submit_tuning_regret.sh check|submit FOLDER fresh|resume|recover STOP QOS LIMIT [AFTER_JOB] [--guard-test SECONDS]
#   FOLDER     smoke, rehearsal or run, or one of them with a suffix (smoke-2, rehearsal-b, run-2: lower-case
#              letters and digits): the output folder tuning-regret-FOLDER. A suffix lets a new rehearsal start
#              in an empty folder after a wrapper fix, since nothing here empties or deletes a folder.
#              smoke: the launcher's --smoke (one update at 128,000 entries, no saves); fresh 1 only; the job
#              first runs the pilot-value check (check_pilot_values.py) and trains nothing unless it passed.
#   fresh      start from Uniform's step 20,000 in an empty folder. A rehearsal or run folder starts only once a
#              smoke job's pilot-value check passed with this wrapper and module (its report in logs/).
#   resume     continue a folder whose last job stopped itself (status "stopped", by its stop point or its time
#              guard), or, with AFTER_JOB, once that job has ended with exit 0 (afterok)
#   recover    continue from the newest full save after a job was killed or failed (status "train", "failed" or
#              "Loading ..."). Read the job's log first: the helper cannot know why it ended. A recover is refused
#              when the folder ended at the update the folder's latest recover recovered from (even with a follow-up
#              queued after that recover): such a failure repeats.
#   STOP       the update the job stops after (the launcher's --stop-after), 1 to 20000. In a run folder it must
#              be a multiple of 500, the save grid. 20000 is the end of the run.
#   QOS LIMIT  debug (at most 01:00:00) or normal, and the time limit as HH:MM:SS
#   AFTER_JOB  with resume: queue this job to start once job AFTER_JOB, this folder's last submission, has ended
#              with exit 0. Never after a job that runs to 20000 or a guard test (its stop is not known).
#   --guard-test SECONDS   rehearsal only: the wrapper stops the job itself SECONDS after it started (the time
#              guard's test) instead of a reserve before the limit; the pace gate then asks only that the guard
#              fires before the job could reach STOP.
#
# check runs every gate and asks Slurm when the job could start (sbatch --test-only). It submits nothing.
# submit runs the same gates, submits, prints the job id, appends one line to submissions.jsonl and copies the
# files as submitted to scrubbed (anytok-online-20k/logs/tuning-regret-code/JOB/).
#
# Every job is billed to stf (no other account is accepted) and has no CPU or memory request. The gates refuse a
# job when the clone, the Python packages, the tokenizer generator, the kit's pinned files, Uniform's text state
# or Online-RL's log differ from what they must be; when scrubbed has too little room; when the job's updates do
# not fit its limit at the planned pace (14 s per update through update 4,000, 8 s after it, measurements
# included); and when this kit's jobs together, read from sacct (every run of a job counted), could pass 62
# H200-hours (queued and running jobs count at their full limits). Every job gets a time guard: the wrapper stops
# it itself, with a full save, 900 s before a limit of an hour or less and 1,500 s before a longer one. Jobs are
# submitted with --no-requeue: Slurm never starts one again by itself, outside these gates.
#
# Things the gates cannot do for you:
#   - Do not edit the files in anytok-online-tuning-regret/ while a run is stopped or running: run-config.json
#     records the wrapper's and the module's hashes and a resume with another version is refused.
#   - Never point the plain launcher or another kit's helper at a tuning-regret folder.
#   - If "submit" ends after sbatch was called without writing its line (exit 3 or 4), the attempt stays open in
#     submit-attempts.jsonl and every later check or submit refuses: look at squeue, then append a line
#     {"state": "resolved", "attempt": "<id>", "note": "..."} to that file by hand, <id> the attempt's string as
#     the refusal prints it (for example "20261213T120000Z-12345").
#
# Exit status: 0 done; 1 a gate refused, nothing submitted; 2 usage; 3 sbatch failed or answered oddly;
# 4 the job was submitted but its line could not be written.
set -euo pipefail

usage() { sed -n '4,26p' "${0}" | sed 's/^# \{0,1\}//' >&2; exit 2; }
GUARD=
if [ $# -ge 2 ]; then
  arguments=("$@")
  count=$#
  if [ "${arguments[$((count - 2))]}" = --guard-test ]; then
    GUARD=${arguments[$((count - 1))]}
    set -- "${arguments[@]:0:$((count - 2))}"
  fi
fi
[ $# -ge 6 ] && [ $# -le 7 ] || usage
MODE=${1}; FOLDER=${2}; KIND=${3}; STOP=${4}; QOS=${5}; LIMIT=${6}; AFTER=${7:-}
refuse() { echo "REFUSED: $*" >&2; exit 1; }

case $MODE in check|submit) ;; *) usage;; esac
case $FOLDER in smoke|rehearsal|run|smoke-[a-z0-9]*|rehearsal-[a-z0-9]*|run-[a-z0-9]*) ;; *) usage;; esac
case ${FOLDER#*-} in *[!a-z0-9]*) usage;; esac
BASE=${FOLDER%%-*}
case $KIND in fresh|resume|recover) ;; *) usage;; esac
case $QOS in debug|normal) ;; *) usage;; esac
case $STOP in ''|*[!0-9]*) usage;; esac
case $AFTER in *[!0-9]*) usage;; esac
case $GUARD in *[!0-9]*) usage;; esac
echo "$LIMIT" | grep -Eq '^[0-9]{2}:[0-5][0-9]:[0-5][0-9]$' || usage
STOP=$((10#$STOP))
[ "$STOP" -ge 1 ] && [ "$STOP" -le 20000 ] || refuse "STOP must be between 1 and 20000"
[ "$BASE" != run ] || [ $((STOP % 500)) -eq 0 ] || refuse "in a run folder STOP must be a multiple of 500 (the save grid)"
if [ "$BASE" = smoke ]; then
  [ "$KIND" = fresh ] && [ "$STOP" = 1 ] && [ -z "$AFTER" ] || refuse "a smoke folder takes one job: fresh 1, with no AFTER_JOB (a second smoke needs a new folder, e.g. smoke-2)"
fi
[ -z "$GUARD" ] || [ "$BASE" = rehearsal ] || refuse "--guard-test goes with a rehearsal folder only"
[ -z "$GUARD" ] || [ "$GUARD" -ge 1 ] || refuse "--guard-test needs a positive number of seconds"
[ -z "$AFTER" ] || [ "$KIND" = resume ] || refuse "AFTER_JOB goes with resume only"
IFS=: read -r hours minutes seconds <<EOF
$LIMIT
EOF
SECONDS_LIMIT=$((10#$hours * 3600 + 10#$minutes * 60 + 10#$seconds))
[ "$SECONDS_LIMIT" -ge 1 ] || refuse "the time limit must be positive"
[ "$QOS" != debug ] || [ "$SECONDS_LIMIT" -le 3600 ] || refuse "the debug queue allows at most 01:00:00"
[ "$SECONDS_LIMIT" -le 86400 ] || refuse "the normal queue allows at most 24:00:00"

ACCOUNT=stf                 # the only account of this run (decision D5)
CAP_HOURS=62                # H200-hours of this kit's rehearsal and run jobs together (decision D5: 55 at first;
                            # the user allowed up to 7 more on 2026-12-13, after the rehearsal's measured pace)
SINCE=2026-12-13            # sacct reads this kit's jobs from this day on
PACE_EARLY=14.0             # planned seconds per update through update 4,000 (measurements included)
PACE_LATE=8.0               # and after it
EARLY_UNTIL=4000
LOAD=600                    # loading the model, the held-back text and the first 220 tuning batches' check
# The smoke job: two loads (the pilot-value check's process and the wrapper's), the pilot's two measurements (10
# and 25 steps), one 128,000-entry measurement and update, and the smoke's milestone check. The wrapper's time
# guard counts from the wrapper's start (after the pilot check) and is read only at the start of an update, so in
# the smoke job it never fires: the job relies on its 1-hour limit.
SMOKE_PLANNED=1800
# The time guard's reserve (tuning_regret.time_guard_seconds): 900 s for a limit up to an hour, 1,500 s above.
if [ "$SECONDS_LIMIT" -le 3600 ]; then RESERVE=900; else RESERVE=1500; fi

# The roots, the quota tool and the JSON interpreter can be redirected for the stand-in test only
# (tests/test_online_tuning_regret_jobs.py).
P=${SCRATCH_P:-/gpfs/projects/stf/$USER}
S=${SCRATCH_S:-/gpfs/scrubbed/$USER}
JSONPY=${SCRATCH_JSON_PYTHON:-python3}
MMLSQUOTA=${SCRATCH_MMLSQUOTA:-/usr/lpp/mmfs/bin/mmlsquota}
W=$S/anytok-online-20k
CLONE=$P/anytok-online-regret
SETUP=$P/anytok-online-setup
H=$P/anytok-online-tuning-regret
IN=$P/anytok-data/input
TEXT=$P/anytok-data/tuning-regret-text/uniform-step-020000-state.pt
PILOT=$P/anytok-paired-pilot/run/units/uniform20k
UNIFORM=$W/uniform-init/checkpoints/step-020000
ONLINE=$W/regret-run/events.jsonl
PY=$P/anytok-data/env/train/bin/python
RUN=$W/tuning-regret-$FOLDER
LAUNCHER=$CLONE/scripts/run_online_tokenizer_training.py
COMMIT=384350b4bb1f9dcd7b299ae81fec8d592236d34f        # the clone's commit; the gap-reward patch changes four files on top
JOB_NAME=anytok-tuning-regret
LOCK=$H/.submit.lock
ATTEMPTS=$H/submit-attempts.jsonl
CODE_FILES="run_online_tuning_regret.py tuning_regret.py measure.py tune_probe.py online-run-config.json online-rl-text.json online_tuning_regret.sbatch submit_tuning_regret.sh check_tuning_regret_run.py check_pilot_values.py start_upload_tuning_regret.sh"
START_FILES="manifest.json lm.pt optimizer.pt hypernet/config.json hypernet/model.safetensors"
PILOT_FILES="u00813-O/seed-1.json u00166-R/seed-1.json"
if [ "$BASE" = smoke ]; then PILOT_CHECK=true; else PILOT_CHECK=false; fi

# No path of this job may lie in another group's project folder (under /gpfs/projects only stf is allowed), and
# neither may anything the job would inherit from this shell's environment.
for path in "$P" "$S" "$H" "$IN" "$TEXT" "$PILOT" "$RUN"; do
  case $path in /gpfs/projects/stf|/gpfs/projects/stf/*) ;; /gpfs/projects/*) refuse "$path is in another group's project folder";; esac
done
pointing=$(env | sed -E 's#/gpfs/projects/stf(/|:|$)#\1#g' | grep '/gpfs/projects/' | cut -d= -f1 | tr '\n' ' ' || true)
[ -z "$pointing" ] || refuse "these environment variables point into another group's project folder: $pointing"

for file in $CODE_FILES; do [ -f "$H/$file" ] || refuse "missing $H/$file"; done
for file in $START_FILES; do [ -f "$UNIFORM/$file" ] || refuse "missing $UNIFORM/$file (Uniform's step 20,000, the start)"; done
for file in "$LAUNCHER" "$IN/recipe.json" "$TEXT" "$ONLINE" "$SETUP/pip-freeze-regret-run.txt" "$SETUP/online-regret.sha256"; do
  [ -f "$file" ] || refuse "missing $file"
done
[ -d "$IN/corpus" ] || refuse "missing $IN/corpus"
if [ "$PILOT_CHECK" = true ]; then
  for file in $PILOT_FILES; do [ -f "$PILOT/$file" ] || refuse "missing $PILOT/$file (the pilot's unit file)"; done
fi
[ -x "$PY" ] || refuse "missing interpreter $PY"

# A submit that ended after calling sbatch without writing its line leaves its attempt open.
if [ -f "$ATTEMPTS" ]; then
  open=$("$JSONPY" -c '
import json, sys
state = {}
for line in open(sys.argv[1]):
    if line.strip():
        row = json.loads(line)
        if row.get("state") == "calling sbatch":
            state[row["attempt"]] = row
        elif row.get("state") in ("submitted", "resolved"):
            state.pop(row.get("attempt"), None)
print(" ".join(str(key) for key in sorted(state)))' "$ATTEMPTS" 2>/dev/null) || refuse "cannot read $ATTEMPTS"
  if [ -n "$open" ]; then
    for id in $open; do
      echo "   to append once squeue is read: {\"state\": \"resolved\", \"attempt\": \"$id\", \"note\": \"...\"}" >&2
    done
    refuse "attempt $open in $ATTEMPTS called sbatch and never wrote its line: look at squeue, then append the line above for each attempt to it by hand"
  fi
fi

hash_of() {       # prints the sha256 of a file, or nothing
  local answer
  answer=$(sha256sum "${1}" 2>/dev/null | cut -c1-64) || true
  case $answer in *[!0-9a-f]*) answer=;; esac
  [ ${#answer} -eq 64 ] && echo "$answer" || true
}
pin=$(sed -n "s/^LAUNCHER_SHA256 = '\([0-9a-f]\{64\}\)'\$/\1/p" "$H/run_online_tuning_regret.py")
[ -n "$pin" ] || refuse "no LAUNCHER_SHA256 in $H/run_online_tuning_regret.py"
[ "$(hash_of "$LAUNCHER")" = "$pin" ] || refuse "the clone's launcher is not the one Online-RL used"
WRAPPER_SHA=$(hash_of "$H/run_online_tuning_regret.py")
MODULE_SHA=$(hash_of "$H/tuning_regret.py")
[ -n "$WRAPPER_SHA" ] && [ -n "$MODULE_SHA" ] || refuse "cannot hash the wrapper or the module in $H"

# The clone as Online-RL used it: its commit, the four patched files, and nothing else changed or added.
[ "$(git -C "$CLONE" rev-parse HEAD 2>/dev/null || true)" = "$COMMIT" ] || refuse "the clone is not at commit $COMMIT"
(cd "$CLONE" && sha256sum --quiet -c "$SETUP/online-regret.sha256" >/dev/null 2>&1) || refuse "a patched file in the clone differs from the reviewed patch"
changes=$(git -C "$CLONE" --no-optional-locks status --short 2>/dev/null | wc -l | tr -d '[:space:]') || true
[ "${changes:-}" = 4 ] || refuse "git status in the clone shows ${changes:-no} changed or new files, not the 4 patched ones"
echo "-- the clone is at Online-RL's commit with its four patched files and no other change"

# The same packages as Online-RL. The list was recorded before PYTHONNOUSERSITE was set, so it is read the same
# way here.
if env -u PYTHONNOUSERSITE "$PY" -m pip freeze --all 2>/dev/null | cmp -s - "$SETUP/pip-freeze-regret-run.txt"; then
  echo "-- the Python packages equal the list recorded at Online-RL's first submission"
else
  refuse "the Python environment's packages differ from the list recorded at Online-RL's first submission"
fi
# The same code and tokenizer generator as Online-RL, the kit's pinned copies, Uniform's text state, Online-RL's
# log with its 79 kinds and 852 measured updates, and (smoke) the pilot's two unit files: the wrapper's preflight.
preflight=("$H/run_online_tuning_regret.py" --preflight --launcher "$LAUNCHER" --text-state "$TEXT" --inputs "$IN"
           --staged "$W" --online-events "$ONLINE")
[ "$PILOT_CHECK" = false ] || preflight+=(--pilot-check "$PILOT")
if ! answer=$(PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "$PY" "${preflight[@]}" 2>&1); then
  echo "$answer" | sed 's/^/   /' >&2
  refuse "the code, the tokenizer generator, the kit, the text state or Online-RL's log differs from what it must be"
fi
echo "-- the launcher, its sources, the tokenizer generator, the trainer's files, the kit, the text state and Online-RL's log are as pinned"
# One field of the preflight's answer (a JSON object; anything printed before it is skipped).
from_preflight() {
  echo "$answer" | "$JSONPY" -c '
import json, sys
text = sys.stdin.read()
value = json.JSONDecoder().raw_decode(text[text.index("{"):])[0].get(sys.argv[1])
print(json.dumps(value, indent=2, sort_keys=True) if isinstance(value, dict) else value)' "${1}" 2>/dev/null || true
}

stored() { "$JSONPY" -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ""))' "$RUN/run-config.json" "${1}" 2>/dev/null || true; }
status_of() { "$JSONPY" -c 'import json, sys; row = json.load(open(sys.argv[1])); print(row["stage"].replace(" ", "_"), int(row["step"]))' "$RUN/status.json" 2>/dev/null || true; }
# This folder's last line of submissions.jsonl: "job kind start stop wrapper module guard was", or nothing.
last_submission() {
  [ -f "$H/submissions.jsonl" ] || return 0
  "$JSONPY" -c '
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
rows = [row for row in rows if row.get("folder") == sys.argv[2]]
if rows:
    row = rows[-1]
    print(row["job"], row["kind"], row["start"], row["stop"], row.get("wrapper", "-"), row.get("module", "-"),
          row.get("guard_test") or "-", "-" if row.get("recovered_from_update") is None else row["recovered_from_update"])' "$H/submissions.jsonl" "$FOLDER" 2>/dev/null || true
}
# This folder's latest recover in submissions.jsonl, whatever was submitted after it: "job recovered_from_update".
last_recover() {
  [ -f "$H/submissions.jsonl" ] || return 0
  "$JSONPY" -c '
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
rows = [row for row in rows if row.get("folder") == sys.argv[2] and row.get("kind") == "recover"]
if rows:
    print(rows[-1]["job"], rows[-1].get("recovered_from_update"))' "$H/submissions.jsonl" "$FOLDER" 2>/dev/null || true
}
# A rehearsal or run folder starts only after a smoke job's pilot-value check passed with this wrapper and module:
# a report logs/pilot-check-smoke*-JOB.json (check_pilot_values.py) with "passed": true and their hashes.
pilot_gate() {
  local found
  found=$("$JSONPY" -c '
import glob, json, sys
for path in sorted(glob.glob(sys.argv[1])):
    try:
        with open(path) as stream:
            report = json.load(stream)
    except (OSError, ValueError):
        continue
    if isinstance(report, dict) and report.get("passed") is True and report.get("wrapper") == sys.argv[2] \
            and report.get("module") == sys.argv[3]:
        print(path)
        break' "$W/logs/pilot-check-smoke*.json" "$WRAPPER_SHA" "$MODULE_SHA" 2>/dev/null) || true
  [ -n "$found" ] || refuse "no pilot-value check has passed with this wrapper and module (a report $W/logs/pilot-check-smoke*-JOB.json with \"passed\": true and their hashes): run and read the smoke job first"
  echo "-- the pilot-value check passed with this wrapper and module: $found"
}

# Storage. Everything is written to scrubbed, one fileset shared by all users; when it is full every write is
# refused, a save fails and the run stops. A run writes about 500 GiB and a rehearsal about 45 GiB.
# (mmlsquota's columns: 2 the type, 3 used, 4 quota, 6 in doubt, 7 grace; for a user 4 used, 5 quota, 8 grace.)
reading=$("$MMLSQUOTA" -j scrubbed --block-size G mmfs1 2>/dev/null | awk '$(2) == "FILESET" {print $(3), $(4), $(6), $(7)}') || true
read -r f_used f_quota f_doubt f_grace <<EOF
${reading:-}
EOF
case "${f_used:-x}${f_quota:-x}${f_doubt:-x}" in *[!0-9]*) refuse "cannot read the scrubbed fileset's quota (got '${reading:-}')";; esac
[ "${f_grace:-}" = none ] || refuse "the scrubbed fileset is over its quota (grace '${f_grace:-}')"
FREE=$((f_quota - f_used - f_doubt))
if [ "$BASE" = run ] && [ "$KIND" = fresh ]; then NEED=1000; MINE=600; elif [ "$BASE" = run ]; then NEED=300; MINE=300; else NEED=100; MINE=100; fi
echo "-- scrubbed, all users together: $f_used of $f_quota GiB used, $FREE GiB free (this job is refused under $NEED)"
[ "$FREE" -ge "$NEED" ] || refuse "only $FREE GiB are free in the shared scrubbed space; this job is not submitted under $NEED"
reading=$("$MMLSQUOTA" -u "$USER" --block-size G mmfs1 2>/dev/null | awk '$(2) == "scrubbed" && $(3) == "USR" {print $(4), $(5), $(8)}') || true
read -r u_used u_quota u_grace <<EOF
${reading:-}
EOF
case "${u_used:-x}${u_quota:-x}" in *[!0-9]*) refuse "cannot read my own scrubbed quota (got '${reading:-}')";; esac
[ "${u_grace:-}" = none ] || refuse "my own scrubbed quota is exceeded (grace '${u_grace:-}')"
[ "$u_quota" -eq 0 ] || [ $((u_quota - u_used)) -ge "$MINE" ] || refuse "only $((u_quota - u_used)) GiB are left of my own scrubbed quota; this job is not submitted under $MINE"

# One job of this kit at a time, except a follow-up that waits for the job named as AFTER_JOB.
queue() { squeue --noheader --user="$USER" --name="$JOB_NAME" --format=%i | tr '\n' ' ' | sed 's/^ *//; s/ *$//'; }
queue_gate() {
  local queued
  queued=$(queue) || refuse "squeue failed, so the queue is not known"
  if [ -n "$AFTER" ]; then
    [ "$queued" = "$AFTER" ] || refuse "AFTER_JOB $AFTER is not the one job of this kit that is queued or running (found: ${queued:-none})"
  else
    [ -z "$queued" ] || refuse "a job of this kit is already queued or running: $queued"
  fi
}
queue_gate

RECOVERED_FROM=
if [ "$KIND" = fresh ]; then
  START=0
  if [ -e "$RUN" ] && [ -n "$(ls -A "$RUN")" ]; then refuse "$RUN is not empty (nothing here empties a folder: start a new one with a suffix, e.g. $BASE-2)"; fi
  [ "$BASE" = smoke ] || pilot_gate
else
  [ "$BASE" != smoke ] || refuse "a smoke folder is never continued"
  read -r previous_job previous_kind previous_start previous_stop previous_wrapper previous_module previous_guard previous_was <<EOF
$(last_submission)
EOF
  if [ -n "$AFTER" ]; then
    # The job to wait for must be this folder's last submission, made with this wrapper and module, with a known
    # stop point before the end.
    [ "${previous_job:-}" = "$AFTER" ] || refuse "job $AFTER is not the last submission for the $FOLDER folder"
    [ "${previous_wrapper:-}" = "$WRAPPER_SHA" ] && [ "${previous_module:-}" = "$MODULE_SHA" ] || refuse "job $AFTER was submitted with another version of the wrapper or the module"
    [ "${previous_guard:-}" = - ] || refuse "job $AFTER is a guard test: where it stops is not known, so submit this job once it has ended"
    START=${previous_stop:-x}
    case "$START" in ''|*[!0-9]*) refuse "cannot read where job $AFTER stops";; esac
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
      [ -f "$RUN/run-config.json" ] || refuse "nothing to recover: $RUN has no run-config.json (a job that never got that far leaves a folder that needs a new name, e.g. $BASE-2)"
      was=$START
      read -r recover_job recover_was <<EOF
$(last_recover)
EOF
      if [ -n "${recover_job:-}" ] && [ "${recover_was:-}" = "$was" ]; then
        refuse "the folder ended at update $was again after job ${recover_job} recovered it from there: a failure that repeats at the same update is not recovered again; read both logs and ask"
      fi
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
      RECOVERED_FROM=$was
    fi
    [ "$(stored tuning_regret_wrapper)" = "$WRAPPER_SHA" ] || refuse "the folder was started with another version of the wrapper than $H/run_online_tuning_regret.py"
    [ "$(stored tuning_regret_module)" = "$MODULE_SHA" ] || refuse "the folder was started with another version of the module than $H/tuning_regret.py"
  fi
fi
[ "$START" -lt "$STOP" ] || refuse "update $STOP is not after update $START, where this job would start"

# The pace gate: the planned seconds of the job's updates (measurements included), loading, and the time guard's
# reserve must fit the limit. With --guard-test the guard must fire before the job could reach its stop.
if [ "$BASE" = smoke ]; then
  PLANNED=$((SMOKE_PLANNED + RESERVE))
else
  PLANNED=$(awk -v start="$START" -v stop="$STOP" -v until="$EARLY_UNTIL" -v early="$PACE_EARLY" -v late="$PACE_LATE" \
      -v extra=$((LOAD + RESERVE)) 'BEGIN {
        first = (stop < until ? stop : until) - start; if (first < 0) first = 0
        second = stop - (start > until ? start : until); if (second < 0) second = 0
        printf "%.0f", first * early + second * late + extra }')
fi
if [ -n "$GUARD" ]; then
  [ $((GUARD + RESERVE)) -le "$SECONDS_LIMIT" ] || refuse "the guard test at $GUARD s needs $RESERVE s more before the limit of $SECONDS_LIMIT s"
  [ $((PLANNED - RESERVE)) -gt "$GUARD" ] || refuse "updates $((START + 1)) to $STOP may finish before the guard fires at $GUARD s: choose a later STOP"
  GUARD_ARGUMENTS=(--stop-before-seconds "$GUARD")
  echo "-- guard test: the wrapper stops the job itself $GUARD s after it started; updates $((START + 1)) to $STOP would need about $PLANNED s"
else
  [ "$PLANNED" -le "$SECONDS_LIMIT" ] || refuse "updates $((START + 1)) to $STOP need about $PLANNED s at the planned pace, more than the limit of $SECONDS_LIMIT s"
  GUARD_ARGUMENTS=(--job-limit-seconds "$SECONDS_LIMIT")
  echo "-- pace: updates $((START + 1)) to $STOP need about $PLANNED s of the $SECONDS_LIMIT s limit; the time guard stops the job $RESERVE s before the limit"
fi

# The cap: this kit's jobs (all folders) from sacct. A finished job counts its elapsed time, a queued or running
# one its whole limit, and this job its limit. --duplicates lists every run of a job Slurm started again (none
# should be: every job has --no-requeue), so no run's hours drop out.
cap_gate() {
  local listing reading
  listing=$(sacct -X -D -n -P -u "$USER" --name="$JOB_NAME" -S "$SINCE" -o JobID,State,ElapsedRaw,TimelimitRaw 2>/dev/null) \
    || refuse "sacct failed, so the H200-hours already used are not known"
  reading=$(echo "$listing" | "$JSONPY" -c '
import json, os, sys
unfinished = ("PENDING", "RUNNING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "SUSPENDED", "CONFIGURING", "COMPLETING",
              "RESIZING", "STAGE_OUT", "SIGNALING")
done = held = 0
known = set()
for line in sys.stdin.read().splitlines():
    if not line.strip():
        continue
    job, state, elapsed, limit = (line.split("|") + ["", "", "", ""])[:4]
    job, state = job.strip(), (state.split() or [""])[0]
    if not job.isdigit() or not elapsed.strip().isdigit():
        raise SystemExit("bad sacct line: " + line)
    known.add(job)
    if state in unfinished:
        if not limit.strip().isdigit():
            raise SystemExit("no time limit for job " + job)
        held += max(int(elapsed), 60 * int(limit))
    else:
        done += int(elapsed)
path = sys.argv[1]
mine = [json.loads(line)["job"] for line in open(path) if line.strip()] if os.path.isfile(path) else []
missing = [job for job in mine if job not in known]
if missing:
    raise SystemExit("sacct does not list jobs " + " ".join(missing) + " of submissions.jsonl")
print("%.2f %.2f %d" % (done / 3600, held / 3600, len(known)))' "$H/submissions.jsonl" 2>&1) || refuse "the sacct listing cannot be read: $reading"
  read -r used_hours held_hours jobs_seen <<EOF
$reading
EOF
  total=$(awk -v a="$used_hours" -v b="$held_hours" -v c="$SECONDS_LIMIT" 'BEGIN {printf "%.2f", a + b + c / 3600}')
  echo "-- H200-hours of this kit's $jobs_seen jobs since $SINCE (sacct): $used_hours used by finished jobs, $held_hours held by queued or running jobs at their limits; with this job's limit $total of the cap of $CAP_HOURS"
  awk -v total="$total" -v cap="$CAP_HOURS" 'BEGIN {exit !(total <= cap)}' \
    || refuse "this job could take this kit's jobs to $total H200-hours, more than the cap of $CAP_HOURS: ask the user before going on"
}
cap_gate

SBATCH_ARGS=(--account="$ACCOUNT" --qos="$QOS" --time="$LIMIT" --job-name="$JOB_NAME" --output="$W/logs/tuning-regret-$FOLDER-%j.log")
[ -z "$AFTER" ] || SBATCH_ARGS+=(--dependency="afterok:$AFTER" --kill-on-invalid-dep=yes)
SBATCH_ARGS+=(--no-requeue)            # a node failure never restarts the job outside these gates
SBATCH_ARGS+=("$H/online_tuning_regret.sbatch" --text-state "$TEXT" "${GUARD_ARGUMENTS[@]}" --inputs "$IN"
              --checkpoint "$UNIFORM" --output "$RUN")
[ "$KIND" = fresh ] || SBATCH_ARGS+=(--resume)
if [ "$BASE" = smoke ]; then
  SBATCH_ARGS+=(--smoke)
elif [ "$STOP" != 20000 ]; then
  SBATCH_ARGS+=(--stop-after "$STOP")    # the launcher's default is 20000, the end of the run
fi
unset SBATCH_ACCOUNT SALLOC_ACCOUNT SLURM_ACCOUNT SBATCH_QOS
unset ANYTOK_INPUTS ANYTOK_START ANYTOK_TEXT_STATE ANYTOK_PILOT_UNITS ANYTOK_STAGED ANYTOK_PILOT_REPORT
export ANYTOK_PYTHON=$PY ANYTOK_TUNING_REGRET_WRAPPER=$H/run_online_tuning_regret.py
export HF_HUB_OFFLINE=1 HF_HOME=$W/.hf-home PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
if [ "$PILOT_CHECK" = true ]; then
  export ANYTOK_PILOT_CHECK=1 ANYTOK_INPUTS=$IN ANYTOK_START=$UNIFORM ANYTOK_TEXT_STATE=$TEXT ANYTOK_PILOT_UNITS=$PILOT
  export ANYTOK_STAGED=$W ANYTOK_PILOT_REPORT=$W/logs/pilot-check-$FOLDER
  checking="the pilot-value check first (report $W/logs/pilot-check-$FOLDER-JOB.json), then one smoke update"
else
  export ANYTOK_PILOT_CHECK=0
  checking="no pilot-value check"
fi
echo "-- updates $((START + 1)) to $STOP in $RUN, billed to $ACCOUNT"
echo "-- $checking"
echo "-- the line: sbatch --parsable ${SBATCH_ARGS[*]}"
echo "   with ANYTOK_PYTHON=$PY ANYTOK_TUNING_REGRET_WRAPPER=$H/run_online_tuning_regret.py HF_HUB_OFFLINE=1 HF_HOME=$W/.hf-home PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 ANYTOK_PILOT_CHECK=$ANYTOK_PILOT_CHECK, from $CLONE"
mkdir -p "$W/logs"
cd "$CLONE"

if [ "$MODE" = check ]; then
  echo "-- the run description the job would write:"
  from_preflight expected_run_config | sed 's/^/   /'
  echo "-- sbatch --test-only (asks Slurm whether it accepts the line and when it could start; submits nothing)"
  if ! answer=$(sbatch --test-only "${SBATCH_ARGS[@]}" 2>&1); then
    echo "$answer" | sed 's/^/   /'
    refuse "sbatch --test-only did not accept the line"
  fi
  echo "$answer" | sed 's/^/   /'
  echo "RESULT: every gate passed; nothing was submitted"
  exit 0
fi

exec 9>>"$LOCK"
flock -n 9 || refuse "another submit is in progress (it holds $LOCK)"
queue_gate                                         # again, now that no other submit can run beside this one
cap_gate
attempt=$(date -u +%Y%m%dT%H%M%SZ)-$$
printf '{"at":"%s","attempt":"%s","state":"calling sbatch","folder":"%s","kind":"%s","stop":%s}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$attempt" "$FOLDER" "$KIND" "$STOP" >> "$ATTEMPTS" \
  || refuse "cannot write $ATTEMPTS, so nothing was submitted"
if ! job=$(sbatch --parsable "${SBATCH_ARGS[@]}"); then
  echo "RESULT: sbatch failed. Attempt $attempt stays open in $ATTEMPTS: look at squeue, then resolve it by hand." >&2
  exit 3
fi
job=${job%%;*}
case $job in ''|*[!0-9]*)
  echo "RESULT: sbatch answered '$job', not a job id. Attempt $attempt stays open in $ATTEMPTS: look at squeue, then resolve it by hand." >&2
  exit 3;;
esac
if ! printf '{"at":"%s","job":"%s","account":"%s","folder":"%s","kind":"%s","start":%s,"stop":%s,"qos":"%s","limit":"%s","after":"%s","guard_test":%s,"pilot_check":%s,"recovered_from_update":%s,"wrapper":"%s","module":"%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$job" "$ACCOUNT" "$FOLDER" "$KIND" "$START" "$STOP" "$QOS" "$LIMIT" "$AFTER" \
    "${GUARD:-null}" "$PILOT_CHECK" "${RECOVERED_FROM:-null}" "$WRAPPER_SHA" "$MODULE_SHA" >> "$H/submissions.jsonl"; then
  echo "RESULT: job $job is submitted but $H/submissions.jsonl could not be written. Attempt $attempt stays open in $ATTEMPTS." >&2
  exit 4
fi
printf '{"at":"%s","attempt":"%s","state":"submitted","job":"%s"}\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$attempt" "$job" >> "$ATTEMPTS" \
  || echo "note: job $job is in submissions.jsonl but its attempt could not be closed in $ATTEMPTS; append {\"state\": \"resolved\", \"attempt\": \"$attempt\"} by hand" >&2
# A copy of the files as submitted, next to the logs: the run's own record holds only the two hashes.
if mkdir -p "$W/logs/tuning-regret-code/$job"; then
  for file in $CODE_FILES; do cp "$H/$file" "$W/logs/tuning-regret-code/$job/" || echo "note: could not copy $file" >&2; done
fi
echo "RESULT: submitted job $job"
echo "$job"
