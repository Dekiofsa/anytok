#!/bin/bash
# Resume the gap-reward online run after a job of it has stopped gracefully. One submission, once.
#
#   bash resume_regret_run.sh check  [HH:MM:SS] [PREVIOUS_JOB]   run every gate and test the sbatch line; submits nothing
#   bash resume_regret_run.sh submit [HH:MM:SS] [PREVIOUS_JOB]   run every gate; submit only if every gate passed
#
# The sbatch line is the one that started job 536061 (see `sacct -j 536061 -o SubmitLine`) plus --resume, with a
# shorter time limit. The script never cancels a job and never changes the run folder, the clone or the environment.
#
# What it writes, all in the setup folder:
#   resume-regret-run.jsonl              one row per check or submit call
#   .resume-submit.lock/                 taken by submit before its first gate. A call that ends before sbatch removes
#                                        it again (a call killed outright leaves it, empty). Once sbatch has been called
#                                        it STAYS, with a note in it, so a second submission is refused until a person
#                                        has read the note and removed the folder.
#   submit-regret-run-segmentN.err       what sbatch printed
#   submissions-regret-run.jsonl         one row appended after a submission
#
# Exit codes: 0 every gate passed (submit mode: the job was submitted and recorded); 1 a gate refused or the lock
# exists, nothing submitted; 2 sbatch failed or returned no clean job id (a job may still exist: look at squeue);
# 3 wrong usage; 4 the job was submitted but its row could not be written to submissions-regret-run.jsonl.
set -uo pipefail

MODE=${1:-}
LIMIT=${2:-04:00:00}
PREV=${3:-536061}
MAX_HOURS=3.0          # the user approved a remainder of roughly 2.5 hours; above this, ask again

case "$MODE" in check|submit) ;; *) echo "usage: $0 check|submit [HH:MM:SS] [PREVIOUS_JOB]"; exit 3;; esac
[[ "$LIMIT" =~ ^0[1-6]:[0-5][0-9]:[0-5][0-9]$ ]] || { echo "the time limit must be HH:MM:SS between 01:00:00 and 06:59:59"; exit 3; }
[[ "$PREV" =~ ^[0-9]+$ ]] || { echo "the previous job must be a job number"; exit 3; }

P=/gpfs/projects/stf/$USER
W=/gpfs/scrubbed/$USER/anytok-online-20k
CLONE=$P/anytok-online-regret
SETUP=$P/anytok-online-setup
IN=$P/anytok-data/input
CK=$W/uniform-init/checkpoints/step-020000
PY=$P/anytok-data/env/train/bin/python
RUN=$W/regret-run
LOG=$W/logs/regret-train-$PREV.log
JOB_NAME=anytok-online-regret
COMMIT=384350b4bb1f9dcd7b299ae81fec8d592236d34f
LOCK=$SETUP/.resume-submit.lock
SUBMISSIONS=$SETUP/submissions-regret-run.jsonl
SINCE=2026-11-27T00:00:00                         # before the run's first job; sacct reads it as local time
note() { if [ -s "$LOCK/attempt" ]; then tr '\n' ';' < "$LOCK/attempt"; else echo "no note in it: the call that made it never reached sbatch, or is still running"; fi; }
GATES=$(dirname "$(readlink -f "$0")")/resume_regret_gates.py      # resolved before any cd
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1

refused=0
STEP=-1
EST=-1.0
ok() { echo "  ok      $*"; }
refuse() { echo "  REFUSE  $*"; refused=$((refused + 1)); }
record() { printf '{"at_utc": "%s", "mode": "%s", "limit": "%s", "previous_job": "%s", "refused": %s, "stopped_step": %s, "estimate_hours": %s, "job": "%s"}\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$MODE" "$LIMIT" "$PREV" "$refused" "$STEP" "$EST" "${1:-}" >> "$SETUP/resume-regret-run.jsonl"; }

echo "== resume_regret_run.sh $MODE | limit $LIMIT | previous job $PREV | $(hostname) | $(date '+%Y-%m-%d %H:%M:%S %Z')"

# The lock comes first, so two submit calls can never both pass the gates.
if [ "$MODE" = "submit" ]; then
  if ! mkdir "$LOCK" 2>/dev/null; then
    refused=1; record ""
    echo "RESULT: cannot take $LOCK: another submit call is running, or a resume was already attempted ($(note)). Nothing was submitted."
    exit 1
  fi
  trap 'rmdir "$LOCK" 2>/dev/null' EXIT          # only until sbatch is called; see below
elif [ -e "$LOCK" ]; then
  refuse "$LOCK exists: a submit call is running, or a resume was already attempted ($(note))"
fi

echo "-- queue, previous job, earlier submissions"
queued=$(squeue -u "$USER" -h -o '%i %j %T' 2>&1)
squeue_status=$?
if [ "$squeue_status" != "0" ]; then refuse "squeue failed (exit $squeue_status): $queued"
elif [ -z "$queued" ]; then ok "no job of mine is queued or running"
else refuse "a job of mine is still queued or running: $(echo "$queued" | tr '\n' ';')"; fi
state=$(sacct -j "$PREV" -X -n -P -o State,ExitCode 2>&1 | head -n 1)
if [ "$state" = "COMPLETED|0:0" ]; then ok "job $PREV ended COMPLETED 0:0"; else refuse "job $PREV is '$state' (need COMPLETED|0:0)"; fi
last_job=$(tail -n 1 "$SUBMISSIONS" 2>/dev/null | sed -n 's/.*"job": "\([0-9][0-9]*\)".*/\1/p')
if [ "$last_job" = "$PREV" ]; then ok "job $PREV is the last job submitted for this run"; else refuse "the last job submitted for this run is '$last_job', not $PREV (a resume was already submitted, or the record is missing)"; fi
# the same question asked of Slurm's own records, which do not depend on any file of mine
newest=$(sacct -u "$USER" -X -n -P --name="$JOB_NAME" -S "$SINCE" -o JobID 2>/dev/null | sort -n | tail -n 1)
if [ "$newest" = "$PREV" ]; then ok "Slurm's records: $PREV is the newest job named $JOB_NAME"; else refuse "Slurm's records name '$newest' as the newest job called $JOB_NAME, not $PREV"; fi

echo "-- code and environment are what the first job ran with"
if cd "$CLONE" 2>/dev/null; then
  [ "$(git rev-parse HEAD 2>/dev/null)" = "$COMMIT" ] && ok "clone is at 384350b" || refuse "clone is not at $COMMIT"
  if sha256sum --quiet -c "$SETUP/online-regret.sha256" >/dev/null 2>&1; then ok "the four patched files match the reviewed patch"; else refuse "a patched file differs from the reviewed patch"; fi
  changes=$(git --no-optional-locks status --short 2>/dev/null | wc -l | tr -d '[:space:]')
  [ "$changes" = "4" ] && ok "git status shows exactly the 4 patched files" || refuse "git status shows $changes changed or new files (need 4)"
else
  refuse "cannot enter $CLONE"
fi
# the list was recorded before PYTHONNOUSERSITE was set, so it is read the same way here
if env -u PYTHONNOUSERSITE "$PY" -m pip freeze --all 2>/dev/null | cmp -s - "$SETUP/pip-freeze-regret-run.txt"; then ok "the Python environment's packages equal the list recorded at the first submission"; else refuse "the Python environment's package list changed since the first submission"; fi
for path in "$IN" "$CK" "$W/logs" "$W/.hf-home" "$RUN"; do [ -d "$path" ] || refuse "missing folder $path"; done
[ -x "$PY" ] || refuse "missing interpreter $PY"

echo "-- storage (the remainder writes about 46 GiB to scrubbed; a fileset over its quota refuses every write)"
read -r f_used f_quota f_doubt f_grace < <(/usr/lpp/mmfs/bin/mmlsquota -j scrubbed --block-size G mmfs1 2>/dev/null | awk '$2 == "FILESET" {print $3, $4, $6, $7}')
if [[ "${f_used:-}" =~ ^[0-9]+$ && "${f_quota:-}" =~ ^[0-9]+$ && "${f_doubt:-}" =~ ^[0-9]+$ ]] && [ "${f_grace:-}" = "none" ] && [ $((f_quota - f_used - f_doubt)) -ge 1000 ]; then
  ok "scrubbed fileset: $f_used of $f_quota GB used, no grace period running"
else
  refuse "scrubbed fileset quota reads '${f_used:-} ${f_quota:-} ${f_doubt:-} ${f_grace:-}' (need used, quota and in-doubt in GB, grace 'none', 1,000 GB free)"
fi
read -r u_used u_quota u_grace < <(/usr/lpp/mmfs/bin/mmlsquota -u "$USER" --block-size G mmfs1 2>/dev/null | awk '$2 == "scrubbed" && $3 == "USR" {print $4, $5, $8}')
if [[ "${u_used:-}" =~ ^[0-9]+$ && "${u_quota:-}" =~ ^[0-9]+$ ]] && [ "${u_grace:-}" = "none" ] && [ $((u_quota - u_used)) -ge 100 ]; then
  ok "my scrubbed quota: $u_used of $u_quota GB used"
else
  refuse "my scrubbed quota reads '${u_used:-} ${u_quota:-} ${u_grace:-}' (need used and quota in GB, grace 'none', 100 GB free)"
fi

echo "-- the run folder, its last save, its identity and the time needed"
[ -f "$GATES" ] || refuse "missing $GATES"
facts=$("$PY" "$GATES" "$CLONE" "$RUN" "$W" "$LOG" "$LIMIT" "$MAX_HOURS" "$CK" 2>&1)
status_py=$?
echo "$facts" | grep -v '^##FACTS'
read -r _ py_refused py_step py_est < <(echo "$facts" | grep '^##FACTS' | tail -n 1)
if [ "$status_py" != "0" ] || ! [[ "${py_refused:-}" =~ ^[0-9]+$ && "${py_step:-}" =~ ^-?[0-9]+$ && "${py_est:-}" =~ ^-?[0-9]+\.[0-9]+$ ]]; then
  refuse "the Python checks did not finish (exit $status_py)"
else
  refused=$((refused + py_refused)); STEP=$py_step; EST=$py_est
fi

echo "-- for information"
scontrol -o show res 2>/dev/null | sed -n 's/^ReservationName=\([^ ]*\) StartTime=\([^ ]*\) EndTime=\([^ ]*\).*/  reservation \1: \2 to \3 (Slurm holds a job that would run into it)/p'
echo "  budget: $(hyakusage 2>/dev/null | grep -E "$USER .*250" | sed 's/│//g' | awk '{print $2" / "$4" USD used"}')"
receipts=$W/upload-receipts/regret-run
if [ "$STEP" -gt 0 ]; then
  name=$(printf '%06d' "$STEP")
  echo "  uploader: receipt for step-$name $([ -f "$receipts/step-$name.json" ] && echo yes || echo no), stop records $([ -f "$receipts/records-stopped-$name.json" ] && echo yes || echo no), refusals $(ls "$receipts" 2>/dev/null | grep -c '^refused-')"
fi

SBATCH_ARGS=(--account=stf --qos=normal --time="$LIMIT" --job-name="$JOB_NAME" --output="$W/logs/regret-train-%j.log"
             scripts/online_tokenizer_training.sbatch --inputs "$IN" --checkpoint "$CK" --output "$RUN" --resume)
export ANYTOK_PYTHON=$PY
export HF_HUB_OFFLINE=1 HF_HOME=$W/.hf-home
echo "-- the line: sbatch --parsable ${SBATCH_ARGS[*]}"
echo "   with ANYTOK_PYTHON=$PY HF_HUB_OFFLINE=1 HF_HOME=$W/.hf-home PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1, from $CLONE"

if [ "$MODE" = "check" ]; then
  echo "-- sbatch --test-only (asks Slurm whether it accepts the line and when it could start; submits nothing)"
  test_out=$(cd "$CLONE" && sbatch --test-only "${SBATCH_ARGS[@]}" 2>&1)
  test_status=$?
  echo "$test_out" | sed 's/^/   /'
  [ "$test_status" = "0" ] || refuse "sbatch --test-only did not accept the line (exit $test_status)"
  record ""
  if [ "$refused" = "0" ]; then echo "RESULT: every gate passed; nothing was submitted (check mode)"; exit 0; fi
  echo "RESULT: $refused gate(s) refused; nothing was submitted (check mode)"; exit 1
fi

if [ "$refused" != "0" ]; then record ""; echo "RESULT: $refused gate(s) refused; nothing was submitted"; exit 1; fi
cd "$CLONE" || { refused=1; record ""; echo "RESULT: cannot enter $CLONE; nothing was submitted"; exit 1; }
# The queue once more, with the lock held, right before the one call that spends money.
again=$(squeue -u "$USER" -h -o '%i %j %T' 2>&1)
again_status=$?
if [ "$again_status" != "0" ] || [ -n "$again" ]; then
  refused=1; record ""
  echo "RESULT: the queue is no longer empty (squeue exit $again_status: $(echo "$again" | tr '\n' ';')); nothing was submitted"; exit 1
fi
segment=$(( $(wc -l < "$SUBMISSIONS") + 1 ))
trap - EXIT                                      # from here the lock stays: any further attempt needs a person
echo "sbatch called $(date -u +%Y-%m-%dT%H:%M:%SZ), previous job $PREV, stopped update $STEP, segment $segment" > "$LOCK/attempt"
job=$(sbatch --parsable "${SBATCH_ARGS[@]}" 2>"$SETUP/submit-regret-run-segment$segment.err")
rc=$?
job=${job%%;*}
if [ "$rc" != "0" ] || ! [[ "$job" =~ ^[0-9]+$ ]]; then
  echo "sbatch exit $rc, output '$job'" >> "$LOCK/attempt"
  refused=1; record ""
  echo "RESULT: sbatch failed (exit $rc, output '$job'). The lock $LOCK stays. Check squeue and read this before anything else:"
  sed 's/^/   /' "$SETUP/submit-regret-run-segment$segment.err"
  exit 2
fi
echo "submitted job $job" >> "$LOCK/attempt"
printf '{"submitted_utc": "%s", "job": "%s", "segment": %s, "qos": "normal", "time_limit": "%s", "clone": "anytok-online-regret (384350b + online-regret.patch)", "output": "%s", "resume": true, "resumed_from_update": %s, "previous_job": "%s"}\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$job" "$segment" "$LIMIT" "$RUN" "$STEP" "$PREV" >> "$SUBMISSIONS"
record "$job"
if ! tail -n 1 "$SUBMISSIONS" 2>/dev/null | grep -q "\"job\": \"$job\""; then
  echo "RESULT: job $job WAS SUBMITTED, but its row is missing from $SUBMISSIONS. Add it by hand before anything else. Do not run submit again."
  exit 4
fi
sed 's/^sbatch: /   /' "$SETUP/submit-regret-run-segment$segment.err" | head -n 6
squeue -u "$USER" -o '%.10i %.22j %.8T %.6M %.11l %.20S %R'
echo "RESULT: submitted job $job (segment $segment), resuming from update $STEP. Do not run submit again."
