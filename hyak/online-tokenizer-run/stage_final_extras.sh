#!/bin/bash
# Stage the small files that go with the finished run on the Hub: the folder's README and the README of
# first-pass-tail/, the logs of the four finishing jobs, Slurm's records, the submission and resume records, the resume
# and publish scripts as run, the upload logs and every upload receipt. The account name is replaced by <user> in
# every file. It writes one new folder in the setup folder and changes nothing else; it uploads nothing.
# Publish the folder afterwards with "publish_final_run.sh extra <folder>" (dry run first).
#
#   bash stage_final_extras.sh "JOB1 JOB2 JOB3 JOB4" [-]
#
# With "-" as the second argument it reads more strings that must not be published from standard input, one per
# line (a real name, an e-mail address), and refuses if any of them is in a staged file. They are read from standard
# input so that they never appear in a command line or in a file.
# Before it: copy the two texts into the setup folder's hf-texts/ (README.md and first-pass-tail/README.md), and run
# "publish_final_run.sh final", whose logs and receipts are staged here.
set -euo pipefail
JOBS=${1:?the four finishing jobs, space separated}
[[ "$JOBS" =~ ^[0-9]+(\ [0-9]+){3}$ ]] && { [ "$#" -eq 1 ] || { [ "$#" -eq 2 ] && [ "$2" = "-" ]; }; } || { echo "usage: $0 \"JOB1 JOB2 JOB3 JOB4\" [-]"; exit 3; }
PRIVATE=""
if [ "$#" -eq 2 ]; then PRIVATE=$(grep -v '^[[:space:]]*$' || true); fi      # from standard input
# also the account holder's name as the cluster's own user record gives it: the whole name and each word of four or
# more letters. It is used for the search below only and never printed.
HOLDER=$(getent passwd "$USER" 2>/dev/null | cut -d: -f5 | cut -d, -f1 || true)
if [ -n "$HOLDER" ]; then
  PRIVATE=$(printf '%s\n%s\n%s\n' "$PRIVATE" "$HOLDER" "$(printf '%s\n' "$HOLDER" | tr ' ' '\n' | grep -E '^.{4,}$' || true)" | grep -v '^[[:space:]]*$' || true)
fi
P=/gpfs/projects/stf/$USER
W=/gpfs/scrubbed/$USER/anytok-online-20k
SETUP=$P/anytok-online-setup
PY=$P/anytok-data/env/train/bin/python
RECEIPTS=$W/upload-receipts/regret-run
TAIL_RECEIPTS=$W/upload-receipts/regret-run-first-pass-tail
KEPT=$SETUP/first-pass-receipts
TEXTS=$SETUP/hf-texts
OLD=$SETUP/hf-extra                     # what was staged and published on 2026-11-28; read only
OUT=$SETUP/hf-extra-final
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1

[ ! -e "$OUT" ] || { echo "REFUSED: $OUT exists already"; exit 1; }
[ -f "$TEXTS/README.md" ] && [ -f "$TEXTS/first-pass-tail/README.md" ] || { echo "REFUSED: copy README.md and first-pass-tail/README.md into $TEXTS first"; exit 1; }
[ -f "$RECEIPTS/records-ended-020000.json" ] || { echo "REFUSED: the final run is not published yet (no records-ended-020000.json)"; exit 1; }
[ -f "$OLD/records/jobs/sacct.txt" ] || { echo "REFUSED: no $OLD/records/jobs/sacct.txt"; exit 1; }
# the resume scripts staged as "as run" must be the version the four jobs were submitted with
printf '%s  %s\n' 9556105c93d5ee646ce482f64b406242dde6fd6fddbf27f71b469ce5fea787a6 resume-candidate/resume_regret_run.sh \
                  85dcd79693b7aedc7c906aa3fc44a8eb1b52d699e990c0d8871c61bab56a113c resume-candidate/resume_regret_gates.py \
  | (cd "$SETUP" && sha256sum --quiet -c -) || { echo "REFUSED: resume-candidate/ is not the version the four jobs were submitted with"; exit 1; }
for log in first-pass-tail final-run-steps final-run-records; do
  [ -f "$SETUP/publish-final-$log.log" ] || { echo "REFUSED: no publish-final-$log.log in $SETUP"; exit 1; }
done
mask() { sed "s/$USER/<user>/gI" "$1" > "$2"; }          # whatever its case

mkdir -p "$OUT/first-pass-tail" "$OUT/records/jobs" "$OUT/records/code" "$OUT/records/hf-upload"
trap 'echo "FAILED before the end: look at $OUT and remove it before running this again"' ERR
cp "$TEXTS/README.md" "$OUT/README.md"
cp "$TEXTS/first-pass-tail/README.md" "$OUT/first-pass-tail/README.md"
for job in $JOBS; do mask "$W/logs/regret-train-$job.log" "$OUT/records/jobs/regret-train-$job.log"; done
# Slurm's records: the seven rows published before, then the four finishing jobs with the same columns
{ cat "$OLD/records/jobs/sacct.txt"
  sacct -j "${JOBS// /,}" -X -n -P -o JobID,JobName,Account,QOS,Partition,State,ExitCode,Submit,Start,End,Elapsed,Timelimit,NodeList,AllocTRES
} | sed "s/$USER/<user>/gI" > "$OUT/records/jobs/sacct.txt"
[ "$(wc -l < "$OUT/records/jobs/sacct.txt")" = "12" ] || { echo "REFUSED: sacct.txt does not have its header and eleven jobs"; exit 1; }
[ "$(tail -n 4 "$OUT/records/jobs/sacct.txt" | cut -d'|' -f1 | tr '\n' ' ')" = "$JOBS " ] || { echo "REFUSED: the last four rows of sacct.txt are not jobs $JOBS"; exit 1; }
[ "$(tail -n 4 "$OUT/records/jobs/sacct.txt" | cut -d'|' -f6,7 | sort -u)" = "COMPLETED|0:0" ] || { echo "REFUSED: not every finishing job is COMPLETED 0:0"; exit 1; }
mask "$SETUP/submissions-regret-run.jsonl" "$OUT/records/code/submit-record.jsonl"
mask "$SETUP/resume-regret-run.jsonl" "$OUT/records/code/resume-record.jsonl"
mask "$SETUP/resume-candidate/resume_regret_run.sh" "$OUT/records/code/resume_regret_run.sh"
mask "$SETUP/resume-candidate/resume_regret_gates.py" "$OUT/records/code/resume_regret_gates.py"
mask "$SETUP/publish_final_run.sh" "$OUT/records/code/publish_final_run.sh"
mask "$0" "$OUT/records/code/stage_final_extras.sh"
for log in first-pass-tail final-run-steps final-run-records; do
  mask "$SETUP/publish-final-$log.log" "$OUT/records/hf-upload/publish-final-$log.log"
done
# every upload receipt in one file, each under the name of its receipt file. Three groups share file names, so two of
# them get a folder in front: first-pass-tail/ for the first pass's tail at its new place, and first-pass/ for the
# first pass's two step folders at their old place, which the final run's folders have replaced.
"$PY" - "$RECEIPTS" "$TAIL_RECEIPTS" "$KEPT" "$OUT/records/hf-upload/receipts.json" <<'EOF'
import json, sys
from pathlib import Path
run, tail, kept, out = (Path(value) for value in sys.argv[1:5])
receipts = {}
for path in sorted(run.glob('*.json')):
    if not path.name.startswith('refused-'):
        receipts[path.name] = json.loads(path.read_text())
for path in sorted(tail.glob('*.json')):
    if not path.name.startswith('refused-'):
        receipts['first-pass-tail/' + path.name] = json.loads(path.read_text())
for name in ('step-018500.json', 'step-019000.json'):
    receipts['first-pass/' + name] = json.loads((kept / name).read_text())
steps = [name for name in receipts if name.startswith('step-')]
if len(steps) != 40 or 'records-ended-020000.json' not in receipts or len([name for name in receipts if name.startswith('first-pass-tail/')]) != 3:
    sys.exit('unexpected receipts: %d step receipts, %s' % (len(steps), sorted(name for name in receipts if not name.startswith('step-'))))
out.write_text(json.dumps(receipts, indent=1, sort_keys=True) + '\n')
print('receipts.json: %d receipts' % len(receipts))
EOF
# nothing staged may hold the account name (in any case), a home directory, an e-mail address, or a string given on
# standard input. grep exits 1 when it finds nothing; any other exit code is a refusal.
found() { local rc=0; grep -r -l "$@" "$OUT" || rc=$?; [ "$rc" = "1" ] && return 1; return 0; }
if found -i -F -e "$USER" -e "$HOME"; then echo "REFUSED: the files listed above hold the account name or the home directory (or grep failed)"; exit 1; fi
if found -E -e '[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}'; then echo "REFUSED: the files listed above hold something that looks like an e-mail address (or grep failed)"; exit 1; fi
if [ -n "$PRIVATE" ] && found -i -F -f <(printf '%s\n' "$PRIVATE"); then echo "REFUSED: the files listed above hold one of the strings given on standard input (or grep failed)"; exit 1; fi
echo "staged in $OUT:"
find "$OUT" -type f -printf '%10s  %P\n' | sort -k2
