#!/bin/bash
# Publish the finished gap-reward online run to the Hub, once it has reported "complete" at update 20,000.
#
# The first job was killed at update 19,187 and the run was resumed from update 18,000, so updates 18,001 to 19,187
# exist twice. The first pass's two saves after 18,000 (step-018500, step-019000) and its records were published at
# online-regret-20k/ on 2026-11-28. The final run's saves have the same names. So this goes in two moves, and nothing
# is deleted anywhere:
#   1. the first pass's tail goes to online-regret-20k/first-pass-tail/ (the same bytes the Hub already holds);
#   2. the final run's step-018500, step-019000, step-019500, step-020000 and records go to online-regret-20k/, where
#      the first two replace the first pass's files of the same names (those stay in the repository's history too).
# Every upload is made by publish_online_run_tail.py with its own checks, receipts and log.
#
#   bash publish_final_run.sh preserve            keep copies of the first pass's three upload receipts (move 2 writes over two of them)
#   bash publish_final_run.sh view                build the view of the first pass's tail that move 1 publishes: hard links to its
#                                                 archived saves and log, copies of its small record files; nothing is moved
#   bash publish_final_run.sh tail  [--dry-run]   move 1
#   bash publish_final_run.sh final [--dry-run]   move 2
#   bash publish_final_run.sh extra DIR [--dry-run]            afterwards: every file under DIR, in one commit, under online-regret-20k/
#                                                 (the folder's README, the README of first-pass-tail/, the job logs and records)
#   bash publish_final_run.sh readme FILE SHA256 [--dry-run]   afterwards: the repository's root README, replaced by FILE only if the
#                                                 README on the Hub now has exactly that SHA-256
#
# Run them in that order, each dry run before its real run. Each one refuses unless what it builds on is there.
# What it writes: first-pass-receipts/, publish-final-*.out (one per call, never overwritten) and publish-final-*.log
# (the publisher's log, one per move) in the setup folder, and the view folder and a second receipts folder beside
# the run folder (never inside it). "final" publishes the four step folders first and the records only if every
# folder went up. If "view" refuses after making the view folder, remove that folder by hand before running it
# again: it holds hard links and small copies only.
# Before "view": copy the first pass's status.json and milestones.json (the copies kept from 2026-11-28; the resume
# rewrote both in the run folder) into the setup folder's first-pass-records/. "view" checks them, and every other
# file it links, against the first pass's receipts.
# Exit codes: 0 done; 1 refused by this script (that call uploaded nothing; in "final" the folders may already be up
# when the records are refused); 3 wrong usage, or the publisher's own code 3 (a part was refused or failed its
# check); 4 the publisher's unexpected error. The output file of each call says which.
set -uo pipefail

MODE=${1:-}
DRY=""
USAGE="usage: $0 preserve | view | tail [--dry-run] | final [--dry-run] | extra DIR [--dry-run] | readme FILE SHA256 [--dry-run]"
usage() { echo "$USAGE"; exit 3; }
dry() { [ "$1" = "--dry-run" ] || usage; DRY=--dry-run; }      # the one option, in its one place
case "$MODE" in
  preserve|view) [ "$#" -eq 1 ] || usage;;
  tail|final) [ "$#" -le 2 ] || usage; [ "$#" -eq 1 ] || dry "$2";;
  extra) [ "$#" -eq 2 ] || [ "$#" -eq 3 ] || usage; EXTRA=$2; [ -n "$EXTRA" ] || usage; [ "$#" -eq 2 ] || dry "$3";;
  readme) [ "$#" -eq 3 ] || [ "$#" -eq 4 ] || usage; README=$2; EXPECT=$3
          [ -n "$README" ] && [[ "$EXPECT" =~ ^[0-9a-f]{64}$ ]] || usage; [ "$#" -eq 3 ] || dry "$4";;
  *) usage;;
esac

P=/gpfs/projects/stf/$USER
W=/gpfs/scrubbed/$USER/anytok-online-20k
SETUP=$P/anytok-online-setup
PY=$P/anytok-data/env/train/bin/python
RUN=$W/regret-run
RECEIPTS=$W/upload-receipts/regret-run                    # the run's receipts; move 2 writes here
KEPT=$SETUP/first-pass-receipts                          # copies of the first pass's receipts
STAGED=$SETUP/first-pass-records                         # the first pass's status.json and milestones.json
VIEW=$W/first-pass-tail-view
TAIL_RECEIPTS=$W/upload-receipts/regret-run-first-pass-tail
REPO=Dekiofsa/RLtokenizers
PREFIX=online-regret-20k
FIRST=(step-018500.json step-019000.json records-ended-019187.json)
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1

refuse() { echo "REFUSED: $*"; exit 1; }

# the run is finished: status.json says "complete" at update 20,000 and no job of mine is queued or running
finished() {
  local stage queued
  stage=$("$PY" -c 'import json, sys; row = json.load(open(sys.argv[1])); print(row.get("stage"), row.get("step") if type(row.get("step")) is int else "?")' "$RUN/status.json" 2>/dev/null)
  [ "$stage" = "complete 20000" ] || refuse "status.json says '$stage', not 'complete 20000'"
  queued=$(squeue -u "$USER" -h -o '%i %j %T' 2>&1) || refuse "squeue failed: $queued"
  [ -z "$queued" ] || refuse "a job of mine is still queued or running: $(echo "$queued" | tr '\n' ';')"
}

# the first pass's receipts, as the uploader wrote them on 2026-11-28: two weights-only saves and the records at update 19,187
first_pass_receipts() {
  "$PY" - "$1" <<'EOF'
import json, sys
from pathlib import Path
folder = Path(sys.argv[1])
for name, want in (('step-018500.json', ('weights_only_checkpoint', 18500, 'online-regret-20k/step-018500')),
                   ('step-019000.json', ('weights_only_checkpoint', 19000, 'online-regret-20k/step-019000'))):
    receipt = json.loads((folder / name).read_text())
    if (receipt.get('kind'), receipt.get('step'), receipt.get('path_in_repo')) != want or not receipt.get('verified_at_utc'):
        sys.exit('%s is not the first pass\'s receipt: kind %r, step %r, path %r' % (name, receipt.get('kind'), receipt.get('step'), receipt.get('path_in_repo')))
receipt = json.loads((folder / 'records-ended-019187.json').read_text())
if (receipt.get('stage'), receipt.get('step'), receipt.get('path_in_repo')) != ('train', 19187, 'online-regret-20k') or not receipt.get('verified_at_utc'):
    sys.exit('records-ended-019187.json is not the first pass\'s receipt')
EOF
}

# the kept copies are the uploader's own receipts, byte for byte. The records receipt is never written over; the two
# step receipts are compared for as long as they still are the first pass's, that is until move 2 has replaced them.
kept_is_original() {
  cmp -s "$KEPT/records-ended-019187.json" "$RECEIPTS/records-ended-019187.json" || return 1
  if first_pass_receipts "$RECEIPTS" 2>/dev/null; then
    cmp -s "$KEPT/step-018500.json" "$RECEIPTS/step-018500.json" && cmp -s "$KEPT/step-019000.json" "$RECEIPTS/step-019000.json" || return 1
  fi
  return 0
}

# the view holds exactly what the first pass published: every file against the kept receipts (sizes and SHA-256)
view_matches() {
  "$PY" - "$VIEW" "$KEPT" <<'EOF'
import hashlib, json, sys
from pathlib import Path
view, kept = Path(sys.argv[1]), Path(sys.argv[2])

def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()

def check(receipt, folder, prefix):
    listed = {key[len(prefix) + 1:]: value for key, value in receipt['files'].items() if key.startswith(prefix + '/')}
    if len(listed) != len(receipt['files']):
        sys.exit('a receipt lists a file outside %s' % prefix)
    for name, want in sorted(listed.items()):
        path = folder / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size != want['bytes'] or sha256(path) != want['sha256']:
            sys.exit('%s differs from the first pass\'s receipt' % path)
    return listed

names = sorted(path.name for path in view.iterdir())
if names != ['events.jsonl', 'milestones.json', 'run-config.json', 'status.json', 'step-018500', 'step-019000']:
    sys.exit('the view holds %s' % names)
records = check(json.loads((kept / 'records-ended-019187.json').read_text()), view, 'online-regret-20k')
if sorted(records) != ['events.jsonl', 'milestones.json', 'run-config.json', 'status.json']:
    sys.exit('the records receipt lists %s' % sorted(records))
for step in ('step-018500', 'step-019000'):
    receipt = json.loads((kept / (step + '.json')).read_text())
    listed = check(receipt, view / step, 'online-regret-20k/' + step)
    present = sorted(str(path.relative_to(view / step)) for path in (view / step).rglob('*') if path.is_file())
    if present != sorted(list(listed) + ['manifest.json']) or sha256(view / step / 'manifest.json') != receipt['manifest_sha256']:
        sys.exit('%s holds %s, or its manifest differs from the receipt' % (step, present))
    manifest = json.loads((view / step / 'manifest.json').read_text())
    if manifest.get('kind') != 'weights_only_checkpoint' or {name: (value['bytes'], value['sha256']) for name, value in manifest['files'].items()} \
            != {name: (value['bytes'], value['sha256']) for name, value in listed.items()}:
        sys.exit('%s: its manifest and its receipt do not list the same files' % step)
print('the view equals the first pass\'s receipts: 2 saves (5 files and a manifest each) and 4 record files')
EOF
}

# before move 2: the first pass's tail is verified at its new place with the very files it had at the old one, and the
# final run's two folders of the same names hold every file name the first pass published there (an upload replaces
# and adds files but removes none, so a name the final folder lacks would stay behind beside the final files)
tail_published() {
  "$PY" - "$KEPT" "$TAIL_RECEIPTS" "$RUN" <<'EOF'
import json, sys
from pathlib import Path
kept, moved_to, run = (Path(value) for value in sys.argv[1:4])

def files(receipt, prefix):
    listed = {}
    for key, value in receipt['files'].items():
        if not key.startswith(prefix + '/'):
            sys.exit('a receipt lists %s outside %s' % (key, prefix))
        listed[key[len(prefix) + 1:]] = (value['bytes'], value['sha256'])
    return listed

for name, old, new in (('step-018500.json', 'online-regret-20k/step-018500', 'online-regret-20k/first-pass-tail/step-018500'),
                       ('step-019000.json', 'online-regret-20k/step-019000', 'online-regret-20k/first-pass-tail/step-019000'),
                       ('records-ended-019187.json', 'online-regret-20k', 'online-regret-20k/first-pass-tail')):
    if not (moved_to / name).is_file():
        sys.exit("no receipt %s in %s: publish the first pass's tail first ('tail')" % (name, moved_to))
    first, moved = json.loads((kept / name).read_text()), json.loads((moved_to / name).read_text())
    if moved.get('path_in_repo') != new or not moved.get('verified_at_utc') or moved.get('repo') != first.get('repo'):
        sys.exit('%s in %s is not a verified receipt for %s' % (name, moved_to, new))
    if files(first, old) != files(moved, new) or first.get('manifest_sha256') != moved.get('manifest_sha256'):
        sys.exit('%s: the receipt at the new place does not list the files the first pass published' % name)
for step in ('step-018500', 'step-019000'):
    first = files(json.loads((kept / (step + '.json')).read_text()), 'online-regret-20k/' + step)
    manifest = json.loads((run / step / 'manifest.json').read_text())
    if manifest.get('kind') != 'full_restart_checkpoint':
        sys.exit('%s in the run folder is not a full restart' % step)
    behind = sorted(set(first) - set(manifest['files']))
    if behind:
        sys.exit("%s: the final folder lacks %s, which the first pass published there and which would stay behind" % (step, behind))
EOF
}

# after move 2: the run's receipts show the four final step folders and the records of the complete run, each verified
final_published() {
  "$PY" - "$RECEIPTS" <<'EOF'
import json, sys
from pathlib import Path
folder = Path(sys.argv[1])
try:
    records = json.loads((folder / 'records-ended-020000.json').read_text())
    steps = {step: json.loads((folder / ('step-%06d.json' % step)).read_text()) for step in (18500, 19000, 19500, 20000)}
except (OSError, ValueError) as error:
    sys.exit('a receipt of the final run is missing or cannot be read (%s)' % type(error).__name__)
if (records.get('stage'), records.get('step'), records.get('path_in_repo')) != ('complete', 20000, 'online-regret-20k') or not records.get('verified_at_utc'):
    sys.exit('records-ended-020000.json is not a verified receipt of the complete run')
for step, receipt in sorted(steps.items()):
    if (receipt.get('kind'), receipt.get('step'), receipt.get('path_in_repo')) != ('full_restart_checkpoint', step, 'online-regret-20k/step-%06d' % step) \
            or not receipt.get('verified_at_utc'):
        sys.exit('step-%06d.json is not a verified receipt of a full restart' % step)
EOF
}

publisher() {             # publisher LABEL RUN PREFIX RECEIPTS [options...]: one run of publish_online_run_tail.py
  local label=$1 run=$2 prefix=$3 receipts=$4 out
  shift 4
  out=$SETUP/publish-final-$label-$(date -u +%Y%m%dT%H%M%SZ).out
  export HF_HOME=$W/.hf-upload-home HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_XET_CACHE=$W/.hf-upload-home/xet
  export HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
  unset HF_HUB_OFFLINE HF_TOKEN HUGGING_FACE_HUB_TOKEN
  nice -n 10 "$PY" "$SETUP/publish_online_run_tail.py" --run "$run" --repo "$REPO" --prefix "$prefix" \
      --receipts "$receipts" --log "$SETUP/publish-final-${label%-dry-run}.log" "$@" > "$out" 2>&1
  local rc=$?
  echo "exit=$rc at $(date -u +%FT%TZ)" >> "$out"
  cat "$out"
  return "$rc"
}

case "$MODE" in
preserve)
  if [ -e "$KEPT" ]; then
    first_pass_receipts "$KEPT" || refuse "$KEPT exists but does not hold the first pass's receipts; look before going on"
    echo "DONE: the first pass's three receipts were kept already in $KEPT"
  else
    # only receipts that still are the first pass's are copied: after move 2 two of them are the final run's
    first_pass_receipts "$RECEIPTS" || refuse "the receipts in $RECEIPTS are no longer the first pass's, so there is nothing to keep from there"
    mkdir "$KEPT" && cp -p "${FIRST[@]/#/$RECEIPTS/}" "$KEPT/" || refuse "cannot copy the receipts into $KEPT"
    first_pass_receipts "$KEPT" || refuse "the copies in $KEPT differ from the first pass's receipts"
    echo "DONE: the first pass's three receipts are in $KEPT"
  fi
  ;;
view)
  finished
  first_pass_receipts "$KEPT" || refuse "run 'preserve' first"
  kept_is_original || refuse "the receipts kept in $KEPT differ from the uploader's own receipts in $RECEIPTS; look before going on"
  [ ! -e "$VIEW" ] || refuse "$VIEW exists already"
  [ -f "$STAGED/status.json" ] && [ -f "$STAGED/milestones.json" ] || refuse "copy the first pass's status.json and milestones.json into $STAGED first"
  archives=("$RUN"/superseded/after-018000-*)
  [ "${#archives[@]}" = "1" ] && [ -d "${archives[0]}" ] && [ ! -L "${archives[0]}" ] || refuse "expected exactly one folder superseded/after-018000-*"
  archive=${archives[0]}
  mkdir "$VIEW" || refuse "cannot make $VIEW"
  # hard links: the same files under a second name, so nothing is copied and the archive is not changed
  cp -al "$archive/step-018500" "$VIEW/step-018500" && cp -al "$archive/step-019000" "$VIEW/step-019000" \
    && ln "$archive/events.jsonl" "$VIEW/events.jsonl" \
    && cp -p "$RUN/run-config.json" "$STAGED/status.json" "$STAGED/milestones.json" "$VIEW/" || refuse "could not build $VIEW; look at what is in it"
  view_matches || refuse "the view does not equal what the first pass published; do not publish it. Look at $VIEW, remove it and run 'view' again"
  echo "DONE: $VIEW is ready"
  ;;
tail)
  finished
  first_pass_receipts "$KEPT" || refuse "run 'preserve' first"
  kept_is_original || refuse "the receipts kept in $KEPT differ from the uploader's own receipts in $RECEIPTS; look before going on"
  [ -d "$VIEW" ] && [ ! -L "$VIEW" ] || refuse "run 'view' first"
  # checked again here: a view that 'view' refused stays on disk, and it must never be published
  view_matches > /dev/null || refuse "$VIEW does not equal what the first pass published; look at it, remove it and run 'view' again"
  publisher "first-pass-tail${DRY:+-dry-run}" "$VIEW" "$PREFIX/first-pass-tail" "$TAIL_RECEIPTS" --steps 18500 19000 --records ${DRY:+"$DRY"}
  exit $?
  ;;
final)
  finished
  first_pass_receipts "$KEPT" || refuse "run 'preserve' first"
  kept_is_original || refuse "the receipts kept in $KEPT differ from the uploader's own receipts in $RECEIPTS; look before going on"
  # the first pass's tail must be verified at its new place before the final run takes its old place
  tail_published || refuse "the first pass's tail is not verified at $PREFIX/first-pass-tail, or the final folders do not cover it (see the line above)"
  # the tool publishes the record files it finds; one that is missing would leave the first pass's copy on the Hub
  for name in run-config.json milestones.json status.json events.jsonl; do
    [ -f "$RUN/$name" ] && [ ! -L "$RUN/$name" ] || refuse "the run folder lacks the record file $name, so the first pass's copy would stay beside the final records"
  done
  # the step folders first, and the records only when every folder is up: the records say "complete", so they must
  # not stand beside a first-pass folder
  publisher "final-run-steps${DRY:+-dry-run}" "$RUN" "$PREFIX" "$RECEIPTS" --steps 18500 19000 19500 20000 ${DRY:+"$DRY"} || exit $?
  finished                # once more: the folders may have taken a while
  publisher "final-run-records${DRY:+-dry-run}" "$RUN" "$PREFIX" "$RECEIPTS" --records ${DRY:+"$DRY"}
  exit $?
  ;;
extra)
  finished
  final_published 2>&1 || refuse "the final run is not published and verified yet ('final' first)"
  [ -d "$EXTRA" ] && [ ! -L "$EXTRA" ] || refuse "$EXTRA is not a folder"
  publisher "extras${DRY:+-dry-run}" "$RUN" "$PREFIX" "$RECEIPTS" --extra "$EXTRA" ${DRY:+"$DRY"}
  exit $?
  ;;
readme)
  finished
  final_published 2>&1 || refuse "the final run is not published and verified yet ('final' first)"
  [ -f "$README" ] && [ ! -L "$README" ] || refuse "$README is not a file"
  publisher "root-readme${DRY:+-dry-run}" "$RUN" "$PREFIX" "$RECEIPTS" --root-readme "$README" --expect-root-sha256 "$EXPECT" ${DRY:+"$DRY"}
  exit $?
  ;;
esac
