#!/bin/bash
# Run ON Tillicum's login node (in tmux: it takes 10 to 20 minutes), only after the user has said yes to the
# download. Fetches the start of the from-scratch runs, the step-0 full restart of the raw-BPB run
# (raw-bpb-rl-20k/step-000000 in the Hugging Face repository below, at a pinned revision), five files and 8.63 GB,
# straight from Hugging Face to the cluster:
#
#   1. downloads them into a staging folder on scrubbed (anytok-online-20k/scratch-start-download/), with the
#      Hugging Face and xet caches on scrubbed too (chunk cache off), so nothing large lands in the home folder;
#   2. checks each file's size and SHA-256 there, and that manifest.json is byte for byte the kit's
#      scratch-start-manifest.json;
#   3. copies the five files into a sibling folder in the project folder (anytok-data/scratch-start/
#      .step-000000.copying/, mode 700), checks them again there, renames that folder to step-000000 in one step
#      and makes it read-only. A failure before the rename leaves step-000000 absent and a rerun copies over the
#      sibling folder.
#
# It refuses when step-000000 already exists. It never deletes anything, and the only thing it moves is that
# checked copy, renamed to a name that does not exist yet: the staging copy stays on scrubbed until the user
# decides about it. The checkpoint's two other files (state.pt and
# policy.pt) are the raw-BPB run's own and are not fetched; the launcher does not read them from a start.
#
# Start: tmux new-session -d -s scratch-fetch "bash /gpfs/projects/stf/$USER/anytok-online-from-scratch/fetch_scratch_start.sh \
#            >> /gpfs/scrubbed/$USER/anytok-online-20k/logs/fetch-scratch-start.out 2>&1"
# Read:  that .out file; its last line says RESULT: ...
#
# Exit status: 0 the start is in place and checked; 1 refused or a check failed; 2 the download failed.
set -euo pipefail

# The roots and the interpreter can be redirected for the stand-in test only (tests/test_online_from_scratch_jobs.py).
P=${SCRATCH_P:-/gpfs/projects/stf/$USER}
S=${SCRATCH_S:-/gpfs/scrubbed/$USER}
PY=${SCRATCH_FETCH_PYTHON:-$P/anytok-data/env/train/bin/python}
W=$S/anytok-online-20k
H=$P/anytok-online-from-scratch
REPO=Dekiofsa/RLtokenizers
REVISION=16e7033665a76ee1822c8f4205cfe44fa81f8752
FOLDER=raw-bpb-rl-20k/step-000000
TARGET=$P/anytok-data/scratch-start/step-000000
COPY=$P/anytok-data/scratch-start/.step-000000.copying
STAGING=$W/scratch-start-download
MANIFEST_SHA256=143b853f8c72bfaa8f52b2ef23613924435a8b6399af6474174652277a2bb3c3
# name, bytes and SHA-256 of the five files (the manifest's own entry first)
FILES='
manifest.json 893 143b853f8c72bfaa8f52b2ef23613924435a8b6399af6474174652277a2bb3c3
lm.pt 7248239832 d6cc1e7e0b33e10b3bcfc7f141d161ac62bd4277c9da4326d5c16b0e3c8620a1
hypernet/config.json 2382 22cb4f86771ec9ca181ff9b32017981707d08f7848f6923f91028c708aca2c8d
hypernet/model.safetensors 1376918848 dd5d0a82a00126e1a59dc6e909a059736484f867d848984447c836967277ae2d
optimizer.pt 2553 525c42c0a3559a9da24729769acb4242b68c16d7bdb5f0abf14dc9883a740ffc
'
refuse() { echo "RESULT: REFUSED: $*" >&2; exit 1; }

hash_of() {       # prints the sha256 of a file, or nothing
  local answer
  answer=$(sha256sum "${1}" 2>/dev/null | cut -c1-64) || true
  case $answer in *[!0-9a-f]*) answer=;; esac
  [ ${#answer} -eq 64 ] && echo "$answer" || true
}
# Every one of the five files in a folder has its pinned size and SHA-256; prints what differs.
differences() {
  local name size sha path found
  echo "$FILES" | while read -r name size sha; do
    [ -n "$name" ] || continue
    path=${1}/$name
    if [ ! -f "$path" ]; then echo "$path is missing"; continue; fi
    found=$(wc -c < "$path" | tr -d '[:space:]')
    if [ "$found" != "$size" ]; then echo "$path has $found bytes, not $size"; continue; fi
    [ "$(hash_of "$path")" = "$sha" ] || echo "$path does not have the pinned SHA-256"
  done
}

for path in "$P" "$S" "$TARGET"; do
  case $path in /gpfs/projects/stf|/gpfs/projects/stf/*) ;; /gpfs/projects/*) refuse "$path is in another group's project folder";; esac
done
[ -f "$H/scratch-start-manifest.json" ] || refuse "missing $H/scratch-start-manifest.json"
[ "$(hash_of "$H/scratch-start-manifest.json")" = "$MANIFEST_SHA256" ] || refuse "$H/scratch-start-manifest.json is not the published manifest"
if [ -e "$TARGET" ] && [ -n "$(ls -A "$TARGET")" ]; then refuse "$TARGET exists and is not empty"; fi
[ ! -e "$TARGET" ] || refuse "$TARGET exists (empty); the start is put there by renaming a checked copy, so that folder must not exist"
[ -x "$PY" ] || refuse "missing interpreter $PY"
mkdir -p "$W/logs"
echo "-- fetching $REPO $FOLDER at $REVISION into $STAGING ($(date -u +%FT%TZ))"

# 1. Download, with every cache on scrubbed and the token file the uploads use (the repository is public).
export HF_HOME=$W/.hf-fetch-home HF_XET_CACHE=$W/.hf-fetch-home/xet HF_TOKEN_PATH=$HOME/.cache/huggingface/token
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset HF_HUB_OFFLINE HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p -m 700 "$STAGING"
names=$(echo "$FILES" | while read -r name size sha; do [ -z "$name" ] || echo "$name"; done)
# shellcheck disable=SC2086
if ! "$PY" -c '
import sys
from huggingface_hub import hf_hub_download
repo, revision, folder, staging, *names = sys.argv[1:]
for name in names:
    path = hf_hub_download(repo, f"{folder}/{name}", revision=revision, local_dir=staging)
    print(f"   downloaded {name} -> {path}", flush=True)
' "$REPO" "$REVISION" "$FOLDER" "$STAGING" $names; then
  echo "RESULT: the download failed; nothing was copied into $TARGET (running this again resumes it)" >&2
  exit 2
fi

# 2. Check the staging copy.
problems=$(differences "$STAGING/$FOLDER")
[ -z "$problems" ] || { echo "$problems" | sed 's/^/   /' >&2; refuse "the downloaded files differ from the pinned ones; nothing was copied into $TARGET"; }
cmp -s "$STAGING/$FOLDER/manifest.json" "$H/scratch-start-manifest.json" || refuse "the downloaded manifest.json is not byte-equal to scratch-start-manifest.json"
echo "-- the five downloaded files have their pinned sizes and SHA-256"

# 3. Copy into a sibling folder of the project folder, check again there, rename it into place, make read-only.
# A rerun after a failure here copies over the sibling folder (made writable again first); step-000000 does not
# exist until the checked copy is renamed to it.
[ -d "$P/anytok-data/scratch-start" ] || mkdir -m 700 "$P/anytok-data/scratch-start"
if [ -d "$COPY" ]; then chmod -R u+w "$COPY" || refuse "cannot make the earlier partial copy $COPY writable"; fi
mkdir -p -m 700 "$COPY/hypernet" || refuse "cannot create $COPY"
for name in $names; do
  cp "$STAGING/$FOLDER/$name" "$COPY/$name" || refuse "copying $name into $COPY failed; $TARGET was not created (a rerun copies again)"
done
problems=$(differences "$COPY")
[ -z "$problems" ] || { echo "$problems" | sed 's/^/   /' >&2; refuse "the copies in $COPY differ from the pinned files; $TARGET was not created"; }
cmp -s "$COPY/manifest.json" "$H/scratch-start-manifest.json" || refuse "$COPY/manifest.json is not byte-equal to scratch-start-manifest.json; $TARGET was not created"
[ ! -e "$TARGET" ] || refuse "$TARGET appeared while copying; the checked copy stays in $COPY"
mv -n -- "$COPY" "$TARGET" || refuse "renaming $COPY to $TARGET failed"
[ ! -e "$COPY" ] && [ -f "$TARGET/manifest.json" ] || refuse "$COPY was not renamed to $TARGET as expected"
chmod -R a-w "$TARGET" || refuse "$TARGET is in place and checked but could not be made read-only"
echo "RESULT: the start is in $TARGET: five files, each with its pinned size and SHA-256, read-only ($(date -u +%FT%TZ)); the download stays in $STAGING"
