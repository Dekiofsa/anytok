#!/bin/bash
# Stage the Uniform continuation (updates 20,001 to 40,000) on Tillicum, one step per call, on a login node.
#
#   bash stage_uniform_40k.sh code CLONE    copy the 17 files the wrapper pins (the trainer, its helpers, the Rust
#                                           sampler and the five memory-fix files) from CLONE, a checkout with the
#                                           repository's layout, into code/, refusing every file whose SHA-256 differs
#                                           from CODE_SHA256 in this kit's resume_uniform_40k.py; and this kit's own
#                                           files (the folder this script is in) into kit/; both read-only.
#                                           Receipt setup/stage-code.json
#   bash stage_uniform_40k.sh inputs [MANIFEST]
#                                           hash every file of the input bundle against BUNDLE_MANIFEST.json (default
#                                           $P/anytok-data/BUNDLE_MANIFEST.json; the clone's docs/raw-bpb-handoff copy
#                                           is the same file), whose own SHA-256 is pinned. Reads only.
#                                           Receipt setup/stage-inputs.json
#   bash stage_uniform_40k.sh run           build run/: run_config.json and heldout_tokenizers.json copied from the
#                                           bundle's uniform_run_config.json and uniform_heldout_tokenizers.json;
#                                           state.pt and initial_eval.json downloaded with the train environment's hf
#                                           command from the public repository at the pinned revision, without a token;
#                                           lm.pt, optimizer.pt, hypernet/ and manifest.json hard-linked from the
#                                           online run's earlier download, after hashing them against the pinned
#                                           manifest.json. Receipt setup/stage-run.json
#   bash stage_uniform_40k.sh smoke         make smoke-run-N (N one more than the highest folder or receipt), the copy the smoke
#                                           trains in, after the same checks of run/: hard links of step-020000's six
#                                           files and copies of the three run files, so no job of the smoke can write
#                                           into run/. Receipt setup/stage-smoke-run-N.json
#
# Every step builds in a hidden .*-building-* folder and renames it into place only after every check passed. It
# refuses to overwrite anything, receipts included (a step whose receipt exists refuses before any work), and deletes
# nothing: a failed step leaves its building folder for a person to look at, and the download keeps download/ so that
# a rerun reuses it. No token is read, sent or printed.
#
# Where (cluster paths, built from $USER):
#   $P/anytok-uniform-40k/{code,kit,setup}          P=/gpfs/projects/stf/$USER: staged code and kit, receipts, job records
#   $S/anytok-uniform-40k/{run,smoke-run-N,download,logs,.hf-home}   S=/gpfs/scrubbed/$USER: the large files
#   $P/anytok-data/{input,BUNDLE_MANIFEST.json,env/train}           the input bundle and the train environment
#   $S/anytok-online-20k/uniform-init/checkpoints/step-020000       the earlier download of the step-20,000 weights
#
# Exit codes: 0 done; 1 refused or a check failed (nothing was put in place); 3 wrong usage.
set -uo pipefail

STEP=${1:-}
USAGE="usage: $0 code CLONE | inputs [BUNDLE_MANIFEST] | run | smoke"
case "$STEP" in
  code) [ "$#" -eq 2 ] && [ -d "$2" ] || { echo "$USAGE"; exit 3; };;
  inputs) [ "$#" -le 2 ] || { echo "$USAGE"; exit 3; };;
  run|smoke) [ "$#" -eq 1 ] || { echo "$USAGE"; exit 3; };;
  *) echo "$USAGE"; exit 3;;
esac

P=/gpfs/projects/stf/$USER
S=/gpfs/scrubbed/$USER
W=$S/anytok-uniform-40k
HOME_RUN=$P/anytok-uniform-40k
ROOT=$P/anytok-data
ENV=$ROOT/env/train
PY=$ENV/bin/python
REUSE=$S/anytok-online-20k/uniform-init/checkpoints/step-020000
HERE=$(cd "$(dirname "$0")" && pwd -P)       # this kit: its resume_uniform_40k.py holds the code pins

# The pins. submit_uniform_40k.sh holds the same values; test_submit_mock.py checks that they are equal and that they
# are the files in this repository (the archived public manifest, the bundle manifest and its two uniform_* entries).
REPO_ID=qingy2024/anytok-pool-smollm2-20k
REVISION=3392c838ab4668e41d56bf686ba392daaabe583e
MANIFEST_SHA256=cb56dc7926d5322c027a263c5b4740d0fe5ff1dbd6cb8458fe67f279c51a79ab
STATE_SHA256=e607923736c5161554e0c82783ba1b9c6834813fdbb459898f40487e9e956c5a
STATE_BYTES=5988373
BUNDLE_SHA256=9bd77180d9bae0701b389fa3b1b257fd6e883c463a985764221a91ca46227ee5
# sha256, bytes, name in the run folder, where it comes from. run_config.json is the run's configuration as of update
# 20,000 (it differs from the Hub's update-4,088 snapshot only in the Modal volume inside warmup_checkpoint);
# initial_eval.json is written once, at update 0, so the Hub's snapshot holds the run's own.
RUN_FILES='
794c45ad0a11a76363ee10b947a6c3fdc615a2b0c9a1ea725f3843f7f497a210 1712 run_config.json bundle:uniform_run_config.json
f2731fdda25480376cae15e6e8902d8dd3f3884d9c2463d2c1d394714325b6dd 2647207 heldout_tokenizers.json bundle:uniform_heldout_tokenizers.json
3a817a3b11d64203c236b9fb8af9c5d6a0c1a592c160f4e5e5afd4f3d74d1c69 317 initial_eval.json hub:run/initial_eval.json
'
KIT_FILES='resume_uniform_40k.py uniform_40k.sbatch submit_uniform_40k.sh stage_uniform_40k.sh README.md'

read -r -d '' STAGE_PY <<'PYEOF'
import ast, hashlib, json, os, re, shutil, subprocess, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

E = os.environ
STEP = sys.argv[1]
HOME_RUN, W, ROOT, HERE = Path(E['U40K_HOME']), Path(E['U40K_W']), Path(E['U40K_ROOT']), Path(E['U40K_HERE'])
CODE, KIT, SETUP = HOME_RUN / 'code', HOME_RUN / 'kit', HOME_RUN / 'setup'
RUN, DOWNLOAD, INPUT = W / 'run', W / 'download', ROOT / 'input'
START = 'step-020000'
FULL_FILES = ('hypernet/config.json', 'hypernet/model.safetensors', 'lm.pt', 'optimizer.pt', 'state.pt')
LINKED = ('hypernet/config.json', 'hypernet/model.safetensors', 'lm.pt', 'optimizer.pt', 'manifest.json')
RUN_FILES = [line.split() for line in E['U40K_RUN_FILES'].strip().splitlines()]       # sha256, bytes, name, origin
SMOKE_NAME = re.compile(r'smoke-run-([1-9][0-9]*)')
SMOKE_RECEIPT = re.compile(r'stage-smoke-run-([1-9][0-9]*)\.json')
USER = E.get('USER', '')


def now():
    return datetime.now(timezone.utc).isoformat()


def redact(text):
    """Receipts and messages name places without the account name."""
    return str(text).replace('/%s/' % USER, '/<netid>/').replace('/%s' % USER, '/<netid>') if USER else str(text)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def receipt_free(name):
    """Refuse before any work when the receipt this step writes exists: a receipt is written once, never replaced."""
    if (SETUP / name).exists() or (SETUP / name).is_symlink():
        refuse('setup/%s exists already; refusing to overwrite it (move it aside by hand, with the user\'s yes, to '
               'run this step again)' % name)


def new_json(path, value):
    """Write a receipt that does not exist yet; open(..., 'x') fails rather than replace one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, 'x') as stream:
            stream.write(json.dumps(value, indent=2, sort_keys=True) + '\n')
    except FileExistsError:
        refuse('%s appeared while this step ran; it was left as it is, and this step\'s result is in place without a '
               'receipt' % path)


def say(text):
    print(redact(text), flush=True)


def refuse(text):
    say('REFUSE  ' + text)
    sys.exit(1)


def wrapper_pins():
    """CODE_SHA256 and MEMORY_FILES as resume_uniform_40k.py states them, read without importing it."""
    tree = ast.parse((HERE / 'resume_uniform_40k.py').read_text())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ('CODE_SHA256', 'MEMORY_FILES'):
                found[node.targets[0].id] = ast.literal_eval(node.value)
    if set(found) != {'CODE_SHA256', 'MEMORY_FILES'} or len(found['CODE_SHA256']) != 17:
        refuse('cannot read the 17 code pins and the memory files from %s' % (HERE / 'resume_uniform_40k.py'))
    return found['CODE_SHA256'], found['MEMORY_FILES']


def origin_of(name, memory_files):
    """Where a staged file lives in the repository: the memory files in scripts/, the rest in runtime/anytok_pool_20k/."""
    return name if name in ['scripts/' + item for item in memory_files] else 'runtime/anytok_pool_20k/' + name


def read_only(folder):
    """Files 0444 (0555 if executable, as the Rust library is) and folders 0555, deepest first: nothing in the folder
    can be changed, added or removed by mistake, and no __pycache__ can appear beside the pinned files."""
    for path in sorted(folder.rglob('*'), key=lambda item: len(item.parts), reverse=True):
        path.chmod(0o555 if path.is_dir() or path.stat().st_mode & 0o111 else 0o444)
    folder.chmod(0o555)


def regular(path):
    return path.is_file() and not path.is_symlink()


def load_manifest(path):
    """The pinned step-20,000 manifest, or a refusal."""
    if not regular(path) or sha256(path) != E['U40K_MANIFEST_SHA256']:
        refuse('%s is missing or is not the pinned step-20,000 manifest.json' % path)
    manifest = json.loads(path.read_text())
    if manifest['files']['state.pt'] != dict(bytes=int(E['U40K_STATE_BYTES']), sha256=E['U40K_STATE_SHA256']):
        refuse('the manifest does not list the pinned state.pt')
    return manifest


def run_problem(run, hash_large=True):
    """None when run is still exactly what the run step built (the trainer's empty .run.lock allowed), else why not.
    Hashes every file, or (hash_large False, right after the large files were hashed) all but the four large ones."""
    names = {path.name for path in run.iterdir()}
    lock = run / '.run.lock'
    if '.run.lock' in names and regular(lock) and lock.stat().st_size == 0:
        names.discard('.run.lock')
    want = {START} | {name for _, _, name, _ in RUN_FILES}
    if names != want:
        return 'it holds %s, not exactly %s' % (sorted(names), sorted(want))
    start = run / START
    if not regular(start / 'manifest.json') or sha256(start / 'manifest.json') != E['U40K_MANIFEST_SHA256']:
        return 'its step-020000/manifest.json is not the pinned one'
    manifest = json.loads((start / 'manifest.json').read_text())
    present = sorted(p.relative_to(start).as_posix() for p in start.rglob('*') if not p.is_dir())
    if present != sorted(list(FULL_FILES) + ['manifest.json']):
        return 'its step-020000 holds %s' % present
    for name in FULL_FILES:
        if not regular(start / name) or (start / name).stat().st_size != manifest['files'][name]['bytes'] \
                or ((hash_large or name in ('state.pt', 'hypernet/config.json'))
                    and sha256(start / name) != manifest['files'][name]['sha256']):
            return 'step-020000/%s differs from the manifest' % name
    for digest, size, name, _ in RUN_FILES:
        if not regular(run / name) or (run / name).stat().st_size != int(size) or sha256(run / name) != digest:
            return '%s is not the pinned file' % name
    return None


def stage_code(clone):
    pins, memory_files = wrapper_pins()
    receipt_free('stage-code.json')
    if any(path.exists() or path.is_symlink() for path in (CODE, KIT)):
        refuse('%s or %s exists already; refusing to overwrite it' % (CODE, KIT))
    HOME_RUN.mkdir(parents=True, exist_ok=True)
    code = Path(tempfile.mkdtemp(prefix='.code-building-', dir=HOME_RUN))
    kit = Path(tempfile.mkdtemp(prefix='.kit-building-', dir=HOME_RUN))
    wrong, staged, kit_files = [], {}, {}
    for name, digest in sorted(pins.items()):
        source = clone / origin_of(name, memory_files)
        if not regular(source):
            wrong.append('%s: missing or not a regular file' % source.relative_to(clone))
            continue
        (code / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, code / name)
        staged[name] = sha256(code / name)
        if staged[name] != digest:
            wrong.append('%s: SHA-256 %s, pinned %s' % (source.relative_to(clone), staged[name][:12], digest[:12]))
    for name in E['U40K_KIT_FILES'].split():
        if not regular(HERE / name):
            wrong.append('kit %s: missing or not a regular file' % name)
            continue
        shutil.copy2(HERE / name, kit / name)
        kit_files[name] = sha256(kit / name)
    if wrong:
        for text in wrong:
            say('  wrong   ' + text)
        refuse('%d file(s) differ; nothing was put in place (left for inspection: %s, %s)' % (len(wrong), code.name, kit.name))
    read_only(code)
    read_only(kit)
    os.rename(code, CODE)
    os.rename(kit, KIT)
    head = None
    try:
        head = subprocess.run(['git', '-C', str(clone), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    new_json(SETUP / 'stage-code.json', dict(at_utc=now(), clone=redact(clone), clone_head=head, code=staged,
                                                kit=kit_files, kit_source=redact(HERE)))
    say('OK: the %d code files equal the wrapper\'s pins -> %s; kit (%d files, the wrapper %s) -> %s; receipt '
        'setup/stage-code.json' % (len(staged), CODE, len(kit_files), kit_files['resume_uniform_40k.py'][:12], KIT))


def stage_inputs(manifest_path):
    receipt_free('stage-inputs.json')
    if not regular(manifest_path) or sha256(manifest_path) != E['U40K_BUNDLE_SHA256']:
        refuse('%s is missing or is not the pinned bundle manifest' % manifest_path)
    manifest = json.loads(manifest_path.read_text())
    expected = manifest['files']
    if (manifest.get('tokenizers'), manifest.get('corpus_buckets'), len(expected)) != (1000, 23, 1062):
        refuse('the bundle manifest is not the complete bundle (1,000 tokenizers, 23 buckets, 1,062 files)')
    actual = set()
    for path in INPUT.rglob('*'):
        if path.is_symlink():
            refuse('symbolic link in the input tree: %s' % path)
        if path.is_file():
            actual.add(path.relative_to(ROOT).as_posix())
    missing = sorted(set(expected) - actual)
    if missing:
        refuse('%d bundle file(s) are missing, for example %s' % (len(missing), missing[:5]))
    # A stray file inside a folder the trainer lists (eval/*.jsonl.gz, the pool, the corpus) would change what it
    # reads; one at the top of input/ would not, and an earlier run of the port may have left one there.
    extra = sorted(actual - set(expected))
    nested = [name for name in extra if name.count('/') > 1]
    if nested:
        refuse('files that are not in the bundle sit inside its folders: %s' % nested[:5])
    say('hashing %d files (%.1f GB)' % (len(expected), manifest['total_bytes'] / 1e9))
    wrong = [name for name, item in sorted(expected.items())
             if (ROOT / name).stat().st_size != item['bytes'] or sha256(ROOT / name) != item['sha256']]
    if wrong:
        refuse('size or SHA-256 differs from the bundle manifest: %s' % wrong[:5])
    new_json(SETUP / 'stage-inputs.json', dict(
        at_utc=now(), bundle_manifest=redact(manifest_path), bundle_manifest_sha256=E['U40K_BUNDLE_SHA256'],
        verified_files=len(expected), tokenizers=manifest['tokenizers'], corpus_buckets=manifest['corpus_buckets'],
        total_bytes=manifest['total_bytes'], extra_top_level_files=extra, input=redact(INPUT)))
    say('OK: all %d input files equal the bundle manifest%s; receipt setup/stage-inputs.json'
        % (len(expected), ' (also at the top of input/, not read by the trainer: %s)' % extra if extra else ''))


def fetch(names):
    """The train environment's hf command, anonymous, at the pinned revision. Its output is shown with anything that
    looks like a token masked."""
    command = [E['U40K_HF'], 'download', E['U40K_REPO_ID'], *names, '--revision', E['U40K_REVISION'],
               '--local-dir', str(DOWNLOAD)]
    say('hf download %s@%s %s -> %s' % (E['U40K_REPO_ID'], E['U40K_REVISION'][:8], ' '.join(names), DOWNLOAD))
    done = subprocess.run(command, capture_output=True, text=True, timeout=3600)
    for line in (done.stdout + done.stderr).splitlines()[-10:]:
        say('  hf: ' + re.sub(r'hf_[A-Za-z0-9]{8,}', 'hf_<masked>', line))
    if done.returncode != 0:
        refuse('hf download failed (exit %d); download/ keeps what arrived' % done.returncode)
    return {name: DOWNLOAD / name for name in names}


def stage_run():
    if RUN.exists() or RUN.is_symlink():
        refuse('%s exists already; refusing to overwrite it' % RUN)
    receipt_free('stage-run.json')
    # 1. every source is checked before anything is assembled
    sources = {}
    for digest, size, name, origin in RUN_FILES:
        kind, where = origin.split(':', 1)
        if kind == 'bundle':
            path = INPUT / where
            if not regular(path) or path.stat().st_size != int(size) or sha256(path) != digest:
                refuse('the bundle\'s %s is missing or is not the pinned file' % where)
            sources[name] = (path, 'copied from the bundle\'s ' + where)
    reuse = Path(E['U40K_REUSE'])
    manifest = load_manifest(reuse / 'manifest.json')
    for name in LINKED[:-1]:
        want = manifest['files'][name]
        path = reuse / name
        if not regular(path) or path.stat().st_size != want['bytes']:
            refuse('the earlier copy\'s %s is missing or has the wrong size' % name)
        say('hashing the earlier copy\'s %s (%.2f GB)' % (name, want['bytes'] / 1e9))
        if sha256(path) != want['sha256']:
            refuse('the earlier copy\'s %s differs from the pinned manifest' % name)
    for folder in (W, W / 'logs', SETUP, DOWNLOAD):
        folder.mkdir(parents=True, exist_ok=True)
    hub = {name: where for _, _, name, origin in RUN_FILES for kind, where in [origin.split(':', 1)] if kind == 'hub'}
    fetched = fetch(['checkpoints/%s/state.pt' % START] + sorted(hub.values()))
    state = fetched['checkpoints/%s/state.pt' % START]
    if not regular(state) or state.stat().st_size != int(E['U40K_STATE_BYTES']) or sha256(state) != E['U40K_STATE_SHA256']:
        refuse('the downloaded state.pt is not the pinned file (%s)' % state)
    for digest, size, name, origin in RUN_FILES:
        if name in hub:
            path = fetched[hub[name]]
            if not regular(path) or path.stat().st_size != int(size) or sha256(path) != digest:
                refuse('the downloaded %s is not the pinned file' % hub[name])
            sources[name] = (path, 'downloaded from %s@%s' % (hub[name], E['U40K_REVISION'][:8]))

    # 2. assemble in a hidden folder next to run/ and rename it into place in one step
    building = Path(tempfile.mkdtemp(prefix='.run-building-', dir=W))
    start = building / START
    (start / 'hypernet').mkdir(parents=True)
    for name in LINKED:
        try:
            os.link(reuse / name, start / name)
        except OSError as exc:
            refuse('cannot hard-link %s (%s); nothing was put in place (left: %s)' % (reuse / name, exc, building.name))
    shutil.copyfile(state, start / 'state.pt')
    (start / 'state.pt').chmod(0o444)
    for name, (path, _) in sources.items():
        shutil.copyfile(path, building / name)
        (building / name).chmod(0o644)
    # The linked files are the earlier copy's too, so their mode stays; their folders become read-only, so nothing
    # can replace or remove a file of the starting checkpoint. The trainer reads step-020000 and never writes there.
    (start / 'hypernet').chmod(0o555)
    start.chmod(0o555)
    building.chmod(0o755)
    problem = run_problem(building, hash_large=False)
    if problem:
        refuse('the assembled folder fails its own check: %s (left: %s)' % (problem, building.name))
    os.rename(building, RUN)
    files = {START + '/' + name: dict(manifest['files'][name], how='hard link of the earlier copy')
             for name in LINKED[:-1]}
    files[START + '/manifest.json'] = dict(sha256=E['U40K_MANIFEST_SHA256'], how='hard link of the earlier copy')
    files[START + '/state.pt'] = dict(manifest['files']['state.pt'],
                                      how='downloaded from checkpoints/%s/state.pt@%s' % (START, E['U40K_REVISION'][:8]))
    for digest, size, name, _ in RUN_FILES:
        files[name] = dict(bytes=int(size), sha256=digest, how=sources[name][1])
    new_json(SETUP / 'stage-run.json', dict(
        at_utc=now(), repo_id=E['U40K_REPO_ID'], revision=E['U40K_REVISION'], run=redact(RUN),
        earlier_copy=redact(reuse), files=files,
        not_staged='the Hub\'s run/events.jsonl (updates 1 to 4,088 only); the trainer starts a new events.jsonl'))
    say('OK: %s holds step-020000 (five files hard-linked and state.pt downloaded, each equal to the pinned manifest) and '
        'the three run files; receipt setup/stage-run.json' % RUN)


def stage_smoke():
    if not RUN.is_dir():
        refuse('%s is missing: run the run step first' % RUN)
    # A number is never used twice, also after a copy was removed: submissions.jsonl counts a smoke copy's jobs by
    # its name, so a new copy under an old name would inherit the old copy's jobs.
    numbers = [int(match.group(1)) for path in W.iterdir() for match in [SMOKE_NAME.fullmatch(path.name)] if match]
    numbers += [int(match.group(1)) for path in (SETUP.iterdir() if SETUP.is_dir() else [])
                for match in [SMOKE_RECEIPT.fullmatch(path.name)] if match]
    smoke = W / ('smoke-run-%d' % (max(numbers, default=0) + 1))
    if smoke.exists() or smoke.is_symlink():
        refuse('%s exists already; refusing to overwrite it' % smoke)
    receipt_free('stage-%s.json' % smoke.name)
    say('checking run/ (hashing step-020000, about 23.5 GB)')
    problem = run_problem(RUN)
    if problem:
        refuse('run/ is no longer the fresh step-20,000 state: %s' % problem)
    building = Path(tempfile.mkdtemp(prefix='.smoke-building-', dir=W))
    (building / START / 'hypernet').mkdir(parents=True)
    for name in list(FULL_FILES) + ['manifest.json']:
        os.link(RUN / START / name, building / START / name)
    for _, _, name, _ in RUN_FILES:
        shutil.copyfile(RUN / name, building / name)       # copies: the trainer rewrites run_config.json in the copy
        (building / name).chmod(0o644)
    (building / START / 'hypernet').chmod(0o555)
    (building / START).chmod(0o555)
    building.chmod(0o755)
    os.rename(building, smoke)
    new_json(SETUP / ('stage-%s.json' % smoke.name), dict(
        at_utc=now(), folder=redact(smoke), hard_linked_from_run=[START + '/' + name for name in list(FULL_FILES) + ['manifest.json']],
        copied_from_run=[name for _, _, name, _ in RUN_FILES]))
    say('OK: %s: step-020000 hard-linked from run/ (no extra space), the three run files copied; receipt setup/stage-%s.json'
        % (smoke, smoke.name))


if STEP == 'code':
    stage_code(Path(sys.argv[2]).resolve())
elif STEP == 'inputs':
    stage_inputs(Path(sys.argv[2]))
elif STEP == 'run':
    stage_run()
else:
    stage_smoke()
PYEOF

[ -x "$PY" ] || { echo "REFUSE  missing interpreter $PY (the train environment)"; exit 1; }
if [ "$STEP" = "run" ] && [ ! -x "$ENV/bin/hf" ]; then echo "REFUSE  missing $ENV/bin/hf (the train environment's Hub command)"; exit 1; fi
export U40K_HOME=$HOME_RUN U40K_W=$W U40K_ROOT=$ROOT U40K_HERE=$HERE U40K_REUSE=$REUSE U40K_HF=$ENV/bin/hf
export U40K_REPO_ID=$REPO_ID U40K_REVISION=$REVISION U40K_MANIFEST_SHA256=$MANIFEST_SHA256 U40K_STATE_SHA256=$STATE_SHA256
export U40K_STATE_BYTES=$STATE_BYTES U40K_BUNDLE_SHA256=$BUNDLE_SHA256 U40K_RUN_FILES=$RUN_FILES U40K_KIT_FILES=$KIT_FILES
# The repository is public: no token is read or sent. HF_HOME on scrubbed storage moves the Hub's cache off the 10 GB
# home and points the hf command away from the token file in its default place; the implicit token is off as well.
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH HF_HUB_OFFLINE PYTHONPATH
export HF_HOME=$W/.hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
umask 022

echo "== stage_uniform_40k.sh $STEP | $(hostname) | $(date '+%Y-%m-%d %H:%M:%S %Z')"
case "$STEP" in
  code) "$PY" -I -c "$STAGE_PY" code "$2";;
  inputs) nice -n 10 "$PY" -I -c "$STAGE_PY" inputs "${2:-$ROOT/BUNDLE_MANIFEST.json}";;
  *) nice -n 10 "$PY" -I -c "$STAGE_PY" "$STEP";;
esac
status=$?
[ "$status" = "0" ] || [ "$status" = "1" ] || echo "REFUSE  the step stopped with exit $status (a traceback above says why); nothing was put in place"
[ "$status" = "0" ] && exit 0
exit 1
