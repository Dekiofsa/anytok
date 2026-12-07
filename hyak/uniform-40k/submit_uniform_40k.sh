#!/bin/bash
# Submit one job of the Uniform continuation (updates 20,001 to 40,000 on one Tillicum H200) after every gate passed.
# One submission per call, and one call per lock. Every submission needs the user's own explicit yes first.
#
#   bash submit_uniform_40k.sh check|submit eval
#   bash submit_uniform_40k.sh check|submit smoke [MAX_UPDATES] [EARLY_STOP_SECONDS|none]
#   bash submit_uniform_40k.sh check|submit run [HH:MM:SS]
#        check runs every gate and sbatch --test-only and submits nothing; submit runs the same gates and submits once,
#        only if every gate passed
#   bash submit_uniform_40k.sh release JOB
#        after job JOB, the last one this script submitted, ended COMPLETED 0:0 (and, for smoke and run, its trainer
#        logged paused_at): move the used lock aside, so that one more submit can run
#   bash submit_uniform_40k.sh release JOB failed "NOTE"
#        only after the user has seen why job JOB did not end cleanly and said yes to going on: the same checks except
#        that JOB must have ended in any other way (for eval: not with a comparison that failed); moves the lock to
#        locks-used/job-JOB-failed and records JOB and NOTE (what the user said yes to, and when) in failed-jobs.jsonl.
#        Then an eval job may run again; a run job resumes from the newest intact full restart (the folder state
#        "recover" below); a smoke copy is finished and a new one must be staged
#
# The kinds, in the order of the runbook (README.md):
#   eval   the evaluation-only check (--mode eval20000) of the step-20,000 weights in run/, debug queue, 01:00:00. run/
#          must still be the fresh step-20,000 state (the check writes nothing into it) and no run job may exist.
#   smoke  a training segment in the newest smoke copy smoke-run-N (stage_uniform_40k.sh smoke), debug queue, 01:00:00,
#          --max-updates-this-run MAX_UPDATES. The first job on a copy needs a passed eval job and defaults to 300
#          updates with a timed stop 1,200 s after the wrapper starts, so that it stops on the wrapper's timer; a later
#          job resumes where the previous one paused, defaults to 400 updates and the stop before the limit, and must
#          be able to reach update 20,116 (the first draw of 128,000 entries) if the copy has not trained it yet.
#   run    the long run in run/, normal queue, limit 24:00:00 unless given (02:00:00 to 24:00:00), --stop-at-update
#          40000. The first run job needs a passed eval job and a finished smoke on the newest copy: at least two jobs,
#          each paused cleanly, one stopped by the timer, update 20,116 trained and a draw of 128,000 entries done.
#          After a run job released as failed, the next one resumes from the newest full restart that its manifest
#          proves whole (submissions.jsonl records it as after_failure, and its restart as a recovery point).
# Each job's --stop-after-seconds is its limit minus MARGIN (25 minutes) unless a smoke asks for an earlier stop. The
# margin covers the last update (about 10 s), its evaluation, one full save of 23.47 GB and the wrapper's SHA-256 of
# it for the manifest, plus the re-hash of the 8.63 GB of weights when an older save is compacted: a few minutes even
# on a slow GPFS. Slurm's TERM 10 minutes before the limit (the job file) is the second chance. A later run job never
# goes in the queue before the previous one has stopped cleanly and been released.
#
# Gates (each prints "ok" or "REFUSE"; any refusal stops a submission):
#   the lock: submit takes $SETUP/.submit.lock before any gate; check refuses while it exists
#   no job of this run (name anytok-u40k-*) is queued or running; squeue answers
#   the previous job of this kind (for smoke: on the same copy), if any, ended COMPLETED 0:0, its log holds the
#     trainer's paused_at line and no traceback, and Slurm's records name the last recorded job of the kind newest;
#     or (eval and run only) it was released as failed
#   code/ holds exactly the 17 files with the SHA-256 the staged wrapper pins; kit/ equals stage-code.json; the
#     train environment has the Python and package versions the wrapper pins, and hyak-libpython/ its libpython
#   the input bundle was verified (stage-inputs.json); recipe.json and corpus/manifest.json hash to the saved
#     configuration's values
#   the order of the runbook (eval passed before smoke and run; the smoke done before the first run job)
#   the folder: either the fresh step-20,000 state (exactly step-020000/ and the three run files, every file hashed
#     against its pin or the pinned manifest), or cleanly stopped: the trainer's last row is paused_at L (20,000 <
#     L < 40,000), its train rows are 20,001..L once each, the newest folder with state.pt is step-L and every file
#     equals its manifest (size and SHA-256), no step folder after L, every other save intact by its manifest
#     (sizes), step-020000 untouched, no unfinished save (.writing-*) or pending configuration (.run-config-*), and
#     run_config.modal.json still the staged run_config.json. Train rows that a resume from a recovery point trained
#     again replace the earlier rows of those updates. After a failed run job (recover): the newest folder with
#     state.pt that is not weights-only is the restart, and every file equals its manifest; what the wrapper's
#     pre-flight repairs without a person (.writing-* folders, newer step folders, an interrupted prune or compaction)
#     is listed, and anything else refuses as above
#   scrubbed storage: room for every save still to come (a full restart 23.47 GB, weights only 8.63 GB) plus three full
#     restarts in flight, on the fileset and on my own quota, with no grace period running
#   sbatch --test-only accepts the line, and its estimated start plus the time limit does not cross a maintenance
#     reservation (scontrol -o show res); if it would, the gate says which shorter limit would fit, or when to wait for
# It prints the cost of the time limit at 0.90 USD per GPU-hour.
#
# What it writes, all in $SETUP: submit-calls.jsonl (one row per check, submit or release call), submissions.jsonl
# (one row per submission), failed-jobs.jsonl (one row per release as failed), .submit.lock/attempt (taken by submit;
# it STAYS once sbatch was called, until release moves it to locks-used/job-JOB or job-JOB-failed),
# submit-<kind>-<n>-<utc>.err (what sbatch printed). It never cancels a job and never changes the run folders, the
# code or the environment.
#
# Exit codes: 0 every gate passed (submit: the job was submitted and recorded; release: the lock was moved); 1 a gate
# refused or the lock exists, nothing submitted or moved; 2 sbatch failed or returned no clean job id (look at squeue:
# a job may exist); 3 wrong usage; 4 the job was submitted (release as failed: the lock was moved) but its row could
# not be written to submissions.jsonl (failed-jobs.jsonl).
set -uo pipefail

MODE=${1:-}
KIND=${2:-}
NOTE=""
USAGE="usage: $0 check|submit eval
       $0 check|submit smoke [MAX_UPDATES] [EARLY_STOP_SECONDS|none]
       $0 check|submit run [HH:MM:SS]
       $0 release JOB [failed \"NOTE\"]"
# The note goes into a JSON row as it is, so it may hold no quote, backslash or other character that JSON escapes.
NOTE_RE="^[A-Za-z0-9 .,:;()/'_+-]+\$"
case "$MODE" in
  check|submit)
    case "$KIND" in
      eval) [ "$#" -eq 2 ] || { echo "$USAGE"; exit 3; };;
      smoke) [ "$#" -le 4 ] || { echo "$USAGE"; exit 3; };;
      run) [ "$#" -le 3 ] || { echo "$USAGE"; exit 3; };;
      *) echo "$USAGE"; exit 3;;
    esac;;
  release)
    if [ "$#" -eq 4 ] && [ "$3" = "failed" ] && [[ "$4" =~ $NOTE_RE ]] && [ "${#4}" -ge 8 ] && [ "${#4}" -le 300 ]; then NOTE=$4
    elif [ "$#" -ne 2 ]; then echo "$USAGE"; echo "NOTE: 8 to 300 letters, digits, spaces and .,:;()/'_+- (what the user said yes to, and when)"; exit 3; fi
    [[ "$KIND" =~ ^[0-9]+$ ]] || { echo "$USAGE"; exit 3; };;
  *) echo "$USAGE"; exit 3;;
esac

P=/gpfs/projects/stf/$USER
S=/gpfs/scrubbed/$USER
W=$S/anytok-uniform-40k
HOME_RUN=$P/anytok-uniform-40k
CODE=$HOME_RUN/code
KIT=$HOME_RUN/kit
SETUP=$HOME_RUN/setup
IN=$P/anytok-data/input
ENV=$P/anytok-data/env/train
PY=$ENV/bin/python
RUN=$W/run
LOGS=$W/logs
LOCK=$SETUP/.submit.lock
SUBMISSIONS=$SETUP/submissions.jsonl
FAILED_JOBS=$SETUP/failed-jobs.jsonl
CALLS=$SETUP/submit-calls.jsonl
NAME_PREFIX=anytok-u40k
SINCE=2026-12-05T00:00:00         # before this run's first job; sacct reads it as local time
MARGIN=1500                       # seconds between the wrapper's own stop and the time limit (as in uniform_40k.sbatch)
PRICE=0.90                        # USD per GPU-hour on Tillicum

# The pins. stage_uniform_40k.sh holds the same values; test_submit_mock.py checks that they are equal. The 17 code
# pins are read from the staged wrapper itself.
MANIFEST_SHA256=cb56dc7926d5322c027a263c5b4740d0fe5ff1dbd6cb8458fe67f279c51a79ab
STATE_SHA256=e607923736c5161554e0c82783ba1b9c6834813fdbb459898f40487e9e956c5a
STATE_BYTES=5988373
BUNDLE_SHA256=9bd77180d9bae0701b389fa3b1b257fd6e883c463a985764221a91ca46227ee5
RUN_FILES='
794c45ad0a11a76363ee10b947a6c3fdc615a2b0c9a1ea725f3843f7f497a210 1712 run_config.json bundle:uniform_run_config.json
f2731fdda25480376cae15e6e8902d8dd3f3884d9c2463d2c1d394714325b6dd 2647207 heldout_tokenizers.json bundle:uniform_heldout_tokenizers.json
3a817a3b11d64203c236b9fb8af9c5d6a0c1a592c160f4e5e5afd4f3d74d1c69 317 initial_eval.json hub:run/initial_eval.json
'

# Read-only checks of files and times. Each call prints "  ok ...", "  REFUSE ..." and "  info ..." lines, then a
# "##FACTS key=value ..." line for this script and a last "##REFUSED n" line. It writes nothing.
read -r -d '' GATES_PY <<'PYEOF'
import ast, hashlib, json, os, re, sys
from datetime import datetime, timedelta
from pathlib import Path

E = os.environ
START, END, GRID, RESUME_EVERY = 20000, 40000, 500, 2000
FIRST_128K, LARGEST_VOCAB = 20116, 128000    # the first update after 20,000 that draws 128,000 entries (seed 42)
FULL_GB, WEIGHTS_GB = 23.47, 8.63
FULL, WEIGHTS = 'full_restart_checkpoint', 'weights_only_checkpoint'
FULL_FILES = ('hypernet/config.json', 'hypernet/model.safetensors', 'lm.pt', 'optimizer.pt', 'state.pt')
WEIGHT_FILES = FULL_FILES[:3]
START_NAME = 'step-020000'
RUN_FILES = [line.split()[:3] for line in E['U40K_RUN_FILES'].strip().splitlines()]          # sha256, bytes, name
TRAINER_STAGES = ('train', 'eval', 'checkpoint', 'paused_at', 'complete')                  # the trainer's own rows
STEP_NAME = re.compile(r'step-(\d{6})')
refused = 0


def ok(text):
    print('  ok      ' + text)


def info(text):
    print('  info    ' + text)


def refuse(text):
    global refused
    refused += 1
    print('  REFUSE  ' + text)


def finish(**facts):
    print('##FACTS ' + ' '.join('%s=%s' % (key, value) for key, value in facts.items()))
    print('##REFUSED %d' % refused)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def wrapper_constant(kit, name):
    """A constant as the staged wrapper states it, read without importing it."""
    for node in ast.parse((kit / 'resume_uniform_40k.py').read_text()).body:
        if isinstance(node, ast.Assign) and [getattr(t, 'id', None) for t in node.targets] == [name]:
            return ast.literal_eval(node.value)
    raise ValueError('the staged wrapper holds no %s' % name)


def code_pins(kit):
    return wrapper_constant(kit, 'CODE_SHA256')


def read_events(run):
    """(rows, problem): the rows of events.jsonl, or why they cannot be read."""
    path = run / 'events.jsonl'
    if not path.is_file():
        return None, 'there is no events.jsonl'
    data = path.read_bytes()
    if not data.endswith(b'\n'):
        return None, 'events.jsonl does not end with a whole row'
    try:
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    except ValueError as exc:
        return None, 'events.jsonl holds a row that is not JSON (%s)' % exc
    if not all(isinstance(row, dict) for row in rows):
        return None, 'events.jsonl holds a row that is not a JSON object'
    return rows, None


def summary(rows):
    """(the trainer's last row, number of paused_at rows, the train rows in order)."""
    trainer = [row for row in rows if row.get('stage') in TRAINER_STAGES]
    return (trainer[-1] if trainer else {}, sum(1 for row in rows if row.get('stage') == 'paused_at'),
            [row for row in rows if row.get('stage') == 'train'])


def check_save(folder, kind, number, hash_files, trainer, allow=None):
    """None when folder is a save of this kind and update whose files are exactly its manifest's plus manifest.json
    (and any whose name the pattern allow matches), each with the manifest's size (and SHA-256 when hash_files);
    otherwise what is wrong."""
    try:
        manifest = json.loads((folder / 'manifest.json').read_text())
    except (OSError, ValueError) as exc:
        return '%s: no readable manifest.json (%s)' % (folder.name, type(exc).__name__)
    if manifest.get('kind') != kind or manifest.get('step') != number or manifest.get('trainer_sha256') != trainer:
        return '%s: its manifest says kind %r, step %r, trainer %r' % (
            folder.name, manifest.get('kind'), manifest.get('step'), str(manifest.get('trainer_sha256'))[:8])
    names = FULL_FILES if kind == FULL else WEIGHT_FILES
    files = manifest.get('files')
    if not isinstance(files, dict) or sorted(files) != sorted(names):
        return '%s: its manifest lists %s' % (folder.name, sorted(files) if isinstance(files, dict) else files)
    present = sorted(path.relative_to(folder).as_posix() for path in folder.rglob('*') if not path.is_dir()
                     and not (allow and re.fullmatch(allow, path.relative_to(folder).as_posix())))
    if present != sorted(list(names) + ['manifest.json']):
        return '%s holds %s, its manifest lists %s' % (folder.name, present, sorted(names))
    if any((folder / name).is_symlink() for name in names):
        return '%s holds a symbolic link' % folder.name
    wrong = [name for name in names if (folder / name).stat().st_size != files[name]['bytes']
             or (hash_files and sha256(folder / name) != files[name]['sha256'])]
    if wrong:
        return '%s: %s differs from the manifest: %s' % (folder.name, 'size or SHA-256' if hash_files else 'size', wrong)
    return None


def gate_code(code, kit, receipt):
    pins = code_pins(kit)
    if len(pins) != 17:
        refuse('the staged wrapper pins %d files, not 17' % len(pins))
    if not code.is_dir():
        refuse('there is no staged code folder %s' % code.name)
    else:
        present = {path.relative_to(code).as_posix(): path for path in code.rglob('*') if not path.is_dir()}
        if set(present) != set(pins) or any(path.is_symlink() for path in present.values()):
            refuse('code/ holds %s besides the pinned files and lacks %s (or holds a link)'
                   % (sorted(set(present) - set(pins)), sorted(set(pins) - set(present))))
        else:
            wrong = [name for name in sorted(pins) if sha256(present[name]) != pins[name]]
            if wrong:
                refuse('code/: SHA-256 differs from the wrapper\'s pin: %s' % wrong)
            else:
                ok('code/: exactly the %d files the wrapper pins (trainer %s, helpers, Rust sampler, five memory-fix '
                   'files)' % (len(pins), pins['scripts/train_joint_smollm_input.py'][:8]))
    try:
        recorded = json.loads(receipt.read_text())['kit']
    except (OSError, ValueError, KeyError, TypeError) as exc:
        refuse('no usable stage-code.json (%s)' % type(exc).__name__)
        return pins
    present = {path.name for path in kit.iterdir()} if kit.is_dir() else set()
    wrong = sorted(set(recorded) ^ present) + [name for name in sorted(set(recorded) & present)
                                               if sha256(kit / name) != recorded[name]]
    if wrong:
        refuse('kit/ differs from what stage-code.json recorded: %s' % wrong)
    else:
        ok('kit/: the %d staged files as recorded (wrapper %s)' % (len(recorded), recorded.get('resume_uniform_40k.py', '?')[:12]))
    return pins


def gate_software(kit, env):
    """The wrapper's verify_software() and the job file's library folder, asked on the login node: a job that differs
    exits 1 within minutes, and a failed job blocks the runbook until a person releases it."""
    from importlib import metadata
    pins, version = wrapper_constant(kit, 'SOFTWARE_PINS'), tuple(wrapper_constant(kit, 'PYTHON_VERSION'))
    found = {}
    for name in pins:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    wrong = ['%s %s (pinned %s)' % (name, found[name], pins[name]) for name in sorted(pins)
             if (found[name] or '').split('+')[0] != pins[name]]
    if tuple(sys.version_info[:2]) != version:
        wrong.insert(0, 'Python %d.%d (pinned %s)' % (sys.version_info[0], sys.version_info[1], '.'.join(map(str, version))))
    if wrong:
        refuse('the train environment differs from the versions the staged wrapper pins, so its job would exit 1: %s'
               % ', '.join(wrong))
    else:
        ok('the train environment: Python %d.%d, %s, as the staged wrapper pins'
           % (version + (', '.join('%s %s' % (name, found[name]) for name in sorted(pins)),)))
    link = env / 'hyak-libpython' / ('libpython%d.%d.so.1.0' % version)
    if not link.is_file():
        refuse('%s does not lead to a file; the job file puts only that folder on LD_LIBRARY_PATH for librust_utils.so'
               % link.relative_to(env.parent))
    else:
        ok('%s leads to a file (librust_utils.so needs it)' % link.relative_to(env.parent))


def gate_inputs(inputs, receipt):
    try:
        record = json.loads(receipt.read_text())
    except (OSError, ValueError) as exc:
        refuse('no usable stage-inputs.json (%s): run "stage_uniform_40k.sh inputs"' % type(exc).__name__)
        return
    if (record.get('bundle_manifest_sha256'), record.get('verified_files'), record.get('tokenizers'),
            record.get('corpus_buckets')) != (E['U40K_BUNDLE_SHA256'], 1062, 1000, 23):
        refuse('stage-inputs.json is not a verification of the pinned bundle (1,062 files, 1,000 tokenizers, 23 buckets)')
    else:
        ok('the input bundle was verified at %s (1,062 files)' % record.get('at_utc'))
    needed = ['recipe.json', 'corpus/manifest.json', 'eval', 'model/config.json', 'warmup/config.json', 'pool/full-results.json']
    missing = [name for name in needed if not (inputs / name).exists()]
    if missing:
        refuse('the inputs lack %s' % missing)
    else:
        ok('the inputs hold recipe.json, corpus/, eval/, model/, warmup/ and pool/')


def recovery_points(path):
    """The updates that run jobs submitted after a failure resumed from (submissions.jsonl, after_failure): the only
    places where events.jsonl may go back and train updates again."""
    points = set()
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue                                 # last_jobs refuses such a row
            if isinstance(row, dict) and row.get('kind') == 'run' and row.get('after_failure') \
                    and isinstance(row.get('resume_from_update'), int):
                points.add(row['resume_from_update'])
    return points


def standing_steps(train, points):
    """(steps, problem): the train rows' updates that stand, in order, after every stretch that a resume from a
    recovery point trained again replaced the earlier rows of; or why the rows cannot be read so. Without recovery
    points this is exactly 'updates 20,001.. once each'."""
    steps = []
    for row in train:
        step = row.get('step')
        if not isinstance(step, int):
            return None, 'a train row has no update number'
        if step == (steps[-1] if steps else START) + 1:
            steps.append(step)
        elif steps and START < step <= steps[-1] and step - 1 in points:
            del steps[step - START - 1:]
            steps.append(step)
        else:
            return None, 'update %d follows update %s%s' % (step, steps[-1] if steps else START, (
                ' and %d is not a recorded recovery point' % (step - 1)) if steps and step <= steps[-1] else '')
    return steps, None


def gate_folder(kind, run, expect, max_text, inputs, kit):
    trainer = code_pins(kit)['scripts/train_joint_smollm_input.py']
    restart, paused, trained, saved = -1, 0, -1, None
    points = recovery_points(Path(E['U40K_SUBMISSIONS'])) if run.name == 'run' else set()
    pending = set()                                     # folders the wrapper's pre-flight repairs (recover only)
    if not run.is_dir():
        refuse('there is no folder %s' % run.name)
        return finish(restart=-1, need=-1, paused=0, trained=-1)
    if expect == 'fresh':
        names = {path.name for path in run.iterdir()}
        lock = run / '.run.lock'
        if '.run.lock' in names and lock.is_file() and not lock.is_symlink() and lock.stat().st_size == 0:
            names.discard('.run.lock')                  # the trainer's lock file, empty: it writes nothing into it
        want = {START_NAME} | {name for _, _, name in RUN_FILES}
        if names != want:
            refuse('%s/ is not the fresh step-20,000 state: unexpected %s, missing %s (a job ran in it, or this is not '
                   'the first job of its kind)' % (run.name, sorted(names - want), sorted(want - names)))
        else:
            ok('%s/ holds exactly step-020000/ and the three run files' % run.name)
        start = run / START_NAME
        if not (start / 'manifest.json').is_file() or sha256(start / 'manifest.json') != E['U40K_MANIFEST_SHA256']:
            refuse('%s/step-020000/manifest.json is missing or is not the pinned manifest' % run.name)
        else:
            problem = check_save(start, FULL, START, True, trainer)
            if problem:
                refuse(problem)
            else:
                ok('step-020000: the pinned manifest, and its five files equal it (size and SHA-256; state.pt %s)'
                   % E['U40K_STATE_SHA256'][:8])
        for digest, size, name in RUN_FILES:
            path = run / name
            if not path.is_file() or path.stat().st_size != int(size) or sha256(path) != digest:
                refuse('%s is missing or is not the pinned file' % name)
        restart, saved = START, run / 'run_config.json'
    else:
        # resume: the previous job stopped cleanly. recover: it failed and a person released it as failed after the
        # user's yes; the folder must then be what the wrapper's pre-flight repairs without a person (preflight() in
        # resume_uniform_40k.py), with a newest full restart that its own manifest proves whole.
        recover = expect == 'recover'
        rows, problem = read_events(run)
        if recover and problem == 'there is no events.jsonl':
            rows, problem = [], None                    # a first run job that failed before the trainer logged a row
        if problem:
            refuse('%s/: %s: the previous job left no readable record' % (run.name, problem))
            rows = None
        steps, odd = {}, []
        for path in run.iterdir():
            match = STEP_NAME.fullmatch(path.name)
            if match and path.is_dir() and not path.is_symlink():
                steps[int(match.group(1))] = path
            elif path.name.startswith('step-'):
                odd.append(path.name)
        if odd:
            refuse('step-* entries that are not step-NNNNNN folders: %s (the wrapper stops on them)' % sorted(odd))

        def weights_only(number):
            try:
                return json.loads((steps[number] / 'manifest.json').read_text()).get('kind') == WEIGHTS
            except (OSError, ValueError, AttributeError):
                return False

        # As the pre-flight sees it: a save whose manifest already says weights-only is no restart, even while its
        # interrupted compaction left optimizer.pt and state.pt behind.
        full = sorted(number for number, path in steps.items() if (path / 'state.pt').is_file()
                      and not (recover and number > START and weights_only(number)))
        standing = []
        if rows is not None:
            last, paused, train = summary(rows)
            standing, why = standing_steps(train, points)
            trained = max([row.get('step') for row in train if isinstance(row.get('step'), int)], default=-1)
            stopped = last.get('step')
            replayed = ', apart from the stretches trained again from the recovery points %s' % sorted(points) if points else ''
            if last.get('stage') == 'complete' or (last.get('stage') == 'paused_at' and isinstance(stopped, int)
                                                   and stopped >= END):
                refuse('the run is complete: the trainer paused at update %s; nothing more to submit' % stopped)
            elif recover:
                if why:
                    refuse('events.jsonl: %s; a person must look first' % why)
                else:
                    ok('events.jsonl: %s%s; the trainer\'s last row: %s' % (
                        'updates 20,001..%d stand' % standing[-1] if standing else 'no train row yet', replayed,
                        '%s at update %s' % (last.get('stage'), stopped) if last else 'none'))
                    restart = full[-1] if full else -1
                    if restart < 0:
                        refuse('no step folder holds state.pt: there is nothing to resume from')
                    elif restart > (standing[-1] if standing else START):
                        refuse('the newest full restart, step-%06d, is past the last trained update %s'
                               % (restart, standing[-1] if standing else START))
                        restart = -1
            elif last.get('stage') != 'paused_at' or not isinstance(stopped, int):
                refuse('the trainer\'s last row is %r at update %r, not paused_at: the previous job did not stop cleanly'
                       % (last.get('stage'), stopped))
            elif stopped <= START:
                refuse('the trainer paused at update %d, not after 20,000' % stopped)
            elif why or standing != list(range(START + 1, stopped + 1)):
                refuse('events.jsonl does not hold the train rows of updates 20,001..%d exactly once each%s (%s)'
                       % (stopped, replayed, why or 'they end at update %s' % (standing[-1] if standing else None)))
            else:
                ok('events.jsonl: updates 20,001..%d once each%s; the trainer\'s last row is paused_at %d (%d stop(s) so far)'
                   % (stopped, replayed, stopped, paused))
                restart = stopped
        temporary = r'\.manifest\.json\..*\.tmp'        # the wrapper's own, which the pre-flight deletes
        if restart >= START:
            if not recover and (not full or full[-1] != restart):
                refuse('the newest folder with state.pt is %s, not step-%06d where the trainer paused'
                       % ('step-%06d' % full[-1] if full else None, restart))
                restart = -1
            else:
                problem = check_save(steps[restart], FULL, restart, True, trainer, temporary if recover else None)
                if problem:
                    refuse(problem + ('. The pre-flight would write a manifest for a whole save without one; whether '
                                      'that save is whole is for a person to judge' if recover and not
                                      (steps[restart] / 'manifest.json').is_file() else ''))
                    restart = -1
                else:
                    ok('step-%06d: full restart, every size and SHA-256 equals its manifest; --resume starts here'
                       % restart)
            newer = sorted('step-%06d' % number for number in steps if number > max(restart, START))
            if restart >= START and newer and recover:
                info('the wrapper\'s pre-flight moves %s to %s.interrupted/<utc>/ (newer than the restart, so the '
                     'trainer would write onto them): %.1f GB stays on scrubbed there'
                     % (newer, run.name, sum(path.stat().st_size for name in newer
                                             for path in (run / name).rglob('*') if path.is_file()) / 1e9))
                pending.update(newer)
            elif restart >= START and newer:
                refuse('step folders after the restart: %s' % newer)
        start = steps.get(START)
        if start is None or not (start / 'manifest.json').is_file() \
                or sha256(start / 'manifest.json') != E['U40K_MANIFEST_SHA256'] \
                or check_save(start, FULL, START, False, trainer):
            refuse('step-020000 is missing or no longer the pinned full restart')
        else:
            ok('step-020000 untouched (pinned manifest, five files with its sizes)')
        between = [number for number in sorted(steps) if START < number < max(restart, START)]
        problems = []
        for number in between:
            folder = steps[number]
            if recover and number % GRID and not (folder / 'state.pt').is_file():
                info('the pre-flight deletes %s, the remainder of the trainer\'s prune of an off-grid stop save'
                     % folder.name)
                pending.add(folder.name)
            elif recover and weights_only(number) and any((folder / name).exists() for name in ('optimizer.pt', 'state.pt')):
                info('the pre-flight finishes the compaction of %s (its manifest says weights-only already)' % folder.name)
                pending.add(folder.name)
                problems.append(check_save(folder, WEIGHTS, number, False, trainer,
                                           r'optimizer\.pt|state\.pt|' + temporary))
            else:
                problems.append(check_save(folder, FULL if (folder / 'state.pt').exists() else WEIGHTS, number, False,
                                           trainer, temporary if recover else None))
        problems = [problem for problem in problems if problem]
        if problems:
            refuse('a save between 20,000 and the restart is not intact: %s' % problems[:3])
        else:
            ok('%d saves between 20,000 and the restart, each intact by its manifest (sizes)' % len(between))
        writing = sorted(path.name for path in run.iterdir() if path.name.startswith('.writing-'))
        configs = sorted(path.name for path in run.iterdir() if path.name.startswith('.run-config-'))
        if recover and writing:
            info('the pre-flight deletes %s: the trainer writes each save there and renames it into place only when '
                 'whole' % writing)
        if configs or (writing and not recover):
            refuse('an interrupted save or configuration write left %s; a person must look first'
                   % (configs + ([] if recover else writing)))
        else:
            ok('no pending configuration (.run-config-*)%s' % ('' if recover else ' and no unfinished save (.writing-*)'))
        known = {'events.jsonl', 'run_config.json', 'run_config.modal.json', 'status.json', '.run.lock'} \
            | {name for _, _, name in RUN_FILES} | {path.name for path in steps.values()}
        others = sorted(path.name for path in run.iterdir()
                        if path.name not in known and path.name not in writing + configs + odd)
        if others:
            info('also in %s/: %s' % (run.name, others))
        saved = run / 'run_config.modal.json'
        if recover and restart == START and not saved.exists():
            # the failed job stopped before the guard kept the source configuration, and so before the trainer
            # rewrote run_config.json
            saved = run / 'run_config.json'
        if not saved.is_file() or sha256(saved) != RUN_FILES[0][0]:
            refuse('%s is missing or is not the staged run_config.json' % saved.name)
        elif saved.name == 'run_config.json':
            ok('run_config.json is still the staged one: no resume has rewritten it yet')
        else:
            ok('run_config.modal.json is the staged run_config.json, kept by the first resume')
        for digest, size, name in RUN_FILES[1:]:
            if not (run / name).is_file() or sha256(run / name) != digest:
                refuse('%s is missing or no longer the pinned file' % name)
    # the trainer would refuse the resume over these anyway; this says so before a GPU is held
    try:
        config = json.loads(saved.read_text())
        if (sha256(inputs / 'recipe.json'), sha256(inputs / 'corpus/manifest.json')) != (
                config['recipe_sha256'], config['data_manifest_sha256']):
            refuse('recipe.json or corpus/manifest.json does not hash to the saved configuration\'s value')
        else:
            ok('recipe.json and corpus/manifest.json hash to the saved configuration\'s values')
    except Exception as exc:
        refuse('cannot compare the inputs with the saved configuration (%s: %s)' % (type(exc).__name__, exc))
    if kind == 'smoke' and restart > 0:
        updates = int(max_text)
        if restart + updates > END:
            refuse('--max-updates-this-run %d from update %d would go past 40,000' % (updates, restart))
        elif expect == 'resume' and trained < FIRST_128K and restart + updates < FIRST_128K:
            refuse('this smoke job must be able to reach update %d, the first draw of 128,000 entries: %d updates '
                   'from %d reach only %d' % (FIRST_128K, updates, restart, restart + updates))
        else:
            ok('--max-updates-this-run %d: from update %d to at most %d' % (updates, restart, restart + updates))
    if kind == 'eval':
        need = 1
    elif kind == 'smoke':
        need = round(3 * FULL_GB)                       # a stop save, a grid save and one being written
    else:
        base = restart if restart > 0 else START
        need = round(sum(FULL_GB if step % RESUME_EVERY == 0 else WEIGHTS_GB
                         for step in range(base - base % GRID + GRID, END + 1, GRID)) + 3 * FULL_GB)
    finish(restart=restart, need=need, paused=paused, trained=trained)


def events_facts(run):
    """The trainer's last row, the paused_at count, the last trained update and the largest draw of a folder."""
    rows, problem = read_events(run) if run.is_dir() else (None, 'no folder')
    if problem:
        return finish(stage='none', step=-1, paused=0, trained=-1, vocab=-1)
    last, paused, train = summary(rows)
    steps = [row.get('step') for row in train if isinstance(row.get('step'), int)]
    vocab = [row.get('tokenizer_vocab_size') for row in train if isinstance(row.get('tokenizer_vocab_size'), int)]
    step = last.get('step') if isinstance(last.get('step'), int) else -1
    finish(stage=last.get('stage', 'none'), step=step, paused=paused, trained=max(steps, default=-1),
           vocab=max(vocab, default=-1))


def smoke_done(folder, logs, jobs):
    """Whether the smoke on this copy showed what the long run needs: every job stopped cleanly, one on the wrapper's
    timer, a resume, update 20,116 and a draw of 128,000 entries. Also shows the memory it measured."""
    rows, problem = read_events(folder) if folder.is_dir() else (None, 'no folder')
    if problem:
        refuse('the smoke copy %s: %s' % (folder.name, problem))
        return finish()
    last, paused, train = summary(rows)
    steps = [row.get('step') for row in train]
    if len(jobs) < 2:
        refuse('the smoke on %s has %d job(s); it needs a stopped job and a resumed one' % (folder.name, len(jobs)))
    if last.get('stage') != 'paused_at' or paused != len(jobs) or not isinstance(last.get('step'), int) \
            or steps != list(range(START + 1, last['step'] + 1)):
        refuse('the smoke on %s did not stop cleanly once per job (%d jobs, %d paused_at rows, last row %r at %r, train '
               'rows contiguous: %s)' % (folder.name, len(jobs), paused, last.get('stage'), last.get('step'),
                                         isinstance(last.get('step'), int) and steps == list(range(START + 1, last['step'] + 1))))
    else:
        ok('the smoke on %s: %d jobs, each ended with paused_at; updates 20,001..%d once each'
           % (folder.name, len(jobs), last['step']))
    timed, bad = [], []
    for job in jobs:
        log = logs / ('anytok-u40k-smoke-%s.log' % job)
        text = log.read_text(errors='replace') if log.is_file() else ''
        if not text or 'Traceback' in text or '"stage": "paused_at"' not in text:
            bad.append(job)
        # the wrapper's own timer fired, and the trainer took the signal (not Slurm's TERM, not the update limit)
        if '"stage": "stop_timer_fired"' in text and '"stage": "stop_requested"' in text:
            timed.append(job)
    if bad:
        refuse('smoke job log(s) missing, without paused_at, or with a traceback: %s' % bad)
    if timed:
        ok('the wrapper\'s timed stop was exercised (stop_timer_fired and stop_requested in job %s)' % timed[0])
    else:
        refuse('no smoke job stopped on the wrapper\'s timer (no stop_timer_fired and stop_requested lines); give one an '
               'earlier stop')
    sized = [row for row in train if isinstance(row.get('tokenizer_vocab_size'), int)]
    largest = max(sized, key=lambda row: row['tokenizer_vocab_size'], default={})
    if max([step for step in steps if isinstance(step, int)], default=-1) < FIRST_128K:
        refuse('the smoke has not trained update %d, the first draw of 128,000 entries' % FIRST_128K)
    elif largest.get('tokenizer_vocab_size', -1) < LARGEST_VOCAB:
        refuse('the smoke reached update %d, but its largest draw was %s entries, not %d'
               % (FIRST_128K, largest.get('tokenizer_vocab_size'), LARGEST_VOCAB))
    else:
        ok('the smoke trained update %d and a draw of %d entries (update %s) without failing'
           % (FIRST_128K, largest['tokenizer_vocab_size'], largest.get('step')))
    # The trainer's peak_gib is the allocated peak of each update, which decides whether a draw fits. These lines are
    # for the user, who decides whether the headroom is enough (README step 8); no threshold is gated here.
    measured = [row for row in train if isinstance(row.get('peak_gib'), (int, float))]
    at_first = [row for row in measured if row.get('step') == FIRST_128K]
    for label, rows_ in (('update %d' % FIRST_128K, at_first),
                         ('draws of 120,000 entries or more', [row for row in measured
                                                               if (row.get('tokenizer_vocab_size') or 0) >= 120000]),
                         ('all updates', measured)):
        top = max(rows_, key=lambda row: row['peak_gib'], default=None)
        if top is None:
            info('allocated peak, %s: none logged' % label)
        else:
            info('allocated peak, %s: %.2f GiB at update %s (%s entries), %.2f GiB below the H200\'s 139.81 GiB'
                 % (label, top['peak_gib'], top.get('step'), top.get('tokenizer_vocab_size'), 139.81 - top['peak_gib']))
    try:
        status = json.loads((folder / 'status.json').read_text())
        reserved = status.get('job_peak', {}).get('peak_reserved_gib', {})
        info('reserved peak of the last smoke job (status.json): %s GiB at update %s (%s entries); under expandable '
             'segments it sits near the ceiling on every update, so it is no criterion'
             % (reserved.get('gib'), reserved.get('step'), reserved.get('vocab_size')))
    except (OSError, ValueError, AttributeError) as exc:
        info('status.json of the smoke copy cannot be read (%s)' % type(exc).__name__)
    finish()


def eval_log(log):
    """The wrapper's last line of an evaluation-only job: stage eval20000_check with passed true."""
    lines = [line for line in (log.read_text(errors='replace').splitlines() if log.is_file() else [])
             if line.startswith('{') and '"eval20000_check"' in line]
    try:
        report = json.loads(lines[-1]) if lines else {}
    except ValueError:
        report = {}
    if report.get('passed') is True:
        ok('%s: the step-20,000 evaluation equals the logged one (largest BPB difference %s, tolerance %s)'
           % (log.name, report.get('max_abs_difference'), report.get('tolerance')))
    else:
        refuse('%s holds no eval20000_check line with passed true' % log.name)
    finish()


def job_rows(path):
    """The rows of a record this script writes (submissions.jsonl, failed-jobs.jsonl), each with a job number."""
    rows = []
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                refuse('%s holds a row that is not JSON: %r' % (path.name, line[:80]))
    if any(not isinstance(row, dict) or not re.fullmatch(r'[0-9]+', str(row.get('job', ''))) for row in rows):
        refuse('%s holds a row without a job number' % path.name)
        rows = [row for row in rows if isinstance(row, dict) and re.fullmatch(r'[0-9]+', str(row.get('job', '')))]
    return rows


def last_jobs(path, smoke_name, failed_path):
    """What submissions.jsonl says: the last job of each kind, the jobs on the current smoke copy, the last job; and
    the jobs that failed-jobs.jsonl says a person released as failed."""
    rows = job_rows(path)
    failed = [str(row['job']) for row in job_rows(failed_path)]
    of = {kind: [str(row['job']) for row in rows if row.get('kind') == kind] for kind in ('eval', 'smoke', 'run')}
    on_copy = [str(row['job']) for row in rows if row.get('kind') == 'smoke' and row.get('folder') == smoke_name]
    finish(eval=(of['eval'] or ['-'])[-1], smoke=(of['smoke'] or ['-'])[-1], run=(of['run'] or ['-'])[-1],
           copy_last=(on_copy or ['-'])[-1], copy_jobs=','.join(on_copy) or '-', copy_count=len(on_copy),
           run_count=len(of['run']), last=str(rows[-1]['job']) if rows else '-',
           last_kind=rows[-1].get('kind', '-') if rows else '-', last_folder=rows[-1].get('folder', '-') if rows else '-',
           failed=','.join(failed) or '-')


def gate_when(kind, limit, test_out, reservations, status):
    found = re.search(r'to start at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)', test_out)
    if not found:
        refuse('sbatch --test-only gave no start estimate, so the maintenance windows cannot be checked')
        return finish()
    start = datetime.fromisoformat(found.group(1))
    end = start + timedelta(seconds=limit)
    ok('Slurm estimates the start at %s; with the time limit the job ends by %s' % (start.isoformat(), end.isoformat()))
    if status != '0':
        refuse('scontrol show res failed (exit %s): %s' % (status, reservations.strip()[:200]))
        return finish()
    hits = []
    for line in reservations.splitlines():
        fields = dict(token.split('=', 1) for token in line.split() if '=' in token)
        name = fields.get('ReservationName')
        if not name:
            continue
        try:
            begins, ends = datetime.fromisoformat(fields['StartTime']), datetime.fromisoformat(fields['EndTime'])
        except (KeyError, ValueError):
            refuse('cannot read the times of reservation %s' % name)
            continue
        flags = fields.get('Flags', '').split(',')
        # A reservation that takes the whole cluster, the H200 partition or is marked as maintenance holds the job.
        blocking = 'MAINT' in flags or 'ALL_NODES' in flags or 'maint' in name.lower() \
            or fields.get('PartitionName') == 'gpu-h200'
        info('reservation %s%s: %s to %s' % (name, ' (counted: no job of this run may run into it)' if blocking else ' (not counted: flags %s)'
                                              % fields.get('Flags', ''), begins.isoformat(), ends.isoformat()))
        if blocking and begins < end and start < ends:
            hits.append((begins, ends, name))
    if not hits:
        ok('no maintenance reservation between the estimated start and the end of the time limit')
        return finish()
    begins, ends, name = min(hits)
    fits = int((begins - start).total_seconds()) - 600       # ten minutes to spare for a later start
    fits -= fits % 60
    if kind == 'run' and fits >= 7200:
        hint = ('a time limit of at most %02d:%02d:00 ends before it starts: check run %02d:%02d:00'
                % (fits // 3600, fits % 3600 // 60, fits // 3600, fits % 3600 // 60))
    else:
        hint = 'no %s fits before it: wait until it ends at %s' % (
            'limit of at least 02:00:00' if kind == 'run' else 'one-hour job', ends.isoformat())
    refuse('from the estimated start to the end of the time limit the job would cross the reservation %s (%s to %s); %s'
           % (name, begins.isoformat(), ends.isoformat(), hint))
    finish()


try:
    command = sys.argv[1]
    if command == 'code':
        gate_code(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
        gate_software(Path(sys.argv[3]), Path(sys.argv[5]))
        finish()
    elif command == 'inputs':
        gate_inputs(Path(sys.argv[2]), Path(sys.argv[3]))
        finish()
    elif command == 'folder':
        gate_folder(sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5], Path(sys.argv[6]), Path(sys.argv[7]))
    elif command == 'events':
        events_facts(Path(sys.argv[2]))
    elif command == 'smoke_done':
        smoke_done(Path(sys.argv[2]), Path(sys.argv[3]), [job for job in sys.argv[4].split(',') if job != '-'])
    elif command == 'eval_log':
        eval_log(Path(sys.argv[2]))
    elif command == 'last':
        last_jobs(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    elif command == 'when':
        gate_when(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6])
except Exception as exc:                        # an unreadable file is a refusal, never a submission
    refuse('a check could not run: %s: %s' % (type(exc).__name__, exc))
    print('##REFUSED %d' % refused)
PYEOF

export U40K_MANIFEST_SHA256=$MANIFEST_SHA256 U40K_STATE_SHA256=$STATE_SHA256 U40K_STATE_BYTES=$STATE_BYTES
export U40K_BUNDLE_SHA256=$BUNDLE_SHA256 U40K_RUN_FILES=$RUN_FILES U40K_SUBMISSIONS=$SUBMISSIONS
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
gates() { "$PY" -I -c "$GATES_PY" "$@" 2>&1; }

refused=0
ok() { echo "  ok      $*"; }
refuse() { echo "  REFUSE  $*"; refused=$((refused + 1)); }
FACTS=""
# run_gates TEXT: show a gates call's lines, add its refusals, keep its facts; fact KEY reads one of them
run_gates() {
  echo "$1" | grep -v '^##'
  FACTS=$(echo "$1" | grep '^##FACTS' | tail -n 1)
  local count
  count=$(echo "$1" | grep '^##REFUSED' | tail -n 1 | awk '{print $2}')
  if [[ "$count" =~ ^[0-9]+$ ]]; then refused=$((refused + count)); else refuse "a Python check did not finish"; FACTS=""; fi
}
fact() { echo "$FACTS" | tr ' ' '\n' | sed -n "s/^$1=//p" | head -n 1; }
slurm_end() { sacct -j "$1" -X -n -P -o State,ExitCode 2>&1 | head -n 1; }
newest_named() { sacct -u "$USER" -X -n -P --name="$1" -S "$SINCE" -o JobID 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -n 1; }
ours_queued() {   # this run's jobs in the queue, or the error; exit status that of squeue
  local out status
  out=$(squeue -u "$USER" -h -o '%i %j %T' 2>&1); status=$?
  if [ "$status" != "0" ]; then echo "squeue failed (exit $status): $out"; return 1; fi
  echo "$out" | awk -v p="$NAME_PREFIX-" 'index($2, p) == 1'
}
note() { if [ -s "$LOCK/attempt" ]; then tr '\n' ';' < "$LOCK/attempt"; else echo "no note in it: the call that made it never reached sbatch, or is still running"; fi; }
cost() { awk -v s="$1" -v p="$PRICE" 'BEGIN {printf "%.2f", s / 3600 * p}'; }

[ -x "$PY" ] || { echo "RESULT: missing interpreter $PY (the train environment); nothing was submitted"; exit 1; }
mkdir -p "$SETUP" || { echo "RESULT: cannot create $SETUP; nothing was submitted"; exit 1; }

# the newest smoke copy (stage_uniform_40k.sh smoke makes smoke-run-1, -2, ...); a smoke job always uses it
SMOKE_NAME=$(ls -1 "$W" 2>/dev/null | grep -E '^smoke-run-[1-9][0-9]*$' | sort -t- -k3,3n | tail -n 1)
SMOKE=${SMOKE_NAME:+$W/$SMOKE_NAME}
run_gates "$(gates last "$SUBMISSIONS" "${SMOKE_NAME:--}" "$FAILED_JOBS")" >/dev/null
LAST_BAD=$(echo "$FACTS" | grep -q . && echo "$refused" || echo 1)
refused=0
EVAL_JOB=$(fact eval); SMOKE_JOB=$(fact smoke); RUN_JOB=$(fact run); COPY_LAST=$(fact copy_last)
COPY_JOBS=$(fact copy_jobs); COPY_COUNT=$(fact copy_count); RUN_COUNT=$(fact run_count)
LAST_JOB=$(fact last); LAST_KIND=$(fact last_kind); LAST_FOLDER=$(fact last_folder); FAILED=$(fact failed)
released_failed() { case ",${FAILED:-}," in *",$1,"*) return 0;; esac; return 1; }

# release: the step a person takes after a submitted job ended cleanly, with its checks written down. It moves the used
# lock aside and keeps it; it submits nothing and changes nothing else. release JOB failed NOTE is the same step for a
# job that did not end cleanly, taken only after the user has seen why and said yes: it moves the lock to
# locks-used/job-JOB-failed and adds a row to failed-jobs.jsonl, which is what lets the next eval job, or a run job
# that resumes from the newest intact full restart, pass the gates. A smoke copy whose job failed is never resumed.
if [ "$MODE" = "release" ]; then
  JOB=$KIND
  MUTEX=$SETUP/.release.mutex
  TARGET=job-$JOB${NOTE:+-failed}
  echo "== submit_uniform_40k.sh release | job $JOB${NOTE:+ | as failed: $NOTE} | $(hostname) | $(date '+%Y-%m-%d %H:%M:%S %Z')"
  if ! mkdir "$MUTEX" 2>/dev/null; then
    echo "RESULT: cannot take $MUTEX: another release call is running, or one was killed (then remove that empty folder by hand). Nothing was moved."
    exit 1
  fi
  trap 'rmdir "$MUTEX" 2>/dev/null' EXIT
  if [ -d "$LOCK" ] && [ ! -L "$LOCK" ]; then ok "the lock folder is there ($(note))"; else refuse "there is no lock folder at $LOCK"; fi
  if [ -f "$LOCK/attempt" ] && [ ! -L "$LOCK/attempt" ] && [ "$(wc -l < "$LOCK/attempt" | tr -d '[:space:]')" = "2" ] \
     && [ "$(sed -n 1p "$LOCK/attempt" | cut -c1-14)" = "sbatch called " ] && [ "$(sed -n 2p "$LOCK/attempt")" = "submitted job $JOB" ]; then
    ok "its note is the two lines of the successful submission of job $JOB"
  else
    refuse "the lock's note is not the two lines a successful submission of job $JOB writes (sbatch called ..., submitted job $JOB)"
  fi
  if [ "${LAST_JOB:-}" = "$JOB" ] && [ "$LAST_BAD" = "0" ]; then ok "job $JOB ($LAST_KIND, ${LAST_FOLDER}/) is the last job submitted for this run"
  else refuse "the last job submitted for this run is '${LAST_JOB:-}', not $JOB (or submissions.jsonl is damaged)"; fi
  if queued=$(ours_queued); then
    if [ -z "$queued" ]; then ok "no job of this run is queued or running"; else refuse "a job of this run is queued or running: $(echo "$queued" | tr '\n' ';')"; fi
  else refuse "$queued"; fi
  state=$(slurm_end "$JOB")
  if [ -z "$NOTE" ]; then
    if [ "$state" = "COMPLETED|0:0" ]; then ok "job $JOB ended COMPLETED 0:0"; else refuse "job $JOB is '$state' (need COMPLETED|0:0): a person must look at its log first"; fi
  elif [ "$state" = "COMPLETED|0:0" ]; then
    refuse "job $JOB ended COMPLETED 0:0: release it with 'release $JOB', not as failed"
  else
    case "${state%%|*}" in
      FAILED|TIMEOUT|CANCELLED*|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE|COMPLETED) ok "job $JOB ended '$state'";;
      *) refuse "job $JOB is '$state', not a job that has ended";;
    esac
  fi
  # --no-requeue in the job file; this is Slurm's own word that the job ran once, so its log is the whole story
  runs=$(sacct -j "$JOB" -X -D -n -P -o JobID 2>/dev/null | grep -c .)
  if [ "$runs" = "1" ]; then ok "Slurm ran job $JOB once (no requeue)"; else refuse "Slurm records $runs runs of job $JOB (a requeue?): a person must look first"; fi
  newest=$(newest_named "$NAME_PREFIX-${LAST_KIND:-}")
  if [ "$newest" = "$JOB" ]; then ok "Slurm's records: $JOB is the newest job named $NAME_PREFIX-$LAST_KIND"; else refuse "Slurm's records name '$newest' as the newest job named $NAME_PREFIX-${LAST_KIND:-}, not $JOB"; fi
  case "${LAST_KIND:-}:${NOTE:+failed}" in
    smoke:|run:)
      run_gates "$(gates events "$W/$LAST_FOLDER")" >/dev/null
      stage=$(fact stage); step=$(fact step)
      if [ "$stage" = "paused_at" ] && [[ "$step" =~ ^[0-9]+$ ]]; then ok "the trainer's last row in $LAST_FOLDER/: paused_at $step"
      else refuse "the trainer's last row in $LAST_FOLDER/ is '$stage $step', not paused_at at an update"; fi;;
    eval:failed)
      # a difference beyond the tolerance is the check's answer, not a failure to run it: it stops the runbook
      if grep -F '"stage": "eval20000_check"' "$LOGS/$NAME_PREFIX-eval-$JOB.log" 2>/dev/null | grep -qF '"passed": false'; then
        refuse "the log of job $JOB holds an eval20000_check line with passed false: the evaluation ran and differs from the logged one; that stops the runbook"
      else ok "the log of job $JOB holds no completed comparison that failed (the job did not get as far)"; fi;;
  esac
  USED=$SETUP/locks-used
  if [ -e "$USED/$TARGET" ] || [ -L "$USED/$TARGET" ]; then refuse "$USED/$TARGET exists already"; fi
  moved=""
  if [ "$refused" = "0" ]; then
    if mkdir -p "$USED" && mv "$LOCK" "$USED/$TARGET" && [ ! -e "$LOCK" ] && [ -f "$USED/$TARGET/attempt" ]; then moved=$USED/$TARGET
    else refuse "the lock could not be moved to $USED/$TARGET"; fi
  fi
  printf '{"at_utc": "%s", "mode": "release", "released_job": "%s", "kind": "%s", "as_failed": %s, "refused": %s, "moved_to": "%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$JOB" "${LAST_KIND:-}" "$([ -n "$NOTE" ] && echo true || echo false)" "$refused" "${moved:+setup/locks-used/$TARGET}" >> "$CALLS"
  if [ "$refused" != "0" ]; then echo "RESULT: $refused check(s) refused; look at $LOCK by hand. Nothing was moved."; exit 1; fi
  if [ -n "$NOTE" ]; then
    # After the move: should this row not get written, the gates still treat the job as an unreleased failure.
    printf '{"at_utc": "%s", "job": "%s", "kind": "%s", "folder": "%s", "slurm_state": "%s", "note": "%s"}\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$JOB" "$LAST_KIND" "$LAST_FOLDER" "$state" "$NOTE" >> "$FAILED_JOBS"
    if ! tail -n 1 "$FAILED_JOBS" 2>/dev/null | grep -qF "\"job\": \"$JOB\""; then
      echo "RESULT: the lock was moved to $moved, but the row of job $JOB is missing from $FAILED_JOBS. Add it by hand before anything else."
      exit 4
    fi
    case "$LAST_KIND" in
      eval) next="the evaluation-only check can be submitted again";;
      run) next="the next run job resumes from the newest intact full restart (check run shows which)";;
      *) next="this smoke copy is finished: stage a new one (stage_uniform_40k.sh smoke)";;
    esac
    echo "RESULT: job $JOB is released as failed; the lock was moved to $moved and the reason recorded in $FAILED_JOBS. Next: $next; it needs the user's yes."
    exit 0
  fi
  echo "RESULT: the used lock of job $JOB was moved to $moved. One more submit can run; it needs the user's yes."
  exit 0
fi

# check and submit: the job's line
EARLY=""
MAX=""
case "$KIND" in
  eval) LIMIT=01:00:00; QOS=debug; FOLDER=$RUN; PREV=${EVAL_JOB#-}; KIND_LAST=${EVAL_JOB#-};;
  smoke) LIMIT=01:00:00; QOS=debug; FOLDER=${SMOKE:-$W/smoke-run-?}; PREV=${COPY_LAST#-}; KIND_LAST=${SMOKE_JOB#-}
     if [ -n "$PREV" ]; then MAX=${3-400}; EARLY=${4-none}; else MAX=${3-300}; EARLY=${4-1200}; fi
     [[ "$MAX" =~ ^[1-9][0-9]{0,4}$ ]] && [ "$MAX" -le 20000 ] || { echo "MAX_UPDATES must be a number of updates from 1 to 20000"; exit 3; }
     [ "$EARLY" = "none" ] || [[ "$EARLY" =~ ^[1-9][0-9]*$ ]] || { echo "EARLY_STOP_SECONDS must be a number of seconds or none"; exit 3; };;
  run) LIMIT=${3-24:00:00}; QOS=normal; FOLDER=$RUN; PREV=${RUN_JOB#-}; KIND_LAST=${RUN_JOB#-};;
esac
[[ "$LIMIT" =~ ^([0-9][0-9]):([0-5][0-9]):([0-5][0-9])$ ]] || { echo "the time limit must be HH:MM:SS"; exit 3; }
LIMIT_S=$(( 10#${BASH_REMATCH[1]} * 3600 + 10#${BASH_REMATCH[2]} * 60 + 10#${BASH_REMATCH[3]} ))
if [ "$KIND" = "run" ] && { [ "$LIMIT_S" -lt 7200 ] || [ "$LIMIT_S" -gt 86400 ]; }; then
  echo "a run job takes a limit from 02:00:00 to 24:00:00 (the normal queue's maximum)"; exit 3
fi
STOP_S=$((LIMIT_S - MARGIN))
if [ -n "$EARLY" ] && [ "$EARLY" != "none" ]; then
  [ "$EARLY" -ge 300 ] && [ "$EARLY" -lt "$STOP_S" ] || { echo "EARLY_STOP_SECONDS must be from 300 to $((STOP_S - 1)) (the stop without it is $STOP_S)"; exit 3; }
  STOP_S=$EARLY
fi
JOB_NAME=$NAME_PREFIX-$KIND
# eval always reads the fresh step-20,000 state; smoke and run resume when a job of theirs ran before
# a run job after one that a person released as failed resumes from the newest intact full restart (recover)
if [ -n "$PREV" ] && [ "$KIND" = "run" ] && released_failed "$PREV"; then EXPECT=recover
elif [ -n "$PREV" ] && [ "$KIND" != "eval" ]; then EXPECT=resume; else EXPECT=fresh; fi
AFTER=""; [ "$EXPECT" = "recover" ] && AFTER=$PREV
STEP=-1; NEED=-1

record() { printf '{"at_utc": "%s", "mode": "%s", "kind": "%s", "limit": "%s", "qos": "%s", "max_updates": "%s", "stop_after_seconds": %s, "previous_job": "%s", "folder": "%s", "refused": %s, "resume_from_update": %s, "job": "%s"}\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$MODE" "$KIND" "$LIMIT" "$QOS" "$MAX" "$STOP_S" "$PREV" "${FOLDER##*/}" "$refused" "$STEP" "${1:-}" >> "$CALLS"; }

echo "== submit_uniform_40k.sh $MODE $KIND | ${FOLDER##*/}/ | limit $LIMIT | qos $QOS | ${MAX:+max updates $MAX | }stop after $STOP_S s | previous job ${PREV:-none} | $(hostname) | $(date '+%Y-%m-%d %H:%M:%S %Z')"

# The lock comes first, so two submit calls can never both pass the gates.
if [ "$MODE" = "submit" ]; then
  if ! mkdir "$LOCK" 2>/dev/null; then
    refused=1; record ""
    echo "RESULT: cannot take $LOCK: another submit call is running, or a job was submitted and not released ($(note)). Nothing was submitted."
    exit 1
  fi
  trap 'rmdir "$LOCK" 2>/dev/null' EXIT          # only until sbatch is called; see below
elif [ -e "$LOCK" ]; then
  refuse "$LOCK exists: a submit call is running, or a job was submitted and not released ($(note))"
fi

echo "-- queue and earlier jobs"
if queued=$(ours_queued); then
  if [ -z "$queued" ]; then ok "no job of this run is queued or running"; else refuse "a job of this run is queued or running: $(echo "$queued" | tr '\n' ';')"; fi
else refuse "$queued"; fi
[ "$LAST_BAD" = "0" ] || refuse "submissions.jsonl or failed-jobs.jsonl cannot be read as this script writes them"
if [ "$KIND" = "smoke" ] && [ -z "$SMOKE" ]; then refuse "there is no smoke copy: run 'stage_uniform_40k.sh smoke' first"; fi
if [ -n "$PREV" ]; then
  state=$(slurm_end "$PREV")
  if [ "$state" = "COMPLETED|0:0" ]; then ok "the previous $KIND job $PREV ended COMPLETED 0:0"
  elif released_failed "$PREV" && [ "$KIND" = "smoke" ]; then refuse "the previous smoke job $PREV on ${FOLDER##*/} ended '$state': that copy is finished; stage a new one (stage_uniform_40k.sh smoke)"
  elif released_failed "$PREV"; then ok "the previous $KIND job $PREV ended '$state', and a person released it as failed after the user's yes (failed-jobs.jsonl)"
  else refuse "the previous $KIND job $PREV is '$state' (need COMPLETED|0:0, or a release as failed after the user's yes): a person must look first"; fi
else
  ok "no earlier $KIND job$([ "$KIND" = "smoke" ] && echo " on ${FOLDER##*/}"): this one starts from the fresh step-20,000 state"
fi
# the same question asked of Slurm's own records, which do not depend on any file of this script
newest=$(newest_named "$JOB_NAME")
if [ "$newest" = "$KIND_LAST" ]; then ok "Slurm's records: the newest job named $JOB_NAME is ${newest:-none}, as recorded"
else refuse "Slurm's records name '$newest' as the newest job named $JOB_NAME; this script recorded '${KIND_LAST}'"; fi

echo "-- staged code, kit and inputs"
run_gates "$(gates code "$CODE" "$KIT" "$SETUP/stage-code.json" "$ENV")"
run_gates "$(gates inputs "$IN" "$SETUP/stage-inputs.json")"

echo "-- the order of the runbook"
eval_passed() {
  local state
  if [ -z "${EVAL_JOB#-}" ]; then refuse "no eval job was submitted: the evaluation-only check comes first"; return; fi
  state=$(slurm_end "$EVAL_JOB")
  if [ "$state" = "COMPLETED|0:0" ]; then ok "the evaluation-only check, job $EVAL_JOB, ended COMPLETED 0:0"
  else refuse "the evaluation-only check, job $EVAL_JOB, is '$state' (need COMPLETED|0:0; it exits 1 when a difference exceeds the tolerance)"; fi
  run_gates "$(gates eval_log "$LOGS/$NAME_PREFIX-eval-$EVAL_JOB.log")"
}
case "$KIND" in
  eval)
    if [ -z "${RUN_JOB#-}" ]; then ok "no run job yet: run/ is still the step-20,000 state the check reads"
    else refuse "run job $RUN_JOB was submitted already; the check reads the fresh step-20,000 state"; fi;;
  smoke)
    if [ "$EXPECT" = "fresh" ]; then eval_passed; else ok "the smoke resumes on ${FOLDER##*/} after job $PREV"; fi;;
  run)
    if [ "$EXPECT" = "fresh" ]; then
      eval_passed
      if [ -z "$SMOKE" ]; then refuse "there is no smoke copy, so no smoke was run"
      else
        s_state=$([ -n "${COPY_LAST#-}" ] && slurm_end "$COPY_LAST")
        if [ "$s_state" = "COMPLETED|0:0" ]; then ok "the last smoke job on $SMOKE_NAME, $COPY_LAST, ended COMPLETED 0:0"
        else refuse "the last smoke job on $SMOKE_NAME is '${COPY_LAST}' '$s_state' (need COMPLETED|0:0)"; fi
        run_gates "$(gates smoke_done "$SMOKE" "$LOGS" "$COPY_JOBS")"
      fi
    else
      ok "the run resumes after job $PREV${AFTER:+, which failed}"
    fi;;
esac

echo "-- the folder ${FOLDER##*/}/ ($EXPECT)"
run_gates "$(gates folder "$KIND" "$FOLDER" "$EXPECT" "${MAX:-0}" "$IN" "$KIT")"
f_step=$(fact restart); f_need=$(fact need)
[[ "${f_step:-}" =~ ^-?[0-9]+$ ]] && STEP=$f_step
[[ "${f_need:-}" =~ ^[0-9]+$ ]] && NEED=$f_need
if [ "$EXPECT" = "resume" ]; then
  log=$LOGS/$JOB_NAME-$PREV.log
  line="{\"stage\": \"paused_at\", \"step\": $STEP}"           # the trainer's record(): json.dumps(sort_keys=True)
  if [ ! -f "$log" ]; then refuse "the previous job's log $log is missing"
  elif grep -q 'Traceback' "$log"; then refuse "${log##*/} holds a traceback"
  elif ! grep -qF "$line" "$log"; then refuse "${log##*/} does not hold the trainer's line $line"
  else ok "${log##*/}: the trainer's paused_at $STEP line, no traceback"; fi
elif [ "$EXPECT" = "recover" ]; then
  echo "  info    the failed job's log is not checked for paused_at: a person read it before releasing job $PREV as failed"
fi

echo "-- storage on scrubbed (needed: about $NEED GB for the saves still to come and three full restarts in flight)"
read -r f_used f_quota f_doubt f_grace < <(/usr/lpp/mmfs/bin/mmlsquota -j scrubbed --block-size G mmfs1 2>/dev/null | awk '$2 == "FILESET" {print $3, $4, $6, $7}')
if [ "$NEED" -lt 0 ]; then refuse "the space needed is unknown (the folder check did not finish)"
elif [[ "${f_used:-}" =~ ^[0-9]+$ && "${f_quota:-}" =~ ^[0-9]+$ && "${f_doubt:-}" =~ ^[0-9]+$ ]] && [ "${f_grace:-}" = "none" ] && [ $((f_quota - f_used - f_doubt)) -ge "$NEED" ]; then
  ok "scrubbed fileset: $f_used of $f_quota GB used, no grace period running"
else
  refuse "scrubbed fileset quota reads '${f_used:-} ${f_quota:-} ${f_doubt:-} ${f_grace:-}' (need used, quota and in-doubt in GB, grace 'none', $NEED GB free)"
fi
read -r u_used u_quota u_grace < <(/usr/lpp/mmfs/bin/mmlsquota -u "$USER" --block-size G mmfs1 2>/dev/null | awk '$2 == "scrubbed" && $3 == "USR" {print $4, $5, $8}')
if [ "$NEED" -ge 0 ] && [[ "${u_used:-}" =~ ^[0-9]+$ && "${u_quota:-}" =~ ^[0-9]+$ ]] && [ "${u_grace:-}" = "none" ] && [ $((u_quota - u_used)) -ge "$NEED" ]; then
  ok "my scrubbed quota: $u_used of $u_quota GB used"
else
  refuse "my scrubbed quota reads '${u_used:-} ${u_quota:-} ${u_grace:-}' (need used and quota in GB, grace 'none', $NEED GB free)"
fi

WRAPPER_ARGS=(--run "$FOLDER")
case "$KIND" in
  eval) WRAPPER_ARGS+=(--mode eval20000);;
  smoke) WRAPPER_ARGS+=(--mode train --max-updates-this-run "$MAX");;
  run) WRAPPER_ARGS+=(--mode train --stop-at-update 40000);;
esac
WRAPPER_ARGS+=(--stop-after-seconds "$STOP_S")
SBATCH_ARGS=(--account=stf --partition=gpu-h200 --qos="$QOS" --time="$LIMIT" --job-name="$JOB_NAME"
             --output="$LOGS/$JOB_NAME-%j.log" "$KIT/uniform_40k.sbatch" "${WRAPPER_ARGS[@]}")
echo "-- the line: sbatch --parsable ${SBATCH_ARGS[*]}"
echo "   from $W; the job adds --code $CODE --inputs $IN"

echo "-- sbatch --test-only (asks Slurm whether it accepts the line and when it could start; submits nothing) and maintenance"
test_out=$(cd "$W" && sbatch --test-only "${SBATCH_ARGS[@]}" 2>&1)
test_status=$?
echo "$test_out" | sed 's/^/   /'
[ "$test_status" = "0" ] || refuse "sbatch --test-only did not accept the line (exit $test_status)"
res_out=$(scontrol -o show res 2>&1)
res_status=$?
run_gates "$(gates when "$KIND" "$LIMIT_S" "$test_out" "$res_out" "$res_status")"
echo "-- cost: the time limit, $LIMIT, is $(awk -v s="$LIMIT_S" 'BEGIN {printf "%.2f", s / 3600}') GPU-hours, at most $(cost "$LIMIT_S") USD at $PRICE USD per GPU-hour (the wrapper stops itself after $STOP_S s)"

if [ "$MODE" = "check" ]; then
  record ""
  if [ "$refused" = "0" ]; then echo "RESULT: every gate passed; nothing was submitted (check mode)"; exit 0; fi
  echo "RESULT: $refused gate(s) refused; nothing was submitted (check mode)"; exit 1
fi

if [ "$refused" != "0" ]; then record ""; echo "RESULT: $refused gate(s) refused; nothing was submitted"; exit 1; fi
cd "$W" || { refused=1; record ""; echo "RESULT: cannot enter $W; nothing was submitted"; exit 1; }
# The queue once more, with the lock held, right before the one call that spends money.
if ! again=$(ours_queued) || [ -n "$again" ]; then
  refused=1; record ""
  echo "RESULT: the queue is no longer clear ($(echo "$again" | tr '\n' ';')); nothing was submitted"; exit 1
fi
count=$( (cat "$SUBMISSIONS" 2>/dev/null || true) | grep -c "\"kind\": \"$KIND\"")
segment=$((count + 1))
# A failed sbatch adds no row, so the next attempt has the same number; the time keeps the earlier output.
ERR=$SETUP/submit-$KIND-$segment-$(date -u +%Y%m%dT%H%M%SZ).err
if [ -e "$ERR" ] || [ -L "$ERR" ]; then
  refused=1; record ""; echo "RESULT: $ERR exists already; nothing was submitted"; exit 1
fi
trap - EXIT                                      # from here the lock stays: any further attempt needs a person
echo "sbatch called $(date -u +%Y-%m-%dT%H:%M:%SZ), $KIND job $segment, ${FOLDER##*/}/, previous job ${PREV:-none}, from update $STEP, limit $LIMIT, qos $QOS${MAX:+, max updates $MAX}, stop after $STOP_S s${AFTER:+, after the failed job $AFTER}, sbatch output ${ERR##*/}" > "$LOCK/attempt"
job=$(sbatch --parsable "${SBATCH_ARGS[@]}" 2>"$ERR")
rc=$?
job=${job%%;*}
if [ "$rc" != "0" ] || ! [[ "$job" =~ ^[0-9]+$ ]]; then
  echo "sbatch exit $rc, output '$job'" >> "$LOCK/attempt"
  refused=1; record ""
  echo "RESULT: sbatch failed (exit $rc, output '$job'). The lock $LOCK stays. Check squeue and read this before anything else:"
  sed 's/^/   /' "$ERR"
  exit 2
fi
echo "submitted job $job" >> "$LOCK/attempt"
printf '{"submitted_utc": "%s", "job": "%s", "kind": "%s", "segment": %s, "qos": "%s", "time_limit": "%s", "folder": "%s", "resume_from_update": %s, "max_updates": "%s", "stop_after_seconds": %s, "previous_job": "%s", "after_failure": "%s", "estimated_cost_usd": %s}\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$job" "$KIND" "$segment" "$QOS" "$LIMIT" "${FOLDER##*/}" "$STEP" "$MAX" "$STOP_S" "$PREV" "$AFTER" \
  "$(cost "$LIMIT_S")" >> "$SUBMISSIONS"
record "$job"
if ! tail -n 1 "$SUBMISSIONS" 2>/dev/null | grep -q "\"job\": \"$job\""; then
  echo "RESULT: job $job WAS SUBMITTED, but its row is missing from $SUBMISSIONS. Add it by hand before anything else. Do not run submit again."
  exit 4
fi
sed 's/^sbatch: /   /' "$ERR" | head -n 6
squeue -u "$USER" -o '%.10i %.22j %.8T %.6M %.11l %.20S %R'
echo "RESULT: submitted $KIND job $job (number $segment of its kind) in ${FOLDER##*/}/, from update $STEP. Do not run submit again before 'release $job'."
