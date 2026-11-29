"""Read-only gates for resume_regret_run.sh: is the gap-reward online run in a state that a --resume job can continue?

  python resume_regret_gates.py CLONE RUN_FOLDER PARENT_OF_RUN PREVIOUS_JOB_LOG TIME_LIMIT MAX_HOURS INITIAL_CHECKPOINT

Prints one line per gate ("  ok      ..." or "  REFUSE  ...") and a last line "##FACTS <refusals> <stopped update> <hours>".
It reads files only; it writes nothing.

Covered, from what scripts/run_online_tokenizer_training.py does on --resume: the run identity against run-config.json
(launcher, source files, generator, staged trainer code), the newest full restart (kind, step, every file's size and
SHA-256), an event log that the replay step would leave alone, no step folder newer than the stop, a stop before the
last update. Not covered here: the SHA-256 of the input files and of the initial checkpoint (sizes only), loading
state.pt, the optimizer check, the GPU. The launcher does those itself at the start of the job.
"""
import hashlib, json, re, sys
from datetime import datetime
from pathlib import Path

clone, run, parent, log = (Path(value) for value in sys.argv[1:5])
limit_text, max_hours, initial = sys.argv[5], float(sys.argv[6]), Path(sys.argv[7])
TOTAL = 20000
RECORDS = ('events.jsonl', 'milestones.json', 'run-config.json', 'status.json')
INITIAL_FILES = ('lm.pt', 'hypernet/config.json', 'hypernet/model.safetensors', 'optimizer.pt')   # as in the launcher
refused = 0


def ok(text):
    print('  ok      ' + text)


def refuse(text):
    global refused
    refused += 1
    print('  REFUSE  ' + text)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


step, estimate = -1, -1.0
try:
    # 1. status.json: the job stopped on purpose, before the end
    status = json.loads((run / 'status.json').read_text())
    stage, step = status.get('stage'), status.get('step')
    if stage == 'stopped' and isinstance(step, int) and 0 < step < TOTAL and 'error' not in status:
        ok('status.json: stopped at update %d of %d' % (step, TOTAL))
    else:
        refuse('status.json: stage %r at step %r (need "stopped", 0 < step < %d, no error)' % (stage, step, TOTAL))
        step = step if isinstance(step, int) else -1

    # 2. events.jsonl: whole rows, every update exactly once, and its last row is the row in status.json
    data = (run / 'events.jsonl').read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    train = [row for row in rows if row.get('stage') == 'train']
    if not data.endswith(b'\n'):
        refuse('events.jsonl does not end with a whole row')
    elif rows[-1] != status:
        refuse('the last row of events.jsonl is not the row in status.json')
    elif [row['step'] for row in train] != list(range(1, step + 1)):
        refuse('events.jsonl does not hold updates 1..%d exactly once each' % step)
    elif any(row.get('stage') == 'failed' for row in rows):
        refuse('events.jsonl holds a "failed" row')
    else:
        ok('events.jsonl: updates 1..%d once each, last row equals status.json, no failed row' % step)

    # 3. the newest full restart is the stopped update, and its files match its manifest (the launcher checks the same)
    full = sorted(path for path in run.glob('step-*') if (path / 'state.pt').is_file())
    latest = full[-1] if full else None
    if latest is None or latest.name != 'step-%06d' % step:
        refuse('the newest full restart is %s, not step-%06d' % (latest.name if latest else None, step))
    else:
        manifest = json.loads((latest / 'manifest.json').read_text())
        present = sorted(str(path.relative_to(latest)) for path in latest.rglob('*') if path.is_file())
        if manifest.get('kind') != 'full_restart_checkpoint' or manifest.get('step') != step:
            refuse('%s: manifest says kind %r, step %r' % (latest.name, manifest.get('kind'), manifest.get('step')))
        elif present != sorted(list(manifest['files']) + ['manifest.json']):
            refuse('%s holds %s, the manifest lists %s' % (latest.name, present, sorted(manifest['files'])))
        else:
            wrong = [name for name, record in manifest['files'].items()
                     if (latest / name).stat().st_size != record['bytes'] or sha256(latest / name) != record['sha256']]
            if wrong:
                refuse('%s: size or SHA-256 differs from the manifest: %s' % (latest.name, wrong))
            else:
                ok('%s: full restart, %d files, every size and SHA-256 equals the manifest' % (latest.name, len(present)))

    # 4. the run folder holds its record files and nothing unexpected (an unfinished save, a replay archive, a newer step)
    known = set(RECORDS) | {'.run.lock'}
    steps = [path for path in run.iterdir() if path.is_dir() and re.fullmatch(r'step-\d{6}', path.name)]
    extra = sorted(path.name for path in run.iterdir() if path.name not in known and path not in steps)
    newer = sorted(path.name for path in steps if int(path.name[5:]) > step)
    missing = [name for name in RECORDS if not (run / name).is_file()]
    if extra or newer or missing:
        refuse('run folder: unexpected entries %s, missing record files %s' % (extra + newer, missing))
    else:
        ok('run folder: %d step folders and the %d record files, nothing unexpected' % (len(steps), len(RECORDS)))

    # 5. the identity the launcher will compute equals run-config.json (else --resume fails and marks the run failed)
    import anytok_online
    sys.path.insert(0, str(clone / 'scripts'))
    import run_raw_bpb_training
    config = json.loads((run / 'run-config.json').read_text())
    launcher = clone / 'scripts/run_online_tokenizer_training.py'
    files = run_raw_bpb_training.source_files()
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sorted(files.items())}
    revision = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    code = parent / ('.raw-bpb-code-' + revision[:16])
    now = dict(launcher=sha256(launcher), sources={name: sha256(launcher.with_name(name)) for name in config['sources']},
               generator=[sha256(anytok_online.__file__), sha256(anytok_online.anytok_online_native.__file__)])
    different = [key for key, value in now.items() if config.get(key) != value]
    staged_wrong = [name for name in hashes if not (code / name).is_file()
                    or hashlib.sha256((code / name).read_bytes()).hexdigest() != hashes[name]] if code.is_dir() else ['(folder missing)']
    manifest_text = json.dumps(hashes, indent=2, sort_keys=True) + '\n'
    if different:
        refuse('run identity differs from run-config.json in: %s' % different)
    elif staged_wrong:
        refuse('staged trainer code %s differs from the clone: %s' % (code.name, staged_wrong[:5]))
    elif hashlib.sha256(manifest_text.encode()).hexdigest() != config.get('trainer') or sha256(code / 'source-manifest.json') != config.get('trainer'):
        refuse('the staged trainer manifest does not hash to run-config.json\'s "trainer"')
    elif config.get('smoke') is not False:
        refuse('run-config.json is a smoke run')
    else:
        ok('identity: launcher, %d source files, generator (2 files) and staged trainer (%s, %d files) equal run-config.json'
           % (len(config['sources']), code.name, len(hashes)))

    # 6. the job log of the stopped job: its last line is the row in status.json, and it holds no traceback
    text = log.read_bytes()
    lines = text.splitlines()
    try:
        tail = json.loads(lines[-1])
    except ValueError:
        tail = None
    if b'Traceback' in text:
        refuse('%s holds a traceback' % log.name)
    elif tail != status:
        refuse('the last line of %s is not the row in status.json' % log.name)
    else:
        ok('%s: last line equals status.json, no traceback' % log.name)

    # 7. the initial checkpoint the launcher re-verifies at every start is still there, with the sizes in its manifest
    first = json.loads((initial / 'manifest.json').read_text())['files']
    wrong = [name for name in INITIAL_FILES if not (initial / name).is_file() or (initial / name).stat().st_size != first[name]['bytes']]
    if wrong:
        refuse('initial checkpoint: missing or wrong size: %s' % wrong)
    else:
        ok('initial checkpoint: its %d files are present with the sizes in its manifest' % len(INITIAL_FILES))

    # 8. time: wall-clock pace of the last 1,000 updates (saves and milestone checks included)
    if len(train) >= 1001 and 0 < step < TOTAL:
        at = lambda row: datetime.fromisoformat(row['at_utc'])
        pace = (at(train[-1]) - at(train[-1001])).total_seconds() / 1000
        seconds = (TOTAL - step) * pace + 300
        estimate = seconds / 3600
        hours, minutes, secs = (int(part) for part in limit_text.split(':'))
        limit = hours * 3600 + minutes * 60 + secs
        if estimate > max_hours:
            refuse('%d updates left at %.2f s each need about %.2f h, more than the %.1f h the user approved' % (TOTAL - step, pace, estimate, max_hours))
        elif seconds * 1.25 > limit - 300:
            refuse('about %.2f h needed; a limit of %s leaves less than a quarter spare before the stop signal' % (estimate, limit_text))
        else:
            ok('%d updates left at %.2f s each: about %.2f h (limit %s; approved up to %.1f h)' % (TOTAL - step, pace, estimate, limit_text, max_hours))
    else:
        refuse('cannot estimate the time left')
except Exception as exc:                                    # an unreadable file is a refusal, never a submission
    refuse('a check could not run: %s: %s' % (type(exc).__name__, exc))
print('##FACTS %d %d %.3f' % (refused, step, estimate))
