"""Read-only gates for resume_regret_run.sh: is the gap-reward online run in a state that a --resume job can continue?

  python resume_regret_gates.py CLONE RUN_FOLDER PARENT_OF_RUN PREVIOUS_JOB_LOG TIME_LIMIT MAX_HOURS INITIAL_CHECKPOINT STATE RECEIPTS STOP_AFTER

STOP_AFTER is the update the next job is told to stop after (the launcher's --stop-after; 20000 is the end of the run).
It must be on the run's own save schedule (a multiple of 500) and after the restart. The time gate counts the updates
from the restart to it, at the pace of the previous job's own last updates.

STATE says how the previous job ended. The caller chooses it; these gates never guess it.
  clean    the job stopped on purpose: status "stopped", a full restart at the stopped update, no newer step folder.
           The run folder may also hold what an earlier resume after a kill left behind, in exactly the launcher's
           shape: superseded/ with only after-NNNNNN-* archives of the replaced events.jsonl and step folders, and at
           most one unfinished save (.writing-*) per archive. The launcher never reads them; nothing here opens the
           saves, moves or deletes any of it.
  timeout  Slurm killed the job at its time limit: status "train" at the last logged update L, and the newest full
           restart R < L is where the killed job's schedule put its last one. --resume will move every step folder
           after R into superseded/ and keep only the rows up to R in events.jsonl, so each of those folders must be a
           weights-only save that matches its manifest and has an upload receipt in RECEIPTS proving the Hub copy was
           verified, and RECEIPTS must hold a receipt for the four record files exactly as they are now. Each receipt
           must be for the run's own place on the Hub (online-regret-20k/<folder>, or online-regret-20k for the
           records), and all of them must name the same repository. The killed job's unfinished save (one .writing-*
           folder) must be there; it is never opened, moved or deleted.
RECEIPTS is read in the timeout state only.

Prints one line per gate ("  ok      ..." or "  REFUSE  ...") and a last line
"##FACTS <refusals> <restart update> <hours> <last logged update>". In the clean state both updates are the stopped one.
It reads files only; it writes nothing.

Covered, from what scripts/run_online_tokenizer_training.py does on --resume: the run identity against run-config.json
(launcher, source files, generator, staged trainer code), the newest full restart (kind, step, every file's size and
SHA-256), an event log that the replay step can read, the step folders the replay step would move, an update to resume
from before the last, an update to stop after that the launcher accepts and that lies on its save schedule. Not covered here: the SHA-256 of the input files and of the initial checkpoint (sizes only),
loading state.pt, the optimizer check, the GPU. The launcher does those itself at the start of the job.
"""
import hashlib, json, os, re, sys
from datetime import datetime
from pathlib import Path

if len(sys.argv) != 11 or sys.argv[8] not in ('clean', 'timeout'):
    sys.exit('usage: resume_regret_gates.py CLONE RUN PARENT LOG LIMIT MAX_HOURS INITIAL clean|timeout RECEIPTS STOP_AFTER')
clone, run, parent, log = (Path(value) for value in sys.argv[1:5])
limit_text, max_hours, initial = sys.argv[5], float(sys.argv[6]), Path(sys.argv[7])
mode, receipts, stop_text = sys.argv[8], Path(sys.argv[9]), sys.argv[10]
TOTAL = 20000
FULL_EVERY = 2000                                                   # FULL_SAVE_EVERY in the launcher
WEIGHTS_EVERY = 500                                                 # WEIGHT_SAVE_EVERY in the launcher
PACE_UPDATES = (200, 1000)                                          # the fewest and the most intervals between updates the pace is taken over
PACE_FLOOR = 1.0                                                    # seconds per update; the run's fastest updates (32k vocabulary) take about 2 s
ARCHIVE_NAME = re.compile(r'after-(\d{6})-[a-z0-9_]{8}')            # the launcher's mkdtemp(prefix='after-NNNNNN-')
LOADING = 'Loading Uniform student and optimizer'                   # the row the launcher writes when a job starts
FULL, WEIGHTS = 'full_restart_checkpoint', 'weights_only_checkpoint'
HUB_PREFIX = 'online-regret-20k'                                    # the uploader's --prefix for this run
STEP_NAME = re.compile(r'step-\d{6}')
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


def check_save(folder, kind, number):
    """(manifest, files present, problem). problem is None when the folder is a save of this kind and update whose files
    are exactly its manifest's plus manifest.json, each with the manifest's size and SHA-256 (the launcher's check)."""
    manifest = json.loads((folder / 'manifest.json').read_text())
    present = sorted(str(path.relative_to(folder)) for path in folder.rglob('*') if path.is_file())
    if manifest.get('kind') != kind or manifest.get('step') != number:
        return manifest, len(present), '%s: manifest says kind %r, step %r' % (folder.name, manifest.get('kind'), manifest.get('step'))
    if present != sorted(list(manifest['files']) + ['manifest.json']):
        return manifest, len(present), '%s holds %s, the manifest lists %s' % (folder.name, present, sorted(manifest['files']))
    wrong = [name for name, record in manifest['files'].items()
             if (folder / name).stat().st_size != record['bytes'] or sha256(folder / name) != record['sha256']]
    if wrong:
        return manifest, len(present), '%s: size or SHA-256 differs from the manifest: %s' % (folder.name, wrong)
    return manifest, len(present), None


def read_receipt(name):
    """(receipt, problem): an upload receipt from the receipts folder, or why there is none that can be used."""
    path = receipts / name
    if not path.is_file():
        return None, 'no receipt %s in %s' % (name, receipts)
    try:
        receipt = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return None, 'receipt %s cannot be read: %s: %s' % (name, type(exc).__name__, exc)
    if not isinstance(receipt, dict):
        return None, 'receipt %s is not a JSON object' % name
    return receipt, None


def verified(receipt):
    value = receipt.get('verified_at_utc')
    return isinstance(value, str) and value.strip() != ''


def same_files(receipt, wanted):
    """The receipt's "files" map, with its "<path_in_repo>/" prefix removed, names exactly the files in wanted
    ({name: (bytes, sha256)}) with the same bytes and SHA-256."""
    prefix, files = receipt.get('path_in_repo'), receipt.get('files')
    if not isinstance(prefix, str) or not prefix or not isinstance(files, dict):
        return False
    if not all(isinstance(key, str) and key.startswith(prefix + '/') for key in files):
        return False
    listed = {key[len(prefix) + 1:]: value for key, value in files.items()}
    return set(listed) == set(wanted) and all(
        isinstance(listed[name], dict) and listed[name].get('bytes') == size and listed[name].get('sha256') == digest
        for name, (size, digest) in wanted.items())


restart, last, estimate = -1, -1, -1.0
try:
    # 1. status.json: the job stopped on purpose (clean), or was killed during training (timeout), before the end
    status = json.loads((run / 'status.json').read_text())
    stage, last = status.get('stage'), status.get('step')
    want = 'stopped' if mode == 'clean' else 'train'
    if stage == want and isinstance(last, int) and 0 < last < TOTAL and 'error' not in status:
        ok('status.json: stopped at update %d of %d' % (last, TOTAL) if mode == 'clean'
           else 'status.json: the killed job last logged update %d of %d (stage "train")' % (last, TOTAL))
    else:
        refuse('status.json: stage %r at step %r (need "%s", 0 < step < %d, no error)' % (stage, last, want, TOTAL))
        last = last if isinstance(last, int) else -1
    if mode == 'clean':
        restart = last

    # 2. events.jsonl: whole rows, every update exactly once, and its last row is the row in status.json
    data = (run / 'events.jsonl').read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    train = [row for row in rows if row.get('stage') == 'train']
    if not data.endswith(b'\n'):
        refuse('events.jsonl does not end with a whole row')
    elif rows[-1] != status:
        refuse('the last row of events.jsonl is not the row in status.json')
    elif [row['step'] for row in train] != list(range(1, last + 1)):
        refuse('events.jsonl does not hold updates 1..%d exactly once each' % last)
    elif any(row.get('stage') == 'failed' for row in rows):
        refuse('events.jsonl holds a "failed" row')
    else:
        ok('events.jsonl: updates 1..%d once each, last row equals status.json, no failed row' % last)

    # 3. the full restart the launcher will take (the newest folder holding state.pt), and its files against its manifest
    full = sorted(path for path in run.glob('step-*') if (path / 'state.pt').is_file())
    latest = full[-1] if full else None
    if mode == 'clean':
        if latest is None or latest.name != 'step-%06d' % last:
            refuse('the newest full restart is %s, not step-%06d' % (latest.name if latest else None, last))
        else:
            _, count, problem = check_save(latest, FULL, last)
            if problem:
                refuse(problem)
            else:
                ok('%s: full restart, %d files, every size and SHA-256 equals the manifest' % (latest.name, count))
    else:
        # The killed job saved a full restart every FULL_EVERY updates after its own start and never finished its stop
        # save, so the newest one must be the last of those (or the update the job started from, if that is later).
        starts = [row.get('step') for row in rows if row.get('stage') == LOADING]
        began = starts[-1] if starts and isinstance(starts[-1], int) else None
        if latest is not None and STEP_NAME.fullmatch(latest.name):
            restart = int(latest.name[5:])
        if began is None:
            refuse('events.jsonl has no "%s" row, so the killed job\'s start and last full restart are unknown' % LOADING)
        elif latest is None or restart != max(began, last - last % FULL_EVERY):
            refuse('the newest full restart is %s; the killed job started at update %d and saved a full restart every %d '
                   'updates, so its last one up to update %d should be step-%06d'
                   % (latest.name if latest else None, began, FULL_EVERY, last, max(began, last - last % FULL_EVERY)))
        elif not 0 < restart < last:
            refuse('the newest full restart, %s, does not lie between update 0 and update %d' % (latest.name, last))
        else:
            _, count, problem = check_save(latest, FULL, restart)
            if problem:
                refuse(problem)
            else:
                ok('%s: full restart, %d files, every size and SHA-256 equals the manifest; --resume restarts here'
                   % (latest.name, count))

    known = set(RECORDS) | {'.run.lock'}
    entries = list(run.iterdir())
    steps = [path for path in entries if path.is_dir() and STEP_NAME.fullmatch(path.name)]
    missing = [name for name in RECORDS if not (run / name).is_file()]
    if mode == 'clean':
        # 4. the run folder holds its record files and nothing unexpected (an unfinished save, a replay archive, a newer
        #    step). One thing is expected besides: what an earlier resume after a kill at the time limit left behind, and
        #    only in the launcher's own shape. That is superseded/ holding nothing but after-NNNNNN-* archives from before
        #    this stop, each holding nothing but the replaced events.jsonl and step folders after update NNNNNN, and at
        #    most one unfinished save (.writing-*) per archive. Anything else about them is unexpected, as before.
        real = lambda path: path.is_dir() and not path.is_symlink()
        writing = sorted(path.name for path in entries if path.name.startswith('.writing-') and real(path))
        archives, superseded = [], run / 'superseded'
        shaped = real(superseded)
        for path in sorted(superseded.iterdir()) if shaped else []:
            match = ARCHIVE_NAME.fullmatch(path.name)
            inside = list(path.iterdir()) if match and real(path) and int(match.group(1)) < last else []
            if inside and all((item.name == 'events.jsonl' and item.is_file() and not item.is_symlink())
                              or (STEP_NAME.fullmatch(item.name) and real(item) and int(item.name[5:]) > int(match.group(1)))
                              for item in inside):
                archives.append(path.name)
            else:
                shaped = False
        left = set(writing) | {'superseded'} if shaped and archives and len(writing) <= len(archives) else set()
        extra = sorted(path.name for path in entries if path.name not in known and path not in steps and path.name not in left)
        newer = sorted(path.name for path in steps if int(path.name[5:]) > last)
        if extra or newer or missing:
            refuse('run folder: unexpected entries %s, missing record files %s' % (extra + newer, missing))
        elif left:
            ok('run folder: %d step folders and the %d record files; left by an earlier resume after a kill and not touched: %s'
               % (len(steps), len(RECORDS), ', '.join(['superseded/' + name for name in archives] + writing)))
        else:
            ok('run folder: %d step folders and the %d record files, nothing unexpected' % (len(steps), len(RECORDS)))
    else:
        # 4a. every step folder the replay will move is a weights-only save of the killed job, intact, verified on the Hub
        above = sorted(path.name for path in steps if int(path.name[5:]) > last)
        if above:
            refuse('step folders after the last logged update %d: %s' % (last, above))
        after = sorted(path for path in steps if restart < int(path.name[5:]) <= last) if restart > 0 else []
        repos = []                                                  # the repository each usable step receipt names
        for folder in after:
            number = int(folder.name[5:])
            if os.path.lexists(folder / 'state.pt'):
                refuse('%s holds state.pt: a full restart after step-%06d' % (folder.name, restart))
                continue
            manifest, count, problem = check_save(folder, WEIGHTS, number)
            if problem:
                refuse(problem)
                continue
            receipt, problem = read_receipt(folder.name + '.json')
            if problem is None:
                if receipt.get('step') != number:
                    problem = 'its receipt is for update %r' % (receipt.get('step'),)
                elif not verified(receipt):
                    problem = 'its receipt has no verified_at_utc'
                elif receipt.get('path_in_repo') != '%s/%s' % (HUB_PREFIX, folder.name):
                    problem = 'its receipt is for %r on the Hub, not %s/%s' % (receipt.get('path_in_repo'), HUB_PREFIX, folder.name)
                elif not isinstance(receipt.get('repo'), str) or not receipt['repo']:
                    problem = 'its receipt names no repository'
                elif receipt.get('manifest_sha256') != sha256(folder / 'manifest.json'):
                    problem = "its receipt's manifest_sha256 is not the SHA-256 of its manifest.json"
                elif not same_files(receipt, {name: (record['bytes'], record['sha256']) for name, record in manifest['files'].items()}):
                    problem = "its receipt's files differ from its manifest's (names, sizes or SHA-256)"
            if problem:
                refuse('%s: %s' % (folder.name, problem))
            else:
                repos.append(receipt['repo'])
                ok('%s: weights only, %d files, every size and SHA-256 equals the manifest; the Hub copy was verified at %s'
                   % (folder.name, count, receipt['verified_at_utc']))
        if restart > 0 and not after and not above:
            ok('no step folder after step-%06d' % restart)

        # 4b. the four record files, exactly as they are now, were verified on the Hub (the replay rewrites three of them)
        receipt, problem = read_receipt('records-ended-%06d.json' % last)
        if problem is None:
            if missing:
                problem = 'record files missing from the run folder: %s' % missing
            elif receipt.get('step') != last:
                problem = 'it is for update %r, not %d' % (receipt.get('step'), last)
            elif receipt.get('stage') != 'train':
                problem = 'it is for stage %r, not "train"' % (receipt.get('stage'),)
            elif not verified(receipt):
                problem = 'it has no verified_at_utc'
            elif receipt.get('path_in_repo') != HUB_PREFIX:
                problem = 'it is for %r on the Hub, not %s' % (receipt.get('path_in_repo'), HUB_PREFIX)
            elif not isinstance(receipt.get('repo'), str) or not receipt['repo']:
                problem = 'it names no repository'
            elif any(repo != receipt['repo'] for repo in repos):
                problem = 'it and the receipts of the step folders do not all name the same repository'
            elif not same_files(receipt, {name: ((run / name).stat().st_size, sha256(run / name)) for name in RECORDS}):
                problem = 'its files differ from the record files now in the run folder (names, sizes or SHA-256)'
        if problem:
            refuse('records receipt: %s' % problem)
        else:
            ok('records-ended-%06d.json: the %d record files as they are now; the Hub copy was verified at %s'
               % (last, len(RECORDS), receipt['verified_at_utc']))

        # 4c. the run folder: record files, step folders and exactly one unfinished save, which nothing here touches
        writing = sorted(path.name for path in entries
                         if path.name.startswith('.writing-') and path.is_dir() and not path.is_symlink())
        extra = sorted(path.name for path in entries if path.name not in known and path not in steps and path.name not in writing)
        if extra or missing or len(writing) != 1:
            refuse('run folder: unexpected entries %s, missing record files %s, unfinished saves %s (need exactly one .writing-* folder)'
                   % (extra, missing, writing))
        else:
            ok('run folder: %d step folders, the %d record files and one unfinished save, %s, left as it is'
               % (len(steps), len(RECORDS), writing[0]))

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

    # 6. the job log of the previous job: it holds no traceback, and the trainer's last row in it is the row in
    #    status.json (clean: that row is its very last line; timeout: Slurm's lines about the time limit may follow it)
    text = log.read_bytes()
    lines = text.splitlines()
    if mode == 'clean':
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
    else:
        tail, after_tail = None, 0
        for line in reversed(lines):
            try:
                value = json.loads(line)
            except ValueError:
                value = None
            if isinstance(value, dict):
                tail = value
                break
            after_tail += 1
        if b'Traceback' in text:
            refuse('%s holds a traceback' % log.name)
        elif tail != status:
            refuse('the last JSON row of %s is not the row in status.json' % log.name)
        else:
            ok('%s: its last JSON row equals status.json (%d other lines after it), no traceback' % (log.name, after_tail))

    # 7. the initial checkpoint the launcher re-verifies at every start is still there, with the sizes in its manifest
    first = json.loads((initial / 'manifest.json').read_text())['files']
    wrong = [name for name in INITIAL_FILES if not (initial / name).is_file() or (initial / name).stat().st_size != first[name]['bytes']]
    if wrong:
        refuse('initial checkpoint: missing or wrong size: %s' % wrong)
    else:
        ok('initial checkpoint: its %d files are present with the sizes in its manifest' % len(INITIAL_FILES))

    # 8. time: the updates from the restart to the update the job stops after (the end of the run unless the caller named
    #    an earlier one), at the wall-clock pace of the previous job's own last updates, at most 1,000 of them (the
    #    saves and held-out checks between them included), plus 300 s to start and to write the last save. Only rows
    #    logged since the previous job started count: the rows before them are another job's, hours or days earlier.
    #    A pace under PACE_FLOOR is not this run's (its timestamps are wrong), so it gives no estimate.
    target = int(stop_text) if re.fullmatch(r'[1-9][0-9]{2,4}', stop_text) else -1
    started = max((index for index, row in enumerate(rows) if row.get('stage') == LOADING), default=-1)
    own = [row for row in rows[started + 1:] if row.get('stage') == 'train']
    span = min(PACE_UPDATES[1], len(own) - 1)
    at = lambda row: datetime.fromisoformat(row['at_utc'])
    pace = (at(own[-1]) - at(own[-1 - span])).total_seconds() / span if span >= PACE_UPDATES[0] else -1.0
    if not (pace >= PACE_FLOOR and 0 < restart < TOTAL and (mode == 'clean' or restart < last)):
        refuse('cannot estimate the time left')
    elif target % WEIGHTS_EVERY or not restart < target <= TOTAL:
        refuse('the update to stop after, %s, must be a multiple of %d after the restart at update %d and at most %d'
               % (stop_text, WEIGHTS_EVERY, restart, TOTAL))
    else:
        seconds = (target - restart) * pace + 300
        estimate = seconds / 3600
        hours, minutes, secs = (int(part) for part in limit_text.split(':'))
        limit = hours * 3600 + minutes * 60 + secs
        left = ('%d updates left' % (TOTAL - restart) if mode == 'clean'
                else '%d updates from the restart at %d' % (TOTAL - restart, restart))
        if target < TOTAL:
            left = '%d updates from the restart at %d to the stop after update %d' % (target - restart, restart, target)
        if estimate > max_hours:
            refuse('%s at %.2f s each need about %.2f h, more than the %.1f h the user approved' % (left, pace, estimate, max_hours))
        elif seconds * 1.25 > limit - 300:
            refuse('about %.2f h needed; a limit of %s leaves less than a quarter spare before the stop signal' % (estimate, limit_text))
        else:
            ok('%s at %.2f s each: about %.2f h (limit %s; approved up to %.1f h)' % (left, pace, estimate, limit_text, max_hours))
except Exception as exc:                                   # an unreadable file is a refusal, never a submission
    refuse('a check could not run: %s: %s' % (type(exc).__name__, exc))
print('##FACTS %d %d %.3f %d' % (refused, restart, estimate, last))
