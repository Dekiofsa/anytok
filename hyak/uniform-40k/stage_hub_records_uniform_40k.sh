#!/bin/bash
# Stage the small files of the Uniform continuation (updates 20,000 to 40,000) for the Hub, once the run is complete:
# the folder's README.md and SOURCE.json, the run's record files, the Python packages, the job logs and Slurm's records,
# the scripts as run, and the checkpoint uploader's log, options and receipts. The account name is replaced by <user>
# in every file that is not an exact copy. It also checks the new root README of the repository, which is published by
# a separate command. It writes ONE new folder, $W/hf-extra, and changes nothing else; it uploads nothing.
# scripts/publish_online_run_tail.py then publishes the folder with --extra (NEXT 1), in one commit under uniform-40k/,
# and afterwards, in a command of its own, the root README with --root-readme (NEXT 2). The last two lines printed say
# how (dry run first).
#
#   bash stage_hub_records_uniform_40k.sh "TRAINJOB1 TRAINJOB2 ..." [-]
#
# TRAINJOBs are the run's training jobs, in order (572725 572878 if nothing went wrong). With "-" as the second
# argument it reads more strings that must not be published from standard input, one per line (an e-mail address, a
# real name), so that they never appear in a command line or in a file. The account holder's name from the cluster's
# user record (getent) is searched for as well: the whole name and each word of four or more letters.
#
# Before it, put four files into $W/hf-texts/:
#   README.md, SOURCE.json     the folder's texts
#   root-README.md             the new root README.md of the repository
#   root-README.base.md        the root README.md as it is on the Hub now (its SHA-256 is pinned below, ROOT_BASE)
# With {{...}} placeholders still in the texts it refuses, but first prints the run's facts, which give their values.
#
# Layout of $W/hf-extra:
#   README.md, SOURCE.json                     from $W/hf-texts/
#   metadata/events.jsonl, status.json, run_config.modal.json, initial_eval.json, heldout_tokenizers.json
#                                              exact copies from run/
#   metadata/run_config.json                   from run/, the account name replaced
#   requirements-freeze.txt                    from $P/anytok-data/env/train.freeze.txt, masked
#   records/jobs/                              train-<job>.log for each training job, smoke-572737.log,
#                                              eval20000-572061.log, eval20000-without-memory-fix-572068.log, sacct.txt,
#                                              submissions.jsonl, all masked
#   records/code/                              the seven scripts as run, from kit/, and kit.sha256
#   records/hf-upload/                         upload-uniform-40k.log (masked), options.json, receipts.json
# The run's files sit under metadata/ (as in regret-rl-20k/) because publish_online_run_tail.py --extra refuses a file
# named events.jsonl or status.json at the top of the folder, where the looping uploader's record files would land.
# The root README is not staged: it is checked where it is, and NEXT 2 checks its SHA-256 before it publishes it.
#
# It refuses (exit 1, with the reason) when:
#   - the folder exists already, or one of the four texts or a file to stage is missing;
#   - run/status.json does not say stage complete at step 40000; run/step-040000/manifest.json is missing or not a full
#     restart; the uploader did not end with exit=0, or its receipts are not exactly step-020500 to step-040000 (each for
#     its own folder and manifest), or a refused-*.json marker exists; a training job is not COMPLETED 0:0 in sacct;
#   - run/heldout_tokenizers.json, initial_eval.json or run_config.modal.json differs from the upstream author's file
#     (its SHA-256 is not the one the wrapper pins);
#   - the training jobs given are not, in order, the jobs of logs/submissions.jsonl whose kind starts with "train";
#   - run/events.jsonl is not what the README says: the handoff row first; then train rows for updates 20,001 to
#     40,000, once each and in order; eval and checkpoint rows at every multiple of 500 and where a job stopped, once
#     each, every eval row with two results; one paused_at row per training job, the last row at 40,000 and every
#     earlier one off the 500 grid (so that job's stop save was not kept); no row of another stage;
#   - a job's log does not hold the paused_at row where it stopped, or a job before the last does not say
#     stop_timer_fired (it stopped itself on its timer);
#   - a text still holds "{{", SOURCE.json is not a JSON object, root-README.base.md is not the pinned root README,
#     root-README.md changes more than the opening paragraph, one table row after the online-regret-20k/ row and one
#     new section at the end, or README.md or root-README.md does not name every training job and every update where a
#     job stopped before the end (as 37,468), README.md the first job's start and the last job's end as Slurm gives them
#     (as "2026-12-06 at 02:52"), and root-README.md the days of the run (as "2026-12-06 to 07");
#   - a script in kit/ holds the account name;
#   - a staged file or path, or the root README, holds the account name (any case), the home path, the holder's name or
#     one of its words, a string from standard input, or something that looks like an e-mail address. The three
#     upstream files, which equal their pinned SHA-256, are searched only for the account name, the home path and
#     e-mail addresses: they are the upstream author's own bytes, and a vocabulary piece may well hold a short word of a
#     name, which no mask could change in an exact copy.
# Every check runs on the bytes in memory, and the folder is written only after all of them have passed (under a
# temporary name next to it, then renamed), so a refusal leaves nothing behind. The output never shows a private
# string: paths are written as $W/... and $P/..., and a refusal names the file and the kind of string, never the string.
set -euo pipefail
# The two roots. UNIFORM40K_TEST_W and UNIFORM40K_TEST_P are for the mock test only (test_stage_hub_records_mock.py);
# on the cluster leave them unset. UNIFORM40K_TEST_PINNED (JSON, file name to SHA-256) replaces pinned hashes for the
# mock test's made-up files; it is read only together with UNIFORM40K_TEST_W.
W=${UNIFORM40K_TEST_W:-/gpfs/scrubbed/$USER/anytok-uniform-40k}
P=${UNIFORM40K_TEST_P:-/gpfs/projects/stf/$USER}
PINNED=
[ -z "${UNIFORM40K_TEST_W:-}" ] || PINNED=${UNIFORM40K_TEST_PINNED:-}
PY=$P/anytok-data/env/train/bin/python
usage() { echo 'usage: bash stage_hub_records_uniform_40k.sh "TRAINJOB1 TRAINJOB2 ..." [-]'; exit 3; }
{ [ "$#" -eq 1 ] || { [ "$#" -eq 2 ] && [ "$2" = "-" ]; }; } || usage
[[ "$1" =~ ^[0-9]+(\ [0-9]+)*$ ]] || usage
[ -x "$PY" ] || { echo 'REFUSED: $P/anytok-data/env/train/bin/python is missing'; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1

IFS= read -r -d '' STAGE <<'EOF' || true
import hashlib, json, os, re, subprocess, sys, tempfile

W, P, JOBS, DASH, TEST_PINS = sys.argv[1:6]
USER, HOME = os.environ.get('USER', ''), os.environ.get('HOME', '')
OUT, TEXTS = os.path.join(W, 'hf-extra'), os.path.join(W, 'hf-texts')
REPO, PREFIX, START, TOTAL, FIRST, EVERY, KEEP = 'Dekiofsa/RLtokenizers', 'uniform-40k', 20000, 40000, 20500, 500, 2000
FULL, WEIGHTS = 'full_restart_checkpoint', 'weights_only_checkpoint'
FULL_FILES = {'hypernet/config.json', 'hypernet/model.safetensors', 'lm.pt', 'optimizer.pt', 'state.pt'}
CHECKS = (('572061', 'eval-572061.out', 'eval20000-572061.log'),
          ('572068', 'eval-nofix-572068.out', 'eval20000-without-memory-fix-572068.log'),
          ('572737', 'smoke-572737.out', 'smoke-572737.log'))
EXACT = ('events.jsonl', 'status.json', 'run_config.modal.json', 'initial_eval.json', 'heldout_tokenizers.json')
# The upstream author's run files as they stood at update 20,000: the wrapper's pins (RUN_FILE_SHA256 and
# SOURCE_RUN_CONFIG_SHA256 in resume_uniform_40k.py), which every job checked at its start. The same
# heldout_tokenizers.json is public in regret-rl-20k/metadata/ already.
UPSTREAM = {'heldout_tokenizers.json': 'f2731fdda25480376cae15e6e8902d8dd3f3884d9c2463d2c1d394714325b6dd',
            'initial_eval.json': '3a817a3b11d64203c236b9fb8af9c5d6a0c1a592c160f4e5e5afd4f3d74d1c69',
            'run_config.modal.json': '794c45ad0a11a76363ee10b947a6c3fdc615a2b0c9a1ea725f3843f7f497a210'}
# The repository's root README.md as it is on the Hub now: the base of hf-texts/root-README.md, and the value of
# --expect-root-sha256 in NEXT 2.
ROOT_BASE = '4679671e69899e17f577802b57bbde369862c88a15f64ec5154a9fc87486fd13'
PINS = dict(UPSTREAM, **{'root-README.base.md': ROOT_BASE})
if TEST_PINS:
    PINS.update(json.loads(TEST_PINS))
KIT = ('eval_nofix.py', 'job_eval_nofix.sh', 'job_smoke.sh', 'job_uniform40k.sh', 'resume_uniform_40k.py',
       'start_upload_uniform_40k.sh', 'upload_online_run_checkpoints.py')
COLUMNS = 'JobID,JobName,Account,QOS,Partition,State,ExitCode,Submit,Start,End,Elapsed,Timelimit,NodeList,AllocTRES'
EMAIL = re.compile(rb'[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}')
TIME = re.compile(r'^([0-9]{4}-[0-9]{2}-[0-9]{2})T([0-9]{2}:[0-9]{2}):[0-9]{2}$')
NEEDLES = []            # (what it is, the string): searched in every staged file and path, case ignored; never printed
# not searched in the upstream author's files (see UPSTREAM)
NAME_KINDS = ("the account holder's name", "a word of the account holder's name", 'a string given on standard input')


def scrub(text):
    """Text as it may be printed: the two roots as $W and $P, and no private string."""
    text = str(text).replace(W, '$W').replace(P, '$P')
    if HOME:
        text = text.replace(HOME, '$HOME')
    for what, needle in sorted(NEEDLES, key=lambda pair: -len(pair[1])):
        text = re.sub(re.escape(needle), '<user>' if what == 'the account name' else '<private>', text, flags=re.I)
    return text


def say(line):
    print(scrub(line), flush=True)


def refuse(why):
    say('REFUSED: ' + why)
    sys.exit(1)


def label(path):
    return scrub(path)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def number(step):
    return '{:,}'.format(step)


SOURCES = {}            # path: SHA-256 of the bytes read, checked again before anything is written


def read(path):
    if not os.path.isfile(path):
        refuse('%s is missing' % label(path))
    with open(path, 'rb') as stream:
        data = stream.read()
    SOURCES[path] = sha256(data)
    return data


def read_json(path):
    try:
        return json.loads(read(path).decode('utf-8'))
    except ValueError:
        refuse('%s is not JSON' % label(path))


def mask(data):
    return re.sub(re.escape(USER.encode()), b'<user>', data, flags=re.I)


def root_problem(base, new):
    """None when new is base with exactly these changes: another opening paragraph (the third line), one table row
    right after the online-regret-20k/ row, and one section "## `uniform-40k/`" at the end."""
    try:
        old, now = base.decode('utf-8').split('\n'), new.decode('utf-8').split('\n')
    except UnicodeDecodeError:
        return 'is not UTF-8 text'
    if now[-1] != '' or old[-1] != '':
        return 'does not end with a newline'
    old, now = old[:-1], now[:-1]
    rows = [index for index, line in enumerate(old) if line.startswith('| `online-regret-20k/` |')]
    if len(rows) != 1 or len(old) < 4:
        return 'cannot be compared: its base has no single online-regret-20k/ table row'
    row, end = rows[0] + 1, len(old)
    if len(now) < end + 3 or now[:2] != old[:2] or now[3:row] != old[3:row] or now[row + 1:end + 1] != old[row:]:
        return ('changes more than the opening paragraph, one table row after the online-regret-20k/ row and one new '
                'section at the end')
    if now[2] == old[2] or not now[2].strip():
        return 'does not change the opening paragraph (the third line)'
    if not now[row].startswith('| `uniform-40k/` |'):
        return 'does not have the uniform-40k/ table row right after the online-regret-20k/ row'
    if now[end + 1:end + 3] != ['', '## `uniform-40k/`'] or any(line.startswith('#') for line in now[end + 3:]):
        return 'does not end with exactly one new section, "## `uniform-40k/`", after a blank line'
    return None


def main():
    jobs = JOBS.split()
    if len(set(jobs)) != len(jobs) or set(jobs) & {job for job, _, _ in CHECKS}:
        say('usage: bash stage_hub_records_uniform_40k.sh "TRAINJOB1 TRAINJOB2 ..." [-]  (each training job once, '
            'none of %s)' % ' '.join(job for job, _, _ in CHECKS))
        sys.exit(3)
    if not USER:
        refuse('$USER is not set, so the account name cannot be replaced')
    NEEDLES.append(('the account name', USER))
    if HOME and HOME != '/':
        NEEDLES.append(('the home path', HOME))
    if DASH == '-':
        for line in sys.stdin.read().splitlines():
            if line.strip():
                NEEDLES.append(('a string given on standard input', line.strip()))
    holder = ''
    try:
        found = subprocess.run(['getent', 'passwd', USER], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60)
        fields = found.stdout.decode('utf-8', 'replace').split('\n')[0].split(':')
        if found.returncode == 0 and len(fields) > 4:
            holder = fields[4].split(',')[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    if holder:
        NEEDLES.append(("the account holder's name", holder))
        words = set(holder.split()) | set(re.findall(r'[^\W\d_]+', holder))
        for word in sorted(words):
            if len(word) >= 4 and word.casefold() != holder.casefold():
                NEEDLES.append(("a word of the account holder's name", word))
    else:
        say("note: the cluster's user record gives no name for this account, so no name is searched for")

    if os.path.lexists(OUT):
        refuse('$W/hf-extra exists already')

    # ---- the texts, read once here (checked further down, after the run's facts are printed)
    texts = {name: read(os.path.join(TEXTS, name)) for name in ('README.md', 'SOURCE.json', 'root-README.md',
                                                                  'root-README.base.md')}

    # ---- the run is complete (the run's files are read once, here; these bytes are the ones staged)
    run = os.path.join(W, 'run')
    sources = {name: read(os.path.join(run, name)) for name in EXACT + ('run_config.json',)}
    try:
        status = json.loads(sources['status.json'].decode('utf-8'))
    except ValueError:
        refuse('$W/run/status.json is not JSON')
    if not (isinstance(status, dict) and status.get('stage') == 'complete' and type(status.get('step')) is int
            and status.get('step') == TOTAL):
        said = (status.get('stage'), status.get('step')) if isinstance(status, dict) else (None, None)
        refuse("$W/run/status.json does not say stage 'complete' at step %d (it says stage %s at step %s)"
               % (TOTAL, json.dumps(said[0]), json.dumps(said[1])))
    last = read_json(os.path.join(run, 'step-%06d' % TOTAL, 'manifest.json'))
    if not (isinstance(last, dict) and last.get('kind') == FULL and last.get('step') == TOTAL
            and isinstance(last.get('files'), dict) and set(last['files']) == FULL_FILES):
        refuse('$W/run/step-%06d/manifest.json is not the manifest of a full restart at step %d' % (TOTAL, TOTAL))
    wrong = [name for name in sorted(UPSTREAM) if sha256(sources[name]) != PINS[name]]
    if wrong:
        refuse("not the upstream author's file as the wrapper pins it (RUN_FILE_SHA256, SOURCE_RUN_CONFIG_SHA256): %s"
               % ', '.join('$W/run/' + name for name in wrong))

    # ---- the checkpoint uploader ended cleanly and every step folder has its receipt
    state = read(os.path.join(W, 'logs', 'upload-uniform-40k.state')).decode('utf-8', 'replace')
    if not state.startswith('exit=0 at '):
        refuse('the checkpoint uploader has not ended with exit=0 ($W/logs/upload-uniform-40k.state says: %s)'
               % (state.split('\n')[0][:200] or 'nothing'))
    receipts_dir = os.path.join(W, 'upload-receipts', PREFIX)
    if not os.path.isdir(receipts_dir):
        refuse('$W/upload-receipts/%s is missing' % PREFIX)
    names = sorted(os.listdir(receipts_dir))
    markers = [name for name in names if name.startswith('refused-')]
    if markers:
        refuse('the uploader refused something: %s in $W/upload-receipts/%s' % (', '.join(markers), PREFIX))
    want = ['step-%06d.json' % step for step in range(FIRST, TOTAL + 1, EVERY)]
    have = [name for name in names if re.match(r'^step-[0-9]{6}\.json$', name)]
    if have != want:
        missing, extra = sorted(set(want) - set(have)), sorted(set(have) - set(want))
        refuse('the uploader holds %d step receipts, not exactly the %d from step-%06d.json to step-%06d.json '
               '(missing: %s; not expected: %s)' % (len(have), len(want), FIRST, TOTAL, ', '.join(missing) or 'none',
                                                   ', '.join(extra) or 'none'))
    receipts = {}
    for name in want:
        item, step = name[:-5], int(name[5:11])
        receipt = read_json(os.path.join(receipts_dir, name))
        manifest = read(os.path.join(run, item, 'manifest.json'))
        kind = FULL if step % KEEP == 0 else WEIGHTS
        if not (isinstance(receipt, dict) and receipt.get('item') == item and receipt.get('step') == step
                and receipt.get('repo') == REPO and receipt.get('path_in_repo') == '%s/%s' % (PREFIX, item)
                and receipt.get('kind') == kind and receipt.get('verified_at_utc')
                and receipt.get('manifest_sha256') == sha256(manifest)):
            refuse('the receipt %s does not record a verified upload of $W/run/%s to %s/%s as a %s with its '
                   'current manifest.json' % (name, item, PREFIX, item, 'full restart' if kind == FULL else 'weights-only save'))
        receipts[item] = receipt
    options = read(os.path.join(receipts_dir, 'options.json'))

    # ---- everything else that is staged, read once
    logs = os.path.join(W, 'logs')
    freeze = read(os.path.join(P, 'anytok-data', 'env', 'train.freeze.txt'))
    train_logs = {job: read(os.path.join(logs, 'seg-%s.out' % job)) for job in jobs}
    check_logs = {target: read(os.path.join(logs, source)) for _, source, target in CHECKS}
    submissions = read(os.path.join(logs, 'submissions.jsonl'))
    upload_log = read(os.path.join(logs, 'upload-uniform-40k.log'))
    kit = {name: read(os.path.join(W, 'kit', name)) for name in KIT}

    # ---- Slurm's records: one header line and one row per job
    asked = [job for job, _, _ in CHECKS] + jobs
    try:
        done = subprocess.run(['sacct', '-j', ','.join(asked), '-X', '-P', '-o', COLUMNS], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=300)
    except (OSError, subprocess.SubprocessError) as error:
        refuse('sacct could not be run (%s)' % type(error).__name__)
    if done.returncode != 0:
        refuse('sacct failed (exit %d): %s' % (done.returncode, done.stderr.decode('utf-8', 'replace').strip()[:300]))
    sacct = done.stdout
    lines = sacct.decode('utf-8', 'replace').rstrip('\n').split('\n')
    if lines[0] != COLUMNS.replace(',', '|'):
        refuse('sacct printed an unexpected header')
    rows = [line.split('|') for line in lines[1:]]
    ids = [row[0] for row in rows]
    if sorted(ids) != sorted(asked) or any(len(row) != len(lines[0].split('|')) for row in rows):
        refuse('sacct did not give exactly one row for each of the jobs %s (it gave: %s)' % (' '.join(asked), ' '.join(ids) or 'none'))
    for row in rows:
        if row[0] in jobs and (row[5], row[6]) != ('COMPLETED', '0:0'):
            refuse('training job %s is %s %s in sacct, not COMPLETED 0:0' % (row[0], row[5], row[6]))
    slurm = {row[0]: row for row in rows}
    for job in jobs:
        if not (TIME.match(slurm[job][8]) and TIME.match(slurm[job][9])):
            refuse('sacct gives training job %s no plain start and end time (%s, %s)' % (job, slurm[job][8], slurm[job][9]))

    # ---- the training jobs given are every train submission, in order
    submitted = []
    for line_number, line in enumerate(submissions.decode('utf-8', 'replace').split('\n'), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            refuse('$W/logs/submissions.jsonl line %d is not JSON' % line_number)
        if isinstance(row, dict) and str(row.get('kind', '')).startswith('train'):
            submitted.append(str(row.get('job')))
    if submitted != jobs:
        refuse('the training jobs given (%s) are not, in order, the jobs in $W/logs/submissions.jsonl whose kind starts '
               'with "train" (%s)' % (' '.join(jobs), ' '.join(submitted) or 'none'))

    # ---- events.jsonl holds what the README says it holds
    events = sources['events.jsonl']
    if not events.endswith(b'\n'):
        refuse('$W/run/events.jsonl does not end with a newline')
    rows = []
    for line_number, line in enumerate(events.decode('utf-8', 'replace').split('\n')[:-1], 1):
        try:
            row = json.loads(line)
        except ValueError:
            refuse('$W/run/events.jsonl line %d is not JSON' % line_number)
        if not isinstance(row, dict) or type(row.get('step')) is not int:
            refuse('$W/run/events.jsonl line %d is not a row with a step' % line_number)
        rows.append(row)
    if not rows or (rows[0].get('stage'), rows[0].get('step')) != ('execution_migration', START):
        refuse('the first row of $W/run/events.jsonl is not the handoff (stage execution_migration at step %d)' % START)
    stages = {}
    for row in rows[1:]:
        stages.setdefault(row.get('stage'), []).append(row['step'])
    other = sorted(set(stages) - {'train', 'eval', 'checkpoint', 'paused_at'}, key=str)
    if other:
        refuse('$W/run/events.jsonl has rows of stages the README does not describe: %s' % ', '.join(json.dumps(s) for s in other))
    trained = stages.get('train', [])
    if trained != list(range(START + 1, TOTAL + 1)):
        refuse('the train rows of $W/run/events.jsonl are not updates %s to %s, once each and in order (%d rows for %d '
               'updates, from %s to %s)' % (number(START + 1), number(TOTAL), len(trained), len(set(trained)),
                                           min(trained, default='none'), max(trained, default='none')))
    stops = stages.get('paused_at', [])
    if len(stops) != len(jobs) or stops != sorted(set(stops)) or rows[-1] != {'stage': 'paused_at', 'step': TOTAL}:
        refuse('$W/run/events.jsonl has %d paused_at rows (at %s) for %d training jobs: it must have one where each job '
               'stopped, in order, and end with the one at %s' % (len(stops), ', '.join(map(str, stops)) or 'none',
                                                                  len(jobs), number(TOTAL)))
    earlier = stops[:-1]
    on_grid = [step for step in earlier if step % EVERY == 0]
    if on_grid:
        refuse('a job stopped on the %d grid (at %s), so its stop save is kept, but the README says the stop save is '
               'not kept' % (EVERY, ', '.join(map(number, on_grid))))
    grid = sorted(list(range(FIRST, TOTAL + 1, EVERY)) + earlier)
    for stage in ('eval', 'checkpoint'):
        if sorted(stages.get(stage, [])) != grid:
            refuse('the %s rows of $W/run/events.jsonl are not one at every multiple of %d from %s to %s and one where '
                   'each earlier job stopped (%d rows, %d expected)' % (stage, EVERY, number(FIRST), number(TOTAL),
                                                                     len(stages.get(stage, [])), len(grid)))
    if any(row.get('stage') == 'eval' and not (isinstance(row.get('results'), list) and len(row['results']) == 2)
           for row in rows):
        refuse('an eval row of $W/run/events.jsonl does not hold the results of the two held-out check tokenizers')
    for index, job in enumerate(jobs):
        paused = ('{"stage": "paused_at", "step": %d}' % stops[index]).encode()
        if not re.search(re.escape(paused) + rb'\r?(\n|$)', train_logs[job]):
            refuse('$W/logs/seg-%s.out does not hold the paused_at row at update %d, where the %s training job stopped'
                   % (job, stops[index], 'last' if index == len(jobs) - 1 else 'number %d' % (index + 1)))
        if index < len(jobs) - 1 and b'{"stage": "stop_timer_fired"' not in train_logs[job]:
            refuse('$W/logs/seg-%s.out does not say stop_timer_fired, but the README says the job stopped itself on its '
                   'timer' % job)

    # ---- the run's facts, which give the values of the texts' placeholders
    first_start, last_end = TIME.match(slurm[jobs[0]][8]).groups(), TIME.match(slurm[jobs[-1]][9]).groups()
    finish_day = last_end[0][8:] if last_end[0][:7] == first_start[0][:7] else last_end[0]
    say('facts: %d training jobs; each update from %s to %s was trained once:' % (len(jobs), number(START + 1), number(TOTAL)))
    for index, job in enumerate(jobs):
        say('facts:   job %s (Slurm, cluster time: %s to %s) trained updates %s to %s and %s'
            % (job, slurm[job][8], slurm[job][9], number(([START] + stops)[index] + 1), number(stops[index]),
               'stopped itself on its timer (off the %d grid)' % EVERY if index < len(jobs) - 1 else 'finished the run'))
    say('facts: fill-in values: FIRST_JOB_LAST_UPDATE %s; FINISH_DATE %s at %s PST; FINISH_DAY %s'
        % (number(stops[0]) if earlier else '(none: one job)', last_end[0], last_end[1], finish_day))

    # ---- the texts: no placeholder left, the root README changes only what it should, and the jobs match
    for name in ('README.md', 'SOURCE.json', 'root-README.md'):
        if b'{{' in texts[name]:
            refuse('$W/hf-texts/%s still holds a {{...}} placeholder (the facts above give the values)' % name)
    try:
        if not isinstance(json.loads(texts['SOURCE.json'].decode('utf-8')), dict):
            raise ValueError
    except ValueError:
        refuse('$W/hf-texts/SOURCE.json is not a JSON object')
    if sha256(texts['root-README.base.md']) != PINS['root-README.base.md']:
        refuse('$W/hf-texts/root-README.base.md is not the root README.md the Hub has now (SHA-256 %s)'
               % PINS['root-README.base.md'])
    problem = root_problem(texts['root-README.base.md'], texts['root-README.md'])
    if problem:
        refuse('$W/hf-texts/root-README.md %s' % problem)
    named = [('job %s' % job, job) for job in jobs] + [
        ('the update where job %s stopped' % job, number(step)) for job, step in zip(jobs, earlier)]
    for name, needs in (('README.md', named + [('the start of job %s' % jobs[0], '%s at %s' % first_start),
                                               ('the end of job %s' % jobs[-1], '%s at %s' % last_end)]),
                        ('root-README.md', named + [('the days of the run', '%s to %s' % (first_start[0], finish_day))])):
        text = texts[name].decode('utf-8', 'replace')
        missing = ['%s, "%s"' % (what, value) for what, value in needs if value not in text]
        if missing:
            refuse('$W/hf-texts/%s does not name %s' % (name, '; '.join(missing)))
    root = texts['root-README.md']

    # ---- the folder, in memory
    staged = {'README.md': texts['README.md'], 'SOURCE.json': texts['SOURCE.json']}
    for name in EXACT:
        staged['metadata/' + name] = sources[name]
    staged['metadata/run_config.json'] = mask(sources['run_config.json'])
    staged['requirements-freeze.txt'] = mask(freeze)
    for job in jobs:
        staged['records/jobs/train-%s.log' % job] = mask(train_logs[job])
    for target, data in check_logs.items():
        staged['records/jobs/' + target] = mask(data)
    staged['records/jobs/sacct.txt'] = mask(sacct if sacct.endswith(b'\n') else sacct + b'\n')
    staged['records/jobs/submissions.jsonl'] = mask(submissions)
    for name, data in kit.items():
        if mask(data) != data:
            refuse('$W/kit/%s holds the account name, so it cannot be published as it was run' % name)
        staged['records/code/' + name] = data
    staged['records/code/kit.sha256'] = ''.join('%s  %s\n' % (sha256(kit[name]), name) for name in sorted(kit)).encode()
    staged['records/hf-upload/upload-uniform-40k.log'] = mask(upload_log)
    staged['records/hf-upload/options.json'] = mask(options)
    staged['records/hf-upload/receipts.json'] = (json.dumps(receipts, indent=1, sort_keys=True) + '\n').encode()

    # ---- nothing private in any file or path, or in the root README
    hits = []
    for rel, data in sorted(staged.items()) + [('$W/hf-texts/root-README.md', root)]:
        upstream = rel.startswith('metadata/') and rel[len('metadata/'):] in UPSTREAM
        text = data.decode('utf-8', 'replace').casefold()
        for what in sorted({what for what, needle in NEEDLES
                            if needle.casefold() in text and not (upstream and what in NAME_KINDS)}):
            hits.append('%s holds %s' % (rel, what))
        if EMAIL.search(data):
            hits.append('%s holds something that looks like an e-mail address' % rel)
    paths = set()
    for rel in staged:
        parts = rel.split('/')
        paths.update('/'.join(parts[:end]) for end in range(1, len(parts) + 1))
    for what in sorted({what for what, _ in NEEDLES}):
        count = sum(1 for path in paths if any(w == what and needle.casefold() in path.casefold() for w, needle in NEEDLES))
        if count:
            hits.append('%d staged path(s) hold %s' % (count, what))
    if hits:
        for hit in hits:
            say('REFUSED: ' + hit)
        refuse('nothing was written (%d problems above)' % len(hits))

    # ---- nothing changed while it was read
    for path, digest in sorted(SOURCES.items()):
        with open(path, 'rb') as stream:
            if sha256(stream.read()) != digest:
                refuse('%s changed while it was read' % label(path))

    # ---- write under a temporary name, check, rename
    if os.path.lexists(OUT):
        refuse('$W/hf-extra exists already')
    partial = tempfile.mkdtemp(prefix='.hf-extra.partial-', dir=W)
    try:
        for rel, data in sorted(staged.items()):
            path = os.path.join(partial, *rel.split('/'))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'xb') as stream:
                stream.write(data)
        for rel, data in staged.items():
            with open(os.path.join(partial, *rel.split('/')), 'rb') as stream:
                if stream.read() != data:
                    raise OSError('%s reads back differently' % rel)
        written = sorted(os.path.relpath(os.path.join(top, name), partial).replace(os.sep, '/')
                         for top, _, files in os.walk(partial) for name in files)
        if written != sorted(staged):
            raise OSError('the written folder does not hold exactly the staged files')
        os.chmod(partial, 0o755)
        if os.path.lexists(OUT):
            raise OSError('$W/hf-extra appeared while the folder was written')
        os.rename(partial, OUT)
    except Exception as error:
        say('FAILED while writing (%s: %s). The unfinished folder is left at $W/%s: look at it, then remove it.'
            % (type(error).__name__, error, os.path.basename(partial)))
        sys.exit(4)

    total = 0
    say('staged in $W/hf-extra (size in bytes, SHA-256, path under %s/):' % PREFIX)
    for rel, data in sorted(staged.items()):
        total += len(data)
        say('%10d  %s  %s' % (len(data), sha256(data), rel))
    say('root README, checked and not staged (NEXT 2 publishes it): %d bytes, SHA-256 %s, $W/hf-texts/root-README.md'
        % (len(root), sha256(root)))
    say('%d files, %d bytes. Searched every file and path, and the root README, for the account name (any case)%s%s%s, '
        'and e-mail addresses; the three upstream files (equal to their pinned SHA-256) only for the account name, the '
        'home path and e-mail addresses.'
        % (len(staged), total, ', the home path' if any(w == 'the home path' for w, _ in NEEDLES) else '',
           ", the holder's name and %d of its words" % sum(1 for w, _ in NEEDLES if w.startswith('a word')) if holder else '',
           ', %d strings from standard input' % sum(1 for w, _ in NEEDLES if w.startswith('a string'))))
    publish = ('$P/anytok-data/env/train/bin/python $W/kit/publish_online_run_tail.py --run $W/run --repo %s --prefix %s '
               '--receipts $W/upload-receipts/%s-records --log $W/logs/publish-records-%s.log' % (REPO, PREFIX, PREFIX, PREFIX))
    say('NEXT 1 (with W=/gpfs/scrubbed/$USER/anytok-uniform-40k, P=/gpfs/projects/stf/$USER, and '
        'scripts/publish_online_run_tail.py copied into $W/kit/ next to the uploader): %s --extra $W/hf-extra --dry-run, '
        'then the same without --dry-run' % publish)
    say('NEXT 2 (a command of its own, only after NEXT 1 printed "extra: published" or "extra: already published": in one '
        'command the publisher would replace the root README even if the extra part failed; this dry run reads the '
        'README on the Hub and uploads nothing): echo "%s  $W/hf-texts/root-README.md" | sha256sum -c --quiet - && %s '
        '--root-readme $W/hf-texts/root-README.md --expect-root-sha256 %s --dry-run, then the same without --dry-run'
        % (sha256(root), publish, PINS['root-README.base.md']))


try:
    main()
except SystemExit:
    raise
except KeyboardInterrupt:
    sys.exit(130)
except Exception as error:
    say('FAILED (%s: %s); nothing was written' % (type(error).__name__, error))
    sys.exit(4)
EOF
exec "$PY" -I -c "$STAGE" "$W" "$P" "$1" "${2:-}" "$PINNED"
