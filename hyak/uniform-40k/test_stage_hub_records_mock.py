#!/usr/bin/env python3
"""Mock test of stage_hub_records_uniform_40k.sh. No cluster, no Slurm, no Hugging Face: nothing is uploaded.

  python test_stage_hub_records_mock.py [SCRATCH_DIR]

Each scenario builds a fake cluster in a fresh temporary folder: the work folder W (run/ with its record files and the
manifests of step-020500 to step-040000, logs/, kit/, upload-receipts/uniform-40k/ with options.json and the 40 receipts,
hf-texts/ with the folder's README.md and SOURCE.json, a made-up root README and its base) and the project folder P
(env/train.freeze.txt, and env/train/bin/python, a wrapper around this machine's python). A fake sacct and a fake getent
come first on PATH. The real script runs unchanged, with its two roots set through UNIFORM40K_TEST_W and
UNIFORM40K_TEST_P, under a made-up account name, home folder and account holder. The made-up account name sits in the
paths of W and P as it does on the cluster, so a path printed by mistake would show. The made-up upstream run files and
root README base cannot have the pinned SHA-256, so UNIFORM40K_TEST_PINNED gives their hashes as they are at each call
(or as a scenario sets them); one scenario runs with the real pins and must be refused.

After the happy path, the staged folder is handed to the real scripts/publish_online_run_tail.py --extra --dry-run, with
a stand-in for the Hub that fails if it is ever called: the publisher must accept the folder as it is, and must refuse
it with events.jsonl moved to the top (the reason the run's files go under metadata/).

When the texts written for the Hub are found (MOCK_HF_PUBLISH, by default
modal_results/archive/2026-11-scratch/bf9faff1-uniform-40k/hf-publish, a local folder that is not in the repository)
and still hold their {{...}} placeholders, they are staged too: README.md, SOURCE.json and root-README.new.md with the
placeholders filled from the mock run's facts, against the real base precedents/README.md and its real pin. Once the
placeholders are filled in with the real run's facts (as they were before publishing), those texts no longer fit the
mock run, and only SOURCE.json's keys are checked.
"""
import hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = Path(os.environ.get('MOCK_SHELL', HERE / 'stage_hub_records_uniform_40k.sh'))   # MOCK_SHELL: try a changed copy
WRAPPER = HERE / 'resume_uniform_40k.py'
SCRIPTS = HERE.parents[1] / 'scripts'
HFPUB = Path(os.environ.get('MOCK_HF_PUBLISH', HERE.parents[1] / 'modal_results' / 'archive' / '2026-11-scratch'
                            / 'bf9faff1-uniform-40k' / 'hf-publish'))
BASH = os.environ.get('MOCK_BASH', '/bin/bash')
ACCOUNT = 'kq7acct'
HOLDER = 'Pat Rook Quillfeather'            # "Pat" has three letters and is not searched for; it sits in many files below
WORDS = ['Rook', 'Quillfeather']
STDIN = ['quokka-lab-77', 'Zebulon Fernsby']
STDIN_TEXT = '\n%s\n  \n%s\n\n' % tuple(STDIN)  # blank lines are ignored
JOBS = ['572725', '572878']
STOPS = [37468, 38712, 39123]               # where the jobs before the last stopped on their timers, in order
STOP = STOPS[0]
CHECKS = ['572061', '572068', '572737']
COLUMNS = 'JobID,JobName,Account,QOS,Partition,State,ExitCode,Submit,Start,End,Elapsed,Timelimit,NodeList,AllocTRES'
KIT = ['eval_nofix.py', 'job_eval_nofix.sh', 'job_smoke.sh', 'job_uniform40k.sh', 'resume_uniform_40k.py',
       'start_upload_uniform_40k.sh', 'upload_online_run_checkpoints.py']
EXACT = ['events.jsonl', 'status.json', 'run_config.modal.json', 'initial_eval.json', 'heldout_tokenizers.json']
UPSTREAM = ['heldout_tokenizers.json', 'initial_eval.json', 'run_config.modal.json']
REAL_ROOT_BASE = '4679671e69899e17f577802b57bbde369862c88a15f64ec5154a9fc87486fd13'
WEIGHTS = ['hypernet/config.json', 'hypernet/model.safetensors', 'lm.pt']
FULL = WEIGHTS + ['optimizer.pt', 'state.pt']
STEPS = list(range(20500, 40001, 500))
START_TIME, END_TIME = '2026-12-06T02:52:45', '2026-12-07T02:39:01'     # every training job's start and end in sacct
FILLS = {'FIRST_JOB_LAST_UPDATE': '37,468', 'FINISH_DATE': '2026-12-07 at 02:39 PST', 'FINISH_DAY': '07'}
FACTS = 'facts: fill-in values: FIRST_JOB_LAST_UPDATE 37,468; FINISH_DATE 2026-12-07 at 02:39 PST; FINISH_DAY 07'
LAYOUT = sorted(['README.md', 'SOURCE.json', 'requirements-freeze.txt']
                + ['metadata/' + name for name in EXACT + ['run_config.json']]
                + ['records/jobs/train-%s.log' % job for job in JOBS]
                + ['records/jobs/' + name for name in ('smoke-572737.log', 'eval20000-572061.log',
                                                       'eval20000-without-memory-fix-572068.log', 'sacct.txt', 'submissions.jsonl')]
                + ['records/code/' + name for name in KIT + ['kit.sha256']]
                + ['records/hf-upload/' + name for name in ('upload-uniform-40k.log', 'options.json', 'receipts.json')])
# A made-up root README with the shape of the real one: the opening paragraph is the third line, then the folder table.
BASE_README = ('# RLtokenizers\n\nThree runs, made up for this test.\n\n| Folder | Run | Chooser\'s reward |\n| --- | --- | --- |\n'
               '| `raw-bpb-rl-20k/` | One | Raw |\n| `regret-rl-20k/` | Two | Regret |\n| `online-regret-20k/` | Three | Gap |\n\n'
               'Reports.\n\n## `online-regret-20k/`\n\nThe third run.\n')

SACCT = '''#!/bin/bash
printf '%s\\n' "$*" >> "$MOCK_ROOT/state/sacct-calls"
rc=$(cat "$MOCK_ROOT/state/sacct_rc" 2>/dev/null || echo 0)
if [ "$rc" != "0" ]; then echo "sacct: error: Problem talking to the database: Connection refused" >&2; exit "$rc"; fi
exec "$MOCK_PYTHON" -B -E -s "$MOCK_ROOT/site/fake_sacct.py" "$@"
'''
FAKE_SACCT = r'''import json, os, sys
args = sys.argv[1:]


def value(flag):
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


if '-X' not in args or '-P' not in args or value('-j') is None or value('-o') is None:
    sys.exit('fake sacct: expected -j JOBS -X -P -o COLUMNS, got %r' % args)
columns, asked = value('-o').split(','), value('-j').split(',')
table = json.load(open(os.path.join(os.environ['MOCK_ROOT'], 'state', 'sacct.json')))     # [[job, {column: value}], ...]
if '-n' not in args:
    print('|'.join(columns))
for job, row in table:
    if job in asked:
        print('|'.join(row.get(column, '') for column in columns))
'''
GETENT = '''#!/bin/bash
printf '%s\\n' "$*" >> "$MOCK_ROOT/state/getent-calls"
[ "$#" -eq 2 ] && [ "$1" = passwd ] && [ "$2" = "$MOCK_ACCOUNT" ] && [ -f "$MOCK_ROOT/state/passwd" ] || exit 2
cat "$MOCK_ROOT/state/passwd"
'''
PYTHON_WRAPPER = '''#!/bin/bash
exec "$MOCK_PYTHON" -B -E -s "$@"
'''
PUBLISHER = r'''import sys
sys.path.insert(0, %r)
import publish_online_run_tail as tail


class NoHub:
    def __getattr__(self, name):
        raise RuntimeError('the dry run must not call the Hub: ' + name)


sys.exit(tail.main(sys.argv[1:], api=NoHub()))
'''


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode('utf-8')).hexdigest()


def fmt(step):
    return '{:,}'.format(step)


def write(path, data, executable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode('utf-8'))
    if executable:
        path.chmod(0o755)
    return path


def dump(value):
    return json.dumps(value, indent=2, sort_keys=True) + '\n'


def sacct_row(job, name, state, code, node):
    return [job, dict(JobID=job, JobName=name, Account='stf', QOS='normal' if name == 'uniform40k' else 'debug',
                      Partition='gpu-h200', State=state, ExitCode=code, Submit='2026-12-06T02:47:57',
                      Start=START_TIME, End=END_TIME, Elapsed='23:46:16', Timelimit='1-00:00:00',
                      NodeList=node, AllocTRES='billing=8,cpu=4,gres/gpu:h200=1,gres/gpu=1,mem=120G,node=1')]


def mock_readme(jobs, stops):
    return ('# Uniform continuation, updates 20,000 to 40,000\n\nPat the path. Jobs %s. The first started on 2026-12-06 at '
            '02:52 PST and the earlier ones stopped at update %s; the run finished on 2026-12-07 at 02:39 PST.\n'
            % (', '.join(jobs), ', '.join(fmt(step) for step in stops[:-1]) or 'none'))


def make_root(base, opening, row, section):
    """base with its third line replaced, row inserted after the online-regret-20k/ row and section lines appended."""
    lines = base.split('\n')[:-1]
    at = next(i for i, line in enumerate(lines) if line.startswith('| `online-regret-20k/` |')) + 1
    return '\n'.join(lines[:2] + [opening] + lines[3:at] + [row] + lines[at:] + ['', '## `uniform-40k/`', ''] + section) + '\n'


def mock_root(jobs, stops, base=BASE_README):
    return make_root(base, 'Four runs, made up for this test.',
                     '| `uniform-40k/` | Updates 20,001\u201340,000 of Uniform, 2026-12-06 to 07 | None: no chooser |',
                     ['Jobs %s; the earlier ones stopped at update %s.' % (' and '.join(jobs), ', '.join(fmt(s) for s in stops[:-1]) or 'none')])


def tree(folder):
    """Every path under folder: 'dir', 'link -> target', or the SHA-256 of a file."""
    out = {}
    for top, dirs, files in os.walk(str(folder)):
        for name in dirs + files:
            path = Path(top, name)
            rel = path.relative_to(folder).as_posix()
            out[rel] = ('link -> ' + os.readlink(str(path)) if path.is_symlink() else 'dir' if path.is_dir()
                        else sha(path.read_bytes()))
    return out


def files_of(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(Path(folder).rglob('*')) if path.is_file()}


def event_rows(jobs, stops):
    """events.jsonl as the trainer writes it: the handoff, then per update a train row, and eval and checkpoint rows on the
    500 grid and where a job stopped, and a paused_at row where each job stopped."""
    handoff = dict(stage='execution_migration', step=20000, changed=['model', 'protected_steps', 'warmup_checkpoint'],
                   changes=dict(model=dict(after='/gpfs/projects/stf/<user>/anytok-data/input/model', before='/mnt/zett/input/model')))
    rows, ends = [handoff], set(stops)
    for step in range(20001, 40001):
        rows.append(dict(stage='train', step=step, loss_nats_per_token=round(2.0 - step / 1e6, 6), tokenizer_pool_index=step % 1000))
        if step % 500 == 0 or step in ends:
            rows.append(dict(stage='eval', step=step, results=[dict(generated_bpb=1.03, canonical_bpb=0.99),
                                                                dict(generated_bpb=1.0, canonical_bpb=0.98)]))
            rows.append(dict(stage='checkpoint', step=step))
        if step in ends:
            rows.append(dict(stage='paused_at', step=step))
    return rows


class Tree:
    """A fake cluster after the run reported 'complete' at update 40,000 and the uploader ended with exit=0."""

    def __init__(self, scratch, jobs=JOBS, stops=None):
        self.root = Path(tempfile.mkdtemp(prefix='stage-hub-mock-', dir=str(scratch)))
        r = self.root
        self.jobs = list(jobs)
        self.stops = list(STOPS[:len(self.jobs) - 1] if stops is None else stops) + [40000]
        self.w = r / 'scrubbed' / ACCOUNT / 'anytok-uniform-40k'
        self.p = r / 'projects' / 'stf' / ACCOUNT
        self.home = str(r / 'homes' / 'h-5531')
        self.out, self.run, self.logs, self.kit = self.w / 'hf-extra', self.w / 'run', self.w / 'logs', self.w / 'kit'
        self.receipts, self.texts, self.state = self.w / 'upload-receipts' / 'uniform-40k', self.w / 'hf-texts', r / 'state'
        self.pinned = UPSTREAM + ['root-README.base.md']   # names whose pins UNIFORM40K_TEST_PINNED replaces
        self.pin_values = {}                                 # a fixed value; otherwise the SHA-256 of the file at the call
        Path(self.home).mkdir(parents=True)
        self.state.mkdir()
        write(r / 'bin/sacct', SACCT, executable=True)
        write(r / 'bin/getent', GETENT, executable=True)
        write(r / 'site/fake_sacct.py', FAKE_SACCT)
        write(self.p / 'anytok-data/env/train/bin/python', PYTHON_WRAPPER, executable=True)
        write(self.state / 'passwd', '%s:*:61234:2000:%s,UW,,:/mmfs1/home/%s:/bin/bash\n' % (ACCOUNT, HOLDER, ACCOUNT))
        table = [sacct_row('572061', 'uniform40k-eval', 'FAILED', '1:0', 'g009'),
                 sacct_row('572068', 'uniform40k-eval-nofix', 'FAILED', '1:0', 'g009'),
                 sacct_row('572725', 'uniform40k', 'COMPLETED', '0:0', 'g017'),
                 sacct_row('572737', 'uniform40k-smoke', 'COMPLETED', '0:0', 'g001')]
        table += [sacct_row(job, 'uniform40k', 'COMPLETED', '0:0', 'g012') for job in self.jobs if job != '572725']
        self.set_sacct(table)
        # ---- the run folder
        self.set_events(event_rows(self.jobs, self.stops))
        write(self.run / 'status.json', json.dumps(dict(stage='complete', step=40000, completed=40000, total=40000,
                                                        platform='Tillicum \u00b7 H200', state='complete', workers=[])) + '\n')
        write(self.run / 'run_config.json', dump(dict(model='/gpfs/projects/stf/%s/anytok-data/input/model' % ACCOUNT, seed=42,
                                                      warmup_checkpoint='/gpfs/projects/stf/%s/anytok-data/input/warmup' % ACCOUNT)))
        write(self.run / 'run_config.modal.json', dump(dict(model='/mnt/zett/input/model', seed=42)))
        write(self.run / 'initial_eval.json', dump([dict(generated_bpb=1.47, canonical_bpb=1.06)]))
        write(self.run / 'heldout_tokenizers.json', json.dumps([['Pat', 'path', '\u2581Pa', '\u0420\u0443'], ['tion', 'Pat']],
                                                              ensure_ascii=False) + '\n')
        for step in [20000] + STEPS:
            full = step % 2000 == 0
            write(self.run / ('step-%06d' % step) / 'manifest.json', dump(dict(
                step=step, kind='full_restart_checkpoint' if full else 'weights_only_checkpoint', trainer_sha256='c6' * 32,
                files={name: dict(bytes=step + len(name), sha256=sha(('%s %d' % (name, step)).encode())) for name in (FULL if full else WEIGHTS)})))
        # ---- logs (the account name appears as on the cluster: in paths, in ls output, once in upper case)
        warning = '/gpfs/projects/stf/%s/anytok-data/env/train/lib/python3.12/site-packages/triton/knobs.py:504: UserWarning\n' % ACCOUNT
        for index, job in enumerate(self.jobs):
            text = 'job %s on g017 at 2026-12-06T10:52:49Z: --stop-at-update 40000\n%s{"stage": "train", "step": %d}\n' % (
                job, warning, ([20000] + self.stops)[index] + 1)
            if index < len(self.jobs) - 1:
                text += '{"stage": "stop_timer_fired", "at_utc": "2026-12-07T10:38:16+00:00", "seconds": 85500.0}\n'
            text += '{"stage": "paused_at", "step": %d}\nscratch at /gpfs/scrubbed/%s/x\n' % (self.stops[index], ACCOUNT.upper())
            write(self.logs / ('seg-%s.out' % job), text)
        write(self.logs / 'smoke-572737.out', 'job 572737 on g001\n-rw-r--r-- 1 %s all 317 Dec  6 02:50 initial_eval.json\n%s' % (ACCOUNT, warning))
        write(self.logs / 'eval-572061.out', 'job 572061 on g009: --mode eval20000\n%s{"stage": "eval20000_check", "passed": false}\n' % warning)
        write(self.logs / 'eval-nofix-572068.out', 'job 572068 on g009: WITHOUT the memory fix\n%s' % warning)
        submissions = [dict(job='572061', kind='eval20000'), dict(job='572068', kind='eval20000-without-memory-fix'),
                       dict(job=self.jobs[0], kind='train'), dict(job='572737', kind='smoke: stop and resume on a scratch copy')]
        submissions += [dict(job=job, kind='train, follow-up') for job in self.jobs[1:]]
        write(self.logs / 'submissions.jsonl', ''.join(json.dumps(row) + '\n' for row in submissions))
        write(self.logs / 'upload-uniform-40k.log', '{"event": "started", "run": "/gpfs/scrubbed/%s/anytok-uniform-40k/run"}\n' % ACCOUNT)
        write(self.logs / 'upload-uniform-40k.state', 'exit=0 at 2026-12-07T15:31:02Z\n')
        write(self.logs / 'upload-uniform-40k.out', 'not staged\n')
        write(self.logs / 'stage-download.err', 'not staged\n')
        # ---- the scripts as run, and two that are not staged
        for name in KIT + ['chain_uniform_40k.sh', 'preview_upload_plan.py']:
            write(self.kit / name, '# %s: the path to P is P=/gpfs/projects/stf/$USER (Pat was here)\n' % name)
        # ---- the uploader's options and receipts
        write(self.receipts / 'options.json', dump(dict(repo='Dekiofsa/RLtokenizers', prefix='uniform-40k', total=40000, full_multiple=2000,
                                                       first_step=20500, no_records=True, step_offset=0)))
        for step in STEPS:
            self.write_receipt(step)
        # ---- the texts and the package list
        write(self.texts / 'README.md', mock_readme(self.jobs, self.stops))
        write(self.texts / 'SOURCE.json', dump(dict(continuation_of='qingy2024/anytok-pool-smollm2-20k', start_step=20000)))
        write(self.texts / 'root-README.base.md', BASE_README)
        write(self.texts / 'root-README.md', mock_root(self.jobs, self.stops))
        write(self.p / 'anytok-data/env/train.freeze.txt', 'torch==2.15.0\nanytok-x @ file:///gpfs/projects/stf/%s/wheels/x.whl\n' % ACCOUNT)

    def write_receipt(self, step, **changes):
        item = 'step-%06d' % step
        manifest = (self.run / item / 'manifest.json').read_bytes()
        receipt = dict(item=item, step=step, kind=json.loads(manifest)['kind'], repo='Dekiofsa/RLtokenizers',
                       path_in_repo='uniform-40k/' + item, commit='c%039d' % step, verified_at_utc='2026-12-07T12:00:00+00:00',
                       files={}, manifest_sha256=sha(manifest))
        receipt.update(changes)
        write(self.receipts / (item + '.json'), dump({k: v for k, v in receipt.items() if v is not None}))

    def set_sacct(self, table):
        write(self.state / 'sacct.json', json.dumps(table))
        self.sacct_table = table

    def set_events(self, rows, end='\n'):
        write(self.run / 'events.jsonl', '\n'.join(json.dumps(row) for row in rows) + end)

    def events(self):
        return [json.loads(line) for line in (self.run / 'events.jsonl').read_text().splitlines()]

    def env(self):
        env = dict(PATH='%s:/usr/bin:/bin:/usr/sbin:/sbin' % (self.root / 'bin'), USER=ACCOUNT, LOGNAME=ACCOUNT, HOME=self.home,
                   MOCK_ROOT=str(self.root), MOCK_PYTHON=sys.executable, MOCK_ACCOUNT=ACCOUNT, LANG='C',
                   UNIFORM40K_TEST_W=str(self.w), UNIFORM40K_TEST_P=str(self.p))
        pins = {}
        for name in self.pinned:
            path = (self.texts if name.startswith('root-') else self.run) / name
            pins[name] = self.pin_values.get(name) or (sha(path.read_bytes()) if path.is_file() else '0' * 64)
        if pins:
            env['UNIFORM40K_TEST_PINNED'] = json.dumps(pins)
        return env

    def call(self, *args, stdin=STDIN_TEXT):
        done = subprocess.run([BASH, str(SCRIPT), *args], input=stdin.encode(), env=self.env(), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, cwd=str(self.root), timeout=300)
        return done.returncode, done.stdout.decode('utf-8', 'replace')

    def snapshot(self):
        return dict(w=tree(self.w), p=tree(self.p))

    def calls(self, name):
        path = self.state / ('%s-calls' % name)
        return path.read_text().splitlines() if path.exists() else []

    def partials(self):
        return sorted(name for name in os.listdir(str(self.w)) if name.startswith('.hf-extra'))

    def leaks(self, text):
        low = text.casefold()
        return [s for s in [ACCOUNT, self.home, HOLDER] + WORDS + STDIN if s.casefold() in low]

    def publish_dry_run(self, folder):
        env = dict(self.env(), PYTHONDONTWRITEBYTECODE='1')
        done = subprocess.run([sys.executable, '-B', '-E', '-s', '-c', PUBLISHER % str(SCRIPTS), '--run', str(self.run),
                               '--repo', 'Dekiofsa/RLtokenizers', '--prefix', 'uniform-40k', '--receipts', str(self.root / 'pub-receipts'),
                               '--log', str(self.root / 'pub.log'), '--extra', str(folder), '--dry-run'],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(self.root), timeout=300)
        return done.returncode, done.stdout.decode('utf-8', 'replace')


results = []


def check(name, condition, detail=''):
    results.append((name, bool(condition)))
    print('%s  %s%s' % ('PASS' if condition else 'FAIL', name, '' if condition else '\n      ' + str(detail)[-1500:]))


def masked(data):
    return re.sub(re.escape(ACCOUNT.encode()), b'<user>', data, flags=re.I)


def happy(scratch):
    t = Tree(scratch)
    before = t.snapshot()
    rc, out = t.call(' '.join(JOBS), '-')
    lines = out.rstrip('\n').split('\n')
    check('happy: exit 0', rc == 0, out)
    staged = files_of(t.out)
    check('happy: the folder holds exactly the expected layout (%d files)' % len(LAYOUT), sorted(staged) == LAYOUT,
          sorted(set(staged) ^ set(LAYOUT)))
    after = t.snapshot()
    check('happy: nothing else changed in W or P, and no temporary folder is left',
          {k: v for k, v in after['w'].items() if not k.startswith('hf-extra')} == before['w'] and after['p'] == before['p']
          and not t.partials(), t.partials())
    check('happy: the five run files are byte-identical copies', all(staged['metadata/' + n] == (t.run / n).read_bytes() for n in EXACT))
    check('happy: README.md and SOURCE.json are byte-identical to hf-texts/',
          staged['README.md'] == (t.texts / 'README.md').read_bytes() and staged['SOURCE.json'] == (t.texts / 'SOURCE.json').read_bytes())
    config = (t.run / 'run_config.json').read_bytes()
    check('happy: run_config.json has both paths masked as <user>',
          staged['metadata/run_config.json'] == config.replace(ACCOUNT.encode(), b'<user>') and config.count(ACCOUNT.encode()) == 2
          and staged['metadata/run_config.json'].count(b'/stf/<user>/') == 2)
    pairs = [('records/jobs/train-%s.log' % job, t.logs / ('seg-%s.out' % job)) for job in JOBS] + [
        ('records/jobs/smoke-572737.log', t.logs / 'smoke-572737.out'), ('records/jobs/eval20000-572061.log', t.logs / 'eval-572061.out'),
        ('records/jobs/eval20000-without-memory-fix-572068.log', t.logs / 'eval-nofix-572068.out'),
        ('records/jobs/submissions.jsonl', t.logs / 'submissions.jsonl'), ('records/hf-upload/upload-uniform-40k.log', t.logs / 'upload-uniform-40k.log'),
        ('requirements-freeze.txt', t.p / 'anytok-data/env/train.freeze.txt'), ('records/hf-upload/options.json', t.receipts / 'options.json')]
    check('happy: logs, package list and options are the sources with the account name masked in any case',
          all(staged[rel] == masked(src.read_bytes()) for rel, src in pairs)
          and ACCOUNT.upper().encode() in (t.logs / 'seg-572878.out').read_bytes() and b'/gpfs/scrubbed/<user>/x' in staged['records/jobs/train-572878.log'])
    hold = [rel for rel, data in staged.items() if ACCOUNT.casefold() in data.decode('utf-8', 'replace').casefold()]
    check('happy: no staged file or path holds the account name in any case', not hold and not any(ACCOUNT in rel for rel in staged), hold)
    check('happy: the three-letter word of the holder\'s name is not searched for ("Pat" is staged in several files)',
          sum(b"Pat" in data for data in staged.values()) >= 9)
    header = COLUMNS.replace(',', '|')
    want = header + '\n' + ''.join('|'.join(row[c] for c in COLUMNS.split(',')) + '\n' for _, row in t.sacct_table)
    check('happy: sacct.txt is one header line and the five jobs, in sacct\'s own order, with the failed checks as they are',
          staged['records/jobs/sacct.txt'].decode() == want and want.count('\n') == 6 and '|FAILED|1:0|' in want, staged['records/jobs/sacct.txt'])
    check('happy: sacct was asked once, for the five jobs, as one allocation row each, parsable',
          t.calls('sacct') == ['-j %s -X -P -o %s' % (','.join(CHECKS + JOBS), COLUMNS)], t.calls('sacct'))
    check('happy: getent was asked for this account only', t.calls('getent') == ['passwd ' + ACCOUNT], t.calls('getent'))
    check('happy: the seven scripts are byte-identical to kit/, the two others are not staged',
          all(staged['records/code/' + n] == (t.kit / n).read_bytes() for n in KIT) and not any('chain' in r or 'preview' in r for r in staged))
    sums = staged['records/code/kit.sha256'].decode().splitlines()
    check('happy: kit.sha256 lists the SHA-256 of the seven scripts', sums == ['%s  %s' % (sha((t.kit / n).read_bytes()), n) for n in sorted(KIT)], sums)
    merged = json.loads(staged['records/hf-upload/receipts.json'])
    check('happy: receipts.json is every step receipt, keyed by item, sorted',
          list(merged) == ['step-%06d' % s for s in STEPS]
          and all(merged['step-%06d' % s] == json.loads((t.receipts / ('step-%06d.json' % s)).read_text()) for s in STEPS), list(merged)[:3])
    listing = {}
    for line in lines:
        found = re.match(r'^\s*(\d+)  ([0-9a-f]{64})  (\S+)$', line)
        if found:
            listing[found.group(3)] = (int(found.group(1)), found.group(2))
    check('happy: it prints every staged file with its size and SHA-256',
          listing == {rel: (len(data), sha(data)) for rel, data in staged.items()}, sorted(set(listing) ^ set(staged)))
    root = (t.texts / 'root-README.md').read_bytes()
    base = (t.texts / 'root-README.base.md').read_bytes()
    check('happy: the root README is checked, not staged, and its size and SHA-256 are printed',
          not any('root' in rel for rel in staged)
          and 'root README, checked and not staged (NEXT 2 publishes it): %d bytes, SHA-256 %s, $W/hf-texts/root-README.md'
          % (len(root), sha(root)) in out, out)
    check('happy: it prints the run\'s facts and the values of the placeholders', FACTS in out
          and 'facts: 2 training jobs; each update from 20,001 to 40,000 was trained once:' in out
          and 'facts:   job 572725 (Slurm, cluster time: %s to %s) trained updates 20,001 to 37,468 and stopped itself on its '
              'timer (off the 500 grid)' % (START_TIME, END_TIME) in out
          and 'facts:   job 572878 (Slurm, cluster time: %s to %s) trained updates 37,469 to 40,000 and finished the run'
              % (START_TIME, END_TIME) in out, out)
    check('happy: the last two lines are NEXT 1 (the folder) and NEXT 2 (the root README, a command of its own)',
          lines[-2].startswith('NEXT 1 ') and lines[-1].startswith('NEXT 2 '), lines[-2:])
    check('happy: NEXT 1 publishes the folder with --extra, dry run first, and not the root README',
          'publish_online_run_tail.py' in lines[-2] and '--extra $W/hf-extra --dry-run' in lines[-2]
          and '--receipts $W/upload-receipts/uniform-40k-records' in lines[-2] and '--root-readme' not in lines[-2], lines[-2])
    check('happy: NEXT 2 runs only after "extra: published", checks the root README\'s SHA-256 first, and expects the base\'s',
          'only after NEXT 1 printed "extra: published" or "extra: already published"' in lines[-1]
          and ('echo "%s  $W/hf-texts/root-README.md" | sha256sum -c --quiet - && ' % sha(root)) in lines[-1]
          and ('--root-readme $W/hf-texts/root-README.md --expect-root-sha256 %s --dry-run' % sha(base)) in lines[-1]
          and '--receipts $W/upload-receipts/uniform-40k-records' in lines[-1] and '--extra' not in lines[-1], lines[-1])
    check('happy: it says what it searched for, by kind and count only',
          "the home path, the holder's name and 2 of its words, 2 strings from standard input" in out
          and 'the three upstream files (equal to their pinned SHA-256) only for the account name' in out, out)
    check('happy: it prints no private string (account, home, holder, words, standard input)', not t.leaks(out), t.leaks(out))

    # the real publisher, dry run, with a Hub that must not be called
    rc, pub = t.publish_dry_run(t.out)
    would = re.findall(r'^would publish uniform-40k/(\S+) \((\d+) bytes\)$', pub, re.M)
    check('publisher: publish_online_run_tail.py --extra --dry-run accepts the folder, one part, every file under uniform-40k/',
          rc == 0 and 'dry run: 1 parts would be published' in pub and dict(would) == {r: str(len(d)) for r, d in staged.items()}, pub)
    flat = t.root / 'flat-layout'
    shutil.copytree(str(t.out), str(flat))
    (flat / 'metadata/events.jsonl').rename(flat / 'events.jsonl')
    rc, pub = t.publish_dry_run(flat)
    check('publisher: with events.jsonl at the top of the folder it refuses the whole part (why the run files are in metadata/)',
          rc == 3 and 'events.jsonl would land on the run record events.jsonl' in pub, pub)

    # a second call
    snap = t.snapshot()
    rc, out = t.call(' '.join(JOBS), '-')
    check('happy, again: refused because the folder exists, and it is left as it was',
          rc == 1 and 'REFUSED: $W/hf-extra exists already' in out and t.snapshot() == snap and not t.leaks(out), out)

    # without "-": nothing is read from standard input
    t = Tree(scratch)
    write(t.logs / 'submissions.jsonl', (t.logs / 'submissions.jsonl').read_text() + '{"job": "572725", "note": "%s"}\n' % STDIN[0])
    rc, out = t.call(' '.join(JOBS), stdin=STDIN_TEXT)
    check('without "-": exit 0, standard input is not read, so its strings are not searched for',
          rc == 0 and STDIN[0].encode() in (t.out / 'records/jobs/submissions.jsonl').read_bytes() and '2 strings from' not in out, out)

    # no name in the user record
    t = Tree(scratch)
    (t.state / 'passwd').unlink()
    rc, out = t.call(' '.join(JOBS), '-')
    check('no name in the user record: exit 0, and it says no name was searched for',
          rc == 0 and "gives no name for this account" in out and sorted(files_of(t.out)) == LAYOUT and not t.leaks(out), out)

    # three training jobs
    jobs = JOBS + ['572901']
    t = Tree(scratch, jobs=jobs)
    rc, out = t.call(' '.join(jobs), '-')
    staged = files_of(t.out)
    check('three training jobs: exit 0, three train logs, six sacct rows',
          rc == 0 and 'records/jobs/train-572901.log' in staged and staged['records/jobs/sacct.txt'].count(b'\n') == 7
          and t.calls('sacct') == ['-j %s -X -P -o %s' % (','.join(CHECKS + jobs), COLUMNS)], out)
    check('three training jobs: the facts give each job its updates',
          'trained updates 37,469 to 38,712 and stopped itself on its timer' in out
          and 'facts:   job 572901 (Slurm, cluster time: %s to %s) trained updates 38,713 to 40,000 and finished the run'
              % (START_TIME, END_TIME) in out, out)

    # the upstream author's files: equal to their pins, so not searched for the holder's name or the strings from standard
    # input (a vocabulary piece may hold a short word of a name), but still for the account name and the like
    t = Tree(scratch)
    write(t.run / 'heldout_tokenizers.json', json.dumps([['\u0120Rook', 'quillfeathers', HOLDER], ['Zebulon Fernsby', 'quokka-lab-77']]) + '\n')
    write(t.run / 'initial_eval.json', '[{"note": "ROOK"}]\n')
    write(t.run / 'run_config.modal.json', '{"note": "Quillfeather quokka-lab-77"}\n')
    rc, out = t.call(' '.join(JOBS), '-')
    staged = files_of(t.out) if t.out.is_dir() else {}
    check("upstream files with the holder's name, its words and the strings from standard input, at their pins: staged as they are",
          rc == 0 and all(staged.get('metadata/' + n) == (t.run / n).read_bytes() for n in UPSTREAM) and not t.leaks(out), out)


def refusals(scratch):
    def refused(name, change, text, args=None, stdin=STDIN_TEXT, jobs=JOBS, stops=None):
        t = Tree(scratch, jobs=jobs, stops=stops)
        change(t)
        before = t.snapshot()
        rc, out = t.call(*(args or (' '.join(JOBS), '-')), stdin=stdin)
        check('%s: exit 1, says why' % name, rc == 1 and 'REFUSED: ' in out and text in out, out)
        check('%s: nothing written, nothing changed, no private string printed' % name,
              t.snapshot() == before and not t.partials() and not t.leaks(out), (t.partials(), t.leaks(out)))
        return t, out

    def put(rel, data, root='w'):
        return lambda t: write((t.w if root == 'w' else t.p) / rel, data)

    def remove(rel, root='w'):
        def change(t):
            path = (t.w if root == 'w' else t.p) / rel
            shutil.rmtree(str(path)) if path.is_dir() else path.unlink()
        return change

    def edit_json(rel, **changes):
        def change(t):
            value = json.loads((t.w / rel).read_text())
            value.update(changes)
            write(t.w / rel, dump({k: v for k, v in value.items() if v is not None}))
        return change

    def append(rel, text, root='w'):
        def change(t):
            path = (t.w if root == 'w' else t.p) / rel
            write(path, path.read_bytes() + text.encode('utf-8'))
        return change

    def replace(rel, old, new, count=1):
        def change(t):
            path = t.w / rel
            text = path.read_text()
            assert old in text, (rel, old)
            write(path, text.replace(old, new, count))
        return change

    def events(edit):
        return lambda t: t.set_events(edit(t.events()))

    def without(stage, step):
        return events(lambda rows: [row for row in rows if (row.get('stage'), row.get('step')) != (stage, step)])

    def root_with(make):
        return lambda t: write(t.texts / 'root-README.md', make(t))

    # the folder exists
    refused('output folder exists', lambda t: t.out.mkdir(), '$W/hf-extra exists already')
    refused('a file stands where the folder goes', put('hf-extra', 'x'), '$W/hf-extra exists already')
    refused('a dangling link stands where the folder goes', lambda t: os.symlink(str(t.root / 'nowhere'), str(t.out)), '$W/hf-extra exists already')
    # the texts
    refused('README.md missing', remove('hf-texts/README.md'), '$W/hf-texts/README.md is missing')
    refused('SOURCE.json missing', remove('hf-texts/SOURCE.json'), '$W/hf-texts/SOURCE.json is missing')
    refused('root-README.md missing', remove('hf-texts/root-README.md'), '$W/hf-texts/root-README.md is missing')
    refused('root-README.base.md missing', remove('hf-texts/root-README.base.md'), '$W/hf-texts/root-README.base.md is missing')
    t, out = refused('README.md still holds a placeholder', append('hf-texts/README.md', 'stopped at {{FIRST_JOB_LAST_UPDATE}}\n'),
                     '$W/hf-texts/README.md still holds a {{...}} placeholder')
    check('README.md still holds a placeholder: the facts, with the values to fill in, are printed first', FACTS in out, out)
    refused('SOURCE.json still holds a placeholder', put('hf-texts/SOURCE.json', '{"stop": "{{X}}"}\n'),
            '$W/hf-texts/SOURCE.json still holds a {{...}} placeholder')
    t, out = refused('the root README still holds a placeholder', replace('hf-texts/root-README.md', '2026-12-06 to 07', '2026-12-06 to {{FINISH_DAY}}'),
                     '$W/hf-texts/root-README.md still holds a {{...}} placeholder')
    check('the root README still holds a placeholder: the facts are printed first', FACTS in out, out)
    refused('SOURCE.json is not JSON', put('hf-texts/SOURCE.json', '{"stop": 40000,\n'), '$W/hf-texts/SOURCE.json is not a JSON object')
    refused('SOURCE.json is a list', put('hf-texts/SOURCE.json', '[1, 2]\n'), '$W/hf-texts/SOURCE.json is not a JSON object')
    # the root README and its base
    refused('the base is not the root README on the Hub now (another SHA-256 than the pin)',
            lambda t: (t.pin_values.update({'root-README.base.md': sha(BASE_README)}), append('hf-texts/root-README.base.md', 'x\n')(t)),
            '$W/hf-texts/root-README.base.md is not the root README.md the Hub has now (SHA-256 %s)' % sha(BASE_README))
    refused('the root README changes another line', replace('hf-texts/root-README.md', '| Two | Regret |', '| Two | Regret, changed |'),
            '$W/hf-texts/root-README.md changes more than the opening paragraph, one table row after the online-regret-20k/ row')
    refused('the root README changes the end of the base', replace('hf-texts/root-README.md', 'The third run.\n', 'The third run, changed.\n'),
            'changes more than the opening paragraph')
    refused('the root README has no new section', root_with(lambda t: mock_root(t.jobs, t.stops).split('\n## `uniform-40k/`')[0] + '\n'),
            'changes more than the opening paragraph')
    refused('the root README has the new row before the online-regret-20k/ row',
            root_with(lambda t: mock_root(t.jobs, t.stops).replace('| `online-regret-20k/` | Three | Gap |\n| `uniform-40k/`', '| `uniform-40k/`', 1)
                      .replace(' | None: no chooser |\n', ' | None: no chooser |\n| `online-regret-20k/` | Three | Gap |\n', 1)),
            'changes more than the opening paragraph')
    refused('the root README has another row after the online-regret-20k/ row', replace('hf-texts/root-README.md', '| `uniform-40k/` |', '| `uniform-80k/` |'),
            'does not have the uniform-40k/ table row right after the online-regret-20k/ row')
    refused('the root README keeps the old opening', replace('hf-texts/root-README.md', 'Four runs, made up', 'Three runs, made up'),
            'does not change the opening paragraph (the third line)')
    refused('the root README adds two sections', append('hf-texts/root-README.md', '\n## `more/`\n\nMore.\n'),
            'does not end with exactly one new section, "## `uniform-40k/`", after a blank line')
    refused('the root README names its section otherwise', replace('hf-texts/root-README.md', '## `uniform-40k/`', '## uniform-40k'),
            'does not end with exactly one new section')
    refused('the root README does not end with a newline', root_with(lambda t: mock_root(t.jobs, t.stops).rstrip('\n')),
            '$W/hf-texts/root-README.md does not end with a newline')
    # the texts name what the run did
    refused('README.md names another stop update', replace('hf-texts/README.md', '37,468', '37,486'),
            '$W/hf-texts/README.md does not name the update where job 572725 stopped, "37,468"')
    refused('README.md does not name the second job', replace('hf-texts/README.md', '572878', '572887'),
            '$W/hf-texts/README.md does not name job 572878, "572878"')
    refused('README.md gives another start time', replace('hf-texts/README.md', '2026-12-06 at 02:52', '2026-12-06 at 02:25'),
            '$W/hf-texts/README.md does not name the start of job 572725, "2026-12-06 at 02:52"')
    refused('README.md gives another end time', replace('hf-texts/README.md', '2026-12-07 at 02:39', '2026-12-07 at 07:00'),
            '$W/hf-texts/README.md does not name the end of job 572878, "2026-12-07 at 02:39"')
    refused('the root README names another stop update', replace('hf-texts/root-README.md', '37,468', '37,500'),
            '$W/hf-texts/root-README.md does not name the update where job 572725 stopped, "37,468"')
    refused('the root README does not name the first job', replace('hf-texts/root-README.md', '572725', '527725'),
            '$W/hf-texts/root-README.md does not name job 572725, "572725"')
    refused('the root README gives other days', replace('hf-texts/root-README.md', '2026-12-06 to 07', '2026-12-06 to 08'),
            '$W/hf-texts/root-README.md does not name the days of the run, "2026-12-06 to 07"')
    # the run is complete
    for stage, step in (('stopped', STOP), ('complete', 39999), ('train', 40000), ('complete', '40000'), ('failed', 40000)):
        refused('status.json says %s at %r' % (stage, step), edit_json('run/status.json', stage=stage, step=step),
                "$W/run/status.json does not say stage 'complete' at step 40000")
    refused('status.json without a step', edit_json('run/status.json', step=None), "does not say stage 'complete' at step 40000")
    refused('status.json missing', remove('run/status.json'), '$W/run/status.json is missing')
    refused('status.json not JSON', put('run/status.json', '{"stage": "complete", '), '$W/run/status.json is not JSON')
    refused('step-040000 manifest missing', remove('run/step-040000/manifest.json'), '$W/run/step-040000/manifest.json is missing')
    for name, changes in (('weights only', dict(kind='weights_only_checkpoint')), ('of another step', dict(step=39500)),
                          ('without optimizer.pt', dict(files={n: dict(bytes=1, sha256='0' * 64) for n in FULL if n != 'optimizer.pt'}))):
        refused('step-040000 manifest %s' % name, edit_json('run/step-040000/manifest.json', **changes),
                '$W/run/step-040000/manifest.json is not the manifest of a full restart at step 40000')
    refused('step-040000 manifest not JSON', put('run/step-040000/manifest.json', '{'), '$W/run/step-040000/manifest.json is not JSON')
    # the upstream author's files must be his, byte for byte
    refused('heldout_tokenizers.json changed after it was pinned',
            lambda t: (t.pin_values.update({'heldout_tokenizers.json': sha((t.run / 'heldout_tokenizers.json').read_bytes())}),
                       write(t.run / 'heldout_tokenizers.json', '[["x"]]\n')),
            "REFUSED: not the upstream author's file as the wrapper pins it (RUN_FILE_SHA256, SOURCE_RUN_CONFIG_SHA256): "
            "$W/run/heldout_tokenizers.json")
    refused('the real pins: the made-up upstream files are not the upstream author\'s', lambda t: setattr(t, 'pinned', ['root-README.base.md']),
            "not the upstream author's file as the wrapper pins it (RUN_FILE_SHA256, SOURCE_RUN_CONFIG_SHA256): $W/run/heldout_tokenizers.json, "
            "$W/run/initial_eval.json, $W/run/run_config.modal.json")
    # the uploader
    refused('uploader ended with exit=3', put('logs/upload-uniform-40k.state', 'exit=3 at 2026-12-07T15:31:02Z\n'),
            'the checkpoint uploader has not ended with exit=0 ($W/logs/upload-uniform-40k.state says: exit=3 at')
    refused('uploader still running', put('logs/upload-uniform-40k.state', 'running since 2026-12-07T09:40:24Z on login01, pid 1, script ab\n'),
            'has not ended with exit=0')
    refused('uploader state missing', remove('logs/upload-uniform-40k.state'), '$W/logs/upload-uniform-40k.state is missing')
    refused('receipts folder missing', remove('upload-receipts/uniform-40k'), '$W/upload-receipts/uniform-40k is missing')
    refused('a step receipt missing (39)', remove('upload-receipts/uniform-40k/step-033500.json'),
            'the uploader holds 39 step receipts, not exactly the 40 from step-020500.json to step-040000.json (missing: step-033500.json')
    refused('one step receipt too many (41, after 40,000)', put('upload-receipts/uniform-40k/step-040500.json', '{}\n'),
            'holds 41 step receipts, not exactly the 40 from step-020500.json to step-040000.json (missing: none; not expected: step-040500.json)')
    refused('one step receipt too many (41, the starting checkpoint)', put('upload-receipts/uniform-40k/step-020000.json', '{}\n'),
            'not expected: step-020000.json')
    refused('one step receipt too many (41, the first job\'s stop save)', put('upload-receipts/uniform-40k/step-037468.json', '{}\n'),
            'not expected: step-037468.json')
    refused('a refusal marker for a step', put('upload-receipts/uniform-40k/refused-step-030000.json', '{"why": "x"}\n'),
            'the uploader refused something: refused-step-030000.json')
    refused('a refusal marker for something else', put('upload-receipts/uniform-40k/refused-records-ended-040000.json', '{}\n'),
            'the uploader refused something: refused-records-ended-040000.json')
    for name, changes in (('for another folder', dict(path_in_repo='uniform-40k/step-031000')),
                          ('for another repository', dict(repo='someone/else')), ('of another item', dict(item='step-031000')),
                          ('as a full restart', dict(kind='full_restart_checkpoint')), ('not verified', dict(verified_at_utc=None)),
                          ('with another manifest', dict(manifest_sha256='0' * 64))):
        refused('a receipt %s' % name, lambda t, c=changes: t.write_receipt(30500, **c),
                'the receipt step-030500.json does not record a verified upload of $W/run/step-030500 to uniform-40k/step-030500 as a weights-only save')
    refused('a manifest changed after its upload', append('run/step-032000/manifest.json', '\n'),
            'the receipt step-032000.json does not record a verified upload of $W/run/step-032000 to uniform-40k/step-032000 as a full restart')
    refused('a receipt is not JSON', put('upload-receipts/uniform-40k/step-021000.json', '{'), '$W/upload-receipts/uniform-40k/step-021000.json is not JSON')
    refused('options.json missing', remove('upload-receipts/uniform-40k/options.json'), '$W/upload-receipts/uniform-40k/options.json is missing')
    # the files to stage
    for rel, root in (('logs/seg-572878.out', 'w'), ('logs/seg-572725.out', 'w'), ('logs/smoke-572737.out', 'w'), ('logs/eval-572061.out', 'w'),
                      ('logs/eval-nofix-572068.out', 'w'), ('logs/submissions.jsonl', 'w'), ('logs/upload-uniform-40k.log', 'w'),
                      ('kit/eval_nofix.py', 'w'), ('kit/upload_online_run_checkpoints.py', 'w'), ('run/heldout_tokenizers.json', 'w'),
                      ('run/run_config.json', 'w'), ('run/events.jsonl', 'w'), ('anytok-data/env/train.freeze.txt', 'p')):
        refused('%s missing' % rel, remove(rel, root), '%s/%s is missing' % ('$W' if root == 'w' else '$P', rel))
    refused('the python is missing', remove('anytok-data/env/train/bin/python', 'p'), 'REFUSED: $P/anytok-data/env/train/bin/python is missing')
    # Slurm
    def job_state(job, state, code, **more):
        def change(t):
            table = [[j, dict(row, State=state, ExitCode=code, **more) if j == job else row] for j, row in t.sacct_table]
            t.set_sacct(table)
        return change
    for job, state, code in (('572725', 'FAILED', '1:0'), ('572878', 'COMPLETED', '1:0'), ('572878', 'TIMEOUT', '0:0'),
                             ('572878', 'CANCELLED by 61234', '0:0'), ('572878', 'RUNNING', '0:0'), ('572725', 'OUT_OF_MEMORY', '0:125')):
        refused('sacct: training job %s %s %s' % (job, state, code), job_state(job, state, code),
                'training job %s is %s %s in sacct, not COMPLETED 0:0' % (job, state, code))
    for job in ('572878', '572061'):
        refused('sacct: no row for %s' % job, lambda t, j=job: t.set_sacct([row for row in t.sacct_table if row[0] != j]),
                'sacct did not give exactly one row for each of the jobs 572061 572068 572737 572725 572878')
    refused('sacct: two rows for 572725', lambda t: t.set_sacct(t.sacct_table + [t.sacct_table[2]]), 'did not give exactly one row')
    refused('sacct fails', lambda t: write(t.state / 'sacct_rc', '1'), 'sacct failed (exit 1): sacct: error: Problem talking to the database')
    refused('sacct: a training job without an end time', job_state('572878', 'COMPLETED', '0:0', End='Unknown'),
            'sacct gives training job 572878 no plain start and end time (%s, Unknown)' % START_TIME)
    # the training jobs given are every train submission, in order
    refused('a failed first job left out (sacct FAILED, only 572878 given)', job_state('572725', 'FAILED', '1:0'),
            'the training jobs given (572878) are not, in order, the jobs in $W/logs/submissions.jsonl whose kind starts with "train" '
            '(572725 572878)', args=('572878', '-'))
    refused('a third training job left out', lambda t: None,
            'the training jobs given (572725 572878) are not, in order, the jobs in $W/logs/submissions.jsonl whose kind starts '
            'with "train" (572725 572878 572901)', jobs=JOBS + ['572901'])
    refused('the training jobs in the wrong order', lambda t: None, 'the training jobs given (572878 572725) are not, in order',
            args=('572878 572725', '-'))
    refused('a submission row that is not JSON', append('logs/submissions.jsonl', '{"job": \n'), '$W/logs/submissions.jsonl line 6 is not JSON')
    # events.jsonl holds what the README says it holds
    refused('events.jsonl does not end with a newline', lambda t: t.set_events(t.events(), end=''),
            '$W/run/events.jsonl does not end with a newline')
    refused('an events.jsonl line is not JSON',
            lambda t: write(t.run / 'events.jsonl', (t.run / 'events.jsonl').read_text().replace('\n', '\n{"stage": \n', 1)),
            '$W/run/events.jsonl line 2 is not JSON')
    refused('an events.jsonl row without a step', events(lambda rows: rows[:5] + [dict(stage='train')] + rows[5:]),
            '$W/run/events.jsonl line 6 is not a row with a step')
    refused('the first row is not the handoff', events(lambda rows: rows[1:]),
            'the first row of $W/run/events.jsonl is not the handoff (stage execution_migration at step 20000)')
    refused('a row of a stage the README does not describe', events(lambda rows: rows[:100] + [dict(stage='note', step=20099)] + rows[100:]),
            '$W/run/events.jsonl has rows of stages the README does not describe: "note"')
    refused('a train row twice', events(lambda rows: rows[:50] + [rows[49]] + rows[50:]),
            'the train rows of $W/run/events.jsonl are not updates 20,001 to 40,000, once each and in order (20001 rows for 20000 updates')

    def replay(rows):
        """the second job resumed from the full restart at 36,000 instead of the stop save: 36,001 to 37,468 twice"""
        at = rows.index(dict(stage='paused_at', step=STOP)) + 1
        return rows[:at] + [dict(stage='train', step=step) for step in range(36001, STOP + 1)] + rows[at:]
    refused('a resume from an earlier full restart (updates 36,001 to 37,468 trained twice)', events(replay),
            'the train rows of $W/run/events.jsonl are not updates 20,001 to 40,000, once each and in order (21468 rows for 20000 updates')
    refused('a train row missing', without('train', 25000), '(19999 rows for 19999 updates, from 20001 to 40000)')
    refused('train rows out of order', events(lambda rows: rows[:10] + [rows[11], rows[10]] + rows[12:]),
            'are not updates 20,001 to 40,000, once each and in order (20000 rows for 20000 updates')
    refused('a job killed without a clean stop (no paused_at at 37,468)', without('paused_at', STOP),
            '$W/run/events.jsonl has 1 paused_at rows (at 40000) for 2 training jobs: it must have one where each job stopped')
    refused('the last row is not the paused_at row at 40,000', events(lambda rows: rows[:-2] + [rows[-1], rows[-2]]),
            '$W/run/events.jsonl has 2 paused_at rows (at 37468, 40000) for 2 training jobs')
    refused('a third paused_at row for two jobs', events(lambda rows: rows[:200] + [dict(stage='paused_at', step=20190)] + rows[200:]),
            'has 3 paused_at rows (at 20190, 37468, 40000) for 2 training jobs')
    refused('the first job stopped on the 500 grid', lambda t: None,
            'a job stopped on the 500 grid (at 37,500), so its stop save is kept, but the README says the stop save is not kept',
            stops=[37500])
    refused('an eval row missing', without('eval', 30000),
            'the eval rows of $W/run/events.jsonl are not one at every multiple of 500 from 20,500 to 40,000 and one where each '
            'earlier job stopped (40 rows, 41 expected)')
    refused('no checkpoint row where the first job stopped', without('checkpoint', STOP),
            'the checkpoint rows of $W/run/events.jsonl are not one at every multiple of 500')
    refused('a checkpoint row twice', events(lambda rows: rows[:-1] + [dict(stage='checkpoint', step=40000), rows[-1]]),
            'the checkpoint rows of $W/run/events.jsonl are not one at every multiple of 500 from 20,500 to 40,000 and one where '
            'each earlier job stopped (42 rows, 41 expected)')
    refused('an eval row with one result', events(lambda rows: [dict(row, results=row['results'][:1]) if row == rows[-3] else row for row in rows]),
            'an eval row of $W/run/events.jsonl does not hold the results of the two held-out check tokenizers')
    refused("the first job's log does not say stop_timer_fired", replace('logs/seg-572725.out', '{"stage": "stop_timer_fired"', '{"stage": "stop_timer"'),
            '$W/logs/seg-572725.out does not say stop_timer_fired, but the README says the job stopped itself on its timer')
    refused("the last job's log does not hold its paused_at row", replace('logs/seg-572878.out', '{"stage": "paused_at", "step": 40000}', ''),
            '$W/logs/seg-572878.out does not hold the paused_at row at update 40000, where the last training job stopped')
    refused("the first job's log holds the wrong paused_at row", replace('logs/seg-572725.out', '"step": 37468}', '"step": 374680}'),
            '$W/logs/seg-572725.out does not hold the paused_at row at update 37468, where the number 1 training job stopped')
    # private strings
    refused('the account name in events.jsonl (an exact copy)', events(lambda rows: [dict(rows[0], by=ACCOUNT)] + rows[1:]),
            'REFUSED: metadata/events.jsonl holds the account name')
    refused('the account name in upper case in heldout_tokenizers.json (an upstream file at its pin)',
            put('run/heldout_tokenizers.json', '["%s"]\n' % ACCOUNT.upper()), 'REFUSED: metadata/heldout_tokenizers.json holds the account name')
    refused('the home path in run_config.modal.json (an upstream file at its pin)',
            lambda t: write(t.run / 'run_config.modal.json', '{"x": "%s/y"}\n' % t.home), 'REFUSED: metadata/run_config.modal.json holds the home path')
    refused('an e-mail address in initial_eval.json (an upstream file at its pin)', put('run/initial_eval.json', '[{"by": "a.b@example.org"}]\n'),
            'REFUSED: metadata/initial_eval.json holds something that looks like an e-mail address')
    refused('the home path in status.json', lambda t: edit_json('run/status.json', note=t.home + '/x')(t),
            'REFUSED: metadata/status.json holds the home path')
    refused("the holder's whole name in events.jsonl (this run's own exact copy)", events(lambda rows: [dict(rows[0], by=HOLDER)] + rows[1:]),
            "REFUSED: metadata/events.jsonl holds the account holder's name")
    refused("a word of the holder's name, other case, in status.json", edit_json('run/status.json', note='ROOK'),
            "REFUSED: metadata/status.json holds a word of the account holder's name")
    refused("a word of the holder's name in a training log (a masked file)", append('logs/seg-572878.out', 'quillfeather\n'),
            "REFUSED: records/jobs/train-572878.log holds a word of the account holder's name")
    refused("a word of the holder's name in the README text", append('hf-texts/README.md', 'Thanks, Rook.\n'),
            "REFUSED: README.md holds a word of the account holder's name")
    refused("a word of the holder's name in the root README", replace('hf-texts/root-README.md', 'made up for this test.', 'made up by Rook.'),
            "REFUSED: $W/hf-texts/root-README.md holds a word of the account holder's name")
    refused('the account name in the root README', append('hf-texts/root-README.md', 'See /gpfs/scrubbed/%s.\n' % ACCOUNT),
            'REFUSED: $W/hf-texts/root-README.md holds the account name')
    refused('an e-mail address in the root README', append('hf-texts/root-README.md', 'Write to x@example.com.\n'),
            'REFUSED: $W/hf-texts/root-README.md holds something that looks like an e-mail address')
    refused('a string from standard input in submissions.jsonl', append('logs/submissions.jsonl', '{"note": "%s"}\n' % STDIN[0].upper()),
            'REFUSED: records/jobs/submissions.jsonl holds a string given on standard input')
    refused('a string from standard input in SOURCE.json', put('hf-texts/SOURCE.json', '{"by": "%s"}\n' % STDIN[1]),
            'REFUSED: SOURCE.json holds a string given on standard input')
    refused('an e-mail address in the smoke log', append('logs/smoke-572737.out', 'mail a.b-c@example.org\n'),
            'REFUSED: records/jobs/smoke-572737.log holds something that looks like an e-mail address')
    refused('an e-mail address in the package list', append('anytok-data/env/train.freeze.txt', 'x @ git+https://tok@example.com/x\n', 'p'),
            'REFUSED: requirements-freeze.txt holds something that looks like an e-mail address')
    refused('the account name in a receipt (receipts.json is not masked)',
            lambda t: t.write_receipt(25000, note='/gpfs/scrubbed/%s' % ACCOUNT), 'REFUSED: records/hf-upload/receipts.json holds the account name')
    refused('the account name in a script of kit/', append('kit/job_smoke.sh', 'T=/gpfs/scrubbed/%s/smoke\n' % ACCOUNT),
            'REFUSED: $W/kit/job_smoke.sh holds the account name, so it cannot be published as it was run')
    t, out = refused('a string from standard input in a staged path', lambda t: None, 'REFUSED: 2 staged path(s) hold a string given on standard input',
                     stdin='eval20000\n')
    check('a string from standard input in a staged path: the paths are not printed', 'eval20000' not in out, out)
    t, out = refused('several problems at once',
                     lambda t: (events(lambda rows: [dict(rows[0], by=ACCOUNT)] + rows[1:])(t), append('logs/seg-572725.out', 'Rook\n')(t)),
                     'REFUSED: nothing was written (2 problems above)')
    check('several problems at once: each file is named', 'metadata/events.jsonl holds the account name' in out
          and "records/jobs/train-572725.log holds a word of the account holder's name" in out, out)


def usage(scratch):
    t = Tree(scratch)
    for args in ((), ('',), ('abc',), ('572725,572878',), (' 572725',), ('572725 ',), ('572725  572878',), ('572725 572878', 'x'),
                 ('572725 572878', ''), ('572725 572878', '-', 'x'), ('572725 572878', '--'), ('572725 572725',), ('572725 572737',),
                 ('572061',)):
        before = t.snapshot()
        rc, out = t.call(*args)
        check('usage %r: exit 3, nothing done, Slurm and the user record not asked' % (args,),
              rc == 3 and out.startswith('usage: ') and t.snapshot() == before and not t.calls('sacct') and not t.calls('getent')
              and not t.leaks(out), out)


def pins():
    """The script's pins are the wrapper's, and the root README base is the copy of the Hub's README kept with the texts."""
    script, wrapper = SCRIPT.read_text(), WRAPPER.read_text()
    names = r"(heldout_tokenizers\.json|initial_eval\.json|run_config\.modal\.json)"
    ours = dict(re.findall(r"'%s': '([0-9a-f]{64})'" % names, script))
    theirs = dict(re.findall(r"'%s': '([0-9a-f]{64})'" % names, wrapper))
    found = re.search(r"SOURCE_RUN_CONFIG_SHA256 = '([0-9a-f]{64})'", wrapper)
    theirs['run_config.modal.json'] = found.group(1) if found else None
    check("pins: the three upstream hashes are the wrapper's RUN_FILE_SHA256 and SOURCE_RUN_CONFIG_SHA256",
          len(ours) == 3 and ours == theirs, (ours, theirs))
    found = re.search(r"ROOT_BASE = '([0-9a-f]{64})'", script)
    check('pins: ROOT_BASE is %s' % REAL_ROOT_BASE, found and found.group(1) == REAL_ROOT_BASE, found and found.group(1))
    base = HFPUB / 'precedents' / 'README.md'
    if base.is_file():
        check('pins: ROOT_BASE is the SHA-256 of precedents/README.md, the root README on the Hub', sha(base.read_bytes()) == REAL_ROOT_BASE)
    else:
        print('SKIP  pins: %s not found' % base)
    source = HFPUB.parent / 'uniform20k' / 'run' / 'initial_eval.json'
    if source.is_file():
        check("pins: the source repository's run/initial_eval.json has the pinned SHA-256", sha(source.read_bytes()) == ours.get('initial_eval.json'))


def real_texts(scratch):
    """The texts written for the Hub, filled with the mock run's facts, staged against the real base and its real pin."""
    base, folder = HFPUB / 'precedents' / 'README.md', HFPUB / 'texts'
    if not (base.is_file() and folder.is_dir()):
        print('SKIP  the real texts: %s not found' % HFPUB)
        return
    raw = {name: (folder / source).read_text() for name, source in (('README.md', 'README.md'), ('SOURCE.json', 'SOURCE.json'),
                                                                     ('root-README.md', 'root-README.new.md'))}
    left = set(re.findall(r'\{\{([A-Z_]+)\}\}', ''.join(raw.values())))
    source = json.loads(re.sub(r'\{\{([A-Z_]+)\}\}', lambda m: FILLS[m.group(1)], raw['SOURCE.json']))
    shared = {'continuation_of', 'source_revision', 'source_prefix', 'source_manifest_sha256', 'source_files', 'source_metadata_sha256',
              'trainer_sha256', 'input_bundle_manifest_sha256', 'start_step', 'stop_step'}
    check("real texts: SOURCE.json keeps regret-rl-20k/SOURCE.json's top-level keys for the shared facts",
          shared <= set(source) and (source['start_step'], source['stop_step']) == (20000, 40000), sorted(shared - set(source)))
    if not left:
        print("SKIP  the real texts are filled in with the real run's facts, which are not the mock run's: not staged here")
        return
    check('real texts: the placeholders left are exactly %s' % ', '.join(sorted(FILLS)), left == set(FILLS), sorted(left))
    filled = {name: re.sub(r'\{\{([A-Z_]+)\}\}', lambda m: FILLS[m.group(1)], text) for name, text in raw.items()}
    for fill, name in ((True, 'filled with the mock run\'s facts'), (False, 'unfilled')):
        t = Tree(scratch)
        t.pinned = list(UPSTREAM)              # the made-up run files; the base is the real one, at its real pin
        write(t.texts / 'root-README.base.md', base.read_bytes())
        for text_name, text in (filled if fill else raw).items():
            write(t.texts / text_name, text)
        rc, out = t.call(' '.join(JOBS), '-')
        if fill:
            staged = files_of(t.out) if t.out.is_dir() else {}
            root = filled['root-README.md'].encode()
            check('real texts, %s: exit 0, README.md and SOURCE.json staged as they are, NEXT 2 expects the real base %s'
                  % (name, REAL_ROOT_BASE[:12]),
                  rc == 0 and staged.get('README.md') == filled['README.md'].encode() and staged.get('SOURCE.json') == filled['SOURCE.json'].encode()
                  and ('echo "%s  $W/hf-texts/root-README.md"' % sha(root)) in out and ('--expect-root-sha256 %s --dry-run' % REAL_ROOT_BASE) in out
                  and not t.leaks(out), out)
        else:
            check('real texts, %s: refused for the placeholder, after the facts with the values to fill in' % name,
                  rc == 1 and 'still holds a {{...}} placeholder' in out and FACTS in out and not t.out.exists(), out)


def main():
    started = time.time()
    scratch = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir())
    scratch.mkdir(parents=True, exist_ok=True)
    version = subprocess.run([BASH, '-c', 'echo $BASH_VERSION'], stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()
    print('bash %s | python %s | scratch %s | script %s' % (version, sys.version.split()[0], scratch, SCRIPT))
    pins()
    happy(scratch)
    real_texts(scratch)
    refusals(scratch)
    usage(scratch)
    failed = [name for name, good in results if not good]
    print('\n%.0f seconds' % (time.time() - started))
    print('%d checks, %d failed%s' % (len(results), len(failed), ': ' + '; '.join(failed) if failed else ''))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
