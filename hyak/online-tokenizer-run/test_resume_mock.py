#!/usr/bin/env python3
"""End-to-end mock test of resume_regret_run.sh and resume_regret_gates.py. No cluster, no Slurm, nothing real is submitted.

  python test_resume_mock.py [SCRATCH_DIR]

For every scenario it builds a fake cluster tree in a fresh temporary folder, puts fake squeue, sacct, sbatch, git,
sha256sum, scontrol, hyakusage and mmlsquota first in PATH, and runs the real scripts. Only three strings of the shell
script are rewritten: its two root folders and the absolute path of mmlsquota. The gates file runs unchanged, with a
fake anytok_online package and a fake clone. The fake sbatch records every call, so each scenario can assert exactly
how many submissions happened and with which arguments, environment and working folder.
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHELL = HERE / 'resume_regret_run.sh'
GATES = HERE / 'resume_regret_gates.py'
BASH = os.environ.get('MOCK_BASH', '/bin/bash')
USER = os.environ.get('USER', 'tester')
SOURCES = ('direct_tokenizer_policy.py', 'online_tokenizer_training.py', 'online_reward_scoring.py',
           'rift_eval_memory.py', 'natural_transfer.py', 'pool_generalization.py')
COMMIT = '384350b4bb1f9dcd7b299ae81fec8d592236d34f'
FIRST_ROW = ('{"submitted_utc": "2026-11-28T05:47:25Z", "job": "536061", "segment": 1, "qos": "normal", "time_limit": "24:00:00", '
             '"clone": "anytok-online-regret (384350b + online-regret.patch)", "output": "/x/regret-run", "resume": false}\n')
FILESET = ('                         Block Limits                                    |     File Limits\n'
           'Filesystem type             GB      quota      limit   in_doubt    grace |    files   quota    limit in_doubt    grace  Remarks\n'
           'mmfs1      FILESET     %s    1300000    1300000         39     %s | 1305173411       0        0     5093     none \n')
USERQ = ('                         Block Limits                                               |     File Limits\n'
         'Filesystem Fileset    type             GB      quota      limit   in_doubt    grace |    files   quota    limit in_doubt    grace  Remarks\n'
         'mmfs1      scrubbed   USR             402     102400     112640          1     none |      399       0        0       80     none \n'
         'mmfs1      home       USR               1         10         11          0     none |      426       0        0        0     none \n')
FAKES = {
    'squeue': '''rc=$(cat "$MOCK_ROOT/state/squeue_rc" 2>/dev/null || echo 0)
if [ "$rc" != "0" ]; then echo "squeue: error: slurm_load_jobs error" >&2; exit "$rc"; fi
cat "$MOCK_ROOT/state/queue" 2>/dev/null; exit 0''',
    'sacct': '''case " $* " in
  *" --name="*) cat "$MOCK_ROOT/state/sacct_jobs" 2>/dev/null;;                          # the accounting list of the run's jobs
  *" -j 536061 "*) cat "$MOCK_ROOT/state/sacct";;                                        # the one job the fake knows
esac''',
    'sbatch': '''if [ "$1" = "--test-only" ]; then
  echo "sbatch: Job 999 to start at 2026-11-29T00:00:00 using 4 processors on nodes g001 in partition gpu-h200" >&2
  exit "$(cat "$MOCK_ROOT/state/test_rc" 2>/dev/null || echo 0)"
fi
{ echo "CALL cwd=$PWD"; printf 'ARG %s\\n' "$@"
  for v in ANYTOK_PYTHON HF_HUB_OFFLINE HF_HOME PYTHONDONTWRITEBYTECODE PYTHONNOUSERSITE; do echo "ENV $v=${!v:-<unset>}"; done
} >> "$MOCK_ROOT/state/sbatch-calls.log"
echo "sbatch: GPUs: 1" >&2; echo "sbatch: *COST: \\$3.60 (Est.)" >&2
rc=$(cat "$MOCK_ROOT/state/sbatch_rc" 2>/dev/null || echo 0)
if [ "$rc" != "0" ]; then echo "sbatch: error: Batch job submission failed" >&2; exit "$rc"; fi
echo "777001 anytok-online-regret PENDING" >> "$MOCK_ROOT/state/queue"
echo "777001" >> "$MOCK_ROOT/state/sacct_jobs"
echo "777001;tillicum"''',
    'git': '''case "$*" in
  "rev-parse HEAD") cat "$MOCK_ROOT/state/git_head";;
  "--no-optional-locks status --short") cat "$MOCK_ROOT/state/git_status";;
  *) echo "fake git: unexpected $*" >&2; exit 1;;
esac''',
    'sha256sum': 'if [ "$1" = "--quiet" ] && [ "$2" = "-c" ] && [ -f "$3" ]; then exit "$(cat "$MOCK_ROOT/state/patch_rc" 2>/dev/null || echo 0)"; fi; exit 1',
    'scontrol': 'echo "ReservationName=December8_Maintenance StartTime=2026-12-08T09:00:00 EndTime=2026-12-09T09:00:00 Duration=1-00:00:00 Nodes=g[001-024]"',
    'hyakusage': 'echo "  $USER             84.02 / 250.00      34%     total   2027-04-19      true  "',
    'mmlsquota': '''case " $* " in
  *" -j scrubbed "*) cat "$MOCK_ROOT/state/quota_fileset" 2>/dev/null;;
  *" -u "*) cat "$MOCK_ROOT/state/quota_user" 2>/dev/null;;
esac''',
}
PYTHON_WRAPPER = '''#!/bin/bash
if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then cat "$MOCK_ROOT/state/pip-freeze"; exit 0; fi
if [ -f "$MOCK_ROOT/state/gates_hook" ]; then . "$MOCK_ROOT/state/gates_hook"; fi
PYTHONPATH="$MOCK_ROOT/site" exec "$MOCK_PYTHON" -B "$@"
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data, executable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    if executable:
        path.chmod(0o755)
    return path


class Tree:
    def __init__(self, scratch, n=18150, pace=4.8, stage='stopped'):
        self.root = Path(tempfile.mkdtemp(prefix='resume-mock-', dir=scratch))
        r = self.root
        self.projects, self.w = r / 'projects', r / 'scrubbed/anytok-online-20k'
        self.setup, self.clone = self.projects / 'anytok-online-setup', self.projects / 'anytok-online-regret'
        self.run, self.state = self.w / 'regret-run', r / 'state'
        self.lock = self.setup / '.resume-submit.lock'
        for name, body in FAKES.items():
            write(r / 'bin' / name, '#!/bin/bash\n' + body + '\n', executable=True)
        write(self.projects / 'anytok-data/env/train/bin/python', PYTHON_WRAPPER, executable=True)
        (self.projects / 'anytok-data/input').mkdir(parents=True)
        for folder in (self.w / 'logs', self.w / '.hf-home', self.w / 'upload-receipts/regret-run', self.state):
            folder.mkdir(parents=True)
        # the fake generator package and the fake clone
        init = write(r / 'site/anytok_online/__init__.py', 'from . import anytok_online_native\n')
        native = write(r / 'site/anytok_online/anytok_online_native.py', '# stands for the compiled module\n')
        launcher = write(self.clone / 'scripts/run_online_tokenizer_training.py', '# launcher\n')
        write(self.clone / 'scripts/online_tokenizer_training.sbatch', '#!/bin/bash\n')
        sources = {name: sha(write(self.clone / 'scripts' / name, '# %s\n' % name).read_bytes()) for name in SOURCES}
        write(self.clone / 'scripts/run_raw_bpb_training.py',
              "from pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\n\n\ndef source_files():\n"
              "    return {'hf_hypernet/x.py': ROOT / 'trainer/x.py', 'scripts/y.py': ROOT / 'trainer/y.py'}\n")
        staged = {'hf_hypernet/x.py': b'# x\n', 'scripts/y.py': b'# y\n'}
        write(self.clone / 'trainer/x.py', staged['hf_hypernet/x.py'])
        write(self.clone / 'trainer/y.py', staged['scripts/y.py'])
        hashes = {name: sha(data) for name, data in sorted(staged.items())}
        revision = sha(json.dumps(hashes, sort_keys=True).encode())
        self.code = self.w / ('.raw-bpb-code-' + revision[:16])
        for name, data in staged.items():
            write(self.code / name, data)
        manifest_text = json.dumps(hashes, indent=2, sort_keys=True) + '\n'
        write(self.code / 'source-manifest.json', manifest_text)
        config = dict(launcher=sha(launcher.read_bytes()), sources=sources, generator=[sha(init.read_bytes()), sha(native.read_bytes())],
                      trainer=sha(manifest_text.encode()), smoke=False, seed=42)
        # the run folder
        start = datetime(2026, 11, 28, 6, 3, 7, 442002, tzinfo=timezone.utc)
        rows = [dict(at_utc=(start - timedelta(seconds=107)).isoformat(), stage='Loading Uniform student and optimizer', step=0, total=20000)]
        for step in range(1, n + 1):
            rows.append(dict(at_utc=(start + timedelta(seconds=pace * step)).isoformat(), stage='train', step=step, total=20000,
                             result=dict(step=step, gap_bpb=0.05)))
        last = dict(at_utc=(start + timedelta(seconds=pace * n + 30)).isoformat(), stage=stage, step=n, total=20000, best_step=5335, workers=[])
        rows.append(last)
        self.status = last
        write(self.run / 'events.jsonl', ''.join(json.dumps(row) + '\n' for row in rows))
        write(self.run / 'status.json', json.dumps(last, indent=2, sort_keys=True))
        write(self.run / 'milestones.json', '[]')
        write(self.run / 'run-config.json', json.dumps(config, indent=2, sort_keys=True))
        write(self.run / '.run.lock', '')
        self.save(n - n % 500 if n % 500 else n - 500, full=False)
        self.save(n, full=True)
        write(self.w / 'logs/regret-train-536061.log',
              b'/env/lib/triton/knobs.py:504: UserWarning: TRITON_DEFAULT_FP_FUSION is unset\n  warn_once(X)\n'
              + ''.join(json.dumps(row) + '\n' for row in rows[:-1]).encode()
              + b'Writing model shards:   0%|          | 0/1\rWriting model shards: 100%|##########| 1/1\n' + json.dumps(last).encode() + b'\n')
        # the initial checkpoint
        initial = self.w / 'uniform-init/checkpoints/step-020000'
        files = {name: write(initial / name, ('init ' + name).encode()).read_bytes()
                 for name in ('lm.pt', 'hypernet/config.json', 'hypernet/model.safetensors', 'optimizer.pt')}
        write(initial / 'manifest.json', json.dumps(dict(files={name: dict(bytes=len(data), sha256=sha(data)) for name, data in files.items()})))
        # the setup folder with the scripts under test
        text = SHELL.read_text()
        for old, new, count in (('P=/gpfs/projects/stf/$USER\n', 'P=%s\n' % self.projects, 1),
                                ('W=/gpfs/scrubbed/$USER/anytok-online-20k\n', 'W=%s\n' % self.w, 1),
                                ('/usr/lpp/mmfs/bin/mmlsquota', 'mmlsquota', 2)):
            assert text.count(old) == count, (old, text.count(old))
            text = text.replace(old, new)
        self.script = write(self.setup / 'resume_regret_run.sh', text)
        shutil.copy(GATES, self.setup / 'resume_regret_gates.py')
        write(self.setup / 'online-regret.sha256', 'x  scripts/a\n')
        write(self.setup / 'pip-freeze-regret-run.txt', 'torch==2.15.0+cu132\nnumpy==2.0.2\n')
        write(self.setup / 'submissions-regret-run.jsonl', FIRST_ROW)
        # what the fake commands answer
        self.set(queue='', sacct='COMPLETED|0:0\n', sacct_jobs='536061\n', git_head=COMMIT + '\n',
                 git_status=' M a\n M b\n M c\n M d\n', quota_fileset=FILESET % ('1159679', 'none'), quota_user=USERQ)
        write(self.state / 'pip-freeze', 'torch==2.15.0+cu132\nnumpy==2.0.2\n')

    def save(self, step, full):
        folder = self.run / ('step-%06d' % step)
        names = ['lm.pt', 'hypernet/config.json', 'hypernet/model.safetensors', 'policy.pt'] + (['optimizer.pt', 'state.pt'] if full else [])
        files = {name: write(folder / name, ('%s at %d' % (name, step)).encode()).read_bytes() for name in names}
        write(folder / 'manifest.json', json.dumps(dict(step=step, kind='full_restart_checkpoint' if full else 'weights_only_checkpoint',
                                                        files={name: dict(bytes=len(data), sha256=sha(data)) for name, data in files.items()})))
        return folder

    def set(self, **files):
        for name, text in files.items():
            write(self.state / name, text)

    def env(self):
        return dict(PATH='%s:/usr/bin:/bin:/usr/sbin:/sbin' % (self.root / 'bin'), USER=USER, HOME=str(self.root), MOCK_ROOT=str(self.root),
                    MOCK_PYTHON=sys.executable, LANG='C')

    def start(self, *args):
        return subprocess.Popen([BASH, str(self.script), *args], env=self.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                cwd=str(self.root))

    def call(self, *args):
        process = self.start(*args)
        out = process.communicate(timeout=120)[0]
        return process.returncode, out

    def calls(self):
        log = self.state / 'sbatch-calls.log'
        return log.read_text().split('CALL ')[1:] if log.exists() else []

    def records(self):
        return [json.loads(line) for line in (self.setup / 'resume-regret-run.jsonl').read_text().splitlines()]

    def submissions(self):
        return [json.loads(line) for line in (self.setup / 'submissions-regret-run.jsonl').read_text().splitlines()]


results = []


def check(name, condition, detail=''):
    results.append((name, bool(condition)))
    print('%s  %s%s' % ('PASS' if condition else 'FAIL', name, '' if condition else '\n      ' + str(detail)[-1500:]))


def main():
    scratch = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir())
    scratch.mkdir(parents=True, exist_ok=True)
    version = subprocess.run([BASH, '-c', 'echo $BASH_VERSION'], capture_output=True, text=True).stdout.strip()
    print('bash %s | python %s | scratch %s' % (version, sys.version.split()[0], scratch))

    # 1. healthy stop: check passes and submits nothing; submit submits exactly once with the original line plus --resume
    t = Tree(scratch)
    rc, out = t.call('check')
    check('healthy: check exits 0 and says every gate passed', rc == 0 and 'RESULT: every gate passed; nothing was submitted (check mode)' in out, out)
    check('healthy: check prints no refusal and 18 ok lines', 'REFUSE' not in out and out.count('  ok      ') == 18, out)
    check('healthy: check called no sbatch, left no lock, wrote one record row', not t.calls() and not t.lock.exists() and len(t.records()) == 1
          and t.records()[0]['refused'] == 0 and t.records()[0]['stopped_step'] == 18150, t.records())
    rc, out = t.call('submit')
    calls = t.calls()
    expected = ['--parsable', '--account=stf', '--qos=normal', '--time=04:00:00', '--job-name=anytok-online-regret',
                '--output=%s/logs/regret-train-%%j.log' % t.w, 'scripts/online_tokenizer_training.sbatch', '--inputs',
                '%s/anytok-data/input' % t.projects, '--checkpoint', '%s/uniform-init/checkpoints/step-020000' % t.w, '--output', str(t.run), '--resume']
    got = [line[4:] for line in calls[0].splitlines() if line.startswith('ARG ')] if calls else None
    env = dict(line[4:].split('=', 1) for line in calls[0].splitlines() if line.startswith('ENV ')) if calls else {}
    check('healthy: submit exits 0 and reports the job', rc == 0 and 'RESULT: submitted job 777001 (segment 2), resuming from update 18150' in out, out)
    check('healthy: exactly one sbatch call', len(calls) == 1, calls)
    check('healthy: the arguments are the original line with --time=04:00:00 and --resume', got == expected, got)
    check('healthy: submitted from the clone', bool(calls) and calls[0].splitlines()[0] == 'cwd=%s' % os.path.realpath(t.clone), calls[:1])
    check('healthy: the five variables are exported as before', env == dict(
        ANYTOK_PYTHON='%s/anytok-data/env/train/bin/python' % t.projects, HF_HUB_OFFLINE='1', HF_HOME='%s/.hf-home' % t.w,
        PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1'), env)
    rows = t.submissions()
    check('healthy: one submissions row appended, valid and complete', len(rows) == 2 and rows[1].get('job') == '777001' and rows[1].get('segment') == 2
          and rows[1].get('resume') is True and rows[1].get('resumed_from_update') == 18150 and rows[1].get('previous_job') == '536061'
          and rows[1].get('time_limit') == '04:00:00', rows)
    note = (t.lock / 'attempt').read_text() if (t.lock / 'attempt').exists() else ''
    check('healthy: the lock stays with a note naming the job', 'submitted job 777001' in note and 'stopped update 18150' in note, note)
    check('healthy: the sbatch messages were saved', (t.setup / 'submit-regret-run-segment2.err').read_text().count('COST') == 1)
    check('healthy: the run folder and the clone were not touched', not list(t.run.glob('**/__pycache__')) and not list(t.clone.glob('**/__pycache__'))
          and json.loads((t.run / 'status.json').read_text()) == t.status and sorted(p.name for p in t.run.iterdir()) == sorted(
              ['.run.lock', 'events.jsonl', 'milestones.json', 'run-config.json', 'status.json', 'step-018000', 'step-018150']))

    # 2. a second submit is refused by the lock; with the lock removed by hand it is refused by the queue and the record
    rc, out = t.call('submit')
    check('second submit: refused at the lock, exit 1, no new sbatch call', rc == 1 and 'a resume was already attempted' in out and len(t.calls()) == 1, out)
    rc, out = t.call('check')
    check('check after a submission: refuses (lock, queue, last submitted job, Slurm records)', rc == 1 and out.count('REFUSE') == 4, out)
    shutil.rmtree(t.lock)
    rc, out = t.call('submit')
    check('lock removed by hand, job pending: refused by the queue and the record, no new call, lock released again', rc == 1 and len(t.calls()) == 1
          and 'a job of mine is still queued or running' in out and "the last job submitted for this run is '777001'" in out and not t.lock.exists(), out)
    t.set(queue='')
    rc, out = t.call('submit')
    check('lock removed, resume job gone from the queue: still refused by my record and by Slurm records', rc == 1 and len(t.calls()) == 1
          and out.count('REFUSE') == 2 and "the last job submitted for this run is '777001'" in out and "Slurm's records name '777001'" in out, out)
    write(t.setup / 'submissions-regret-run.jsonl', FIRST_ROW)
    rc, out = t.call('submit')
    check('lock removed and my record lost: still refused, by Slurm records alone', rc == 1 and len(t.calls()) == 1
          and out.count('REFUSE') == 1 and "Slurm's records name '777001'" in out, out)

    # 3. two overlapping submit calls: one submission
    t = Tree(scratch)
    t.set(gates_hook='sleep 2\n')
    first = t.start('submit')
    time.sleep(0.5)
    second = t.start('submit')
    out2, out1 = second.communicate(timeout=120)[0], first.communicate(timeout=120)[0]
    check('overlap: exactly one sbatch call', len(t.calls()) == 1, out1 + out2)
    check('overlap: the first call submitted, the second was refused at the lock', first.returncode == 0 and second.returncode == 1
          and 'another submit call is running' in out2, out1 + out2)

    # 4. unhealthy states: every one refuses, submits nothing, and releases the lock
    def refuses(name, text, build=None, change=None, mode='submit', want_rc=1, args=()):
        tree = build() if build else Tree(scratch)
        if change:
            change(tree)
        code, output = tree.call(mode, *args)
        check('%s: exit %d, no sbatch call, lock released' % (name, want_rc), code == want_rc and not tree.calls() and not tree.lock.exists(), output)
        check('%s: says why' % name, text in output, output)
        return tree, output

    refuses('run already complete', 'status.json: stage \'complete\' at step 20000', build=lambda: Tree(scratch, n=20000, stage='complete'))
    refuses('previous job still running', "job 536061 is 'RUNNING|0:0'", change=lambda x: x.set(sacct='RUNNING|0:0\n', queue='536061 anytok-online-regret RUNNING\n'))
    refuses('previous job out of memory', "job 536061 is 'OUT_OF_MEMORY|0:125'", build=lambda: Tree(scratch, n=15000, stage='train'),
            change=lambda x: x.set(sacct='OUT_OF_MEMORY|0:125\n'))

    def failed(x):
        row = dict(x.status, stage='failed', error='Run configuration differs from the original')
        write(x.run / 'status.json', json.dumps(row))
        with (x.run / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
    refuses('a failed row', "status.json: stage 'failed'", change=failed)
    refuses('an unfinished save left behind', "unexpected entries ['.writing-abc123']", change=lambda x: (x.run / '.writing-abc123').mkdir())
    refuses('a replay archive', "unexpected entries ['superseded']", change=lambda x: (x.run / 'superseded').mkdir())
    refuses('a step folder newer than the stop', "unexpected entries ['step-018500']", change=lambda x: x.save(18500, full=False))
    refuses('the stop save is not a full restart', 'the newest full restart is step-018000, not step-018150',
            change=lambda x: ((x.run / 'step-018150/state.pt').unlink(), x.save(18000, full=True)))
    refuses('a damaged file in the stop save', "size or SHA-256 differs from the manifest: ['lm.pt']",
            change=lambda x: write(x.run / 'step-018150/lm.pt', 'lm.pt at 18151'))
    refuses('an extra file in the stop save', 'step-018150 holds', change=lambda x: write(x.run / 'step-018150/extra.bin', 'x'))
    refuses('an update missing from the log of events', 'events.jsonl does not hold updates 1..18150 exactly once each',
            change=lambda x: write(x.run / 'events.jsonl', ''.join(line for line in (x.run / 'events.jsonl').read_text().splitlines(True)
                                                                  if '"step": 9000,' not in line)))
    refuses('a half-written last row', 'events.jsonl does not end with a whole row',
            change=lambda x: write(x.run / 'events.jsonl', (x.run / 'events.jsonl').read_text()[:-1]))
    refuses('the launcher changed', "run identity differs from run-config.json in: ['launcher']",
            change=lambda x: write(x.clone / 'scripts/run_online_tokenizer_training.py', '# edited\n'))
    refuses('a source file changed', "run identity differs from run-config.json in: ['sources']",
            change=lambda x: write(x.clone / 'scripts/natural_transfer.py', '# edited\n'))
    refuses('the generator changed', "run identity differs from run-config.json in: ['generator']",
            change=lambda x: write(x.root / 'site/anytok_online/anytok_online_native.py', '# rebuilt\n'))
    refuses('the trainer source changed', 'staged trainer code', change=lambda x: write(x.clone / 'trainer/x.py', '# edited\n'))
    refuses('the staged trainer code changed', 'staged trainer code', change=lambda x: write(x.code / 'hf_hypernet/x.py', '# edited\n'))
    refuses('a traceback in the job log', 'regret-train-536061.log holds a traceback',
            change=lambda x: write(x.w / 'logs/regret-train-536061.log', b'Traceback (most recent call last):\n' + (x.w / 'logs/regret-train-536061.log').read_bytes()))
    refuses('the job log ends with something else', 'the last line of regret-train-536061.log is not the row in status.json',
            change=lambda x: write(x.w / 'logs/regret-train-536061.log', (x.w / 'logs/regret-train-536061.log').read_bytes() + b'slurmstepd: error: *** JOB CANCELLED ***\n'))
    refuses('the initial checkpoint lost a file', "initial checkpoint: missing or wrong size: ['optimizer.pt']",
            change=lambda x: (x.w / 'uniform-init/checkpoints/step-020000/optimizer.pt').unlink())
    refuses('too slow: more than the approved time', 'more than the 3.0 h the user approved', build=lambda: Tree(scratch, n=18150, pace=6.5))
    refuses('stopped too early: more than the approved time', 'more than the 3.0 h the user approved', build=lambda: Tree(scratch, n=17000))
    refuses('a time limit with too little spare', 'leaves less than a quarter spare', args=('03:00:00',))
    refuses('the clone is at another commit', 'clone is not at', change=lambda x: x.set(git_head='0000\n'))
    refuses('a patched file differs', 'a patched file differs from the reviewed patch', change=lambda x: x.set(patch_rc='1'))
    refuses('a fifth changed file', 'git status shows 5 changed or new files', change=lambda x: x.set(git_status=' M a\n M b\n M c\n M d\n?? e\n'))
    refuses('the package list changed', "package list changed", change=lambda x: x.set(**{'pip-freeze': 'torch==2.16.0\n'}))
    refuses('squeue fails', 'squeue failed (exit 1)', change=lambda x: x.set(squeue_rc='1'))
    refuses('the fileset is over quota with a grace period', 'scrubbed fileset quota reads', change=lambda x: x.set(quota_fileset=FILESET % ('1300500', '7 days')))
    refuses('the fileset is nearly full', 'scrubbed fileset quota reads', change=lambda x: x.set(quota_fileset=FILESET % ('1299500', 'none')))
    refuses('the quota command prints nothing', 'scrubbed fileset quota reads', change=lambda x: x.set(quota_fileset='', quota_user=''))
    refuses('the submissions record is missing', 'the last job submitted for this run is', change=lambda x: (x.setup / 'submissions-regret-run.jsonl').unlink())
    refuses('the accounting query answers nothing', "Slurm's records name ''", change=lambda x: x.set(sacct_jobs=''))
    refuses('a newer job of the run is in Slurm records', "Slurm's records name '600000'", change=lambda x: x.set(sacct_jobs='536061\n600000\n'))
    refuses('the previous job is unknown to Slurm', "job 536060 is ''", args=('04:00:00', '536060'))
    refuses('the checks file is missing', 'the Python checks did not finish', change=lambda x: (x.setup / 'resume_regret_gates.py').unlink())
    refuses('the Python checks crash', 'the Python checks did not finish', change=lambda x: x.set(gates_hook='echo boom; exit 1\n'))
    refuses('a job appears while the gates run', 'the queue is no longer empty',
            change=lambda x: x.set(gates_hook='echo "888 other-job PENDING" >> "$MOCK_ROOT/state/queue"\n'))
    refuses('check mode: Slurm rejects the line', 'sbatch --test-only did not accept the line', change=lambda x: x.set(test_rc='1'), mode='check')

    # 5. sbatch itself fails: exit 2, the lock stays, nothing is recorded as submitted
    t = Tree(scratch)
    t.set(sbatch_rc='1')
    rc, out = t.call('submit')
    check('sbatch fails: exit 2, one attempt, lock stays with the reason, no submissions row', rc == 2 and len(t.calls()) == 1 and t.lock.exists()
          and 'sbatch exit 1' in (t.lock / 'attempt').read_text() and len(t.submissions()) == 1 and 'RESULT: sbatch failed' in out, out)
    rc, out = t.call('submit')
    check('sbatch failed earlier: a retry is refused at the lock', rc == 1 and len(t.calls()) == 1 and 'a resume was already attempted' in out, out)

    # 5b. the job is submitted but its row cannot be written: exit 4 and a loud message; the lock still guards
    t = Tree(scratch)
    (t.setup / 'submissions-regret-run.jsonl').chmod(0o444)
    rc, out = t.call('submit')
    check('row not written: exit 4, one sbatch call, loud message, lock stays', rc == 4 and len(t.calls()) == 1 and 'WAS SUBMITTED, but its row is missing' in out
          and 'submitted job 777001' in (t.lock / 'attempt').read_text(), out)
    (t.setup / 'submissions-regret-run.jsonl').chmod(0o644)
    rc, out = t.call('submit')
    check('row not written earlier: a retry is refused at the lock', rc == 1 and len(t.calls()) == 1, out)

    # 5c. a lock left empty by a killed call says so
    t = Tree(scratch)
    t.lock.mkdir()
    rc, out = t.call('submit')
    check('empty lock from a killed call: refused, and the message explains it', rc == 1 and not t.calls() and 'no note in it' in out and t.lock.exists(), out)

    # 6. usage
    t = Tree(scratch)
    for args, text in (((), 'usage:'), (('submit', '12:00:00'), 'the time limit must be'), (('submit', '04:00:00', 'abc'), 'the previous job must be'),
                       (('run',), 'usage:')):
        rc, out = t.call(*args)
        check('usage %r: exit 3, nothing written' % (args,), rc == 3 and text in out and not t.calls() and not t.lock.exists()
              and not (t.setup / 'resume-regret-run.jsonl').exists(), out)

    # 7. every record row is valid JSON, whatever the branch
    t = Tree(scratch, n=20000, stage='complete')
    t.call('check'); t.call('submit')
    t.set(gates_hook='exit 1\n')
    t.call('submit')
    try:
        rows = t.records()
        check('record rows: three valid rows with numbers', len(rows) == 3 and all(isinstance(row['refused'], int) and isinstance(row['stopped_step'], int)
                                                                                 and isinstance(row['estimate_hours'], float) for row in rows), rows)
    except ValueError as exc:
        check('record rows: valid JSON', False, exc)

    failed_names = [name for name, good in results if not good]
    print('\n%d checks, %d failed%s' % (len(results), len(failed_names), ': ' + '; '.join(failed_names) if failed_names else ''))
    return 1 if failed_names else 0


if __name__ == '__main__':
    sys.exit(main())
