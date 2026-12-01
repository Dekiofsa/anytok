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
  *" -j 536061 "*) cat "$MOCK_ROOT/state/sacct";;                                        # the run's first job
  *" -j "*) cat "$MOCK_ROOT/state/sacct-$(echo " $* " | sed -n 's/.* -j \\([0-9][0-9]*\\) .*/\\1/p')" 2>/dev/null;;   # a job this test submitted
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
job=$(cat "$MOCK_ROOT/state/next_job" 2>/dev/null || echo 777001)
echo $((job + 1)) > "$MOCK_ROOT/state/next_job"
echo "$job anytok-online-regret PENDING" >> "$MOCK_ROOT/state/queue"
echo "$job" >> "$MOCK_ROOT/state/sacct_jobs"
echo "PENDING|0:0" > "$MOCK_ROOT/state/sacct-$job"
echo "$job;tillicum"''',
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
    """A fake cluster. By default the run stopped cleanly at update n. With killed=True, Slurm killed the job at its time
    limit after it logged update n: the newest full restart is the last multiple of 2,000, the weights-only folders after
    it and the four record files have upload receipts, and one unfinished save (.writing-*) is left in the run folder."""

    def __init__(self, scratch, n=18150, pace=4.8, stage='stopped', killed=False):
        self.root = Path(tempfile.mkdtemp(prefix='resume-mock-', dir=scratch))
        r = self.root
        self.projects, self.w = r / 'projects', r / 'scrubbed/anytok-online-20k'
        self.setup, self.clone = self.projects / 'anytok-online-setup', self.projects / 'anytok-online-regret'
        self.run, self.state = self.w / 'regret-run', r / 'state'
        self.receipts = self.w / 'upload-receipts/regret-run'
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
        if killed:                       # no stop row: the last row is the last training update the job logged
            last = rows[-1]
        else:
            last = dict(at_utc=(start + timedelta(seconds=pace * n + 30)).isoformat(), stage=stage, step=n, total=20000, best_step=5335, workers=[])
            rows.append(last)
        self.status = last
        write(self.run / 'events.jsonl', ''.join(json.dumps(row) + '\n' for row in rows))
        write(self.run / 'status.json', json.dumps(last, indent=2, sort_keys=True))
        write(self.run / 'milestones.json', '[]')
        write(self.run / 'run-config.json', json.dumps(config, indent=2, sort_keys=True))
        write(self.run / '.run.lock', '')
        if killed:
            self.restart = n - n % 2000
            self.save(self.restart, full=True)
            self.after = list(range(self.restart + 500, n + 1, 500))
            for step in self.after:
                self.save(step, full=False)
            self.unfinished = self.run / '.writing-k3j9x2a1'
            write(self.unfinished / 'hypernet/config.json', '{"partial": tru')
            write(self.w / 'logs/regret-train-536061.log',
                  b'/env/lib/triton/knobs.py:504: UserWarning: TRITON_DEFAULT_FP_FUSION is unset\n  warn_once(X)\n'
                  + ''.join(json.dumps(row) + '\n' for row in rows).encode()
                  + b'Writing model shards:   0%|          | 0/1\n'
                  + b'slurmstepd: error: *** JOB 536061 ON g001 CANCELLED AT 2026-11-29T05:47:58 DUE TO TIME LIMIT ***\n')
        else:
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
        self.set(queue='', sacct='TIMEOUT|0:0\n' if killed else 'COMPLETED|0:0\n', sacct_jobs='536061\n', git_head=COMMIT + '\n',
                 git_status=' M a\n M b\n M c\n M d\n', quota_fileset=FILESET % ('1159679', 'none'), quota_user=USERQ)
        write(self.state / 'pip-freeze', 'torch==2.15.0+cu132\nnumpy==2.0.2\n')
        # the uploader's receipts for what --resume will move or rewrite
        if killed:
            for step in self.after:
                self.receipt(step)
            self.records_receipt()

    def receipt(self, number, **changes):
        """The uploader's receipt for a step folder, as it writes it; a change to None removes that key."""
        step = number
        folder = self.run / ('step-%06d' % step)
        manifest = json.loads((folder / 'manifest.json').read_text())
        target = 'online-regret-20k/' + folder.name
        body = dict(commit='c0ffee' * 6 + 'c0ff', item=folder.name, kind=manifest['kind'], repo='example-owner/example-models',
                    path_in_repo=target, step=step, verified_at_utc='2026-11-29T06:39:31+00:00',
                    manifest_sha256=sha((folder / 'manifest.json').read_bytes()),
                    files={'%s/%s' % (target, name): dict(bytes=record['bytes'], sha256=record['sha256'])
                           for name, record in sorted(manifest['files'].items())})
        body.update(changes)
        write(self.receipts / (folder.name + '.json'), json.dumps({k: v for k, v in body.items() if v is not None}, indent=2, sort_keys=True))

    def records_receipt(self, name=None, **changes):
        """The uploader's receipt for the four record files as they are now; a change to None removes that key."""
        step = self.status['step']
        target = 'online-regret-20k'
        files = {}
        for record in ('events.jsonl', 'milestones.json', 'run-config.json', 'status.json'):
            data = (self.run / record).read_bytes()
            files['%s/%s' % (target, record)] = dict(bytes=len(data), sha256=sha(data))
        body = dict(commit='c0ffee' * 6 + 'c0ff', item='records-ended-%06d' % step, repo='example-owner/example-models',
                    path_in_repo=target, stage=self.status['stage'], step=step, verified_at_utc='2026-11-29T06:39:35+00:00', files=files)
        body.update(changes)
        write(self.receipts / ((name or 'records-ended-%06d' % step) + '.json'),
              json.dumps({k: v for k, v in body.items() if v is not None}, indent=2, sort_keys=True))

    def edit_json(self, path, change):
        data = json.loads(path.read_text())
        change(data)
        write(path, json.dumps(data, indent=2, sort_keys=True))

    def snapshot(self):
        """Every path under the run folder and the receipts folder, with the SHA-256 of each file."""
        return {str(path.relative_to(self.w)): sha(path.read_bytes()) if path.is_file() else 'dir'
                for folder in (self.run, self.receipts) for path in sorted(folder.rglob('*'))}

    def save(self, step, full):
        folder = self.run / ('step-%06d' % step)
        names = ['lm.pt', 'hypernet/config.json', 'hypernet/model.safetensors', 'policy.pt'] + (['optimizer.pt', 'state.pt'] if full else [])
        files = {name: write(folder / name, ('%s at %d' % (name, step)).encode()).read_bytes() for name in names}
        write(folder / 'manifest.json', json.dumps(dict(step=step, kind='full_restart_checkpoint' if full else 'weights_only_checkpoint',
                                                        files={name: dict(bytes=len(data), sha256=sha(data)) for name, data in files.items()})))
        return folder

    def ran(self, job, stop, pace=3.7, ended='COMPLETED|0:0'):
        """What job `job` leaves when the launcher resumes from the newest full restart, trains to update `stop`, writes a
        full restart there and reports "stopped" ("complete" at 20,000). First the launcher's own replay step, as in
        rollback_uncommitted_steps: step folders after the restart and the whole events.jsonl go into superseded/."""
        run = self.run
        restart = max(int(folder.name[5:]) for folder in run.glob('step-*') if (folder / 'state.pt').is_file())
        newer = [folder for folder in run.glob('step-*') if folder.is_dir() and int(folder.name[5:]) > restart]
        original = (run / 'events.jsonl').read_bytes()
        kept = b''.join(row for row in original.splitlines(keepends=True) if json.loads(row).get('step', 0) <= restart)
        if newer or original != kept:
            self.archive = run / 'superseded' / ('after-%06d-k7x_2m9q' % restart)
            self.archive.mkdir(parents=True)
            if original != kept:
                write(self.archive / 'events.jsonl', original)
                write(run / 'events.jsonl', kept)
            for folder in newer:
                folder.rename(self.archive / folder.name)
        begin = datetime.fromisoformat(json.loads(kept.splitlines()[-1])['at_utc']) + timedelta(hours=44)   # two days later
        rows = [dict(at_utc=begin.isoformat(), stage='Loading Uniform student and optimizer', step=restart, total=20000)]
        for step in range(restart + 1, stop + 1):
            rows.append(dict(at_utc=(begin + timedelta(seconds=139 + pace * (step - restart))).isoformat(), stage='train', step=step,
                             total=20000, result=dict(step=step, gap_bpb=0.05)))
        last = dict(at_utc=(begin + timedelta(seconds=169 + pace * (stop - restart))).isoformat(), stage='complete' if stop == 20000 else 'stopped',
                    step=stop, total=20000, best_step=5335, workers=[])
        rows.append(last)
        with (run / 'events.jsonl').open('a') as stream:
            stream.write(''.join(json.dumps(row) + '\n' for row in rows))
        write(run / 'status.json', json.dumps(last, indent=2, sort_keys=True))
        self.status = last
        for step in range(restart - restart % 500 + 500, stop, 500):
            self.save(step, full=step % 2000 == 0)
        self.save(stop, full=True)
        write(self.w / ('logs/regret-train-%s.log' % job),
              b'/env/lib/triton/knobs.py:504: UserWarning: TRITON_DEFAULT_FP_FUSION is unset\n  warn_once(X)\n'
              + ''.join(json.dumps(row) + '\n' for row in rows[:-1]).encode()
              + b'Writing model shards:   0%|          | 0/1\rWriting model shards: 100%|##########| 1/1\n' + json.dumps(last).encode() + b'\n')
        self.set(queue='', **{'sacct-%s' % job: ended + '\n'})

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
    scratch = scratch.resolve()   # macOS keeps its temporary folder behind a symlink; the fake sbatch records the folder as the shell names it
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
    check('healthy: the rows say state clean, with the stopped update as the restart and the last logged update',
          rows[1].get('state') == 'clean' and rows[1].get('last_logged_update') == 18150 and len(t.records()) == 2
          and all(row['state'] == 'clean' and row['stopped_step'] == 18150 and row['resume_from_update'] == 18150 for row in t.records()), (rows, t.records()))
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
    for args in (('check', '04:00:00', '536061', 'killed'), ('submit', '04:00:00', '536061', 'TIMEOUT'), ('submit', '04:00:00', '536061', ''),
                 ('submit', '04:00:00', '536061', 'timeout', 'yes')):
        rc, out = t.call(*args)
        check('usage %r: exit 3, nothing written' % (args,), rc == 3 and 'usage:' in out and not t.calls() and not t.lock.exists()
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

    # 8. the timeout state: Slurm killed the job at its time limit after update 19,187; --resume restarts from step-018000
    TIMEOUT = ('04:00:00', '536061', 'timeout')

    def killed(**options):
        return Tree(scratch, n=19187, killed=True, **options)

    def line(tree):
        return ['--parsable', '--account=stf', '--qos=normal', '--time=04:00:00', '--job-name=anytok-online-regret',
                '--output=%s/logs/regret-train-%%j.log' % tree.w, 'scripts/online_tokenizer_training.sbatch', '--inputs',
                '%s/anytok-data/input' % tree.projects, '--checkpoint', '%s/uniform-init/checkpoints/step-020000' % tree.w,
                '--output', str(tree.run), '--resume']

    t = killed()
    before = t.snapshot()
    rc, out = t.call('check', *TIMEOUT)
    check('timeout healthy: check exits 0 and says every gate passed', rc == 0 and 'RESULT: every gate passed; nothing was submitted (check mode)' in out, out)
    check('timeout healthy: check prints no refusal and 21 ok lines', 'REFUSE' not in out and out.count('  ok      ') == 21, out)
    check('timeout healthy: the header names the state', '| state timeout |' in out.splitlines()[0], out)
    check('timeout healthy: Slurm\'s TIMEOUT is the expected ending', 'ok      job 536061 ended TIMEOUT 0:0' in out, out)
    check('timeout healthy: the gates name the restart, both folders after it, the records receipt and the unfinished save',
          all(text in out for text in ('step-018000: full restart, 7 files', 'step-018500: weights only, 5 files', 'step-019000: weights only, 5 files',
                                       'records-ended-019187.json: the 4 record files', 'status.json: the killed job last logged update 19187',
                                       'one unfinished save, .writing-k3j9x2a1, left as it is', 'its last JSON row equals status.json (2 other lines after it)',
                                       '2000 updates from the restart at 18000 at 4.80 s each: about 2.75 h')), out)
    check('timeout healthy: the information line shows which receipts exist',
          'uploader: receipts for the step folders after step-018000: step-018500 yes; step-019000 yes; records at update 19187 yes, refusals 0' in out, out)
    check('timeout healthy: the information lines show the uploader\'s state file and STOP file',
          'uploader process: no state file, STOP file no (run again under the same prefix after the resume, it replaces' in out, out)
    rows = t.records()
    check('timeout healthy: check called no sbatch, left no lock, wrote one row with the state and both updates', not t.calls() and not t.lock.exists()
          and len(rows) == 1 and rows[0]['state'] == 'timeout' and rows[0]['refused'] == 0 and rows[0]['stopped_step'] == 19187
          and rows[0]['resume_from_update'] == 18000, rows)
    rc, out = t.call('submit', *TIMEOUT)
    calls = t.calls()
    got = [line_[4:] for line_ in calls[0].splitlines() if line_.startswith('ARG ')] if calls else None
    check('timeout healthy: submit exits 0 and reports the restart update', rc == 0 and 'RESULT: submitted job 777001 (segment 2), resuming from update 18000' in out, out)
    check('timeout healthy: exactly one sbatch call, the same line as the clean state (it ends with --resume)', len(calls) == 1 and got == line(t), got)
    check('timeout healthy: submitted from the clone', bool(calls) and calls[0].splitlines()[0] == 'cwd=%s' % os.path.realpath(t.clone), calls[:1])
    rows = t.submissions()
    check('timeout healthy: the submissions row says the job resumes from R = 18000 and the killed job last logged 19187',
          len(rows) == 2 and rows[1].get('job') == '777001' and rows[1].get('segment') == 2 and rows[1].get('state') == 'timeout'
          and rows[1].get('resume') is True and rows[1].get('resumed_from_update') == 18000 and rows[1].get('last_logged_update') == 19187
          and rows[1].get('previous_job') == '536061' and rows[1].get('time_limit') == '04:00:00', rows)
    rows = t.records()
    check('timeout healthy: the record row of the submission names the job, the state and both updates', len(rows) == 2 and rows[1]['job'] == '777001'
          and rows[1]['state'] == 'timeout' and rows[1]['stopped_step'] == 19187 and rows[1]['resume_from_update'] == 18000, rows)
    note = (t.lock / 'attempt').read_text() if (t.lock / 'attempt').exists() else ''
    check('timeout healthy: the lock stays with a note naming the job and both updates', 'submitted job 777001' in note
          and 'killed at its time limit after update 19187, resuming from update 18000' in note, note)
    check('timeout healthy: nothing in the run folder or the receipts changed, the unfinished save included',
          t.snapshot() == before and t.unfinished.is_dir() and not list(t.run.glob('**/__pycache__')), sorted(set(t.snapshot().items()) ^ set(before.items())))
    rc, out = t.call('submit', *TIMEOUT)
    check('timeout second submit: refused at the lock, exit 1, no new sbatch call', rc == 1 and 'a resume was already attempted' in out and len(t.calls()) == 1, out)
    rc, out = t.call('check', *TIMEOUT)
    check('timeout check after the submission: refuses (lock, queue, last submitted job, Slurm records)', rc == 1 and out.count('REFUSE') == 4, out)

    receipts = lambda x, name: x.receipts / name
    log_of = lambda x: x.w / 'logs/regret-train-536061.log'
    # how Slurm says the job ended, against the state the caller chose
    refuses('timeout state: Slurm says COMPLETED', "job 536061 is 'COMPLETED|0:0' (need TIMEOUT|0:0)", build=killed,
            change=lambda x: x.set(sacct='COMPLETED|0:0\n'), args=TIMEOUT)
    refuses('timeout state: Slurm says OUT_OF_MEMORY', "job 536061 is 'OUT_OF_MEMORY|0:125' (need TIMEOUT|0:0)", build=killed,
            change=lambda x: x.set(sacct='OUT_OF_MEMORY|0:125\n'), args=TIMEOUT)
    refuses('clean state: Slurm says TIMEOUT', "job 536061 is 'TIMEOUT|0:0' (need COMPLETED|0:0)", change=lambda x: x.set(sacct='TIMEOUT|0:0\n'))
    refuses('clean state on the killed run', "job 536061 is 'TIMEOUT|0:0' (need COMPLETED|0:0)", build=killed)
    refuses('timeout state on a clean stop', 'status.json: stage \'stopped\' at step 18150 (need "train"',
            change=lambda x: x.set(sacct='TIMEOUT|0:0\n'), args=TIMEOUT)
    # the step folders after the restart and their receipts
    refuses('timeout: a step folder after the restart has no receipt', 'step-019000: no receipt step-019000.json', build=killed,
            change=lambda x: receipts(x, 'step-019000.json').unlink(), args=TIMEOUT)
    refuses('timeout: a receipt whose manifest_sha256 differs', "step-019000: its receipt's manifest_sha256 is not the SHA-256 of its manifest.json",
            build=killed, change=lambda x: x.receipt(19000, manifest_sha256='0' * 64), args=TIMEOUT)
    refuses('timeout: a receipt without verified_at_utc', 'step-018500: its receipt has no verified_at_utc', build=killed,
            change=lambda x: x.receipt(18500, verified_at_utc=None), args=TIMEOUT)
    refuses('timeout: a receipt with an empty verified_at_utc', 'step-018500: its receipt has no verified_at_utc', build=killed,
            change=lambda x: x.receipt(18500, verified_at_utc=''), args=TIMEOUT)
    refuses('timeout: a receipt for another update', 'step-018500: its receipt is for update 18000', build=killed,
            change=lambda x: x.receipt(18500, step=18000), args=TIMEOUT)
    refuses('timeout: a receipt listing a file the manifest does not', "step-019000: its receipt's files differ from its manifest's", build=killed,
            change=lambda x: x.edit_json(receipts(x, 'step-019000.json'), lambda d: d['files'].update(
                {'online-regret-20k/step-019000/optimizer.pt': dict(bytes=1, sha256='0' * 64)})), args=TIMEOUT)
    refuses('timeout: a receipt with another size', "step-019000: its receipt's files differ from its manifest's", build=killed,
            change=lambda x: x.edit_json(receipts(x, 'step-019000.json'), lambda d: d['files']['online-regret-20k/step-019000/lm.pt'].update(bytes=1)),
            args=TIMEOUT)
    refuses('timeout: a receipt that is not JSON', 'step-018500: receipt step-018500.json cannot be read', build=killed,
            change=lambda x: write(receipts(x, 'step-018500.json'), '{"step": 18500,'), args=TIMEOUT)
    refuses('timeout: a step folder after the restart is a full restart', 'the newest full restart is step-019000; the killed job started at update 0',
            build=killed, change=lambda x: (shutil.rmtree(x.run / 'step-019000'), x.save(19000, full=True), x.receipt(19000)), args=TIMEOUT)
    refuses('timeout: a step folder after the restart holds state.pt', 'step-018500 holds state.pt: a full restart after step-018000', build=killed,
            change=lambda x: (x.run / 'step-018500/state.pt').mkdir(), args=TIMEOUT)
    refuses('timeout: a step folder after the last logged update', "step folders after the last logged update 19187: ['step-019500']", build=killed,
            change=lambda x: (x.save(19500, full=False), x.receipt(19500)), args=TIMEOUT)
    refuses('timeout: a file in a step folder after the restart changed', "step-018500: size or SHA-256 differs from the manifest: ['policy.pt']",
            build=killed, change=lambda x: write(x.run / 'step-018500/policy.pt', 'policy.pt at 18501'), args=TIMEOUT)
    # the restart itself
    refuses('timeout: a file of the restart changed after its manifest', "step-018000: size or SHA-256 differs from the manifest: ['lm.pt']",
            build=killed, change=lambda x: write(x.run / 'step-018000/lm.pt', 'lm.pt at 18001'), args=TIMEOUT)
    refuses('timeout: the restart lost its state.pt', 'the newest full restart is None', build=killed,
            change=lambda x: (x.run / 'step-018000/state.pt').unlink(), args=TIMEOUT)
    # the records receipt
    refuses('timeout: the records receipt is missing', 'records receipt: no receipt records-ended-019187.json', build=killed,
            change=lambda x: receipts(x, 'records-ended-019187.json').unlink(), args=TIMEOUT)
    refuses('timeout: the records receipt has another events.jsonl hash', 'records receipt: its files differ from the record files now in the run folder',
            build=killed, change=lambda x: x.edit_json(receipts(x, 'records-ended-019187.json'),
                                                       lambda d: d['files']['online-regret-20k/events.jsonl'].update(sha256='0' * 64)), args=TIMEOUT)
    refuses('timeout: a records receipt for another update', 'records receipt: it is for update 19100, not 19187', build=killed,
            change=lambda x: x.records_receipt(step=19100), args=TIMEOUT)
    refuses('timeout: only a records receipt from another update', 'records receipt: no receipt records-ended-019187.json', build=killed,
            change=lambda x: receipts(x, 'records-ended-019187.json').rename(receipts(x, 'records-ended-019100.json')), args=TIMEOUT)
    refuses('timeout: the records receipt without verified_at_utc', 'records receipt: it has no verified_at_utc', build=killed,
            change=lambda x: x.records_receipt(verified_at_utc=None), args=TIMEOUT)
    refuses('timeout: the records receipt is for a stop', 'records receipt: it is for stage \'stopped\'', build=killed,
            change=lambda x: x.records_receipt(stage='stopped'), args=TIMEOUT)
    refuses('timeout: a record file changed after its receipt', 'records receipt: its files differ from the record files now in the run folder',
            build=killed, change=lambda x: write(x.run / 'milestones.json', '[ ]'), args=TIMEOUT)
    # the run folder
    refuses('timeout: no unfinished save', 'unfinished saves [] (need exactly one .writing-* folder)', build=killed,
            change=lambda x: shutil.rmtree(x.unfinished), args=TIMEOUT)
    refuses('timeout: two unfinished saves', "unfinished saves ['.writing-k3j9x2a1', '.writing-zz9'] (need exactly one", build=killed,
            change=lambda x: (x.run / '.writing-zz9').mkdir(), args=TIMEOUT)
    refuses('timeout: the unfinished save is a file', "unexpected entries ['.writing-k3j9x2a1']", build=killed,
            change=lambda x: (shutil.rmtree(x.unfinished), write(x.unfinished, 'x')), args=TIMEOUT)
    refuses('timeout: a replay archive (a rollback already happened)', "unexpected entries ['superseded']", build=killed,
            change=lambda x: (x.run / 'superseded').mkdir(), args=TIMEOUT)
    refuses('timeout: a stray file in the run folder', "unexpected entries ['.events-abc']", build=killed,
            change=lambda x: write(x.run / '.events-abc', ''), args=TIMEOUT)
    # status, events, log, time
    refuses('timeout: status.json says stopped', 'status.json: stage \'stopped\' at step 19187 (need "train"', build=killed,
            change=lambda x: x.edit_json(x.run / 'status.json', lambda d: d.update(stage='stopped')), args=TIMEOUT)
    refuses('timeout: an update missing from the log of events', 'events.jsonl does not hold updates 1..19187 exactly once each', build=killed,
            change=lambda x: write(x.run / 'events.jsonl', ''.join(row for row in (x.run / 'events.jsonl').read_text().splitlines(True)
                                                                   if '"step": 18900,' not in row)), args=TIMEOUT)
    refuses('timeout: a traceback in the job log', 'regret-train-536061.log holds a traceback', build=killed,
            change=lambda x: write(log_of(x), log_of(x).read_bytes() + b'Traceback (most recent call last):\n'), args=TIMEOUT)
    refuses('timeout: the log\'s last JSON row is not status.json', 'the last JSON row of regret-train-536061.log is not the row in status.json',
            build=killed, change=lambda x: write(log_of(x), log_of(x).read_bytes() + b'{"stage": "train", "step": 19188}\n'), args=TIMEOUT)
    refuses('timeout: too slow: an estimate above the approved maximum', 'more than the 3.0 h the user approved', build=lambda: killed(pace=5.5), args=TIMEOUT)
    refuses('timeout: a time limit with too little spare', 'leaves less than a quarter spare', build=killed, args=('03:00:00', '536061', 'timeout'))
    refuses('timeout: the Python checks crash', 'the Python checks did not finish', build=killed, change=lambda x: x.set(gates_hook='echo boom; exit 1\n'),
            args=TIMEOUT)
    refuses('timeout check mode: a receipt missing', 'step-018500: no receipt step-018500.json', build=killed,
            change=lambda x: receipts(x, 'step-018500.json').unlink(), mode='check', args=TIMEOUT)

    # 8b. after the review: receipts tied to the run's place on the Hub, R equal to L, a malformed facts line, the information lines
    def elsewhere(name, path):
        return lambda x: x.edit_json(receipts(x, name), lambda d: d.update(path_in_repo=path, files={
            path + key[len(d['path_in_repo']):]: value for key, value in d['files'].items()}))
    refuses('timeout: a step receipt for another place on the Hub',
            "step-019000: its receipt is for 'scratch-copy/step-019000' on the Hub, not online-regret-20k/step-019000", build=killed,
            change=elsewhere('step-019000.json', 'scratch-copy/step-019000'), args=TIMEOUT)
    refuses('timeout: the records receipt for another place on the Hub', "records receipt: it is for 'scratch-copy' on the Hub, not online-regret-20k",
            build=killed, change=elsewhere('records-ended-019187.json', 'scratch-copy'), args=TIMEOUT)
    refuses('timeout: a step receipt without a repository', 'step-019000: its receipt names no repository', build=killed,
            change=lambda x: x.receipt(19000, repo=None), args=TIMEOUT)
    refuses('timeout: a step receipt for another repository',
            'records receipt: it and the receipts of the step folders do not all name the same repository', build=killed,
            change=lambda x: x.receipt(18500, repo='someone-else/other-models'), args=TIMEOUT)
    refuses('timeout: the records receipt for another repository',
            'records receipt: it and the receipts of the step folders do not all name the same repository', build=killed,
            change=lambda x: x.records_receipt(repo='someone-else/other-models'), args=TIMEOUT)
    refuses('timeout: the newest full restart is at the last logged update (R = L)',
            'the newest full restart, step-018000, does not lie between update 0 and update 18000', build=lambda: Tree(scratch, n=18000, killed=True),
            args=TIMEOUT)
    refuses('timeout: the facts line has no last logged update', 'the Python checks did not finish (exit 0)', build=killed,
            change=lambda x: x.set(gates_hook="echo '##FACTS 0 18000 2.000 x'; exit 0\n"), args=TIMEOUT)
    _, out = refuses('timeout: status.json\'s step is not a number', "status.json: stage 'train' at step '19187'", build=killed,
                     change=lambda x: x.edit_json(x.run / 'status.json', lambda d: d.update(step='19187')), args=TIMEOUT)
    check('timeout: an unknown last update is said so in the information line, not printed as a negative name',
          'records: the last logged update is unknown' in out and 'records at update -1' not in out, out)
    t = killed()
    write(t.setup / 'upload-regret-run.state', 'running since 2026-11-28T06:43:33Z on login02, script 8f3303cc6f47a061\n')
    write(t.receipts / 'STOP', '')
    rc, out = t.call('check', *TIMEOUT)
    check('timeout: the uploader\'s state file and STOP file are shown, for information only', rc == 0 and not t.calls()
          and 'uploader process: running since 2026-11-28T06:43:33Z on login02, script 8f3303cc6f47a061, STOP file yes' in out, out)
    try:
        t = killed()
        t.set(gates_hook='exit 1\n')
        t.call('submit', *TIMEOUT)
        rows = t.records()
        check('timeout record rows: valid, with the state and numbers when the checks did not finish', len(rows) == 1 and rows[0]['state'] == 'timeout'
              and rows[0]['refused'] >= 1 and rows[0]['stopped_step'] == -1 and rows[0]['resume_from_update'] == -1
              and isinstance(rows[0]['estimate_hours'], float), rows)
    except ValueError as exc:
        check('timeout record rows: valid JSON', False, exc)

    # 9. finishing the run with short jobs on the debug queue, each told the update to stop after. The killed job is
    #    resumed to stop after update 18,500; after each clean stop the used lock is released and the next job goes on.
    FIRST = ('01:00:00', '536061', 'timeout', 'debug', '18500')
    SECOND = ('01:00:00', '777001', 'clean', 'debug', '19000')

    def short_line(tree, *tail):
        return ['--parsable', '--account=stf', '--qos=debug', '--time=01:00:00', '--job-name=anytok-online-regret',
                '--output=%s/logs/regret-train-%%j.log' % tree.w, 'scripts/online_tokenizer_training.sbatch', '--inputs',
                '%s/anytok-data/input' % tree.projects, '--checkpoint', '%s/uniform-init/checkpoints/step-020000' % tree.w,
                '--output', str(tree.run), '--resume', *tail]

    def arguments(call):
        return [row[4:] for row in call.splitlines() if row.startswith('ARG ')]

    used = lambda x, job: x.setup / 'resume-locks-used' / ('job-%s' % job)
    t = killed(pace=4.4)
    rc, out = t.call('check', *FIRST)
    check('short jobs: the check of the first one passes, and the header names the queue and the stop', rc == 0 and 'REFUSE' not in out
          and '| state timeout | limit 01:00:00 | qos debug | stop after update 18500 |' in out.splitlines()[0], out)
    check('short jobs: the time gate counts the updates to the stop only',
          '500 updates from the restart at 18000 to the stop after update 18500 at 4.40 s each: about 0.69 h (limit 01:00:00' in out, out)
    check('short jobs: the line shown ends with --resume --stop-after 18500 on the debug queue',
          '--qos=debug --time=01:00:00' in out and out.count('--resume --stop-after 18500') == 1 and not t.calls(), out)
    rc, out = t.call('submit', *FIRST)
    calls = t.calls()
    check('short jobs: the first job is submitted once, with the debug queue, one hour and --stop-after 18500', rc == 0 and len(calls) == 1
          and arguments(calls[0]) == short_line(t, '--stop-after', '18500')
          and 'RESULT: submitted job 777001 (segment 2), resuming from update 18000, to stop after update 18500.' in out, (out, calls))
    rows, records = t.submissions(), t.records()
    check('short jobs: the submissions row and the record rows name the queue and the stop', rows[1].get('qos') == 'debug' and rows[1].get('stop_after') == 18500
          and rows[1].get('time_limit') == '01:00:00' and rows[1].get('state') == 'timeout' and rows[1].get('resumed_from_update') == 18000
          and all(row.get('qos') == 'debug' and row.get('stop_after') == 18500 for row in records), (rows, records))
    check('short jobs: the lock note names the stop and the queue',
          'resuming from update 18000, to stop after update 18500, qos debug' in (t.lock / 'attempt').read_text(), (t.lock / 'attempt').read_text())
    rc, out = t.call('release', '777001')
    check('release while the job is still queued: refused, the lock stays', rc == 1 and t.lock.is_dir() and 'a job of mine is still queued or running' in out
          and "job 777001 is 'PENDING|0:0' (need COMPLETED|0:0)" in out and not used(t, '777001').exists(), out)
    t.ran('777001', 18500)
    after_job = t.snapshot()
    check('fixture (the stand-in launcher, not the helper): the first job left the archive and the old unfinished save',
          sorted(p.name for p in t.archive.iterdir()) == ['events.jsonl', 'step-018500', 'step-019000'] and t.unfinished.is_dir()
          and (t.run / 'step-018500/state.pt').is_file(), sorted(p.name for p in t.run.iterdir()))
    rc, out = t.call('check', *SECOND)
    check('short jobs: before the release the next check refuses on the lock alone', rc == 1 and out.count('REFUSE') == 1
          and 'a resume was already attempted' in out, out)
    rc, out = t.call('submit', *SECOND)
    check('short jobs: before the release the next submit is refused at the lock', rc == 1 and len(t.calls()) == 1 and 'a resume was already attempted' in out, out)
    rc, out = t.call('release', '536061')
    check('release naming another job: refused, the lock stays', rc == 1 and t.lock.is_dir() and "does not end with 'submitted job 536061'" in out
          and not (t.setup / 'resume-locks-used').exists(), out)
    rc, out = t.call('release', '777001')
    note = (used(t, '777001') / 'attempt').read_text() if (used(t, '777001') / 'attempt').exists() else ''
    check('release after the clean stop: exit 0, the lock is moved aside with its note, nothing is submitted', rc == 0 and not t.lock.exists()
          and 'submitted job 777001' in note and len(t.calls()) == 1 and out.count('  ok      ') == 8 and 'REFUSE' not in out
          and 'RESULT: the used lock of job 777001 was moved to' in out and not (t.setup / '.resume-release.mutex').exists(), out)
    rows = [row for row in t.records() if row.get('mode') == 'release']
    check('release: every call wrote a row with mode release and no job key', [row.get('released_job') for row in rows] == ['777001', '536061', '777001']
          and all('job' not in row for row in rows) and [row['refused'] > 0 for row in rows] == [True, True, False]
          and [row['moved_to'] for row in rows[:2]] == ['', ''] and rows[-1]['moved_to'].endswith('resume-locks-used/job-777001'), rows)
    rc, out = t.call('release', '777001')
    check('release a second time: refused, nothing to move', rc == 1 and 'there is no lock folder' in out and 'exists already' in out
          and used(t, '777001').is_dir(), out)
    rc, out = t.call('check', *SECOND)
    check('short jobs: after the release the check of the second job passes', rc == 0 and 'REFUSE' not in out and 'ok      job 777001 ended COMPLETED 0:0' in out, out)
    check('short jobs: the leftovers of the resume after the kill are named and accepted',
          'left by an earlier resume after a kill and not touched: superseded/after-018000-k7x_2m9q, .writing-k3j9x2a1' in out
          and 'step-018500: full restart, 7 files' in out and 'status.json: stopped at update 18500 of 20000' in out, out)
    check('short jobs: the pace is the previous job\'s own (3.70 s), not the two-day gap before it nor the first job\'s 4.40 s',
          '500 updates from the restart at 18500 to the stop after update 19000 at 3.70 s each: about 0.60 h (limit 01:00:00' in out, out)
    rc, out = t.call('submit', *SECOND)
    calls = t.calls()
    check('short jobs: the second job is submitted once, from update 18500 to stop after 19000', rc == 0 and len(calls) == 2
          and arguments(calls[1]) == short_line(t, '--stop-after', '19000')
          and 'RESULT: submitted job 777002 (segment 3), resuming from update 18500, to stop after update 19000.' in out, (out, calls))
    rows = t.submissions()
    check('short jobs: the second submissions row', len(rows) == 3 and rows[2].get('job') == '777002' and rows[2].get('previous_job') == '777001'
          and rows[2].get('state') == 'clean' and rows[2].get('resumed_from_update') == 18500 and rows[2].get('stop_after') == 19000
          and rows[2].get('qos') == 'debug', rows)
    check('short jobs: checks, release and submit changed nothing in the run folder or the receipts', t.snapshot() == after_job,
          sorted(set(t.snapshot().items()) ^ set(after_job.items())))
    t.ran('777002', 19000)
    check('fixture (the stand-in launcher, not the helper): a clean resume makes no second archive', sorted(p.name for p in (t.run / 'superseded').iterdir()) == ['after-018000-k7x_2m9q'])
    rc, out = t.call('release', '777002')
    check('short jobs: the second lock is released', rc == 0 and not t.lock.exists() and used(t, '777002').is_dir(), out)
    rc, out = t.call('submit', '01:00:00', '777002', 'clean', 'debug', '19500')
    check('short jobs: the third job goes from 19000 to stop after 19500', rc == 0 and len(t.calls()) == 3
          and arguments(t.calls()[2]) == short_line(t, '--stop-after', '19500') and 'RESULT: submitted job 777003 (segment 4), resuming from update 19000' in out, out)
    t.ran('777003', 19500)
    rc, out = t.call('release', '777003')
    rc2, out2 = t.call('check', '01:00:00', '777003', 'clean', 'debug', '20000')
    check('short jobs: the check of the last job passes and its line has no --stop-after', rc == 0 and rc2 == 0 and '--stop-after' not in out2
          and '500 updates left at 3.70 s each: about 0.60 h (limit 01:00:00' in out2, out + out2)
    rc, out = t.call('submit', '01:00:00', '777003', 'clean', 'debug', '20000')
    check('short jobs: the last job runs to the end: the line ends with --resume', rc == 0 and len(t.calls()) == 4 and arguments(t.calls()[3]) == short_line(t)
          and t.submissions()[4].get('stop_after') == 20000, (out, t.calls()[3:]))
    t.ran('777004', 20000)
    rc, out = t.call('release', '777004')
    check('after the run is complete: the lock is not released', rc == 1 and t.lock.is_dir() and "status.json says 'complete at update 20000'" in out, out)
    shutil.rmtree(t.lock)
    rc, out = t.call('submit', '01:00:00', '777004', 'clean', 'debug', '20000')
    check('after the run is complete: nothing more is submitted, even with the lock removed by hand', rc == 1 and len(t.calls()) == 4
          and "status.json: stage 'complete' at step 20000" in out, out)

    # 9b. what must refuse along that way. Each starts from the state after the first short job stopped at 18,500.
    def stopped_first(release=True, stop=18500, **options):
        tree = killed(pace=4.4)
        tree.call('submit', *FIRST)
        tree.ran('777001', stop, **options)
        if release:
            tree.call('release', '777001')
        return tree

    def refuses_next(name, text, change=None, args=SECOND, mode='submit', build=stopped_first, want_rc=1):
        tree = build()
        if change:
            change(tree)
        code, output = tree.call(mode, *args)
        check('%s: exit %d, no new sbatch call, lock released' % (name, want_rc), code == want_rc and len(tree.calls()) == 1 and not tree.lock.exists(), output)
        check('%s: says why' % name, text in output, output)
        return tree, output

    refuses_next('next job: a stop at the restart itself', 'the update to stop after, 18500, must be a multiple of 500 after the restart at update 18500',
                 args=('01:00:00', '777001', 'clean', 'debug', '18500'))
    refuses_next('next job: a stop before the restart', 'the update to stop after, 18000, must be a multiple of 500 after the restart at update 18500',
                 args=('01:00:00', '777001', 'clean', 'debug', '18000'))
    refuses_next('next job: the previous short job was killed at its limit, the lock removed by hand', "job 777001 is 'TIMEOUT|0:0' (need COMPLETED|0:0)",
                 build=lambda: stopped_first(release=False, ended='TIMEOUT|0:0'), change=lambda x: shutil.rmtree(x.lock))
    refuses_next('next job: the previous job was too slow for another 500 updates in an hour', 'leaves less than a quarter spare',
                 build=lambda: stopped_first(pace=6.0))
    refuses_next('next job: the previous job logged too few updates to give a pace', 'cannot estimate the time left',
                 build=lambda: stopped_first(stop=18100))
    refuses_next('next job: timestamps that give a pace no update of this run has', 'cannot estimate the time left',
                 build=lambda: stopped_first(pace=0.5))
    refuses_next('next job: 199 intervals are too few for a pace', 'cannot estimate the time left', build=lambda: stopped_first(stop=18200))
    refuses_next('next job: 200 intervals give a pace (here one that leaves too little spare)', 'leaves less than a quarter spare',
                 build=lambda: stopped_first(stop=18201))
    refuses_next('next job: an archive numbered at the stop itself', "unexpected entries ['.writing-k3j9x2a1', 'superseded']",
                 change=lambda x: x.archive.rename(x.archive.with_name('after-018500-k7x_2m9q')))
    refuses_next('next job: the unfinished save is a file', "unexpected entries ['.writing-k3j9x2a1']",
                 change=lambda x: (shutil.rmtree(x.unfinished), write(x.unfinished, 'x')))
    refuses_next('next job: the archive is a link', "unexpected entries ['.writing-k3j9x2a1', 'superseded']",
                 change=lambda x: (x.archive.rename(x.w / 'moved-archive'), x.archive.symlink_to(x.w / 'moved-archive')))
    refuses_next('next job: the archived log is a link', "unexpected entries ['.writing-k3j9x2a1', 'superseded']",
                 change=lambda x: ((x.archive / 'events.jsonl').rename(x.w / 'moved-events'), (x.archive / 'events.jsonl').symlink_to(x.w / 'moved-events')))
    refuses_next('next job: a second unfinished save', "unexpected entries ['.writing-k3j9x2a1', '.writing-zz9', 'superseded']",
                 change=lambda x: (x.run / '.writing-zz9').mkdir())
    refuses_next('next job: a stray file in superseded/', "unexpected entries ['.writing-k3j9x2a1', 'superseded']",
                 change=lambda x: write(x.run / 'superseded/notes.txt', 'x'))
    refuses_next('next job: a stray file in the archive', "unexpected entries ['.writing-k3j9x2a1', 'superseded']",
                 change=lambda x: write(x.archive / 'extra.bin', 'x'))
    refuses_next('next job: an archive named for an update after the stop', "unexpected entries ['.writing-k3j9x2a1', 'superseded']",
                 change=lambda x: x.archive.rename(x.archive.with_name('after-019000-k7x_2m9q')))
    refuses_next('next job: an archive with another kind of name', "unexpected entries ['.writing-k3j9x2a1', 'superseded']",
                 change=lambda x: x.archive.rename(x.archive.with_name('after-018000-copy')))
    refuses_next('next job: an empty archive', "unexpected entries ['.writing-k3j9x2a1', 'superseded']",
                 change=lambda x: (x.run / 'superseded/after-017000-abcd1234').mkdir())
    refuses_next('next job: an archive holding a step folder from before its own update', "unexpected entries ['.writing-k3j9x2a1', 'superseded']",
                 change=lambda x: (x.archive / 'step-017500').mkdir())
    refuses_next('next job: superseded is a link', "unexpected entries ['.writing-k3j9x2a1', 'superseded']",
                 change=lambda x: ((x.run / 'superseded').rename(x.w / 'moved-away'), (x.run / 'superseded').symlink_to(x.w / 'moved-away')))
    refuses_next('next job: the unfinished save without its archive', "unexpected entries ['.writing-k3j9x2a1']",
                 change=lambda x: (x.run / 'superseded').rename(x.w / 'moved-away'))
    refuses_next('next job: a step folder after the stop', "unexpected entries ['step-019000']", change=lambda x: x.save(19000, full=False))
    refuses_next('next job: the stop save lost its state.pt', 'the newest full restart is step-018000, not step-018500',
                 change=lambda x: (x.run / 'step-018500/state.pt').unlink())
    refuses_next('next job: the job log ends with something else', 'the last line of regret-train-777001.log is not the row in status.json',
                 change=lambda x: write(x.w / 'logs/regret-train-777001.log', (x.w / 'logs/regret-train-777001.log').read_bytes() + b'slurmstepd: error: ***\n'))
    tree, out = refuses_next('next job, check mode: the unfinished save alone is accepted with its archive', 'RESULT: every gate passed', mode='check', want_rc=0)
    check('next job, check mode: one archive and one unfinished save', out.count('superseded/after-018000-k7x_2m9q, .writing-k3j9x2a1') == 1, out)
    tree, out = refuses_next('next job, check mode: the archive alone is accepted', 'not touched: superseded/after-018000-k7x_2m9q\n', mode='check', want_rc=0,
                             change=lambda x: shutil.rmtree(x.unfinished))

    # 9c. release refuses whatever is not a clean stop of the job the lock names
    def release_refuses(name, text, change=None, build=lambda: stopped_first(release=False), job='777001', lock_stays=True):
        tree = build()
        if change:
            change(tree)
        before = tree.snapshot()
        code, output = tree.call('release', job)
        check('%s: exit 1, nothing moved, nothing submitted' % name, code == 1 and len(tree.calls()) <= 1 and tree.lock.is_dir() == lock_stays
              and not used(tree, job).exists() and tree.snapshot() == before, output)
        check('%s: says why' % name, text in output, output)
        return tree, output

    release_refuses('release: the job was killed at its limit', "job 777001 is 'TIMEOUT|0:0' (need COMPLETED|0:0)",
                    build=lambda: stopped_first(release=False, ended='TIMEOUT|0:0'))
    release_refuses('release: the run failed', "status.json says 'failed at update 18500'",
                    change=lambda x: x.edit_json(x.run / 'status.json', lambda d: d.update(stage='failed')))
    release_refuses('release: status.json cannot be read', "status.json says ''", change=lambda x: write(x.run / 'status.json', '{"stage": "stop'))
    release_refuses('release: the note says sbatch failed', "does not end with 'submitted job 777001' (it ends with 'sbatch exit 1, output ''')",
                    build=lambda: killed(pace=4.4), change=lambda x: (x.set(sbatch_rc='1'), x.call('submit', *FIRST), x.set(queue='')))
    release_refuses('release: an empty lock from a killed call', "does not end with 'submitted job 777001' (it ends with '')",
                    build=lambda: killed(pace=4.4), change=lambda x: x.lock.mkdir())
    release_refuses('release: the lock is a link to a folder with a good note', 'there is no lock folder',
                    change=lambda x: (x.lock.rename(x.setup / 'real-lock'), x.lock.symlink_to(x.setup / 'real-lock')))
    release_refuses('release: status.json says stopped without an update number', "status.json says 'stopped at update None'",
                    change=lambda x: x.edit_json(x.run / 'status.json', lambda d: d.pop('step')))
    forged = 'is not the two lines a successful submission writes'
    release_refuses('release: a forged note that also records an sbatch failure', forged, change=lambda x: write(
        x.lock / 'attempt', "sbatch called 2026-12-01T03:38:02Z, previous job 536061\nsbatch exit 1, output ''\nsubmitted job 777001\n"))
    release_refuses('release: a note without its first line', forged, change=lambda x: write(x.lock / 'attempt', 'submitted job 777001\n'))
    release_refuses('release: a note without its last newline', forged,
                    change=lambda x: write(x.lock / 'attempt', (x.lock / 'attempt').read_text().rstrip('\n')))
    release_refuses('release: the note is a link to a good note', forged,
                    change=lambda x: ((x.lock / 'attempt').rename(x.setup / 'good-note'), (x.lock / 'attempt').symlink_to(x.setup / 'good-note')))
    release_refuses('release: no lock at all', 'there is no lock folder', build=lambda: killed(pace=4.4), lock_stays=False)
    release_refuses('release: a newer job of the run is in Slurm\'s records', "Slurm's records name '777050'", change=lambda x: x.set(sacct_jobs='536061\n777001\n777050\n'))
    release_refuses('release: the submissions record names another job', "the last job submitted for this run is '536061'",
                    change=lambda x: write(x.setup / 'submissions-regret-run.jsonl', FIRST_ROW))
    release_refuses('release: squeue fails', 'squeue failed (exit 1)', change=lambda x: x.set(squeue_rc='1'))
    tree = stopped_first(release=False)
    used(tree, '777001').mkdir(parents=True)
    rc, out = tree.call('release', '777001')
    check('release: the place for the used lock is taken: refused, nothing moved', rc == 1 and tree.lock.is_dir() and 'resume-locks-used/job-777001 exists already' in out
          and not list(used(tree, '777001').iterdir()), out)
    tree = stopped_first(release=False)
    (tree.setup / '.resume-release.mutex').mkdir()
    rc, out = tree.call('release', '777001')
    check('release: another release call holds the mutex: refused, nothing moved', rc == 1 and tree.lock.is_dir() and 'another release call is running' in out
          and (tree.setup / '.resume-release.mutex').is_dir(), out)

    # 9d. usage of the new arguments
    t = Tree(scratch)
    for args, text in ((('submit', '04:00:00', '536061', 'clean', 'fast'), 'usage:'), (('submit', '04:00:00', '536061', 'clean', ''), 'usage:'),
                       (('submit', ''), 'the time limit must be'), (('submit', '04:00:00', ''), 'the previous job must be a job number'),
                       (('submit', '04:00:00', '536061', 'clean', 'debug'), 'the debug queue takes a time limit of exactly 01:00:00'),
                       (('submit', '01:00:01', '536061', 'clean', 'debug'), 'the debug queue takes a time limit of exactly 01:00:00'),
                       (('submit', '04:00:00', '536061', 'clean', 'normal', '18600'), 'the update to stop after must be a multiple of 500'),
                       (('submit', '04:00:00', '536061', 'clean', 'normal', '20500'), 'the update to stop after must be a multiple of 500'),
                       (('submit', '04:00:00', '536061', 'clean', 'normal', '0'), 'the update to stop after must be a multiple of 500'),
                       (('submit', '04:00:00', '536061', 'clean', 'normal', '019000'), 'the update to stop after must be a multiple of 500'),
                       (('submit', '04:00:00', '536061', 'clean', 'normal', ''), 'the update to stop after must be a multiple of 500'),
                       (('submit', '04:00:00', '536061', 'clean', 'normal', '19000 '), 'the update to stop after must be a multiple of 500'),
                       (('check', '04:00:00', '536061', 'clean', 'normal', '20000', 'x'), 'usage:'),
                       (('release',), 'usage:'), (('release', 'abc'), 'usage:'), (('release', '777001', 'x'), 'usage:'), (('release', ''), 'usage:')):
        rc, out = t.call(*args)
        check('usage %r: exit 3, nothing written' % (args,), rc == 3 and text in out and not t.calls() and not t.lock.exists()
              and not (t.setup / 'resume-regret-run.jsonl').exists() and not (t.setup / '.resume-release.mutex').exists(), out)
    rc, out = t.call('check', '04:00:00', '536061', 'clean', 'normal', '20000')
    rc2, out2 = t.call('check')
    strip = lambda value: '\n'.join(row for row in value.splitlines()[1:])
    check('the defaults written out give the same check as no arguments', rc == 0 and rc2 == 0 and strip(out) == strip(out2), out + out2)
    rc, out = t.call('submit', '04:00:00', '536061', 'clean', 'normal', '19000')
    check('a stop on the normal queue: one submission, the original line plus --stop-after 19000', rc == 0 and len(t.calls()) == 1
          and arguments(t.calls()[0]) == line(t) + ['--stop-after', '19000'] and t.submissions()[1].get('qos') == 'normal'
          and t.submissions()[1].get('stop_after') == 19000, (out, t.calls()))

    failed_names = [name for name, good in results if not good]
    print('\n%d checks, %d failed%s' % (len(results), len(failed_names), ': ' + '; '.join(failed_names) if failed_names else ''))
    return 1 if failed_names else 0


if __name__ == '__main__':
    sys.exit(main())
