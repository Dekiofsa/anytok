#!/usr/bin/env python3
"""Stand-in test of the Uniform 40k kit: stage_uniform_40k.sh, submit_uniform_40k.sh and uniform_40k.sbatch. No cluster,
no Slurm, no GPU, no network; nothing real is submitted or downloaded.

  python test_submit_mock.py [SCRATCH_DIR]

Every scenario builds a fake cluster in a fresh temporary folder: fake squeue, sacct, sbatch, scontrol, mmlsquota and
nvidia-smi first in PATH; a fake hf command that copies from a fake Hub on disk and records its environment; a
stand-in for the train environment's Python; a clone holding the repository's real code files (the wrapper's pins are
the real ones); the kit folder with the real resume_uniform_40k.py; a small input bundle; the online run's earlier copy
of the step-20,000 checkpoint, small. The scripts run unchanged except for these strings: the two root folders (P= and
S=), the absolute path of mmlsquota, and the pins of the checkpoint and the run files (and, in one test, the bundle
manifest), which are replaced by the stand-ins' own values. The fake sbatch records every call, so each scenario can
assert how many submissions happened and with which arguments. Training is simulated by writing what the trainer and
the wrapper leave behind (events.jsonl rows, step folders with manifests, the run_config.modal.json copy, status.json,
the job's log).
"""
import ast, hashlib, json, os, re, shutil, stat, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUBMIT, STAGE, SBATCH = HERE / 'submit_uniform_40k.sh', HERE / 'stage_uniform_40k.sh', HERE / 'uniform_40k.sbatch'
WRAPPER = HERE / 'resume_uniform_40k.py'
KIT_FILES = ('resume_uniform_40k.py', 'uniform_40k.sbatch', 'submit_uniform_40k.sh', 'stage_uniform_40k.sh', 'README.md')
BASH = os.environ.get('MOCK_BASH', '/bin/bash')
FULL_FILES = ('hypernet/config.json', 'hypernet/model.safetensors', 'lm.pt', 'optimizer.pt', 'state.pt')
WEIGHT_FILES = FULL_FILES[:3]
RUN_NAMES = ('run_config.json', 'heldout_tokenizers.json', 'initial_eval.json')
REPO_ID, REVISION = 'qingy2024/anytok-pool-smollm2-20k', '3392c838ab4668e41d56bf686ba392daaabe583e'
FILESET = ('                         Block Limits                                    |     File Limits\n'
           'Filesystem type             GB      quota      limit   in_doubt    grace |    files   quota    limit in_doubt    grace  Remarks\n'
           'mmfs1      FILESET     %s    1300000    1300000         39     %s | 1305173411       0        0     5093     none \n')
USERQ = ('                         Block Limits                                               |     File Limits\n'
         'Filesystem Fileset    type             GB      quota      limit   in_doubt    grace |    files   quota    limit in_doubt    grace  Remarks\n'
         'mmfs1      scrubbed   USR             %s     %s     112640          1     none |      399       0        0       80     none \n'
         'mmfs1      home       USR               1         10         11          0     none |      426       0        0        0     none \n')
MAINTENANCE = ('ReservationName=December8_Maintenance StartTime=2026-12-08T09:00:00 EndTime=2026-12-09T09:00:00 '
               'Duration=1-00:00:00 Nodes=g[001-024] NodeCnt=24 Flags=MAINT,IGNORE_JOBS,SPEC_NODES,ALL_NODES State=INACTIVE\n')
FAKES = {
    # squeue_sleep holds a call (to overlap two submit calls); from call number late_from on, late_queue is the queue
    'squeue': '''rc=$(cat "$MOCK_ROOT/state/squeue_rc" 2>/dev/null || echo 0)
if [ "$rc" != "0" ]; then echo "squeue: error: slurm_load_jobs error" >&2; exit "$rc"; fi
case " $* " in *" -o %l "*) cat "$MOCK_ROOT/state/limit"; exit 0;; esac
n=$(( $(cat "$MOCK_ROOT/state/squeue_calls" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$MOCK_ROOT/state/squeue_calls"
[ -f "$MOCK_ROOT/state/squeue_sleep" ] && sleep "$(cat "$MOCK_ROOT/state/squeue_sleep")"
if [ -f "$MOCK_ROOT/state/late_queue" ] && [ "$n" -ge "$(cat "$MOCK_ROOT/state/late_from")" ]; then cat "$MOCK_ROOT/state/late_queue"; exit 0; fi
cat "$MOCK_ROOT/state/queue" 2>/dev/null; exit 0''',
    # -D (every run of a job, a requeue included): one line unless sacctD-JOB says otherwise
    'sacct': '''case " $* " in
  *" --name="*) cat "$MOCK_ROOT/state/names/$(echo " $* " | sed -n 's/.* --name=\\([^ ]*\\) .*/\\1/p')" 2>/dev/null;;
  *" -D "*) j=$(echo " $* " | sed -n 's/.* -j \\([0-9][0-9]*\\) .*/\\1/p')
            if [ -f "$MOCK_ROOT/state/sacctD-$j" ]; then cat "$MOCK_ROOT/state/sacctD-$j"; else echo "$j"; fi;;
  *" -j "*) cat "$MOCK_ROOT/state/sacct-$(echo " $* " | sed -n 's/.* -j \\([0-9][0-9]*\\) .*/\\1/p')" 2>/dev/null;;
esac''',
    # coreutils timeout, which macOS lacks: the job file's bounded squeue call runs unbounded here
    'timeout': 'shift; exec "$@"',
    'sbatch': '''if [ "$1" = "--test-only" ]; then
  echo "sbatch: Job 999 to start at $(cat "$MOCK_ROOT/state/test_start") using 4 processors on nodes g001 in partition gpu-h200" >&2
  exit "$(cat "$MOCK_ROOT/state/test_rc" 2>/dev/null || echo 0)"
fi
{ echo "CALL cwd=$PWD"; printf 'ARG %s\\n' "$@"; } >> "$MOCK_ROOT/state/sbatch-calls.log"
echo "sbatch: GPUs: 1" >&2
rc=$(cat "$MOCK_ROOT/state/sbatch_rc" 2>/dev/null || echo 0)
if [ "$rc" != "0" ]; then echo "sbatch: error: Batch job submission failed" >&2; exit "$rc"; fi
job=$(cat "$MOCK_ROOT/state/next_job")
echo $((job + 1)) > "$MOCK_ROOT/state/next_job"
name=$(printf '%s\\n' "$@" | sed -n 's/^--job-name=//p')
echo "$job $name PENDING" >> "$MOCK_ROOT/state/queue"
echo "$job" >> "$MOCK_ROOT/state/names/$name"
echo "PENDING|0:0" > "$MOCK_ROOT/state/sacct-$job"
echo "$job;tillicum"''',
    'scontrol': 'cat "$MOCK_ROOT/state/reservations"; exit "$(cat "$MOCK_ROOT/state/scontrol_rc" 2>/dev/null || echo 0)"',
    'mmlsquota': '''case " $* " in
  *" -j scrubbed "*) cat "$MOCK_ROOT/state/quota_fileset";;
  *" -u "*) cat "$MOCK_ROOT/state/quota_user";;
esac''',
    'nvidia-smi': 'echo "GPU 0: NVIDIA H200 (UUID: GPU-mock)"',
}
# The train environment's Python: the system's; -I is dropped so that the stand-in runs anywhere, and fake-site/ comes
# first on its path: it holds the package metadata the software gate reads (versions as set by Tree.versions) and a
# sitecustomize that reports the Python version in state/python_version (3.12.7 unless a test says otherwise).
PYTHON_WRAPPER = '''#!/bin/bash
args=()
for a in "$@"; do [ "$a" = "-I" ] || args+=("$a"); done
export PYTHONPATH="$MOCK_ROOT/fake-site"
exec "$MOCK_PYTHON" "${args[@]}"
'''
SITECUSTOMIZE = '''import collections, os, sys
_path = os.path.join(os.environ.get('MOCK_ROOT', ''), 'state', 'python_version')
if os.path.isfile(_path):
    _v = [int(part) for part in open(_path).read().split('.')]
    sys.version_info = collections.namedtuple('version_info', 'major minor micro releaselevel serial')(*_v, 'final', 0)
'''
VERSIONS = dict(torch='2.15.0+cu132', transformers='5.15.1', tokenizers='0.22.2', numpy='2.3.5', safetensors='0.8.0',
                accelerate='1.14.0')
# In the job test, the same place holds a recorder instead: what exec started, with which arguments and environment.
PYTHON_RECORDER = '''#!/bin/bash
{ echo "PYPID $$"; printf 'ARG %s\\n' "$@"
  for v in HF_TOKEN PYTHONPATH PYTORCH_ALLOC_CONF HF_HUB_OFFLINE TOKENIZERS_PARALLELISM PYTHONNOUSERSITE LD_LIBRARY_PATH; do echo "ENV $v=${!v-<unset>}"; done
} > "$MOCK_ROOT/state/python-call.log"
'''
# hf download REPO FILE... --revision REV --local-dir DIR, from the fake Hub; it prints a token-like string to show
# that the stage script masks it, and records whether a token could have been sent.
FAKE_HF = '''#!/bin/bash
[ "$1" = "download" ] || exit 2
shift; repo=$1; shift; files=(); rev=""; dir=""
while [ "$#" -gt 0 ]; do
  case "$1" in --revision) rev=$2; shift 2;; --local-dir) dir=$2; shift 2;; --*) shift;; *) files+=("$1"); shift;; esac
done
echo "CALL repo=$repo rev=$rev dir=$dir files=${files[*]} HF_TOKEN=${HF_TOKEN-<unset>} IMPLICIT=${HF_HUB_DISABLE_IMPLICIT_TOKEN-<unset>} HF_HOME=${HF_HOME-<unset>}" >> "$MOCK_ROOT/state/hf-calls.log"
echo "note: a token such as hf_ABCDEFGHIJKLMNOPQRST is never needed here" >&2
for f in "${files[@]}"; do
  src="$MOCK_ROOT/hub/$repo/$rev/$f"
  [ -f "$src" ] || { echo "404 $f" >&2; exit 1; }
  mkdir -p "$(dirname "$dir/$f")" && cp "$src" "$dir/$f"
done
echo "$dir"
'''

checks = failures = 0


def check(condition, label, detail=''):
    global checks, failures
    checks += 1
    if not condition:
        failures += 1
        print('FAIL  %s%s' % (label, ('\n      ' + detail.replace('\n', '\n      ')) if detail else ''))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data, executable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not os.access(path, os.W_OK):
        path.chmod(0o644)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    if executable:
        path.chmod(0o755)
    return path


def wrapper_constant(name):
    for node in ast.parse(WRAPPER.read_text()).body:
        if isinstance(node, ast.Assign) and [getattr(t, 'id', None) for t in node.targets] == [name]:
            return ast.literal_eval(node.value)
    raise KeyError(name)


CODE_SHA256, MEMORY_FILES = wrapper_constant('CODE_SHA256'), wrapper_constant('MEMORY_FILES')
TRAINER = CODE_SHA256['scripts/train_joint_smollm_input.py']


def origin(name):
    return name if name in ['scripts/' + item for item in MEMORY_FILES] else 'runtime/anytok_pool_20k/' + name


def pins_block(text, name):
    """The value of NAME='...' (a multi-line pin table) or NAME=value in a shell script."""
    match = re.search(r"^%s='\n(.*?)'\n" % name, text, re.S | re.M) or re.search(r'^%s=(\S+)\n' % name, text, re.M)
    return match.group(1)


def replace_pin(text, name, value):
    if "%s='\n" % name in text:
        return re.sub(r"^%s='\n.*?'\n" % name, lambda _: "%s='\n%s'\n" % (name, value), text, count=1, flags=re.S | re.M)
    old = '%s=%s\n' % (name, pins_block(text, name))
    assert text.count(old) == 1, old
    return text.replace(old, '%s=%s\n' % (name, value))


def manifest_bytes(files, step, kind='full_restart_checkpoint'):
    return (json.dumps(dict(files={name: dict(bytes=len(data), sha256=sha(data)) for name, data in sorted(files.items())},
                            kind=kind, step=step, trainer_sha256=TRAINER), indent=2, sort_keys=True) + '\n').encode()


def save_folder(folder, step, full=True):
    """A save as the trainer writes it and the wrapper describes it (manifest.json in the public format)."""
    files = {name: ('%s of update %d\n' % (name, step)).encode() for name in (FULL_FILES if full else WEIGHT_FILES)}
    for name, data in files.items():
        write(folder / name, data)
    write(folder / 'manifest.json', manifest_bytes(files, step, 'full_restart_checkpoint' if full else 'weights_only_checkpoint'))


def steps_of(folder):
    return {int(path.name[5:]): path for path in folder.glob('step-*') if re.fullmatch(r'step-\d{6}', path.name)}


def weights_only(path):
    return (path / 'manifest.json').is_file() and json.loads((path / 'manifest.json').read_text())['kind'] == 'weights_only_checkpoint'


def force_rmtree(path):
    for item in [path, *path.rglob('*')]:
        if item.is_dir() and not item.is_symlink():
            item.chmod(stat.S_IRWXU)
    shutil.rmtree(path)


class Tree:
    """A fake cluster. stage=True: the real stage script has staged the code and kit and built run/ (the fresh
    step-20,000 state); the inputs are recorded as verified; Slurm holds no job of this run."""

    def __init__(self, scratch, stage=True):
        self.root = Path(tempfile.mkdtemp(prefix='u40k-mock-', dir=scratch))
        r = self.root
        self.projects, self.scrubbed = r / 'projects', r / 'scrubbed'
        self.w = self.scrubbed / 'anytok-uniform-40k'
        self.home = self.projects / 'anytok-uniform-40k'
        self.code, self.kit, self.setup = self.home / 'code', self.home / 'kit', self.home / 'setup'
        self.data = self.projects / 'anytok-data'
        self.inputs = self.data / 'input'
        self.run, self.logs = self.w / 'run', self.w / 'logs'
        self.earlier = self.scrubbed / 'anytok-online-20k/uniform-init/checkpoints/step-020000'
        self.hub = r / 'hub' / REPO_ID / REVISION
        self.state = r / 'state'
        self.lock = self.setup / '.submit.lock'
        self.submissions = self.setup / 'submissions.jsonl'
        for name, body in FAKES.items():
            write(r / 'bin' / name, '#!/bin/bash\n' + body + '\n', executable=True)
        write(self.data / 'env/train/bin/python', PYTHON_WRAPPER, executable=True)
        write(self.data / 'env/train/bin/hf', FAKE_HF, executable=True)
        write(self.data / 'env/train/lib/libpython3.12.so.1.0', 'ELF')
        (self.data / 'env/train/hyak-libpython').mkdir()
        os.symlink('../lib/libpython3.12.so.1.0', self.data / 'env/train/hyak-libpython/libpython3.12.so.1.0')
        write(r / 'fake-site/sitecustomize.py', SITECUSTOMIZE)
        self.versions()
        (self.state / 'names').mkdir(parents=True)
        self.set(python_version='3.12.7')
        self.logs.mkdir(parents=True)
        # small inputs: what the gates look for, and the two uniform_* files the run folder is built from
        recipe = write(self.inputs / 'recipe.json', '{"buckets": 23}\n').read_bytes()
        corpus = write(self.inputs / 'corpus/manifest.json', '{"bucket": {}}\n').read_bytes()
        for name in ('eval/bucket.jsonl.gz', 'model/config.json', 'warmup/config.json', 'pool/full-results.json'):
            write(self.inputs / name, '{}\n')
        self.run_files = {
            'run_config.json': (json.dumps(dict(model='/mnt/zett/input/model', warmup_checkpoint='/__modal/volumes/vo-x/input/warmup',
                                                protected_steps=list(range(500, 20001, 500)), recipe_sha256=sha(recipe),
                                                data_manifest_sha256=sha(corpus), seed=42), indent=2, sort_keys=True) + '\n').encode(),
            'heldout_tokenizers.json': b'[[["a", 0.0]], [["b", 0.0]]]\n',
            'initial_eval.json': b'[{"generated_bpb": 1.47}, {"generated_bpb": 1.40}]\n'}
        write(self.inputs / 'uniform_run_config.json', self.run_files['run_config.json'])
        write(self.inputs / 'uniform_heldout_tokenizers.json', self.run_files['heldout_tokenizers.json'])
        # the starting checkpoint: the earlier copy (no state.pt) and the Hub's state.pt and initial_eval.json
        self.start_files = {name: ('%s at 20000\n' % name).encode() for name in FULL_FILES}
        self.manifest = manifest_bytes(self.start_files, 20000)
        for name in FULL_FILES[:4]:
            write(self.earlier / name, self.start_files[name])
        write(self.earlier / 'manifest.json', self.manifest)
        write(self.hub / 'checkpoints/step-020000/state.pt', self.start_files['state.pt'])
        write(self.hub / 'run/initial_eval.json', self.run_files['initial_eval.json'])
        origins = {'run_config.json': 'bundle:uniform_run_config.json', 'heldout_tokenizers.json': 'bundle:uniform_heldout_tokenizers.json',
                   'initial_eval.json': 'hub:run/initial_eval.json'}
        self.pins = dict(MANIFEST_SHA256=sha(self.manifest), STATE_SHA256=sha(self.start_files['state.pt']),
                         STATE_BYTES=str(len(self.start_files['state.pt'])),
                         RUN_FILES=''.join('%s %d %s %s\n' % (sha(data), len(data), name, origins[name])
                                           for name, data in self.run_files.items()))
        # the kit as copied to the cluster, and a clone with the repository's layout
        self.upload = r / 'kit-upload'
        self.submit = self.script(SUBMIT, 'submit_uniform_40k.sh')
        self.stage = self.script(STAGE, 'stage_uniform_40k.sh')
        self.script(SBATCH, 'uniform_40k.sbatch')
        write(self.upload / 'resume_uniform_40k.py', WRAPPER.read_bytes())
        write(self.upload / 'README.md', (HERE / 'README.md').read_bytes() if (HERE / 'README.md').exists() else b'# kit\n')
        self.clone = r / 'clone'
        for name in CODE_SHA256:
            write(self.clone / origin(name), (REPO / origin(name)).read_bytes())
        self.set(queue='', next_job='800001', test_start='2026-12-06T10:00:00', reservations=MAINTENANCE, limit='1-00:00:00',
                 quota_fileset=FILESET % ('1159679', 'none'), quota_user=USERQ % ('402', '102400'))
        if stage:
            for args in (('code', str(self.clone)), ('run',)):
                status, out = self.sh(self.stage, *args)
                assert status == 0, out
            write(self.setup / 'stage-inputs.json', json.dumps(dict(at_utc='2026-12-06T00:00:00+00:00', verified_files=1062, tokenizers=1000,
                                                                    corpus_buckets=23, bundle_manifest_sha256=pins_block(STAGE.read_text(), 'BUNDLE_SHA256'))))

    def script(self, original, name):
        text = original.read_text()
        for old, new in (('P=/gpfs/projects/stf/$USER\n', 'P=%s\n' % self.projects), ('S=/gpfs/scrubbed/$USER\n', 'S=%s\n' % self.scrubbed)):
            assert text.count(old) == 1, (name, old)
            text = text.replace(old, new)
        text = text.replace('/usr/lpp/mmfs/bin/mmlsquota', 'mmlsquota')
        for key, value in self.pins.items():
            if re.search(r'^%s=' % key, text, re.M):
                text = replace_pin(text, key, value)
        return write(self.upload / name, text)

    def set(self, **values):
        for name, value in values.items():
            write(self.state / name, value if value.endswith('\n') or value == '' else value + '\n')

    def versions(self, **changes):
        """The train environment's installed packages, as package metadata in fake-site/."""
        for path in (self.root / 'fake-site').glob('*.dist-info'):
            shutil.rmtree(path)
        for name, version in dict(VERSIONS, **changes).items():
            write(self.root / 'fake-site' / ('%s-%s.dist-info' % (name, version)) / 'METADATA',
                  'Metadata-Version: 2.1\nName: %s\nVersion: %s\n' % (name, version))

    def sh(self, script, *args, env=None):
        environment = {key: value for key, value in os.environ.items() if not key.startswith(('PYTHON', 'HF_'))}
        environment.update(PATH='%s:%s' % (self.root / 'bin', os.environ['PATH']), MOCK_ROOT=str(self.root),
                           MOCK_PYTHON=sys.executable, USER='tester', HF_TOKEN='hf_mock_token_never_used', **(env or {}))
        done = subprocess.run([BASH, str(script), *args], env=environment, capture_output=True, text=True, cwd=str(self.root), timeout=600)
        return done.returncode, done.stdout + done.stderr

    def calls(self):
        path = self.state / 'sbatch-calls.log'
        if not path.is_file():
            return []
        return [[line[4:] for line in block.splitlines() if line.startswith('ARG ')] for block in path.read_text().split('CALL cwd=')[1:]]

    def end(self, job, state='COMPLETED|0:0'):
        """Slurm's view once the job has ended."""
        queue = [line for line in (self.state / 'queue').read_text().splitlines() if not line.startswith(job + ' ')]
        self.set(queue='\n'.join(queue), **{'sacct-' + job: state})

    def record(self, job, kind, folder, state='COMPLETED|0:0'):
        """A job this script submitted earlier and that has ended: its submissions row and Slurm's records."""
        with self.submissions.open('a') as stream:
            stream.write(json.dumps(dict(submitted_utc='2026-12-06T00:00:00Z', job=job, kind=kind, segment=1, folder=folder)) + '\n')
        with (self.state / 'names' / ('anytok-u40k-' + kind)).open('a') as stream:
            stream.write(job + '\n')
        self.set(**{'sacct-' + job: state})

    def eval_log(self, job, passed=True):
        report = dict(stage='eval20000_check', step=20000, results=[], max_abs_difference=0.0001, tolerance=0.0005, passed=passed)
        write(self.logs / ('anytok-u40k-eval-%s.log' % job), 'pid 1 on g001\n{"stage": "execution_migration"}\n' + json.dumps(report) + '\n')

    def stage_smoke(self):
        status, out = self.sh(self.stage, 'smoke')
        assert status == 0, out
        return sorted(self.w.glob('smoke-run-*'), key=lambda path: int(path.name.split('-')[-1]))[-1]

    def train(self, folder, kind, job, upto, timed=False, largest=128000, killed=False):
        """What a job leaves behind that resumed from the folder's newest full restart and paused at update upto (or,
        killed, was killed after training update upto, before any stop save): the wrapper's pre-flight (unfinished
        saves deleted, step folders newer than the restart moved to <folder>.interrupted/), the trainer's rows (train,
        eval and checkpoint every 500 and at the stop, paused_at), its saves with the trainer's pruning of the previous
        stop save, the wrapper's manifests and its compaction (grid saves not on 2,000 lose their restart state once a
        newer grid save exists; the newest grid save and the newest save stay full), the run_config.modal.json copy at
        the first resume, status.json and the job's log."""
        rows = []
        for path in folder.glob('.writing-*'):
            force_rmtree(path)
        restart = max(number for number, path in steps_of(folder).items()
                      if (path / 'state.pt').exists() and not weights_only(path))
        for number, path in steps_of(folder).items():
            if number > restart:
                (folder.parent / (folder.name + '.interrupted') / 'mock').mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(folder.parent / (folder.name + '.interrupted') / 'mock' / path.name))
        if not (folder / 'run_config.modal.json').exists():
            shutil.copyfile(folder / 'run_config.json', folder / 'run_config.modal.json')
            config = json.loads((folder / 'run_config.json').read_text())
            config.update(protected_steps=list(range(500, 40001, 500)), model=str(self.inputs / 'model'))
            write(folder / 'run_config.json', json.dumps(config, indent=2, sort_keys=True) + '\n')
            rows.append(dict(stage='execution_migration', step=20000, changed=['model', 'protected_steps', 'warmup_checkpoint']))
        for step in range(restart + 1, upto + 1):
            rows.append(dict(stage='train', step=step, seconds=5.1, peak_gib=115.9 if step == 20116 else 101.2,
                             tokenizer_vocab_size=largest if step == 20116 else 64000))
            if step % 500 == 0 or (step == upto and not killed):
                rows.append(dict(stage='eval', step=step, results=[{'generated_bpb': 1.04}, {'generated_bpb': 1.01}]))
                for path in folder.glob('step-*'):                 # the trainer's prune: the earlier stop save goes
                    if int(path.name[5:]) % 500 and (path / 'state.pt').exists():
                        force_rmtree(path)
                save_folder(folder / ('step-%06d' % step), step)
                saves = steps_of(folder)                           # the wrapper's compaction
                grid = [number for number, path in saves.items() if number % 500 == 0 and (path / 'state.pt').exists()]
                kept = {max(grid), max(saves)}
                for number, path in saves.items():
                    if number > 20000 and number % 500 == 0 and number % 2000 and number not in kept and (path / 'state.pt').exists():
                        force_rmtree(path)
                        save_folder(path, number, full=False)
                rows.append(dict(stage='checkpoint', step=step))
        if not killed:
            rows.append(dict(stage='paused_at', step=upto))
        with (folder / 'events.jsonl').open('a') as stream:
            stream.write(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
        write(folder / 'status.json', json.dumps(dict(stage='train' if killed else 'stopped', step=upto, total=40000, platform='Tillicum H200',
                                                      profiles=['stf'], workers=[],
                                                      job_peak=dict(peak_reserved_gib=dict(gib=136.2, step=20116, vocab_size=128000)))))
        lines = ['pid 1 on g001, job %s' % job, 'GPU 0: NVIDIA H200']
        for row in rows:
            if timed and not killed and row is rows[-2]:
                lines.append('{"stage": "stop_timer_fired", "at_utc": "2026-12-06T10:20:00+00:00", "seconds": 1200.0}')
                lines.append('{"stage": "stop_requested", "signal": 15}')
            lines.append(json.dumps(row, sort_keys=True))
        write(self.logs / ('anytok-u40k-%s-%s.log' % (kind, job)), '\n'.join(lines) + '\n')

    def history(self, until):
        """Earlier jobs, written straight into the records: 'eval' (the check passed), 'smoke1' (one timed smoke job),
        'smoke' (the smoke done), 'run1' (the first run job paused at 31,317)."""
        self.record('700001', 'eval', 'run')
        self.eval_log('700001')
        if until == 'eval':
            return
        smoke = self.stage_smoke()
        self.record('700002', 'smoke', smoke.name)
        self.train(smoke, 'smoke', '700002', 20060, timed=True)
        if until == 'smoke1':
            return
        self.record('700003', 'smoke', smoke.name)
        self.train(smoke, 'smoke', '700003', 20431, timed=True)
        if until == 'smoke':
            return
        self.record('700004', 'run', 'run')
        self.train(self.run, 'run', '700004', 31317, timed=True)


def args_after(call, flag):
    return call[call.index(flag) + 1] if flag in call else None


def expect(tree, args, status, label, must=(), must_not=(), calls=None):
    code, out = tree.sh(tree.submit, *args)
    check(code == status, '%s: exit %d (expected %d)' % (label, code, status), out[-3000:])
    for text in must:
        check(text in out, '%s: output holds %r' % (label, text), out[-3000:])
    for text in must_not:
        check(text not in out, '%s: output lacks %r' % (label, text), out[-3000:])
    if calls is not None:
        check(len(tree.calls()) == calls, '%s: %d sbatch calls (expected %d)' % (label, len(tree.calls()), calls))
    return out


def test_pins():
    stage, submit, sbatch = STAGE.read_text(), SUBMIT.read_text(), SBATCH.read_text()
    for name in ('MANIFEST_SHA256', 'STATE_SHA256', 'STATE_BYTES', 'BUNDLE_SHA256', 'RUN_FILES'):
        check(pins_block(stage, name) == pins_block(submit, name), 'pin %s is the same in both scripts' % name)
    for digest in CODE_SHA256.values():
        check(digest not in stage and digest not in submit, 'the code pins are read from the wrapper, not retyped (%s)' % digest[:8])
    for name, digest in CODE_SHA256.items():
        check(sha((REPO / origin(name)).read_bytes()) == digest, 'the wrapper pin of %s equals the repository file' % origin(name))
    archive = REPO / 'modal_results/archive/2026-11-scratch/bf9faff1-uniform-40k/uniform20k'
    manifest = archive / 'checkpoints/step-020000/manifest.json'
    check(sha(manifest.read_bytes()) == pins_block(stage, 'MANIFEST_SHA256'), 'MANIFEST_SHA256 is the archived public manifest')
    state = json.loads(manifest.read_text())['files']['state.pt']
    check((state['bytes'], state['sha256']) == (int(pins_block(stage, 'STATE_BYTES')), pins_block(stage, 'STATE_SHA256')),
          'the state.pt pin is the manifest\'s')
    check(json.loads(manifest.read_text())['trainer_sha256'] == TRAINER, 'the public manifest names the pinned trainer')
    bundle = REPO / 'docs/raw-bpb-handoff/BUNDLE_MANIFEST.json'
    check(sha(bundle.read_bytes()) == pins_block(stage, 'BUNDLE_SHA256'), 'BUNDLE_SHA256 is docs/raw-bpb-handoff/BUNDLE_MANIFEST.json')
    entries = json.loads(bundle.read_text())['files']
    rows = {line.split()[2]: line.split() for line in pins_block(stage, 'RUN_FILES').strip().splitlines()}
    for name, source in (('run_config.json', 'input/uniform_run_config.json'), ('heldout_tokenizers.json', 'input/uniform_heldout_tokenizers.json')):
        check([rows[name][0], int(rows[name][1]), rows[name][3]] == [entries[source]['sha256'], entries[source]['bytes'], 'bundle:' + source[6:]],
              'RUN_FILES %s is the bundle\'s %s' % (name, source))
    initial = (archive / 'run/initial_eval.json').read_bytes()
    check([rows['initial_eval.json'][0], int(rows['initial_eval.json'][1]), rows['initial_eval.json'][3]]
          == [sha(initial), len(initial), 'hub:run/initial_eval.json'], 'RUN_FILES initial_eval.json is the Hub\'s run/initial_eval.json')
    # the bundle's run_config.json is the Hub snapshot with only the Modal volume in warmup_checkpoint changed
    snapshot = json.loads((archive / 'run/run_config.json').read_text())
    rebuilt = (archive / 'run/run_config.json').read_text().replace(snapshot['warmup_checkpoint'], '/__modal/volumes/vo-Q4yty65hVtdj87Mu7hF1yy/input/warmup')
    check(sha(rebuilt.encode()) == rows['run_config.json'][0], 'the pinned run_config.json differs from the Hub snapshot only in the volume')
    # the wrapper checks the same files again at every start; its pins and the kit's must agree
    check(wrapper_constant('SOURCE_RUN_CONFIG_SHA256') == rows['run_config.json'][0]
          and wrapper_constant('RUN_FILE_SHA256') == {name: rows[name][0] for name in ('heldout_tokenizers.json', 'initial_eval.json')}
          and wrapper_constant('RESTART_20000_MANIFEST_SHA256') == pins_block(stage, 'MANIFEST_SHA256'),
          'the kit\'s run-file and manifest pins equal the wrapper\'s')
    check(re.search(r'^MARGIN=1500\b', sbatch, re.M) and re.search(r'^MARGIN=1500\b', submit, re.M), 'MARGIN is 1500 s in both')
    header = [line for line in sbatch.splitlines() if line.startswith('#SBATCH')]
    check('#SBATCH --signal=B:TERM@600' in header and '#SBATCH --partition=gpu-h200' in header and '#SBATCH --account=stf' in header
          and '#SBATCH --gres=gpu:1' in header, 'the job file asks for gpu-h200, one GPU, account stf, TERM 600 s before the limit')
    check('#SBATCH --no-requeue' in header and '#SBATCH --open-mode=append' in header,
          'the job file is never requeued, and a log is appended to, never truncated')
    check(not any(re.search(r'--mem|--cpus|-c\b|--ntasks|--time', line) for line in header), 'the job file asks for no CPUs, memory or time')
    check(re.search(r'^exec "\$ENV/bin/python" -u "\$KIT/resume_uniform_40k.py"', sbatch, re.M), 'the job file execs the wrapper')
    for path in [HERE / name for name in KIT_FILES if (HERE / name).exists()] + [Path(__file__)]:
        text = path.read_text()
        check(not re.search(r'/gpfs/(projects/stf|scrubbed)/(?!\$USER|%u|<netid>)', text), '%s names no account in a path' % path.name)
        check('Co-Authored' + '-By' not in text and 'Generated ' + 'with' not in text, '%s holds no attribution line' % path.name)


def test_job_file(scratch):
    tree = Tree(scratch, stage=False)
    write(tree.data / 'env/train/bin/python', PYTHON_RECORDER, executable=True)
    job = tree.upload / 'uniform_40k.sbatch'
    good = ['--run', str(tree.run), '--mode', 'train', '--stop-at-update', '40000', '--stop-after-seconds', '84900']
    status, out = tree.sh(job, *good, env=dict(SLURM_JOB_ID='800004', PYTHONPATH='/somewhere'))
    log = (tree.state / 'python-call.log').read_text() if (tree.state / 'python-call.log').exists() else ''
    check(status == 0, 'job: starts', out)
    shell_pid = re.search(r'^pid (\d+) ', out, re.M)
    check(shell_pid and 'PYPID %s' % shell_pid.group(1) in log, 'job: exec replaces the shell (same pid), so TERM reaches Python', out + log)
    args = [line[4:] for line in log.splitlines() if line.startswith('ARG ')]
    check(args == ['-u', str(tree.kit / 'resume_uniform_40k.py'), '--code', str(tree.code), '--inputs', str(tree.inputs)] + good,
          'job: the wrapper line', repr(args))
    for line in ('ENV HF_TOKEN=<unset>', 'ENV PYTHONPATH=<unset>', 'ENV PYTORCH_ALLOC_CONF=expandable_segments:True', 'ENV HF_HUB_OFFLINE=1',
                 'ENV PYTHONNOUSERSITE=1', 'ENV LD_LIBRARY_PATH=%s/hyak-libpython:' % (tree.data / 'env/train')):
        check(line in log, 'job: environment %s' % line, log)
    (tree.state / 'python-call.log').unlink()
    for label, args, limit, text in (
            ('another folder', ['--run', str(tree.w / 'other')] + good[2:], '1-00:00:00', '--run must be'),
            ('a smoke folder without its number', ['--run', str(tree.w / 'smoke-run')] + good[2:], '1-00:00:00', '--run must be'),
            ('no stop', good[:6], '1-00:00:00', '--stop-after-seconds must be'),
            ('a stop too close to the limit', good[:7] + ['2101'], '1:00:00', 'at least 1500 s before'),
            ('an unreadable limit', good, 'UNLIMITED', 'at least 1500 s before'),
            ('--code from outside', good + ['--code', '/tmp'], '1-00:00:00', 'this job sets --code itself')):
        tree.set(limit=limit)
        status, out = tree.sh(job, *args, env=dict(SLURM_JOB_ID='800004'))
        check(status == 2 and text in out and not (tree.state / 'python-call.log').exists(), 'job refuses: ' + label, out)
    tree.set(limit='1:00:00')
    status, out = tree.sh(job, '--run', str(tree.w / 'smoke-run-2'), '--mode', 'train', '--max-updates-this-run', '300',
                          '--stop-after-seconds', '1200', env=dict(SLURM_JOB_ID='800002'))
    check(status == 0 and (tree.state / 'python-call.log').exists(), 'job: a debug-queue smoke with a timed stop', out)
    (tree.state / 'python-call.log').unlink()
    tree.set(limit='59:00')
    status, out = tree.sh(job, '--run', str(tree.run), '--mode', 'eval20000', '--stop-after-seconds', '2100', env=dict(SLURM_JOB_ID='800001'))
    check(status == 2 and 'at least 1500 s before' in out, 'job: a limit of 59:00 read as minutes and seconds', out)
    tree.set(limit='1:00:00')
    (tree.data / 'env/train/hyak-libpython/libpython3.12.so.1.0').unlink()
    status, out = tree.sh(job, '--run', str(tree.run), '--mode', 'eval20000', '--stop-after-seconds', '2100', env=dict(SLURM_JOB_ID='800001'))
    check(status == 2 and 'does not lead to a file' in out and not (tree.state / 'python-call.log').exists(), 'job refuses: no libpython link', out)
    force_rmtree(tree.root)


def test_stage(scratch):
    # code
    tree = Tree(scratch, stage=False)
    status, out = tree.sh(tree.stage, 'code', str(tree.clone))
    check(status == 0 and 'OK: the 17 code files' in out, 'stage code', out)
    receipt = json.loads((tree.setup / 'stage-code.json').read_text())
    check(receipt['code'] == CODE_SHA256 and sorted(receipt['kit']) == sorted(KIT_FILES), 'stage code: receipt', json.dumps(receipt)[:500])
    check('tester' not in json.dumps(receipt) and 'tester' not in out, 'stage code: no account name in the receipt or output')
    check(not os.access(tree.code / 'scripts/train_joint_smollm_input.py', os.W_OK) and not os.access(tree.code / 'scripts', os.W_OK)
          and not os.access(tree.kit, os.W_OK), 'stage code: read-only')
    check(sorted(p.relative_to(tree.code).as_posix() for p in tree.code.rglob('*') if p.is_file()) == sorted(CODE_SHA256), 'stage code: exactly the 17 files')
    status, out = tree.sh(tree.stage, 'code', str(tree.clone))
    check(status == 1 and 'exists already' in out, 'stage code twice', out)
    force_rmtree(tree.root)
    tree = Tree(scratch, stage=False)
    write(tree.clone / 'scripts/chunked_hypernetwork.py', '# other\n')
    status, out = tree.sh(tree.stage, 'code', str(tree.clone))
    check(status == 1 and 'scripts/chunked_hypernetwork.py' in out and not tree.code.exists() and not tree.kit.exists(), 'stage code: a wrong file', out)
    (tree.clone / 'runtime/anytok_pool_20k/hf_hypernet/hyper_t5.py').unlink()
    status, out = tree.sh(tree.stage, 'code', str(tree.clone))
    check(status == 1 and 'hyper_t5.py: missing' in out and not tree.code.exists(), 'stage code: a missing file', out)
    for args in (('code',), ('run', 'x'), ('inputs', 'a', 'b'), ('other',), ()):
        status, out = tree.sh(tree.stage, *args)
        check(status == 3, 'stage: usage %s' % (args,), out)
    force_rmtree(tree.root)

    # inputs: a bundle of 1,062 small files
    tree = Tree(scratch, stage=False)
    shutil.rmtree(tree.inputs)
    names = ['input/recipe.json', 'input/corpus/manifest.json', 'input/pool/full-results.json', 'input/model/config.json',
             'input/model/model.safetensors', 'input/model/tokenizer.json', 'input/warmup/config.json', 'input/warmup/model.safetensors',
             'input/uniform_run_config.json', 'input/uniform_heldout_tokenizers.json']
    names += ['input/corpus/b%02d/train.jsonl.gz' % i for i in range(23)] + ['input/pool/tokenizers/%04d/tokenizer.json' % i for i in range(1000)]
    names += ['input/eval/e%02d.jsonl.gz' % i for i in range(1062 - len(names))]
    files = {name: write(tree.data / name, name.encode()).read_bytes() for name in names}
    bundle = json.dumps(dict(files={name: dict(bytes=len(data), sha256=sha(data)) for name, data in files.items()}, tokenizers=1000,
                             corpus_buckets=23, total_bytes=sum(len(data) for data in files.values()))).encode()
    write(tree.data / 'BUNDLE_MANIFEST.json', bundle)
    tree.stage = write(tree.stage, replace_pin(tree.stage.read_text(), 'BUNDLE_SHA256', sha(bundle)))
    write(tree.inputs / 'pairing.json', '{}')                      # at the top of input/: not read by the trainer
    status, out = tree.sh(tree.stage, 'inputs')
    check(status == 0 and 'all 1062 input files' in out and 'pairing.json' in out, 'stage inputs', out)
    check(json.loads((tree.setup / 'stage-inputs.json').read_text())['verified_files'] == 1062, 'stage inputs: receipt')
    first = (tree.setup / 'stage-inputs.json').read_bytes()
    shutil.copyfile(tree.data / 'BUNDLE_MANIFEST.json', tree.root / 'copy.json')
    status, out = tree.sh(tree.stage, 'inputs', str(tree.root / 'copy.json'))
    check(status == 1 and 'stage-inputs.json exists already' in out and (tree.setup / 'stage-inputs.json').read_bytes() == first,
          'stage inputs: a second call leaves the receipt as it is', out)
    (tree.setup / 'stage-inputs.json').rename(tree.setup / 'stage-inputs.first.json')     # as a person would, after the yes
    status, out = tree.sh(tree.stage, 'inputs', str(tree.root / 'copy.json'))
    check(status == 0, 'stage inputs: the manifest named on the command line', out)
    (tree.setup / 'stage-inputs.json').rename(tree.setup / 'stage-inputs.second.json')
    write(tree.root / 'copy.json', bundle + b' ')
    status, out = tree.sh(tree.stage, 'inputs', str(tree.root / 'copy.json'))
    check(status == 1 and 'not the pinned bundle manifest' in out, 'stage inputs: another manifest', out)
    write(tree.inputs / 'eval/extra.jsonl.gz', 'x')
    status, out = tree.sh(tree.stage, 'inputs')
    check(status == 1 and 'inside its folders' in out, 'stage inputs: a stray evaluation file', out)
    (tree.inputs / 'eval/extra.jsonl.gz').unlink()
    write(tree.data / 'input/pool/tokenizers/0007/tokenizer.json', 'changed')
    status, out = tree.sh(tree.stage, 'inputs')
    check(status == 1 and 'differs from the bundle manifest' in out, 'stage inputs: a changed file', out)
    (tree.data / 'input/pool/tokenizers/0007/tokenizer.json').unlink()
    status, out = tree.sh(tree.stage, 'inputs')
    check(status == 1 and 'are missing' in out, 'stage inputs: a missing file', out)
    force_rmtree(tree.root)

    # run: bundle files copied, two files downloaded, five hard-linked
    tree = Tree(scratch, stage=False)
    status, out = tree.sh(tree.stage, 'run')
    check(status == 0 and 'OK: ' in out, 'stage run', out)
    check(sorted(p.relative_to(tree.run).as_posix() for p in tree.run.rglob('*') if not p.is_dir())
          == sorted(['step-020000/' + n for n in FULL_FILES] + ['step-020000/manifest.json'] + list(RUN_NAMES)), 'stage run: the run folder')
    linked = all((tree.run / 'step-020000' / name).stat().st_ino == (tree.earlier / name).stat().st_ino
                 for name in FULL_FILES[:4] + ('manifest.json',))
    check(linked and (tree.run / 'step-020000/state.pt').read_bytes() == tree.start_files['state.pt'], 'stage run: five hard links and state.pt')
    check(all((tree.run / name).read_bytes() == data for name, data in tree.run_files.items()), 'stage run: the three run files')
    calls = (tree.state / 'hf-calls.log').read_text().splitlines()
    check(len(calls) == 1 and 'rev=%s' % REVISION in calls[0] and 'files=checkpoints/step-020000/state.pt run/initial_eval.json' in calls[0]
          and 'HF_TOKEN=<unset>' in calls[0] and 'IMPLICIT=1' in calls[0] and 'HF_HOME=%s/.hf-home' % tree.w in calls[0],
          'stage run: one hf download of state.pt and initial_eval.json at the pinned revision, no token', '\n'.join(calls))
    check('hf_mock_token' not in out and 'hf_ABCDEFGH' not in out and 'hf_<masked>' in out, 'stage run: nothing token-like is printed', out)
    receipt = json.loads((tree.setup / 'stage-run.json').read_text())
    check(receipt['files']['step-020000/lm.pt']['how'].startswith('hard link') and receipt['files']['step-020000/state.pt']['how'].startswith('downloaded')
          and receipt['files']['run_config.json']['how'].startswith('copied from the bundle') and receipt['revision'] == REVISION
          and 'tester' not in json.dumps(receipt), 'stage run: receipt', json.dumps(receipt)[:600])
    check(not os.access(tree.run / 'step-020000', os.W_OK) and os.access(tree.run, os.W_OK), 'stage run: step-020000 read-only, run/ writable')
    status, out = tree.sh(tree.stage, 'run')
    check(status == 1 and 'exists already' in out, 'stage run twice', out)
    # the submit gate accepts the folder the stage built
    tree.sh(tree.stage, 'code', str(tree.clone))
    status, out = tree.sh(tree.submit, 'check', 'eval')
    check('step-020000: the pinned manifest, and its five files equal it' in out and 'run/ holds exactly step-020000/' in out,
          'stage run: the submit gate accepts the folder', out[-2500:])
    force_rmtree(tree.root)
    for label, breaker, text in (
            ('a changed earlier copy', lambda t: write(t.earlier / 'optimizer.pt', b'Z' * len(t.start_files['optimizer.pt'])), "optimizer.pt differs"),
            ('another manifest', lambda t: write(t.earlier / 'manifest.json', t.manifest + b'\n'), 'not the pinned step-20,000 manifest'),
            ('a missing earlier file', lambda t: (t.earlier / 'lm.pt').unlink(), "lm.pt is missing"),
            ('the bundle\'s configuration changed', lambda t: write(t.inputs / 'uniform_run_config.json', b'{}\n'), 'uniform_run_config.json is missing or'),
            ('the Hub\'s state.pt differs', lambda t: write(t.hub / 'checkpoints/step-020000/state.pt', b'x'), 'downloaded state.pt is not'),
            ('the Hub lacks a file', lambda t: (t.hub / 'run/initial_eval.json').unlink(), 'hf download failed'),
            ('the Hub\'s initial_eval differs', lambda t: write(t.hub / 'run/initial_eval.json', b'[]\n'), 'downloaded run/initial_eval.json')):
        tree = Tree(scratch, stage=False)
        breaker(tree)
        status, out = tree.sh(tree.stage, 'run')
        check(status == 1 and text in out and not tree.run.exists(), 'stage run refuses: ' + label, out)
        force_rmtree(tree.root)

    # smoke: a new numbered copy each time, never over anything, and only from a fresh run/
    tree = Tree(scratch)
    first = tree.stage_smoke()
    check(first.name == 'smoke-run-1', 'stage smoke: smoke-run-1')
    check(all((first / 'step-020000' / name).stat().st_ino == (tree.run / 'step-020000' / name).stat().st_ino
              for name in FULL_FILES + ('manifest.json',)), 'stage smoke: step-020000 hard-linked')
    check(all((first / name).stat().st_ino != (tree.run / name).stat().st_ino and (first / name).read_bytes() == (tree.run / name).read_bytes()
              for name in RUN_NAMES), 'stage smoke: the run files are copies')
    check(json.loads((tree.setup / 'stage-smoke-run-1.json').read_text())['folder'].endswith('/smoke-run-1'), 'stage smoke: receipt')
    check(tree.stage_smoke().name == 'smoke-run-2', 'stage smoke: the second copy is smoke-run-2')
    force_rmtree(tree.w / 'smoke-run-2')                     # removed (with the user's yes): its number is not used again
    check(tree.stage_smoke().name == 'smoke-run-3', 'stage smoke: after smoke-run-2 was removed, the next copy is smoke-run-3')
    write(tree.run / 'events.jsonl', '{}\n')
    status, out = tree.sh(tree.stage, 'smoke')
    check(status == 1 and 'no longer the fresh' in out and not (tree.w / 'smoke-run-4').exists(), 'stage smoke: run/ not fresh', out)
    (tree.run / 'events.jsonl').unlink()
    write(tree.setup / 'stage-smoke-run-4.json', '{}\n')       # a receipt without its folder
    check(tree.stage_smoke().name == 'smoke-run-5' and (tree.setup / 'stage-smoke-run-4.json').read_text() == '{}\n',
          'stage smoke: a receipt keeps its number too, and is not overwritten')
    force_rmtree(tree.root)
    tree = Tree(scratch)
    (tree.run / 'step-020000').chmod(0o755)
    (tree.run / 'step-020000/lm.pt').chmod(0o644)
    write(tree.earlier / 'lm.pt', b'Y' * len(tree.start_files['lm.pt']))      # the same inode as run/'s copy
    status, out = tree.sh(tree.stage, 'smoke')
    check(status == 1 and 'lm.pt differs' in out and not (tree.w / 'smoke-run-1').exists(), 'stage smoke: a changed checkpoint file', out)
    force_rmtree(tree.root)


def test_healthy_flow(scratch):
    tree = Tree(scratch)
    expect(tree, ['check', 'eval'], 0, 'eval check', must=['RESULT: every gate passed', 'at most 0.90 USD', '1.00 GPU-hours'], calls=0)
    expect(tree, ['submit', 'eval'], 0, 'eval submit', must=['RESULT: submitted eval job 800001'], calls=1)
    call = tree.calls()[0]
    check(call[:7] == ['--parsable', '--account=stf', '--partition=gpu-h200', '--qos=debug', '--time=01:00:00',
                       '--job-name=anytok-u40k-eval', '--output=%s/anytok-u40k-eval-%%j.log' % tree.logs], 'eval: the sbatch options', repr(call))
    check(call[7:] == [str(tree.kit / 'uniform_40k.sbatch'), '--run', str(tree.run), '--mode', 'eval20000', '--stop-after-seconds', '2100'],
          'eval: the wrapper arguments', repr(call))
    check((tree.lock / 'attempt').read_text().splitlines()[1] == 'submitted job 800001', 'eval: the lock note')
    row = json.loads(tree.submissions.read_text().splitlines()[-1])
    check((row['job'], row['kind'], row['folder'], row['resume_from_update'], row['estimated_cost_usd']) == ('800001', 'eval', 'run', 20000, 0.9),
          'eval: the row', repr(row))
    expect(tree, ['submit', 'smoke'], 1, 'a second submit while the lock is held', must=['cannot take'], calls=1)
    expect(tree, ['check', 'smoke'], 1, 'check while the lock is held', must=['.submit.lock exists'], calls=1)
    expect(tree, ['release', '800001'], 1, 'release while the job is pending', must=["'PENDING|0:0'"])
    tree.end('800001')
    tree.eval_log('800001')
    expect(tree, ['release', '800001'], 0, 'release after eval', must=['moved to'])
    check((tree.setup / 'locks-used/job-800001/attempt').is_file() and not tree.lock.exists(), 'release: the lock moved')
    expect(tree, ['check', 'run'], 1, 'run before the smoke', must=['there is no smoke copy'], calls=1)
    expect(tree, ['check', 'smoke'], 1, 'smoke before its copy exists', must=['there is no smoke copy'])
    smoke = tree.stage_smoke()
    expect(tree, ['check', 'smoke', '300', '200'], 3, 'an early stop under 300 s')
    expect(tree, ['check', 'smoke', '300', '2100'], 3, 'an early stop no earlier than the usual one')
    expect(tree, ['submit', 'smoke'], 0, 'smoke 1 submit', must=['RESULT: submitted smoke job 800002', 'the step-20,000 evaluation equals the logged one'], calls=2)
    call = tree.calls()[1]
    check(args_after(call, '--run') == str(smoke) and args_after(call, '--max-updates-this-run') == '300' and '--stop-at-update' not in call
          and '--qos=debug' in call and '--time=01:00:00' in call and args_after(call, '--stop-after-seconds') == '1200',
          'smoke 1: smoke-run-1, 300 updates, debug, a timed stop after 1,200 s', repr(call))
    tree.train(smoke, 'smoke', '800002', 20060, timed=True)
    tree.end('800002')
    expect(tree, ['release', '800002'], 0, 'release smoke 1', must=['paused_at 20060'])
    expect(tree, ['check', 'smoke', '50'], 1, 'smoke 2 that cannot reach 20,116', must=['must be able to reach update 20116'])
    expect(tree, ['check', 'run'], 1, 'run after one smoke job', must=['has 1 job(s)'])
    expect(tree, ['submit', 'smoke'], 0, 'smoke 2 submit (resume)', must=['the smoke resumes on smoke-run-1 after job 800002',
                                                                          'paused_at 20060 line'], calls=3)
    call = tree.calls()[2]
    check(args_after(call, '--max-updates-this-run') == '400' and args_after(call, '--stop-after-seconds') == '2100', 'smoke 2: 400 updates, the usual stop', repr(call))
    tree.train(smoke, 'smoke', '800003', 20431, timed=True)
    tree.end('800003')
    expect(tree, ['release', '800003'], 0, 'release smoke 2')
    out = expect(tree, ['submit', 'run'], 0, 'run 1 submit (first job)',
                 must=['the smoke on smoke-run-1: 2 jobs', 'timed stop was exercised', 'a draw of 128000 entries (update 20116)',
                       '136.2 GiB at update 20116', 'at most 21.60 USD', '24.00 GPU-hours', 'RESULT: submitted run job 800004'], calls=4)
    call = tree.calls()[3]
    check(call[3:6] == ['--qos=normal', '--time=24:00:00', '--job-name=anytok-u40k-run'] and args_after(call, '--run') == str(tree.run)
          and args_after(call, '--stop-at-update') == '40000' and args_after(call, '--stop-after-seconds') == '84900'
          and '--max-updates-this-run' not in call, 'run 1: normal queue, 24 h, to 40,000, stop after 84,900 s', repr(call))
    check((tree.run / 'step-020000/lm.pt').read_bytes() == tree.start_files['lm.pt'] and not (tree.run / 'events.jsonl').exists(),
          'run 1: the smoke never touched run/')
    tree.train(tree.run, 'run', '800004', 31317, timed=True)
    tree.end('800004')
    expect(tree, ['check', 'run'], 1, 'run 2 before the release', must=['.submit.lock exists'])
    expect(tree, ['release', '800004'], 0, 'release run 1')
    expect(tree, ['check', 'run'], 0, 'run 2 check (resume)', must=['step-031317: full restart', 'updates 20,001..31317 once each',
                                                                     '22 saves between 20,000 and the restart'])
    expect(tree, ['submit', 'run', '20:00:00'], 0, 'run 2 submit (resume)', must=['RESULT: submitted run job 800005', 'at most 18.00 USD'], calls=5)
    call = tree.calls()[4]
    check('--time=20:00:00' in call and args_after(call, '--stop-after-seconds') == '70500', 'run 2: 20 h, stop after 70,500 s', repr(call))
    row = json.loads(tree.submissions.read_text().splitlines()[-1])
    check((row['resume_from_update'], row['previous_job'], row['segment'], row['folder']) == (31317, '800004', 2, 'run'), 'run 2: the row', repr(row))
    tree.train(tree.run, 'run', '800005', 40000)
    tree.end('800005')
    expect(tree, ['release', '800005'], 0, 'release run 2 (the end)')
    expect(tree, ['check', 'run'], 1, 'after 40,000', must=['the run is complete'])
    full = sorted(path.name for path in tree.run.glob('step-*') if (path / 'state.pt').exists())
    weights = sorted(path.name for path in tree.run.glob('step-*') if not (path / 'state.pt').exists())
    check(len(full) == 11 and len(weights) == 30, 'the simulated end state: step-020000, 10 full restarts on 2,000 and 30 weights-only',
          '%s %s' % (full, len(weights)))
    calls = [json.loads(line) for line in (tree.setup / 'submit-calls.jsonl').read_text().splitlines()]
    check(sum(1 for call in calls if call.get('job')) == 5 and all('tester' not in json.dumps(call) for call in calls),
          'submit-calls.jsonl: five submissions, no account name')
    check('tester' not in tree.submissions.read_text(), 'submissions.jsonl: no account name')
    force_rmtree(tree.root)


def test_refusals(scratch):
    def resumable():
        tree = Tree(scratch)
        tree.history('run1')
        return tree

    # each: (label, how to break a resumable tree, what the refusal says)
    cases = [
        ('this run queued', lambda t: t.set(queue='800100 anytok-u40k-run PENDING'), 'a job of this run is queued or running'),
        ('squeue fails', lambda t: t.set(squeue_rc='1'), 'squeue failed'),
        ('previous job TIMEOUT', lambda t: t.set(**{'sacct-700004': 'TIMEOUT|0:0'}), "is 'TIMEOUT|0:0'"),
        ('a job outside the records', lambda t: (t.state / 'names/anytok-u40k-run').write_text('700004\n700099\n'), "Slurm's records name '700099'"),
        ('code file changed', lambda t: (t.code.chmod(0o755), (t.code / 'scripts').chmod(0o755), (t.code / 'scripts/lossless_mlp.py').chmod(0o644),
                                         write(t.code / 'scripts/lossless_mlp.py', '# changed\n')), "SHA-256 differs from the wrapper's pin"),
        ('extra code file', lambda t: ((t.code / 'scripts').chmod(0o755), write(t.code / 'scripts/sitecustomize.py', '')), 'besides the pinned files'),
        ('kit changed', lambda t: (t.kit.chmod(0o755), (t.kit / 'resume_uniform_40k.py').chmod(0o644),
                                   write(t.kit / 'resume_uniform_40k.py', WRAPPER.read_text() + '# other\n')), 'kit/ differs'),
        ('inputs not verified', lambda t: (t.setup / 'stage-inputs.json').unlink(), 'no usable stage-inputs.json'),
        ('recipe changed', lambda t: write(t.inputs / 'recipe.json', '{}\n'), 'does not hash to the saved configuration'),
        ('killed: last row train', lambda t: write(t.run / 'events.jsonl', (t.run / 'events.jsonl').read_text()
                                                    + json.dumps(dict(stage='train', step=31318)) + '\n'), 'not paused_at'),
        ('restart differs from manifest', lambda t: write(t.run / 'step-031317/lm.pt', b'X' + (t.run / 'step-031317/lm.pt').read_bytes()[1:]),
         'size or SHA-256 differs'),
        ('restart without manifest', lambda t: (t.run / 'step-031317/manifest.json').unlink(), 'no readable manifest.json'),
        # the wrapper keeps the newest grid save full until the next grid save, so 31,000 is still a full restart
        ('newest full restart elsewhere', lambda t: (t.run / 'step-031317/state.pt').unlink(), 'the newest folder with state.pt is step-031000'),
        ('a newer step folder', lambda t: save_folder(t.run / 'step-031500', 31500, full=False), 'step folders after the restart'),
        ('unfinished save', lambda t: write(t.run / '.writing-abc123/lm.pt', 'partial'), 'interrupted save'),
        ('pending configuration', lambda t: write(t.run / '.run-config-xyz', '{'), 'interrupted save'),
        ('modal config changed', lambda t: write(t.run / 'run_config.modal.json', '{}\n'), 'run_config.modal.json is missing'),
        ('intermediate save broken', lambda t: (t.run / 'step-030500/lm.pt').unlink(), 'is not intact'),
        ('step-020000 touched', lambda t: ((t.run / 'step-020000').chmod(0o755), (t.run / 'step-020000/optimizer.pt').unlink()),
         'step-020000 is missing or no longer'),
        ('duplicate train rows', lambda t: write(t.run / 'events.jsonl', json.dumps(dict(stage='train', step=20001)) + '\n'
                                                  + (t.run / 'events.jsonl').read_text()), 'exactly once each'),
        ('half a row', lambda t: write(t.run / 'events.jsonl', (t.run / 'events.jsonl').read_text() + '{"stage": "tr'), 'whole row'),
        ('traceback in the log', lambda t: write(t.logs / 'anytok-u40k-run-700004.log', (t.logs / 'anytok-u40k-run-700004.log').read_text()
                                                  + 'Traceback (most recent call last):\n'), 'holds a traceback'),
        ('log without the pause', lambda t: write(t.logs / 'anytok-u40k-run-700004.log', 'nothing\n'), "does not hold the trainer's line"),
        ('fileset in grace', lambda t: t.set(quota_fileset=FILESET % ('1159679', '6 days')), 'scrubbed fileset quota'),
        ('fileset nearly full', lambda t: t.set(quota_fileset=FILESET % ('1299800', 'none')), 'scrubbed fileset quota'),
        ('my quota nearly full', lambda t: t.set(quota_user=USERQ % ('102300', '102400')), 'my scrubbed quota'),
        ('test-only refuses', lambda t: t.set(test_rc='1'), 'did not accept the line'),
        ('maintenance crossed', lambda t: t.set(test_start='2026-12-07T12:00:00'), 'check run 20:50:00'),
        ('maintenance soon', lambda t: t.set(test_start='2026-12-08T08:00:00'), 'wait until it ends at 2026-12-09T09:00:00'),
        ('a partition reservation', lambda t: t.set(reservations=MAINTENANCE.replace('December8_Maintenance', 'H200_block')
                                                   .replace('Flags=MAINT,IGNORE_JOBS,SPEC_NODES,ALL_NODES', 'Flags=SPEC_NODES PartitionName=gpu-h200'),
                                                   test_start='2026-12-07T12:00:00'),
         'cross the reservation H200_block'),
        ('scontrol fails', lambda t: t.set(scontrol_rc='1'), 'scontrol show res failed'),
        ('submissions damaged', lambda t: write(t.submissions, t.submissions.read_text() + 'not json\n'), 'submissions.jsonl'),
        ('lock left behind', lambda t: write(t.lock / 'attempt', 'sbatch called x\n'), '.submit.lock exists'),
        ('a package differs', lambda t: t.versions(accelerate='1.13.0'), 'accelerate 1.13.0 (pinned 1.14.0)'),
        ('a package is missing', lambda t: shutil.rmtree(t.root / 'fake-site/safetensors-0.8.0.dist-info'), 'safetensors None (pinned 0.8.0)'),
        ('another Python', lambda t: t.set(python_version='3.11.9'), 'Python 3.11 (pinned 3.12)'),
        ('no libpython link', lambda t: (t.data / 'env/train/hyak-libpython/libpython3.12.so.1.0').unlink(), 'hyak-libpython/libpython3.12.so.1.0 does not lead'),
        ('paused at 20,000', lambda t: write(t.run / 'events.jsonl', (t.run / 'events.jsonl').read_text()
                                              + json.dumps(dict(stage='paused_at', step=20000)) + '\n'), 'paused at update 20000, not after 20,000'),
        ('held-out tokenizers changed', lambda t: write(t.run / 'heldout_tokenizers.json', '[]\n'), 'heldout_tokenizers.json is missing or no longer'),
        ('initial_eval changed', lambda t: write(t.run / 'initial_eval.json', '[]\n'), 'initial_eval.json is missing or no longer'),
        ('no start estimate', lambda t: t.set(test_start='soon'), 'gave no start estimate'),
        ('unreadable reservation', lambda t: t.set(reservations=MAINTENANCE.replace('StartTime=2026-12-08T09:00:00', 'StartTime=Tuesday')),
         'cannot read the times of reservation December8_Maintenance'),
        ('an odd step entry', lambda t: write(t.run / 'step-31500.bak', 'x'), 'not step-NNNNNN folders'),
        ('a train row going back', lambda t: write(t.run / 'events.jsonl', (t.run / 'events.jsonl').read_text().replace(
            '"step": 25001,', '"step": 24001,', 1)), 'exactly once each'),
        ('failed-jobs.jsonl damaged', lambda t: write(t.setup / 'failed-jobs.jsonl', 'not json\n'), 'submissions.jsonl or failed-jobs.jsonl cannot be read'),
        ('previous job NODE_FAIL, not released', lambda t: t.set(**{'sacct-700004': 'NODE_FAIL|0:0'}), "need COMPLETED|0:0, or a release as failed"),
    ]
    for label, breaker, text in cases:
        tree = resumable()
        breaker(tree)
        expect(tree, ['check', 'run'], 1, 'refuse: ' + label, must=['REFUSE  ', text], calls=0)
        expect(tree, ['submit', 'run'], 1, 'refuse (submit): ' + label, calls=0)
        check(not (tree.lock / 'attempt').exists() or label == 'lock left behind', 'refuse (submit): %s: no lock note left' % label)
        force_rmtree(tree.root)
    tree = resumable()
    expect(tree, ['check', 'run'], 0, 'the resumable tree passes', calls=0)
    tree.set(queue='555 someone-else RUNNING\n556 interactive RUNNING')
    expect(tree, ['check', 'run'], 0, 'other jobs of mine do not count', calls=0)
    tree.set(reservations=MAINTENANCE.replace('Flags=MAINT,IGNORE_JOBS,SPEC_NODES,ALL_NODES', 'Flags=SPEC_NODES')
             .replace('December8_Maintenance', 'Lab_Block').replace('2026-12-08T09', '2026-12-06T11'))
    expect(tree, ['check', 'run'], 0, 'a reservation of other nodes', must=['info    reservation Lab_Block (not counted'], calls=0)
    tree.set(reservations='No reservations in the system\n')
    expect(tree, ['check', 'run'], 0, 'no reservations', calls=0)
    expect(tree, ['check', 'eval'], 1, 'refuse: eval after a run job', must=['run job 700004 was submitted already'])
    force_rmtree(tree.root)
    tree = resumable()
    out = expect(tree, ['check', 'run'], 0, 'the software gate passes with a local version suffix',
                 must=['torch 2.15.0+cu132', 'hyak-libpython/libpython3.12.so.1.0 leads to a file'])
    force_rmtree(tree.root)

    # fresh folders that are not fresh, for eval and smoke
    tree = Tree(scratch)
    write(tree.run / 'heldout_tokenizers.json', '[]\n')
    expect(tree, ['check', 'eval'], 1, 'refuse: eval on a changed run file', must=['heldout_tokenizers.json is missing or is not the pinned file'])
    force_rmtree(tree.root)
    tree = Tree(scratch)
    tree.history('eval')
    smoke = tree.stage_smoke()
    write(smoke / 'events.jsonl', '{}\n')
    expect(tree, ['check', 'smoke'], 1, 'refuse: the first smoke job on a used copy', must=['is not the fresh step-20,000 state'])
    force_rmtree(tree.root)
    tree = Tree(scratch)
    tree.history('smoke1')
    expect(tree, ['check', 'smoke', '20000'], 1, 'refuse: a smoke past 40,000', must=['would go past 40,000'])
    force_rmtree(tree.root)

    # the order of the runbook and the smoke's own conditions
    tree = Tree(scratch)
    expect(tree, ['check', 'smoke'], 1, 'refuse: smoke before eval', must=['there is no smoke copy'])
    tree.stage_smoke()
    expect(tree, ['check', 'smoke'], 1, 'refuse: smoke before eval (with a copy)', must=['no eval job was submitted'])
    tree.set(quota_fileset='')
    expect(tree, ['check', 'eval'], 1, 'refuse: no quota answer', must=['scrubbed fileset quota reads'])
    force_rmtree(tree.root)
    tree = Tree(scratch)
    tree.history('eval')
    tree.set(**{'sacct-700001': 'FAILED|1:0'})
    tree.stage_smoke()
    expect(tree, ['check', 'smoke'], 1, 'refuse: the eval job failed', must=["is 'FAILED|1:0'"])
    expect(tree, ['check', 'eval'], 1, 'refuse: eval again after a failed eval', must=["the previous eval job 700001 is 'FAILED|1:0'"])
    tree.set(**{'sacct-700001': 'COMPLETED|0:0'})
    tree.eval_log('700001', passed=False)
    expect(tree, ['check', 'smoke'], 1, 'refuse: the eval log has no pass', must=['no eval20000_check line with passed true'])
    tree.eval_log('700001')
    expect(tree, ['check', 'smoke'], 0, 'first smoke, healthy')
    expect(tree, ['check', 'eval'], 0, 'eval again before any run job', calls=0)
    force_rmtree(tree.root)
    tree = Tree(scratch)
    tree.history('smoke1')
    expect(tree, ['check', 'run'], 1, 'refuse: run after one smoke job', must=['has 1 job(s)'])
    smoke = tree.w / 'smoke-run-1'
    tree.record('700003', 'smoke', smoke.name)
    tree.train(smoke, 'smoke', '700003', 20100, timed=True)
    expect(tree, ['check', 'run'], 1, 'refuse: the smoke never reached 20,116', must=['has not trained update 20116'])
    expect(tree, ['check', 'smoke'], 0, 'a third smoke job may go on to 20,116')
    force_rmtree(tree.root)
    tree = Tree(scratch)
    tree.history('eval')
    smoke = tree.stage_smoke()
    tree.record('700002', 'smoke', smoke.name)
    tree.train(smoke, 'smoke', '700002', 20060)                      # stopped by MAX_UPDATES, not by the timer
    tree.record('700003', 'smoke', smoke.name)
    tree.train(smoke, 'smoke', '700003', 20200)
    expect(tree, ['check', 'run'], 1, 'refuse: no smoke job stopped on the timer', must=["no smoke job stopped on the wrapper's timer"])
    log = tree.logs / 'anytok-u40k-smoke-700003.log'
    write(log, log.read_text().replace('{"stage": "paused_at"', '{"stage": "stop_requested", "signal": 15}\n{"stage": "paused_at"'))
    expect(tree, ['check', 'run'], 1, "refuse: a stop on Slurm's TERM is not the timer", must=["no smoke job stopped on the wrapper's timer"])
    force_rmtree(tree.root)
    tree = Tree(scratch)
    tree.history('eval')
    smoke = tree.stage_smoke()
    tree.record('700002', 'smoke', smoke.name)
    tree.train(smoke, 'smoke', '700002', 20060, timed=True)
    tree.record('700003', 'smoke', smoke.name)
    tree.train(smoke, 'smoke', '700003', 20300, largest=96000)
    expect(tree, ['check', 'run'], 1, 'refuse: the largest draw was not 128,000', must=['largest draw was 96000 entries'])
    force_rmtree(tree.root)
    # a failed smoke job: its copy is done for; a new copy starts afresh
    tree = Tree(scratch)
    tree.history('eval')
    smoke = tree.stage_smoke()
    tree.record('700002', 'smoke', smoke.name, state='FAILED|1:0')
    write(smoke / 'events.jsonl', json.dumps(dict(stage='execution_migration', step=20000)) + '\n')
    expect(tree, ['check', 'smoke'], 1, 'refuse: a smoke after a failed one on the same copy', must=["is 'FAILED|1:0'"])
    second = tree.stage_smoke()
    out = expect(tree, ['check', 'smoke'], 0, 'a smoke on a new copy after a failed one', must=['no earlier smoke job on smoke-run-2'])
    check(second.name == 'smoke-run-2' and 'smoke-run-2/ (fresh)' in out, 'the new copy is the one checked', out[-2000:])
    force_rmtree(tree.root)
    # first run job states
    tree = Tree(scratch)
    tree.history('smoke')
    expect(tree, ['check', 'run'], 0, 'first run job, healthy', must=['run/ holds exactly step-020000/ and the three run files'])
    write(tree.run / 'events.jsonl', '{}\n')
    expect(tree, ['check', 'run'], 1, 'refuse: run/ not fresh', must=["unexpected ['events.jsonl']"])
    (tree.run / 'events.jsonl').unlink()
    write(tree.run / '.run.lock', '')
    expect(tree, ['check', 'run'], 0, 'the trainer\'s empty lock file is allowed')
    (tree.run / 'step-020000').chmod(0o755)
    (tree.run / 'step-020000/state.pt').chmod(0o644)
    write(tree.run / 'step-020000/state.pt', b'x' * len(tree.start_files['state.pt']))
    expect(tree, ['check', 'run'], 1, 'refuse: state.pt changed', must=['size or SHA-256 differs from the manifest'])
    force_rmtree(tree.root)

    # usage
    tree = Tree(scratch, stage=False)
    for args, label in ((['check', 'run', '25:00:00'], 'a run limit over 24 h'), (['check', 'run', '01:00:00'], 'a run limit under 2 h'),
                        (['check', 'eval', '01:00:00'], 'eval with a limit'), (['check', 'train'], 'an unknown kind'),
                        (['check', 'run', ''], 'an empty limit'), (['release', 'x'], 'release without a number'),
                        (['check', 'smoke', '0'], 'zero updates'), (['check', 'smoke', '300', 'soon'], 'an early stop that is not a number'),
                        (['check', 'smoke', '300', '1200', 'x'], 'too many arguments'), (['go', 'run'], 'an unknown mode')):
        expect(tree, args, 3, 'usage: ' + label, calls=0)
    force_rmtree(tree.root)

    # sbatch fails: exit 2, the lock stays with the failure in its note, release refuses
    tree = Tree(scratch)
    tree.set(sbatch_rc='1')
    expect(tree, ['submit', 'eval'], 2, 'sbatch fails', must=['sbatch failed'], calls=1)
    check('sbatch exit 1' in (tree.lock / 'attempt').read_text(), 'sbatch fails: the note says so')
    expect(tree, ['release', '800001'], 1, 'release after a failed sbatch', must=['is not the two lines'])
    check(tree.lock.is_dir() and not tree.submissions.exists(), 'sbatch fails: lock kept, no submission row')
    force_rmtree(tree.root)

    # release refusals
    tree = Tree(scratch)
    tree.history('smoke')
    expect(tree, ['submit', 'run'], 0, 'run 1 submit for release tests', calls=1)
    tree.end('800001', 'FAILED|1:0')
    expect(tree, ['release', '800001'], 1, 'release: the job failed', must=["is 'FAILED|1:0'"])
    tree.set(**{'sacct-800001': 'COMPLETED|0:0'})
    expect(tree, ['release', '800002'], 1, 'release: another job number', must=['not 800002'])
    expect(tree, ['release', '800001'], 1, 'release: the trainer did not pause', must=['not paused_at'])
    tree.train(tree.run, 'run', '800001', 24000)
    expect(tree, ['release', '800001'], 0, 'release: now it can', must=['paused_at 24000'])
    expect(tree, ['release', '800001'], 1, 'release twice', must=['there is no lock folder'])
    force_rmtree(tree.root)


YES = "user's yes 2026-12-07 10:00: resume after the timeout"


def test_recovery(scratch):
    """A job that did not end cleanly: release JOB failed NOTE, then what each kind may do next."""
    def killed_run():
        """A second run job (800001, from 31,317) killed during its save at 31,500: its rows reach 31,499, the trainer's
        prune of step-031317 was cut short (state.pt and optimizer.pt gone) and its unfinished save is in .writing-*."""
        tree = Tree(scratch)
        tree.history('run1')
        expect(tree, ['submit', 'run'], 0, 'recovery: the second run job', calls=1)
        tree.train(tree.run, 'run', '800001', 31499, killed=True)
        for name in ('state.pt', 'optimizer.pt'):
            (tree.run / 'step-031317' / name).unlink()
        write(tree.run / '.writing-k2m9/lm.pt', 'partial')
        tree.end('800001', 'TIMEOUT|0:0')
        return tree

    tree = killed_run()
    expect(tree, ['check', 'run'], 1, 'recovery: check before any release', must=['.submit.lock exists', "is 'TIMEOUT|0:0'"])
    expect(tree, ['release', '800001'], 1, 'recovery: a plain release refuses', must=["is 'TIMEOUT|0:0' (need COMPLETED|0:0)"])
    for args, label in ((['release', '800001', 'failed'], 'no note'), (['release', '800001', 'failed', 'yes "quoted"'], 'a quote in the note'),
                        (['release', '800001', 'failed', 'short'], 'a note under 8 characters'), (['release', '800001', 'gone', YES], 'not "failed"')):
        expect(tree, args, 3, 'recovery: usage, ' + label)
    out = expect(tree, ['release', '800001', 'failed', YES], 0, 'recovery: release as failed',
                 must=["job 800001 ended 'TIMEOUT|0:0'", 'Slurm ran job 800001 once', 'resumes from the newest intact full restart'])
    check((tree.setup / 'locks-used/job-800001-failed/attempt').is_file() and not tree.lock.exists(), 'recovery: the lock moved to job-800001-failed')
    row = json.loads((tree.setup / 'failed-jobs.jsonl').read_text().splitlines()[-1])
    check((row['job'], row['kind'], row['folder'], row['slurm_state'], row['note']) == ('800001', 'run', 'run', 'TIMEOUT|0:0', YES),
          'recovery: the failed-jobs.jsonl row', repr(row))
    expect(tree, ['release', '800001', 'failed', YES], 1, 'recovery: release as failed twice', must=['there is no lock folder'])
    out = expect(tree, ['check', 'run'], 0, 'recovery: check run after the release as failed',
                 must=['run/ (recover)', "released it as failed after the user's yes", 'updates 20,001..31499 stand',
                       'step-031000: full restart, every size and SHA-256', "moves ['step-031317'] to run.interrupted",
                       "the pre-flight deletes ['.writing-k2m9']", 'is not checked for paused_at', '21 saves between'])
    expect(tree, ['submit', 'run'], 0, 'recovery: the recovering run job', must=['RESULT: submitted run job 800002', 'from update 31000'], calls=2)
    row = json.loads(tree.submissions.read_text().splitlines()[-1])
    check((row['job'], row['resume_from_update'], row['previous_job'], row['after_failure']) == ('800002', 31000, '800001', '800001'),
          'recovery: the submission row names the failed job and the restart', repr(row))
    check('after the failed job 800001' in (tree.lock / 'attempt').read_text(), 'recovery: the lock note says so')
    tree.train(tree.run, 'run', '800002', 33210, timed=True)
    check((tree.w / 'run.interrupted/mock/step-031317').is_dir() and not list(tree.run.glob('.writing-*')), 'recovery: the stand-in pre-flight ran')
    tree.end('800002')
    expect(tree, ['release', '800002'], 0, 'recovery: release the recovering job', must=['paused_at 33210'])
    expect(tree, ['check', 'run'], 0, 'recovery: a clean resume after the replay',
           must=['updates 20,001..33210 once each, apart from the stretches trained again from the recovery points [31000]'])
    rows = [json.loads(line) for line in tree.submissions.read_text().splitlines()]
    write(tree.submissions, ''.join(json.dumps(dict(row, after_failure='')) + '\n' for row in rows))
    expect(tree, ['check', 'run'], 1, 'recovery: a replay that no recovery recorded', must=['exactly once each', '31000 is not a recorded recovery point'])
    force_rmtree(tree.root)

    # what the pre-flight would repair but a person must judge, and what it cannot repair
    for label, breaker, text in (
            ('the restart lacks its manifest', lambda t: (t.run / 'step-031000/manifest.json').unlink(), 'for a person to judge'),
            ('the restart differs from its manifest', lambda t: write(t.run / 'step-031000/state.pt', 'X'), 'size or SHA-256 differs'),
            ('a pending configuration', lambda t: write(t.run / '.run-config-ab12', '{'), "left ['.run-config-ab12']"),
            ('half a row', lambda t: write(t.run / 'events.jsonl', (t.run / 'events.jsonl').read_text() + '{"stage": "tr'), 'whole row'),
            ('rows end before the restart', lambda t: write(t.run / 'events.jsonl', ''.join(
                line + '\n' for line in (t.run / 'events.jsonl').read_text().splitlines() if '"step": 31' not in line)),
             'past the last trained update'),
            ('step-020000 touched', lambda t: ((t.run / 'step-020000').chmod(0o755), (t.run / 'step-020000/lm.pt').unlink()), 'step-020000 is missing')):
        tree = killed_run()
        expect(tree, ['release', '800001', 'failed', YES], 0, 'recovery refuses (%s): release' % label)
        breaker(tree)
        expect(tree, ['check', 'run'], 1, 'recovery refuses: ' + label, must=['REFUSE  ', text])
        expect(tree, ['submit', 'run'], 1, 'recovery refuses (submit): ' + label, calls=1)
        force_rmtree(tree.root)

    # an interrupted compaction and prune between the saves: listed, and the folder still passes
    tree = killed_run()
    expect(tree, ['release', '800001', 'failed', YES], 0, 'recovery with repairs: release')
    manifest = json.loads((tree.run / 'step-030500/manifest.json').read_text())
    save_folder(tree.run / 'step-030500', 30500)                       # restart state back, manifest weights-only
    write(tree.run / 'step-030500/manifest.json', json.dumps(manifest))
    write(tree.run / 'step-029317/lm.pt', 'the rest of an old stop save')
    write(tree.run / 'step-030000/.manifest.json.77.1.tmp', '{')
    expect(tree, ['check', 'run'], 0, 'recovery with repairs: check',
           must=['finishes the compaction of step-030500', 'deletes step-029317', 'step-031000: full restart'])
    force_rmtree(tree.root)

    # the first run job failed before the trainer logged a row: the folder holds a status.json of the failure only
    tree = Tree(scratch)
    tree.history('smoke')
    expect(tree, ['submit', 'run'], 0, 'first run job, for a failure', calls=1)
    write(tree.run / 'status.json', '{"stage": "failed", "error": "ValueError: The environment differs"}\n')
    write(tree.run / '.run.lock', '')
    tree.end('800001', 'FAILED|1:0')
    expect(tree, ['release', '800001', 'failed', YES], 0, 'first run job failed: release as failed')
    expect(tree, ['check', 'run'], 0, 'first run job failed: resume from step-020000',
           must=['step-020000: full restart', 'run_config.json is still the staged one'])
    force_rmtree(tree.root)

    # eval: a job that never compared may run again; a comparison that failed stops the runbook
    tree = Tree(scratch)
    expect(tree, ['submit', 'eval'], 0, 'eval to fail', calls=1)
    tree.end('800001', 'FAILED|1:0')
    write(tree.logs / 'anytok-u40k-eval-800001.log', 'ValueError: The environment differs from the source run\'s image\n')
    expect(tree, ['check', 'eval'], 1, 'eval after a failed eval, not released', must=['.submit.lock exists'])
    expect(tree, ['release', '800001', 'failed', YES], 0, 'eval failed: release as failed', must=['no completed comparison that failed'])
    expect(tree, ['check', 'smoke'], 1, 'smoke after a failed eval', must=['there is no smoke copy'])
    expect(tree, ['submit', 'eval'], 0, 'eval again after the release as failed',
           must=["the previous eval job 800001 ended 'FAILED|1:0', and a person released it as failed"], calls=2)
    tree.end('800002', 'FAILED|1:0')
    tree.eval_log('800002', passed=False)
    expect(tree, ['release', '800002', 'failed', YES], 1, 'eval: a comparison that failed is not released as failed',
           must=['holds an eval20000_check line with passed false'])
    force_rmtree(tree.root)

    # smoke: the copy of a failed job is finished
    tree = Tree(scratch)
    tree.history('eval')
    smoke = tree.stage_smoke()
    expect(tree, ['submit', 'smoke'], 0, 'smoke to fail', calls=1)
    tree.train(smoke, 'smoke', '800001', 20040, killed=True)
    tree.end('800001', 'OUT_OF_MEMORY|0:125')
    expect(tree, ['release', '800001', 'failed', YES], 0, 'smoke failed: release as failed', must=['stage a new one'])
    expect(tree, ['check', 'smoke'], 1, 'smoke on the failed copy', must=['that copy is finished'])
    tree.stage_smoke()
    expect(tree, ['check', 'smoke'], 0, 'smoke on a new copy after the release as failed', must=['no earlier smoke job on smoke-run-2'])
    force_rmtree(tree.root)

    # release as failed refuses a clean job, a job still pending, and a job Slurm ran twice
    tree = Tree(scratch)
    expect(tree, ['submit', 'eval'], 0, 'eval for release refusals', calls=1)
    expect(tree, ['release', '800001', 'failed', YES], 1, 'release as failed: still pending', must=["is 'PENDING|0:0', not a job that has ended"])
    tree.end('800001')
    tree.eval_log('800001')
    expect(tree, ['release', '800001', 'failed', YES], 1, 'release as failed: a clean job', must=["release it with 'release 800001'"])
    tree.set(**{'sacctD-800001': '800001\n800001\n'})
    expect(tree, ['release', '800001'], 1, 'release: Slurm ran the job twice', must=['records 2 runs of job 800001'])
    force_rmtree(tree.root)


def test_submit_edges(scratch):
    # the queue is checked again, under the lock, right before sbatch
    tree = Tree(scratch)
    tree.set(squeue_calls='0', late_from='2', late_queue='800777 anytok-u40k-run PENDING')
    expect(tree, ['submit', 'eval'], 1, 'a job appeared in the queue during the gates', must=['the queue is no longer clear'], calls=0)
    check(not tree.lock.exists(), 'the queue re-check: the lock was given back')
    force_rmtree(tree.root)

    # the submission row cannot be written: exit 4, the lock stays
    tree = Tree(scratch)
    write(tree.submissions, '')
    tree.submissions.chmod(0o444)
    expect(tree, ['submit', 'eval'], 4, 'submissions.jsonl not writable', must=['job 800001 WAS SUBMITTED'], calls=1)
    check((tree.lock / 'attempt').read_text().splitlines()[1] == 'submitted job 800001', 'exit 4: the lock note is kept')
    tree.submissions.chmod(0o644)
    force_rmtree(tree.root)

    # two submit calls at once: one takes the lock, the other refuses; one sbatch call
    tree = Tree(scratch)
    tree.set(squeue_sleep='3')
    environment = {key: value for key, value in os.environ.items() if not key.startswith(('PYTHON', 'HF_'))}
    environment.update(PATH='%s:%s' % (tree.root / 'bin', os.environ['PATH']), MOCK_ROOT=str(tree.root), MOCK_PYTHON=sys.executable, USER='tester')
    calls = [subprocess.Popen([BASH, str(tree.submit), 'submit', 'eval'], env=environment, cwd=str(tree.root), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) for _ in range(2)]
    results = sorted((call.wait(timeout=600), call.stdout.read()) for call in calls)
    check([code for code, _ in results] == [0, 1] and 'cannot take' in results[1][1] and len(tree.calls()) == 1,
          'two submit calls at once: one submission', '\n'.join(out[-1500:] for _, out in results))
    force_rmtree(tree.root)

    # release: another release call holds the mutex
    tree = Tree(scratch)
    expect(tree, ['submit', 'eval'], 0, 'eval for the mutex', calls=1)
    tree.end('800001')
    tree.eval_log('800001')
    (tree.setup / '.release.mutex').mkdir()
    expect(tree, ['release', '800001'], 1, 'release while another release call runs', must=['another release call is running'])
    check(tree.lock.is_dir() and (tree.setup / '.release.mutex').is_dir(), 'the mutex refusal moved nothing')
    force_rmtree(tree.root)

    # a failed sbatch, the lock moved aside by a person, a second failed sbatch: both outputs are kept
    tree = Tree(scratch)
    tree.set(sbatch_rc='1')
    expect(tree, ['submit', 'eval'], 2, 'sbatch fails once', calls=1)
    (tree.setup / 'locks-used').mkdir()
    tree.lock.rename(tree.setup / 'locks-used/sbatch-failed-1')
    time.sleep(1.1)
    expect(tree, ['submit', 'eval'], 2, 'sbatch fails twice', calls=2)
    errors = sorted(tree.setup.glob('submit-eval-1-*.err'))
    check(len(errors) == 2 and all('Batch job submission failed' in path.read_text() for path in errors),
          'two failed sbatch calls keep two outputs', repr(errors))
    check(errors[-1].name in (tree.lock / 'attempt').read_text(), 'the lock note names the sbatch output')
    force_rmtree(tree.root)


def main():
    scratch = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix='u40k-test-'))
    scratch.mkdir(parents=True, exist_ok=True)
    test_pins()
    test_job_file(scratch)
    test_stage(scratch)
    test_healthy_flow(scratch)
    test_refusals(scratch)
    test_recovery(scratch)
    test_submit_edges(scratch)
    print('%d checks, %d failed' % (checks, failures))
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
