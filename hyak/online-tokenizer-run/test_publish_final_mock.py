#!/usr/bin/env python3
"""End-to-end mock test of publish_final_run.sh. No cluster, no Slurm, no Hugging Face: nothing real is uploaded.

  python test_publish_final_mock.py [SCRATCH_DIR]

For every scenario it builds a fake cluster tree in a fresh temporary folder and runs the real shell script with only its
two root folders rewritten. A fake squeue is first in PATH; $PY is a wrapper around this machine's python; the setup
folder's publish_online_run_tail.py is a shim that loads the REAL scripts/publish_online_run_tail.py (and so the real
upload_online_run_checkpoints.py) and calls its main(argv, api=<fake Hub>). The fake Hub keeps its files and its list of
commits on disk, because every publisher call is a new process. It answers get_paths_info the way the Hub does: size,
SHA-256 and the pointer's blob id for files stored with LFS (.pt, .safetensors), size and git blob id for the others.

The first pass is published by the real tools against the fake Hub (the looping uploader for the saves up to the full
restart at 18,000, then the tail publisher exactly as run_publish_tail.sh ran it on 2026-11-28), so its receipts are the
tools' own. Then the resume is imitated (the two later saves and events.jsonl go to superseded/after-018000-k7x_2m9q/,
milestones.json and status.json are rewritten) and the final run's saves and records are added.

huggingface_hub is not needed: when it cannot be imported, the shim replaces the uploader's commit_operation with a plain
object carrying path_in_repo and path_or_fileobj, as the tool's own tests do. macOS cp takes "cp -al" (hard links, -R),
so no fake cp is used; the test checks that the view's files are hard links.
"""
import hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHELL = Path(os.environ.get('MOCK_SHELL', HERE / 'publish_final_run.sh'))      # MOCK_SHELL: try a changed copy of the script
SCRIPTS = HERE.parents[1] / 'scripts'
TOOL = SCRIPTS / 'publish_online_run_tail.py'
BASE = SCRIPTS / 'upload_online_run_checkpoints.py'
BASH = os.environ.get('MOCK_BASH', '/bin/bash')
USER = os.environ.get('USER', 'tester')
PREFIX = 'online-regret-20k'
TAILP = PREFIX + '/first-pass-tail'
RECORDS = ('events.jsonl', 'milestones.json', 'run-config.json', 'status.json')
FIRST = ('step-018500.json', 'step-019000.json', 'records-ended-019187.json')
WEIGHTS = ['hypernet/config.json', 'hypernet/model.safetensors', 'lm.pt', 'policy.pt']
FULL = WEIGHTS + ['optimizer.pt', 'state.pt']
ARCHIVE = 'superseded/after-018000-k7x_2m9q'
OLD = time.time() - 3 * 3600            # every run file is dated back, as if the job ended three hours ago

FAKEHUB = r'''"""A stand-in for the Hugging Face Hub that keeps its files, blobs and commits on disk."""
import fnmatch, hashlib, json, os
from pathlib import Path
from types import SimpleNamespace

LFS_SUFFIXES = ('.pt', '.safetensors')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def blob_id(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def commit_operation(path_in_repo, data):
    return SimpleNamespace(path_in_repo=path_in_repo, path_or_fileobj=data)


class Hub:
    def __init__(self, root, repo):
        self.root, self.repo = Path(root), repo
        (self.root / 'blobs').mkdir(parents=True, exist_ok=True)

    def load(self):
        path = self.root / 'state.json'
        return json.loads(path.read_text()) if path.exists() else dict(files={}, commits=[])

    def save(self, state):
        temporary = self.root / 'state.json.tmp'
        temporary.write_text(json.dumps(state, indent=1, sort_keys=True))
        os.replace(str(temporary), str(self.root / 'state.json'))

    @staticmethod
    def head(state):
        return state['commits'][-1]['oid'] if state['commits'] else 'initial'

    def check_repo(self, repo_id, repo_type):
        if repo_id != self.repo or repo_type not in (None, 'model'):
            raise ValueError('fake Hub: no such repository %r (%r)' % (repo_id, repo_type))

    def commit(self, repo_id, repo_type, kind, message, adds, parent_commit=None):
        self.check_repo(repo_id, repo_type)
        state = self.load()
        if parent_commit is not None and parent_commit != self.head(state):
            raise ValueError('fake Hub: the branch moved since %s' % parent_commit)
        changed = {}
        for path, data in sorted(adds.items()):
            if not path or path.startswith('/') or '..' in path.split('/'):
                raise ValueError('fake Hub: bad path %r' % path)
            digest = sha256(data)
            (self.root / 'blobs' / digest).write_bytes(data)
            if state['files'].get(path) != digest:
                changed[path] = [state['files'].get(path), digest]
            state['files'][path] = digest
        oid = hashlib.sha1(('%s %d %s' % (self.head(state), len(state['commits']), message)).encode()).hexdigest()
        state['commits'].append(dict(oid=oid, parent=self.head(state), kind=kind, repo=repo_id, message=message,
                                     paths=sorted(adds), changed=changed))
        self.save(state)
        return SimpleNamespace(oid=oid, commit_url='https://hub.invalid/commit/' + oid)

    def upload_folder(self, *, repo_id, folder_path, path_in_repo=None, commit_message=None, repo_type=None, allow_patterns=None):
        folder, adds = Path(folder_path), {}
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                rel = path.relative_to(folder).as_posix()
                if allow_patterns is None or any(fnmatch.fnmatch(rel, pattern) for pattern in allow_patterns):
                    adds[(path_in_repo.strip('/') + '/' if path_in_repo else '') + rel] = path.read_bytes()
        return self.commit(repo_id, repo_type, 'folder', commit_message, adds)

    def create_commit(self, repo_id, operations, *, commit_message, repo_type=None, parent_commit=None):
        adds = {}
        for op in operations:
            if not isinstance(op.path_or_fileobj, bytes):
                raise TypeError('fake Hub: expected the snapshot bytes, got %r' % type(op.path_or_fileobj))
            adds[op.path_in_repo] = op.path_or_fileobj
        return self.commit(repo_id, repo_type, 'commit', commit_message, adds, parent_commit=parent_commit)

    def get_paths_info(self, repo_id, paths, *, repo_type=None, revision=None, expand=False):
        self.check_repo(repo_id, repo_type)
        files, out = self.load()['files'], []
        for name in ([paths] if isinstance(paths, str) else paths):
            if name in files:
                data = (self.root / 'blobs' / files[name]).read_bytes()
                if name.endswith(LFS_SUFFIXES):
                    pointer = b'version https://git-lfs.github.com/spec/v1\noid sha256:%s\nsize %d\n' % (sha256(data).encode(), len(data))
                    out.append(SimpleNamespace(path=name, size=len(data), blob_id=blob_id(pointer),
                                               lfs=dict(size=len(data), sha256=sha256(data), pointer_size=len(pointer))))
                else:
                    out.append(SimpleNamespace(path=name, size=len(data), blob_id=blob_id(data), lfs=None))
        return out

    def repo_info(self, repo_id, *, repo_type=None, revision=None, **ignored):
        self.check_repo(repo_id, repo_type)
        return SimpleNamespace(sha=self.head(self.load()))

    def hf_hub_download(self, repo_id, filename, *, repo_type=None, revision=None, **ignored):
        self.check_repo(repo_id, repo_type)
        state = self.load()
        if revision not in (None, self.head(state)):
            raise ValueError('fake Hub: only the head revision is kept')
        target = self.root / 'downloads' / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((self.root / 'blobs' / state['files'][filename]).read_bytes())
        return str(target)
'''

PRELUDE = r'''import importlib.util, os, sys
from pathlib import Path
SITE = os.path.join(os.environ['MOCK_ROOT'], 'site')
sys.path.insert(0, SITE)
sys.path.insert(0, %(scripts)r)                 # the real upload_online_run_checkpoints.py
import fakehub
import upload_online_run_checkpoints as base
assert Path(base.__file__).resolve() == Path(%(base)r).resolve(), base.__file__
try:
    import huggingface_hub                       # noqa: F401
except ImportError:                              # not installed on this Mac: the tool's own tests make the same swap
    base.commit_operation = fakehub.commit_operation
HUB = fakehub.Hub(os.path.join(os.environ['MOCK_ROOT'], 'hub'), os.environ['MOCK_REPO'])
'''
SHIM = PRELUDE + r'''spec = importlib.util.spec_from_file_location('publish_online_run_tail', %(tool)r)
tail = importlib.util.module_from_spec(spec)
sys.modules['publish_online_run_tail'] = tail
spec.loader.exec_module(tail)
assert tail.base is base
sys.exit(tail.main(sys.argv[1:], api=HUB))
'''
LOOP = PRELUDE + r'''sys.exit(base.Uploader(HUB, base.parse_args(sys.argv[1:])).loop())
'''
SQUEUE = '''#!/bin/bash
printf '%s\\n' "$*" >> "$MOCK_ROOT/state/squeue-calls"
rc=$(cat "$MOCK_ROOT/state/squeue_rc" 2>/dev/null || echo 0)
if [ "$rc" != "0" ]; then echo "squeue: error: slurm_load_jobs error: Socket timed out" >&2; exit "$rc"; fi
cat "$MOCK_ROOT/state/queue" 2>/dev/null; exit 0
'''
PYTHON_WRAPPER = '''#!/bin/bash
exec "$MOCK_PYTHON" -B -E -s "$@"
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data, executable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    if executable:
        path.chmod(0o755)
    return path


def backdate(folder, when=OLD):
    for path in [folder] + list(folder.rglob('*')):
        if not path.is_symlink():
            os.utime(str(path), (when, when))


def tree_state(folder):
    """Every path under folder: 'dir', or (SHA-256, mtime) of a file."""
    if not folder.exists():
        return None
    return {path.relative_to(folder).as_posix(): ('link' if path.is_symlink() else 'dir' if path.is_dir()
                                                  else (sha(path.read_bytes()), path.stat().st_mtime_ns))
            for path in sorted(folder.rglob('*'))}


def files_of(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(folder.rglob('*')) if path.is_file()} if folder.exists() else None


class Tree:
    """A fake cluster after the resumed run reported "complete" at update 20,000, with the first pass published as on 2026-11-28."""

    def __init__(self, scratch, stage_records=True, private_in_milestones=False):
        self.root = Path(tempfile.mkdtemp(prefix='publish-final-mock-', dir=scratch))
        r = self.root
        self.projects, self.w, self.state = r / 'projects', r / 'scrubbed/anytok-online-20k', r / 'state'
        self.setup, self.run = self.projects / 'anytok-online-setup', self.w / 'regret-run'
        self.receipts, self.tail_receipts = self.w / 'upload-receipts/regret-run', self.w / 'upload-receipts/regret-run-first-pass-tail'
        self.kept, self.staged, self.view = self.setup / 'first-pass-receipts', self.setup / 'first-pass-records', self.w / 'first-pass-tail-view'
        self.archive, self.hub_root, self.log = self.run / ARCHIVE, r / 'hub', self.setup / 'publish-tail-regret-run.log'
        self.state.mkdir(parents=True)
        write(r / 'bin/squeue', SQUEUE, executable=True)
        self.py = write(self.projects / 'anytok-data/env/train/bin/python', PYTHON_WRAPPER, executable=True)
        write(r / 'site/fakehub.py', FAKEHUB)
        paths = dict(scripts=str(SCRIPTS), base=str(BASE), tool=str(TOOL))
        write(r / 'site/loop_once.py', LOOP % paths)
        write(self.setup / 'publish_online_run_tail.py', SHIM % paths)
        text = SHELL.read_text()
        for old, new in (('P=/gpfs/projects/stf/$USER\n', 'P=%s\n' % self.projects), ('W=/gpfs/scrubbed/$USER/anytok-online-20k\n', 'W=%s\n' % self.w)):
            assert text.count(old) == 1, (old, text.count(old))
            text = text.replace(old, new)
        self.script = write(self.setup / 'publish_final_run.sh', text)
        self.repo = [line.split('=', 1)[1] for line in text.splitlines() if line.startswith('REPO=')][0]
        self.set(queue='')
        # the Hub before the run's uploads: a model card
        self.call_tool('python', '-c', 'import sys; sys.path.insert(0, "%s/site"); import fakehub; '
                       'fakehub.Hub("%s", "%s").create_commit("%s", [fakehub.commit_operation("README.md", b"# RLtokenizers\\n")], '
                       'commit_message="Initial commit", repo_type="model")' % (r, self.hub_root, self.repo, self.repo))
        # ---- the first pass, as the time limit left it at update 19,187
        rows = [dict(stage='Loading Uniform student and optimizer', step=0, total=20000)]
        rows += [dict(stage='train', step=step, total=20000, gap=round(0.05 + (step % 97) / 1e4, 4)) for step in range(1, 19188)]
        write(self.run / 'events.jsonl', ''.join(json.dumps(row) + '\n' for row in rows))
        self.first_status = (json.dumps(rows[-1], indent=2, sort_keys=True) + '\n').encode()
        self.first_milestones = b'[{"kind": "best", "step": 5335}]\n'
        write(self.run / 'status.json', self.first_status)
        write(self.run / 'milestones.json', self.first_milestones)
        write(self.run / 'run-config.json', '{"reward": "regret", "seed": 42, "total": 20000}\n')
        self.save(17500, full=False, tag='first pass')
        self.save(18000, full=True, tag='first pass')
        self.save(18500, full=False, tag='first pass')
        self.save(19000, full=False, tag='first pass')
        write(self.run / '.writing-q8w3e5r1/hypernet/config.json', '{"partial": tru')
        backdate(self.run)
        # the looping uploader published up to the full restart at 18,000; run_publish_tail.sh published the rest
        rc, out = self.call_tool(str(self.py), str(r / 'site/loop_once.py'), '--run', str(self.run), '--repo', self.repo, '--prefix', PREFIX,
                                 '--receipts', str(self.receipts), '--log', str(self.setup / 'upload-regret-run.log'), '--once')
        assert rc == 0, out
        rc, out = self.call_tool(str(self.py), str(self.setup / 'publish_online_run_tail.py'), '--run', str(self.run), '--repo', self.repo,
                                 '--prefix', PREFIX, '--receipts', str(self.receipts), '--log', str(self.log), '--steps', '18500', '19000', '--records')
        assert rc == 0 and out.splitlines()[-1] == 'RESULT: 3 parts published, 0 refused', out
        self.first_receipts = {name: (self.receipts / name).read_bytes() for name in FIRST}
        self.first_log = self.log.read_bytes()        # the log of that first publish; the script under test must leave it alone
        self.first_files = {}           # what the first pass published for the tail: repository path below PREFIX -> bytes
        for step in ('step-018500', 'step-019000'):
            for name, data in files_of(self.run / step).items():
                self.first_files['%s/%s' % (step, name)] = data
        for name in RECORDS:
            self.first_files[name] = (self.run / name).read_bytes()
        self.hub_first = self.hub_files()
        assert all(self.hub_first[PREFIX + '/' + name] == data for name, data in self.first_files.items())
        # ---- the resume from 18,000: the launcher's replay step, then the run to 20,000
        self.archive.mkdir(parents=True)
        for name in ('step-018500', 'step-019000', 'events.jsonl'):
            (self.run / name).rename(self.archive / name)
        kept = [row for row in rows if row['step'] <= 18000]
        again = [dict(stage='Loading Uniform student and optimizer', step=18000, total=20000)]
        again += [dict(stage='train', step=step, total=20000, gap=round(0.04 + (step % 89) / 1e4, 4)) for step in range(18001, 20001)]
        last = dict(stage='complete', step=20000, total=20000, best_step=5335)
        write(self.run / 'events.jsonl', ''.join(json.dumps(row) + '\n' for row in kept + again + [last]))
        self.final_status = (json.dumps(last, indent=2, sort_keys=True) + '\n').encode()
        write(self.run / 'status.json', self.final_status)
        milestones = '[{"kind": "best", "step": 5335}, {"kind": "complete", "step": 20000%s}]\n' % (', "by": "%s"' % USER if private_in_milestones else '')
        write(self.run / 'milestones.json', milestones)
        for step in (18500, 19000, 19500, 20000):
            self.save(step, full=True, tag='final run')
        backdate(self.run)
        self.final_files = {}
        for step in ('step-018500', 'step-019000', 'step-019500', 'step-020000'):
            for name, data in files_of(self.run / step).items():
                self.final_files['%s/%s' % (step, name)] = data
        for name in RECORDS:
            self.final_files[name] = (self.run / name).read_bytes()
        if stage_records:               # the copies of the first pass's status.json and milestones.json kept from 2026-11-28
            self.stage(self.first_status, self.first_milestones)

    def stage(self, status, milestones):
        write(self.staged / 'status.json', status)
        write(self.staged / 'milestones.json', milestones)
        backdate(self.staged)

    def save(self, step, full, tag):
        folder = self.run / ('step-%06d' % step)
        files = {name: write(folder / name, ('%s at %d, %s' % (name, step, tag)).encode()).read_bytes() for name in (FULL if full else WEIGHTS)}
        write(folder / 'manifest.json', json.dumps(dict(step=step, kind='full_restart_checkpoint' if full else 'weights_only_checkpoint',
                                                        files={name: dict(bytes=len(data), sha256=sha(data)) for name, data in files.items()})))

    def set(self, **files):
        for name, text in files.items():
            write(self.state / name, text)

    def env(self):
        return dict(PATH='%s:/usr/bin:/bin:/usr/sbin:/sbin' % (self.root / 'bin'), USER=USER, LOGNAME=USER, HOME=str(self.root),
                    MOCK_ROOT=str(self.root), MOCK_PYTHON=sys.executable, MOCK_REPO=self.repo, LANG='C')

    def call_tool(self, *argv):
        if argv[0] == 'python':
            argv = (sys.executable, '-B', '-E', '-s') + argv[1:]
        done = subprocess.run(list(argv), env=self.env(), capture_output=True, text=True, cwd=str(self.root), timeout=300)
        return done.returncode, done.stdout + done.stderr

    def call(self, *args):
        done = subprocess.run([BASH, str(self.script), *args], env=self.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              cwd=str(self.root), timeout=300)
        return done.returncode, done.stdout

    # ---- what the fake Hub holds
    def hub_state(self):
        return json.loads((self.hub_root / 'state.json').read_text())

    def hub_files(self):
        return {path: (self.hub_root / 'blobs' / digest).read_bytes() for path, digest in self.hub_state()['files'].items()}

    def commits(self):
        return self.hub_state()['commits']

    def world(self):
        """Everything an upload or a refusal could change: the Hub, the receipts, the kept receipts, the publisher's log."""
        return dict(hub=(self.hub_root / 'state.json').read_bytes(), receipts=tree_state(self.w / 'upload-receipts'), kept=tree_state(self.kept),
                    log=self.log.read_bytes() if self.log.exists() else None,
                    logs={p.name: p.read_bytes() for p in sorted(self.setup.glob('publish-final-*.log'))},
                    outs=sorted(p.name for p in self.setup.glob('publish-final-*.out')))

    def squeue_calls(self):
        path = self.state / 'squeue-calls'
        return path.read_text().splitlines() if path.exists() else []

    def run_snapshot(self):
        """Names, kinds and contents of everything in the run folder (hard-link counts may change)."""
        return {path.relative_to(self.run).as_posix(): ('link' if path.is_symlink() else 'dir' if path.is_dir() else sha(path.read_bytes()))
                for path in sorted(self.run.rglob('*'))}


results = []


def check(name, condition, detail=''):
    results.append((name, bool(condition)))
    print('%s  %s%s' % ('PASS' if condition else 'FAIL', name, '' if condition else '\n      ' + str(detail)[-1500:]))


def main():
    started = time.time()
    scratch = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir())
    scratch.mkdir(parents=True, exist_ok=True)
    version = subprocess.run([BASH, '-c', 'echo $BASH_VERSION'], capture_output=True, text=True).stdout.strip()
    print('bash %s | python %s | scratch %s | script %s' % (version, sys.version.split()[0], scratch, SHELL))

    def changed_paths(commits):
        """Every path the commits carried (a path whose bytes did not change, such as run-config.json, is still carried)."""
        assert all(set(commit['changed']) <= set(commit['paths']) for commit in commits)
        return sorted(path for commit in commits for path in commit['paths'])

    # 1. the whole order: preserve, view, tail --dry-run, tail, final --dry-run, final
    t = Tree(scratch)
    run_before, run_files_before = t.run_snapshot(), tree_state(t.run)
    receipts_before = files_of(t.receipts)
    hub_before = t.hub_files()
    check('setup: the first pass was published by the real tools, receipts as on 2026-11-28',
          sorted(json.loads(t.first_receipts[name]).get('kind') or json.loads(t.first_receipts[name]).get('stage') for name in FIRST)
          == ['train', 'weights_only_checkpoint', 'weights_only_checkpoint']
          and json.loads(t.first_receipts['records-ended-019187.json'])['step'] == 19187, t.first_receipts)

    rc, out = t.call('preserve')
    check('1 preserve: exit 0, DONE', rc == 0 and "DONE: the first pass's three receipts are in %s" % t.kept in out, out)
    check('1 preserve: the kept receipts are byte copies of the three first-pass receipts', files_of(t.kept) == t.first_receipts, files_of(t.kept))
    check('1 preserve: nothing touched the Hub and squeue was not asked', t.hub_files() == hub_before and not t.squeue_calls(), t.squeue_calls())

    rc, out = t.call('view')
    check('1 view: exit 0, the check passed, DONE', rc == 0 and "the view equals the first pass's receipts: 2 saves" in out
          and 'DONE: %s is ready' % t.view in out, out)
    check('1 view: squeue was asked for this user only', t.squeue_calls() == ['-u %s -h -o %%i %%j %%T' % USER], t.squeue_calls())
    names = sorted(p.name for p in t.view.iterdir())
    check('1 view: it holds the two saves and four records', names == ['events.jsonl', 'milestones.json', 'run-config.json', 'status.json',
                                                                         'step-018500', 'step-019000'], names)
    linked = all(os.path.samefile(str(t.view / rel), str(t.archive / rel)) for rel in
                 ['events.jsonl'] + ['%s/%s' % (step, name) for step in ('step-018500', 'step-019000') for name in WEIGHTS + ['manifest.json']])
    check('1 view: the saves and events.jsonl are hard links to the archived files (cp -al works with this cp)', linked)
    view_files = {rel: data for rel, data in files_of(t.view).items()}
    check('1 view: its files are exactly what the first pass published', view_files == t.first_files, sorted(set(view_files) ^ set(t.first_files)))

    world = t.world()
    rc, out = t.call('tail', '--dry-run')
    check('1 tail --dry-run: exit 0, 3 parts would be published', rc == 0 and 'dry run: 3 parts would be published' in out
          and 'RESULT: 0 parts published, 0 refused' in out and 'exit=0 at ' in out, out)
    check('1 tail --dry-run: lists the first-pass-tail paths', 'would publish %s/step-018500/lm.pt (%d bytes)' % (TAILP, len(t.first_files['step-018500/lm.pt'])) in out
          and 'would publish %s/milestones.json (%d bytes)' % (TAILP, len(t.first_milestones)) in out, out)
    after = t.world()
    check('1 tail --dry-run: the Hub is unchanged and no receipt was written', after['hub'] == world['hub'] and after['receipts'] == {
        k: v for k, v in world['receipts'].items()} | {'regret-run-first-pass-tail': 'dir'} and after['kept'] == world['kept'],
          (sorted(set(after['receipts']) ^ set(world['receipts']))))

    commits_before = len(t.commits())
    rc, out = t.call('tail')
    check('1 tail: exit 0, 3 parts published', rc == 0 and 'RESULT: 3 parts published, 0 refused' in out and 'exit=0 at ' in out, out)
    hub = t.hub_files()
    tail_ok = all(hub.get('%s/%s' % (TAILP, name)) == data for name, data in t.first_files.items())
    check('1 tail: every first-pass-tail path holds the first pass\'s bytes (two saves, four records)', tail_ok and len(t.first_files) == 14,
          [name for name, data in t.first_files.items() if hub.get('%s/%s' % (TAILP, name)) != data])
    new = t.commits()[commits_before:]
    check('1 tail: its commits changed first-pass-tail paths only, 14 of them', changed_paths(new) == sorted('%s/%s' % (TAILP, n) for n in t.first_files)
          and len(new) == 3, [c['paths'] for c in new])
    check('1 tail: online-regret-20k/ outside first-pass-tail/ still is the first pass', {p: d for p, d in hub.items() if not p.startswith(TAILP + '/')} == t.hub_first)
    tail_receipts = {name: json.loads(data) for name, data in files_of(t.tail_receipts).items()}
    check('1 tail: three receipts for first-pass-tail, outside the run folder', sorted(tail_receipts) == sorted(FIRST)
          and all(r['path_in_repo'].startswith(TAILP) and r['verified_at_utc'] for r in tail_receipts.values()), tail_receipts)
    check('1 tail: the run\'s receipts are unchanged', files_of(t.receipts) == receipts_before)

    world = t.world()
    rc, out = t.call('final', '--dry-run')
    check('1 final --dry-run: exit 0, 4 folders and then the records would be published', rc == 0
          and out.index('dry run: 4 parts would be published') < out.index('dry run: 1 parts would be published')
          and out.count('RESULT: 0 parts published, 0 refused') == 2, out)
    check('1 final --dry-run: lists optimizer.pt of step-018500 and the four records', 'would publish %s/step-018500/optimizer.pt' % PREFIX in out
          and 'would publish %s/step-020000/state.pt' % PREFIX in out and 'would publish %s/status.json (%d bytes)' % (PREFIX, len(t.final_status)) in out, out)
    after = t.world()
    check('1 final --dry-run: the Hub and every receipt are unchanged', after['hub'] == world['hub'] and after['receipts'] == world['receipts']
          and after['kept'] == world['kept'], sorted(set(after['receipts'] or {}) ^ set(world['receipts'] or {})))

    hub_mid, commits_before = t.hub_files(), len(t.commits())
    rc, out = t.call('final')
    check('1 final: exit 0, the 4 folders published and then the records', rc == 0 and out.count('exit=0 at ') == 2
          and out.index('RESULT: 4 parts published, 0 refused') < out.index('records: published: commit ') < out.index('RESULT: 1 parts published, 0 refused'), out)
    hub = t.hub_files()
    wrong = [name for name, data in t.final_files.items() if hub.get('%s/%s' % (PREFIX, name)) != data]
    check('1 final: step-018500..020000 and the four records at online-regret-20k/ are the final run\'s bytes', not wrong, wrong)
    check('1 final: step-018500 and step-019000 now hold optimizer.pt and state.pt',
          all('%s/%s/%s' % (PREFIX, s, n) in hub for s in ('step-018500', 'step-019000') for n in ('optimizer.pt', 'state.pt')))
    check('1 final: first-pass-tail/ still holds the first pass\'s bytes', all(hub.get('%s/%s' % (TAILP, n)) == d for n, d in t.first_files.items()))
    gone = sorted(set(hub_before) - set(hub))
    check('1 final: no path that existed before is gone', not gone, gone)
    added = sorted(set(hub) - set(hub_before))
    want_added = sorted(['%s/%s' % (TAILP, n) for n in t.first_files] + ['%s/%s' % (PREFIX, n) for n in t.final_files if '%s/%s' % (PREFIX, n) not in hub_before])
    check('1 final: the only new paths are first-pass-tail/ and the final run\'s new files', added == want_added, sorted(set(added) ^ set(want_added)))
    untouched = {p: d for p, d in hub_before.items() if not any(p == '%s/%s' % (PREFIX, n) for n in t.final_files)}
    check('1 final: every other path (README, step-017500, step-018000) is unchanged', all(hub[p] == d for p, d in untouched.items()))
    new = t.commits()[commits_before:]
    check('1 final: its commits changed only the final run\'s paths', changed_paths(new) == sorted('%s/%s' % (PREFIX, n) for n in t.final_files)
          and len(new) == 5 and all(c['repo'] == t.repo for c in t.commits()), [c['paths'] for c in new])
    check('1 final: no .writing or superseded path reached the Hub', not any('writing' in p or 'superseded' in p for p in hub))
    check('1: the run folder is byte-for-byte unchanged', t.run_snapshot() == run_before)
    check('1: file dates in the run folder are unchanged too', tree_state(t.run) == run_files_before,
          [k for k in run_files_before if tree_state(t.run).get(k) != run_files_before[k]][:5])
    check('1: the kept receipts still equal the first pass\'s originals', files_of(t.kept) == t.first_receipts)
    final_receipts = {name: json.loads((t.receipts / name).read_text()) for name in ('step-018500.json', 'step-019000.json')}
    check('1: the run\'s receipts for step-018500 and step-019000 are now the final run\'s', all(
        r['kind'] == 'full_restart_checkpoint' and r['path_in_repo'] == '%s/%s' % (PREFIX, n[:-5])
        and r['files'] == {'%s/%s/%s' % (PREFIX, n[:-5], f): dict(bytes=len(d), sha256=sha(d))
                           for f, d in files_of(t.run / n[:-5]).items() if f != 'manifest.json'} for n, r in final_receipts.items()), final_receipts)
    check('1: the run\'s records-ended-019187 receipt is untouched and records-ended-020000 was added',
          (t.receipts / 'records-ended-019187.json').read_bytes() == t.first_receipts['records-ended-019187.json']
          and json.loads((t.receipts / 'records-ended-020000.json').read_text())['stage'] == 'complete')
    stamp = re.compile(r'-\d{8}T\d{6}Z\.out$')
    outs = sorted(p.name for p in t.setup.glob('publish-final-*.out'))
    check('1: one output file per publisher call in the setup folder, each with its time in the name', all(stamp.search(name) for name in outs)
          and sorted(stamp.sub('', name) for name in outs) == [
              'publish-final-final-run-records', 'publish-final-final-run-records-dry-run', 'publish-final-final-run-steps',
              'publish-final-final-run-steps-dry-run', 'publish-final-first-pass-tail', 'publish-final-first-pass-tail-dry-run'], outs)
    check('1: each move wrote its own log, and the log of the 2026-11-28 publish was not touched',
          sorted(p.name for p in t.setup.glob('publish-final-*.log')) == ['publish-final-final-run-records.log', 'publish-final-final-run-steps.log',
                                                                         'publish-final-first-pass-tail.log']
          and t.log.read_bytes() == t.first_log, sorted(p.name for p in t.setup.glob('publish-final-*')))

    # 1b. afterwards: the small extra files in one commit, then the root README, guarded by the SHA-256 it has now
    extra = t.root / 'staged-extras'
    added = {PREFIX + '/README.md': b'# the finished run\n', TAILP + '/README.md': b"# the first pass's tail\n",
             PREFIX + '/records/jobs/regret-train-545539.log': b'a job log\n'}
    for target, data in added.items():
        write(extra / target[len(PREFIX) + 1:], data)
    hub_before = t.hub_files()
    rc, out = t.call('extra', str(extra), '--dry-run')
    check('1b extra --dry-run: exit 0, one part would be published, the Hub unchanged', rc == 0 and 'dry run: 1 parts would be published' in out
          and t.hub_files() == hub_before, out)
    rc, out = t.call('extra', str(extra))
    hub = t.hub_files()
    check('1b extra: exit 0, the three files are under online-regret-20k/ and nothing else changed', rc == 0 and 'extra: published: commit ' in out
          and all(hub.get(p) == d for p, d in added.items())
          and {p: d for p, d in hub.items() if p not in added} == {p: d for p, d in hub_before.items() if p not in added}, out)
    old_root, new_root = hub['README.md'], t.root / 'root-README.new.md'
    write(new_root, '# RLtokenizers\n\nThe run is complete.\n')
    rc, out = t.call('readme', str(new_root), sha(b'another README'))
    check('1b readme with another expected SHA-256: the tool leaves the README alone (exit 3)', rc == 3 and 'so it was left alone' in out
          and t.hub_files() == hub, out)
    rc, out = t.call('readme', str(new_root), sha(old_root), '--dry-run')
    check('1b readme --dry-run: exit 0, the Hub unchanged', rc == 0 and t.hub_files() == hub, out)
    rc, out = t.call('readme', str(new_root), sha(old_root))
    after = t.hub_files()
    check('1b readme: exit 0, the root README is replaced and nothing else changed', rc == 0 and after['README.md'] == new_root.read_bytes()
          and {p: d for p, d in after.items() if p != 'README.md'} == {p: d for p, d in hub.items() if p != 'README.md'}, out)

    # 2. every real step a second time changes nothing on the Hub
    world = t.world()
    rc, out = t.call('preserve')
    check('2 preserve again: exit 0, kept already', rc == 0 and 'were kept already' in out, out)
    rc, out = t.call('view')
    check('2 view again: refused, exit 1, the view stays', rc == 1 and 'exists already' in out and files_of(t.view) == t.first_files, out)
    rc, out = t.call('tail')
    check('2 tail again: exit 0, 3 parts already published', rc == 0 and out.count('already published') == 3
          and 'RESULT: 3 parts published, 0 refused' in out, out)
    rc, out = t.call('final')
    check('2 final again: exit 0, 5 parts already published', rc == 0 and out.count('already published') == 5
          and 'RESULT: 4 parts published, 0 refused' in out and 'RESULT: 1 parts published, 0 refused' in out, out)
    after = t.world()
    check('2: the Hub and every receipt are unchanged', after['hub'] == world['hub'] and after['receipts'] == world['receipts'] and after['kept'] == world['kept'])
    check('2: the run folder is still unchanged', t.run_snapshot() == run_before)

    # 3. wrong order and wrong state
    def refused(name, tree, args, text, keep_view=True):
        world = tree.world()
        view = files_of(tree.view)
        rc, out = tree.call(*args)
        after = tree.world()
        check('3 %s: exit 1, says why' % name, rc == 1 and 'REFUSED: ' in out and text in out, out)
        check('3 %s: nothing uploaded, no receipt or log written%s' % (name, ', the view left as it was' if keep_view else ''),
              after == world and (not keep_view or files_of(tree.view) == view), [key for key in world if after[key] != world[key]])
        return out

    t = Tree(scratch)
    hub_start = t.hub_files()
    refused('view before preserve', t, ('view',), "run 'preserve' first")
    check('3 view before preserve: no view was made', not t.view.exists())
    rc, out = t.call('preserve')
    assert rc == 0, out
    refused('tail before view', t, ('tail',), "run 'view' first")
    refused('tail --dry-run before view', t, ('tail', '--dry-run'), "run 'view' first")
    refused('final before view and tail', t, ('final',), 'publish the first pass\'s tail first')
    for args in (('view',),):
        for status in ({'stage': 'stopped', 'step': 19500}, {'stage': 'complete', 'step': 19999}, {'stage': 'train', 'step': 20000}):
            write(t.run / 'status.json', json.dumps(status))
            refused('%s while status.json says %s %s' % (args[0], status['stage'], status['step']), t, args, "not 'complete 20000'")
        (t.run / 'status.json').unlink()
        refused('view without status.json', t, ('view',), "not 'complete 20000'")
        write(t.run / 'status.json', t.final_status)
        backdate(t.run)
    t.set(queue='777001 anytok-online-eval PENDING\n')
    refused('view while a job is queued', t, ('view',), 'a job of mine is still queued or running: 777001 anytok-online-eval PENDING')
    t.set(queue='', squeue_rc='1')
    refused('view while squeue fails', t, ('view',), 'squeue failed: squeue: error')
    t.set(squeue_rc='0')
    check('3: no view was made by the refused calls', not t.view.exists())
    rc, out = t.call('view')
    check('3 view once the run is finished: exit 0', rc == 0, out)
    refused('final before tail', t, ('final',), 'no receipt step-018500.json in %s' % t.tail_receipts)
    refused('extra before the final run is published', t, ('extra', str(t.root)), 'is not published and verified yet')
    refused('readme before the final run is published', t, ('readme', str(t.root / 'x.md'), '0' * 64), 'is not published and verified yet')
    refused('final --dry-run before tail', t, ('final', '--dry-run'), 'no receipt step-018500.json')
    for mode in (('tail',), ('tail', '--dry-run')):
        write(t.run / 'status.json', json.dumps({'stage': 'stopped', 'step': 19500}))
        refused('%s while status.json says stopped 19500' % ' '.join(mode), t, mode, "not 'complete 20000'")
        write(t.run / 'status.json', t.final_status)
        backdate(t.run)
        t.set(queue='777002 anytok-online-regret RUNNING\n')
        refused('%s while a job is running' % ' '.join(mode), t, mode, 'a job of mine is still queued or running')
        t.set(queue='', squeue_rc='1')
        refused('%s while squeue fails' % ' '.join(mode), t, mode, 'squeue failed')
        t.set(squeue_rc='0')
    rc, out = t.call('tail')
    check('3 tail once the run is finished: exit 0', rc == 0, out)
    for mode in (('final',), ('final', '--dry-run')):
        write(t.run / 'status.json', json.dumps({'stage': 'stopped', 'step': 19500}))
        refused('%s while status.json says stopped 19500' % ' '.join(mode), t, mode, "not 'complete 20000'")
        write(t.run / 'status.json', t.final_status)
        backdate(t.run)
        t.set(queue='777002 anytok-online-regret RUNNING\n')
        refused('%s while a job is running' % ' '.join(mode), t, mode, 'a job of mine is still queued or running')
        t.set(queue='', squeue_rc='1')
        refused('%s while squeue fails' % ' '.join(mode), t, mode, 'squeue failed')
        t.set(squeue_rc='0')
    for name in FIRST:
        (t.tail_receipts / name).rename(t.root / name)
        refused('final when the first-pass-tail receipt %s is missing' % name, t, ('final',), 'no receipt %s in' % name)
        (t.root / name).rename(t.tail_receipts / name)
    receipt = (t.tail_receipts / 'step-019000.json').read_text()
    write(t.tail_receipts / 'step-019000.json', receipt.replace('"path_in_repo": "%s/' % TAILP, '"path_in_repo": "%s/' % PREFIX))
    refused('final when a first-pass-tail receipt names another path', t, ('final',), 'is not a verified receipt for %s' % TAILP)
    write(t.tail_receipts / 'step-019000.json', receipt)
    for name in ('milestones.json', 'run-config.json'):
        (t.run / name).rename(t.root / name)
        refused('final when the run folder lacks %s' % name, t, ('final',), 'the run folder lacks the record file %s' % name)
        (t.root / name).rename(t.run / name)
    kept_receipt = (t.kept / 'records-ended-019187.json').read_bytes()
    write(t.kept / 'records-ended-019187.json', kept_receipt.replace(b'"stage": "train"', b'"stage":  "train"'))
    for mode in (('tail',), ('final',)):
        refused('%s when a kept receipt was edited' % mode[0], t, mode, "differ from the uploader's own receipts")
    write(t.kept / 'records-ended-019187.json', kept_receipt)
    write(t.run / 'status.json', t.final_status.replace(b'"step": 20000', b'"step": "20000"') if isinstance(t.final_status, bytes)
          else t.final_status.replace('"step": 20000', '"step": "20000"'))
    refused('final when status.json gives the update as text', t, ('final',), "not 'complete 20000'")
    write(t.run / 'status.json', t.final_status)
    backdate(t.run)
    check('3: after all the refusals the Hub holds the first pass plus first-pass-tail only',
          {p: d for p, d in t.hub_files().items() if not p.startswith(TAILP + '/')} == hub_start)
    rc, out = t.call('final')
    check('3 final once everything is in place: exit 0', rc == 0 and 'RESULT: 4 parts published, 0 refused' in out
          and 'RESULT: 1 parts published, 0 refused' in out, out)
    refused('extra on a missing folder', t, ('extra', str(t.root / 'nothing-here')), 'is not a folder')
    (t.root / 'extras-link').symlink_to(t.root / 'site')
    refused('extra on a link to a folder', t, ('extra', str(t.root / 'extras-link')), 'is not a folder')
    refused('readme on a missing file', t, ('readme', str(t.root / 'no-readme.md'), '0' * 64), 'is not a file')
    final_step = (t.receipts / 'step-019000.json').read_bytes()
    write(t.receipts / 'step-019000.json', (t.kept / 'step-019000.json').read_bytes())
    for mode in (('extra', str(t.root / 'site')), ('readme', str(t.root / 'no-readme.md'), '0' * 64)):
        refused('%s while a step receipt still is the first pass\'s' % mode[0], t, mode, 'is not published and verified yet')
    write(t.receipts / 'step-019000.json', final_step)
    t.kept.rename(t.root / 'kept-aside')
    out = refused('preserve after final, kept folder missing', t, ('preserve',), 'are no longer the first pass\'s, so there is nothing to keep')
    check('3 preserve after final: no kept folder was made', not t.kept.exists())
    (t.root / 'kept-aside').rename(t.kept)

    # 3. the view's own checks
    def view_refuses(name, change, text, made=True, tail_after=False):
        tree = Tree(scratch)
        rc, out = tree.call('preserve')
        assert rc == 0, out
        change(tree)
        refused('view %s' % name, tree, ('view',), text, keep_view=not made or tree.view.exists())
        check('3 view %s: %s' % (name, 'the half-built view is left for a look' if made else 'no view was made'), tree.view.exists() == made)
        if tail_after:
            world = tree.world()
            rc, out = tree.call('tail')
            hub = tree.hub_files()
            wrong = sorted(n for n, d in tree.first_files.items() if '%s/%s' % (TAILP, n) in hub and hub['%s/%s' % (TAILP, n)] != d)
            check('3 tail after a view that refused (%s): exit 1, nothing uploaded' % name, rc == 1 and tree.world()['hub'] == world['hub'], out)
            check('3 tail after a view that refused (%s): nothing but the first pass\'s bytes at first-pass-tail/' % name, not wrong, wrong)
        return tree

    view_refuses('when the view folder exists already', lambda x: x.view.mkdir(), 'exists already')
    view_refuses('without the staged records', lambda x: shutil.rmtree(x.staged),
                 "copy the first pass's status.json and milestones.json into", made=False)

    def one_byte(data):
        at = data.index(b'\n')                  # the first line break becomes a space: still the same JSON
        return data[:at] + b' ' + data[at + 1:]
    view_refuses('with a staged status.json one byte off', lambda x: x.stage(one_byte(x.first_status), x.first_milestones),
                 "the view does not equal what the first pass published", tail_after=True)
    view_refuses('with a staged milestones.json one byte off', lambda x: x.stage(x.first_status, x.first_milestones.replace(b'5335', b'5336')),
                 "the view does not equal what the first pass published", tail_after=True)

    def damage(x):
        path = x.archive / 'step-019000/policy.pt'
        data = path.read_bytes()
        path.write_bytes(data[:-1] + b'X')     # same size, other bytes
    view_refuses('when a file of an archived save was changed', damage, 'the view does not equal what the first pass published', tail_after=True)
    view_refuses('with two superseded/after-018000-* folders', lambda x: (x.run / 'superseded/after-018000-zz9_0000').mkdir(),
                 'expected exactly one folder superseded/after-018000-*', made=False)

    # 4. the account name inside a final-run record file
    t = Tree(scratch, private_in_milestones=True)
    for args in (('preserve',), ('view',), ('tail',)):
        rc, out = t.call(*args)
        assert rc == 0, (args, out)
    hub_before = t.hub_files()
    rc, out = t.call('final')
    check('4 private string: exit 3 (a part refused)', rc == 3 and 'exit=3 at ' in out, out)
    check('4 private string: the records are refused and the file is named', 'records: refused: milestones.json contains a private string' in out, out)
    check('4 private string: it still says what it did with each step folder',
          all('step-%06d: published: full restart, 7 files, commit ' % s in out for s in (18500, 19000, 19500, 20000))
          and 'RESULT: 4 parts published, 0 refused' in out and 'RESULT: 0 parts published, 1 refused' in out, out)
    hub = t.hub_files()
    leaks = [p for p, d in hub.items() if USER.encode() in d or USER in p] + [c['message'] for c in t.commits() if USER in c['message']]
    check('4 private string: nothing with the account name reached the Hub', not leaks, leaks)
    check('4 private string: the records at online-regret-20k/ are still the first pass\'s',
          all(hub['%s/%s' % (PREFIX, n)] == hub_before['%s/%s' % (PREFIX, n)] for n in RECORDS))
    check('4 private string: the steps went up', all(hub.get('%s/%s' % (PREFIX, n)) == d for n, d in t.final_files.items() if n.startswith('step-')))
    check('4 private string: a refusal marker, no records receipt', (t.receipts / 'refused-records-ended-020000.json').exists()
          and not (t.receipts / 'records-ended-020000.json').exists())
    check('4 private string: the account name is not in the output', len(USER) < 3 or USER not in out, out)

    # 5. usage errors
    t = Tree(scratch)
    for args in ((), ('',), ('bogus',), ('TAIL',), ('preserve', 'x'), ('preserve', '--dry-run'), ('view', '--dry-run'), ('tail', '--dryrun'),
                 ('tail', ''), ('tail', '--dry-run', 'x'), ('final', 'x'), ('final', '--dry-run', '--dry-run'), ('--dry-run', 'final'),
                 ('extra',), ('extra', ''), ('extra', 'dir', 'x'), ('extra', 'dir', '--dry-run', 'x'), ('readme', 'file'), ('readme', 'file', 'abc'),
                 ('readme', '', '0' * 64), ('readme', 'file', '0' * 64, 'x'), ('readme', 'file', 'A' * 64)):
        world = t.world()
        rc, out = t.call(*args)
        check('5 usage %r: exit 3, nothing done' % (args,), rc == 3 and out.startswith('usage: ') and t.world() == world and not t.squeue_calls()
              and not t.kept.exists() and not t.view.exists(), out)

    failed_names = [name for name, good in results if not good]
    print('\n%.0f seconds' % (time.time() - started))
    print('%d checks, %d failed%s' % (len(results), len(failed_names), ': ' + '; '.join(failed_names) if failed_names else ''))
    return 1 if failed_names else 0


if __name__ == '__main__':
    sys.exit(main())
