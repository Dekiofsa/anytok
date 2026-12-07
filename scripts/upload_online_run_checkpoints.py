#!/usr/bin/env python3
"""Upload finished checkpoints of the online tokenizer run to Hugging Face, from the cluster.

The script reads the run folder and never writes into it.

Step folders. The trainer renames a finished temporary folder into place, so a listed step folder
is complete and never changes. One is uploaded once a later resume can no longer replace it:

  * a full restart checkpoint: as soon as it exists;
  * a weights-only checkpoint: once a full restart at a later step has been uploaded and verified.

A folder without a usable manifest.json (one that is still being written, for example) is skipped
on that pass and keeps the script from finishing.

Runs whose saves change after they are written (--full-multiple N). In some runs only the full
restarts at multiples of N stay full. Every other full restart is temporary: the run's wrapper
later strips it to its weights (it rewrites manifest.json to weights only first, then deletes
optimizer.pt and state.pt), or the trainer deletes it (a save between grid steps, written when a
job is stopped on time). So with --full-multiple N, a full restart at a step that is not a
multiple of N is never uploaded while it is full. It does not count as the later full restart
that lets a weights-only folder go up, and the script does not finish while it is there. Once it
has become weights only it is uploaded like any other weights-only folder; once it is gone it is
forgotten. A weights-only folder that still holds optimizer.pt or state.pt was caught between
those two writes: it waits for the next pass instead of being refused. With the option, --total
must be a multiple of N, since the last save stays a full restart. Without it, every full restart
counts as final and such a folder is refused, as before.

With --full-multiple, if the run's last job stops between its final save and the wrapper's work on
it (the manifest of the save at --total, or the stripping of the saves before it), no later job
finishes that work, so the script waits for ever. It never writes into the run folder, so it cannot
fix this itself. Instead, after three such passes, it logs "waiting for the last manifest" or
"waiting for compaction" once, with the folders and the steps to do by hand (with no job running).
Once they are done, the running script uploads those folders and ends by itself.

Folders below --first-step N are left out entirely (for example a starting checkpoint that was
published elsewhere): they are not uploaded, they do not let a weights-only folder go up, and they
do not keep the script from finishing. Each one is logged once.

Commit titles name the student step, which is --step-offset plus the folder's step (default
20000: the online run counts its updates from Uniform's update 20,000). Use --step-offset 0 when
the folder numbers already count from the start of training.

Before a folder is uploaded, every file is read once: it is searched for private strings and its
SHA-256 is compared with the folder's manifest.json. After the upload, the Hub's copy is compared
with the manifest again (size and SHA-256 for files the Hub stores with LFS, size and git blob id
for the others). Only then is a receipt written, OUTSIDE the run folder. A folder whose receipt
matches the current repository, path and manifest is never uploaded again.

Record files. Each time the run reports stage "stopped" or "complete", run-config.json,
milestones.json, status.json and events.jsonl are read once into memory. Those exact bytes are
searched for private strings, uploaded in one commit, and compared with the Hub's copy. If a new
job started while they were being read, they are skipped until the next stop.

With --no-records the script never reads or uploads any record file, status.json included. The
run then counts as complete when the step folder at --total exists as a full restart.

Options record. A restart that leaves out one of these options would publish the wrong folders, or
name them wrongly, for good. So the first start that sets --full-multiple, --first-step,
--no-records or --step-offset away from its default writes options.json in the receipts folder:
the repository, the prefix, --total and those four. Every later start with that receipts folder
is refused before anything is uploaded if any of them differs (also a start without these
options). A dry run checks the record but never writes it. Delete options.json only to change the
options on purpose. Without these options and without a record, nothing new is written, as before.

Trouble with one item never stops the others. An item that must not be published (a private
string, a file that differs from its manifest, an upload that still differs after three tries)
gets a refusal marker in the receipts folder and is skipped from then on; delete the marker to
try it again. Network and Hub errors are retried on the next pass.

The access token is read by huggingface_hub from its own token file. This script never reads,
prints or logs it. It never deletes anything on the Hub, and it never touches jobs.

  python upload_online_run_checkpoints.py --run RUN --repo USER/REPO --prefix online-regret-20k \
      --receipts DIR --log FILE [--once] [--dry-run] [--interval 300] [--total 20000] \
      [--full-multiple N] [--first-step N] [--no-records] [--step-offset 20000]

The script ends only when the run is complete and a fresh look at the run folder shows every
step folder (except those left out by --first-step) either verified on the Hub, marked as refused
or blocked by a refused later full restart, and, unless --no-records, the final record files
verified, refused or blocked.

Exit codes: 0 the run is complete and everything is uploaded (or --once / --dry-run finished
with nothing refused); 2 a stop file (<receipts>/STOP) was found; 3 finished, but at least one
item was refused or blocked; 4 --once or --dry-run ended on a pass that raised an error. A start
that is refused (the receipts or the log inside the run folder, no private strings, options that do
not fit together or that differ from options.json) exits with 1 before anything is uploaded.
"""
import argparse
import getpass
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

STEP = re.compile(r'^step-(\d{6})$')
RECORDS = ('run-config.json', 'milestones.json', 'status.json', 'events.jsonl')
FULL, WEIGHTS = 'full_restart_checkpoint', 'weights_only_checkpoint'
COMPACTED = ('optimizer.pt', 'state.pt')    # what the wrapper deletes when it strips a full restart to its weights
OPTIONS = 'options.json'                    # in the receipts folder: the options of the first start, see the docstring
# The options that decide what goes up and under which name, with their defaults (repo, prefix and total have none).
CHOSEN_DEFAULTS = dict(full_multiple=0, first_step=0, no_records=False, step_offset=20000)
# Logged when the run's last job stopped before the wrapper finished its work on the final saves (--full-multiple).
BY_HAND = ('if no job is running, do by hand, holding run/.run.lock, what the run\'s wrapper would have done: give a save '
           'at --total that holds exactly the files of a full restart its manifest.json; for a save whose manifest still '
           'says full restart, check its weight files against the manifest, rewrite manifest.json atomically to list only '
           'them as weights only, then delete optimizer.pt and state.pt; for one whose manifest already says weights only, '
           'just delete optimizer.pt and state.pt. For the Uniform continuation, "with RunLock(run): '
           'preflight(run, CODE_SHA256[TRAINER]); compact_grid_checkpoints(run)" from hyak/uniform-40k/resume_uniform_40k.py '
           'does all of this. Do not restart the uploader: its next pass uploads these saves and it ends by itself')
CHUNK = 8 << 20
SMALL = 100 << 20          # files up to this size may be stored without LFS; their git blob id is computed when needed
TRIES = 3
HEARTBEAT_PASSES = 12


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(str(temporary), str(path))


def inside(path, folder):
    """True when path is the folder or lies under it, after resolving links."""
    path, folder = Path(path).resolve(), Path(folder).resolve()
    return path == folder or folder in path.parents


def blob_id_of_bytes(data):
    """The id git gives this content; the Hub reports it for files it stores without LFS."""
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def git_blob_id(path):
    digest = hashlib.sha1()
    digest.update(b'blob %d\0' % Path(path).stat().st_size)
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(CHUNK), b''):
            digest.update(block)
    return digest.hexdigest()


def private_in_bytes(data, needles):
    for needle in needles:
        if needle and needle in data:
            return needle.decode('utf-8', 'replace')
    return None


def scan_file(path, needles):
    """Read the file once: return (first private string found or None, SHA-256, git blob id for small files or None)."""
    needles = [n for n in needles if n]
    overlap = max((len(n) for n in needles), default=1) - 1
    size = Path(path).stat().st_size
    digest, hit, tail = hashlib.sha256(), None, b''
    blob = hashlib.sha1(b'blob %d\0' % size) if size <= SMALL else None
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(CHUNK), b''):
            digest.update(block)
            if blob is not None:
                blob.update(block)
            if hit is None and needles:
                window = tail + block
                hit = private_in_bytes(window, needles)
                tail = window[-overlap:] if overlap else b''
    return hit, digest.hexdigest(), blob.hexdigest() if blob is not None else None


def step_folders(run):
    """Return ({step: (kind, folder, manifest)}, [names of step folders whose manifest cannot be used])."""
    found, unusable = {}, []
    for path in sorted(Path(run).iterdir()):
        match = STEP.match(path.name)
        if not match or not path.is_dir() or path.is_symlink():
            continue
        try:
            manifest = json.loads((path / 'manifest.json').read_text())
            step = int(match.group(1))
            if manifest.get('step') != step or manifest.get('kind') not in (FULL, WEIGHTS) or not isinstance(manifest.get('files'), dict):
                raise ValueError('unexpected manifest')
        except Exception as error:      # whatever is wrong with one folder must not stop the others
            unusable.append('%s: %s' % (path.name, type(error).__name__))
            continue
        found[step] = (manifest['kind'], path, manifest)
    return found, unusable


def local_problem(folder, manifest):
    """The folder must hold exactly the files its manifest lists, with the listed sizes."""
    listed = set(manifest['files']) | {'manifest.json'}
    present = {p.relative_to(folder).as_posix() for p in Path(folder).rglob('*') if p.is_file()}
    if present != listed:
        return 'its files differ from its manifest: %s' % sorted(present ^ listed)
    for name, record in manifest['files'].items():
        if (Path(folder) / name).stat().st_size != record['bytes']:
            return 'the size of %s differs from its manifest' % name
    return None


def remote_problem(api, repo, expected):
    """expected = {path_in_repo: dict(bytes=, sha256=, blob=git blob id or None, data=bytes or None)}; return a problem or None."""
    infos = {info.path: info for info in api.get_paths_info(repo, sorted(expected), repo_type='model')}
    for name, want in expected.items():
        info = infos.get(name)
        if info is None:
            return '%s is not on the Hub' % name
        lfs = getattr(info, 'lfs', None)
        if lfs:
            size = lfs['size'] if isinstance(lfs, dict) else lfs.size
            sha = lfs['sha256'] if isinstance(lfs, dict) else lfs.sha256
            if size != want['bytes'] or sha != want['sha256']:
                return '%s on the Hub differs in size or SHA-256' % name
            continue
        if info.size != want['bytes']:
            return '%s on the Hub differs in size' % name
        blob = blob_id_of_bytes(want['data']) if want.get('data') is not None else want.get('blob')
        if blob is None:
            return '%s is large but the Hub did not store it with LFS' % name
        if info.blob_id != blob:
            return '%s on the Hub differs in content' % name
    return None


def differences(recorded, given):
    """The options that differ from the record, as the operator types them: '--full-multiple 2000 then, 0 now'."""
    if not isinstance(recorded, dict):
        return 'the record cannot be read'
    names = sorted(set(recorded) | set(given))
    return ', '.join('--%s %s then, %s now' % (name.replace('_', '-'), json.dumps(recorded.get(name)), json.dumps(given.get(name)))
                     for name in names if recorded.get(name) != given.get(name))


def commit_operation(path_in_repo, data):
    from huggingface_hub import CommitOperationAdd
    return CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=data)


class Uploader:
    def __init__(self, api, args):
        run, receipts = Path(args.run), Path(args.receipts)
        if inside(receipts, run):                                   # checked before anything is created
            raise SystemExit('Receipts must live outside the run folder')
        if args.log and inside(args.log, run):
            raise SystemExit('The log must live outside the run folder')
        self.needles = [n.encode() for n in args.private if n]
        if not self.needles:                                        # never publish without the search
            raise SystemExit('The list of private strings is empty')
        # Read with defaults, so that callers with their own argument list (publish_online_run_tail.py) keep working.
        self.full_multiple = getattr(args, 'full_multiple', 0) or 0
        self.first_step = getattr(args, 'first_step', 0) or 0
        self.with_records = not getattr(args, 'no_records', False)
        self.step_offset = getattr(args, 'step_offset', 20000)
        if self.full_multiple < 0:
            raise SystemExit('--full-multiple must be 0 (off) or a positive number of updates')
        if self.full_multiple and args.total % self.full_multiple:
            raise SystemExit('--total must be a multiple of --full-multiple: the last save stays a full restart')
        # A restart by hand that leaves out one of these would publish folders that are not final, or under the wrong
        # name, and nothing on the Hub can be removed. So they must match the record of the first start, if there is one.
        chosen = dict(full_multiple=self.full_multiple, first_step=self.first_step, no_records=not self.with_records,
                      step_offset=self.step_offset)
        self.options = dict(repo=args.repo, prefix=args.prefix, total=getattr(args, 'total', None), **chosen)
        record = receipts / OPTIONS
        if record.is_file():
            try:
                recorded = json.loads(record.read_text())
            except ValueError:
                recorded = None
            if recorded != self.options:
                raise SystemExit('Refusing to start: the options differ from those of the first start, recorded in %s in the '
                                 'receipts folder (%s). Start with the recorded options; delete that file only to change '
                                 'them on purpose' % (OPTIONS, differences(recorded, self.options)))
        receipts.mkdir(parents=True, exist_ok=True)
        if chosen != CHOSEN_DEFAULTS and not record.is_file() and not getattr(args, 'dry_run', False):
            atomic_json(record, self.options)
        self.api, self.args, self.run, self.receipts = api, args, run, receipts
        self.tries = {}
        self.passes = 0
        self.warned_failed = False
        self.passes_without_complete = 0
        self.noted = set()              # (event, step) pairs already logged by note_once
        self.waiting = {}               # step: 'still full' or 'half stripped', for saves that wait on this pass for the wrapper
        self.passes_waiting_for_compaction = 0
        self.passes_without_last_manifest = 0

    # ---- bookkeeping -------------------------------------------------------------------------
    def log(self, event, **fields):
        line = json.dumps(dict(at_utc=utc_now(), event=event, **fields), sort_keys=True)
        print(line, flush=True)
        if self.args.log:
            with open(self.args.log, 'a') as stream:
                stream.write(line + '\n')

    def note_once(self, event, step, why):
        """Log an event about a step folder the first time this process sees it, not on every pass."""
        if (event, step) not in self.noted:
            self.noted.add((event, step))
            self.log(event, item='step-%06d' % step, why=why)

    def marker(self, item):
        return self.receipts / ('refused-%s.json' % item)

    def refuse(self, item, why):
        if not self.args.dry_run:
            atomic_json(self.marker(item), dict(item=item, why=why, refused_at_utc=utc_now()))
        self.log('refused', item=item, why=why)
        return 'refused'

    def receipt_ok(self, item, target, files):
        """A receipt counts only if it is for this repository, this path and these exact files."""
        path = self.receipts / ('%s.json' % item)
        if not path.is_file():
            return False
        try:
            receipt = json.loads(path.read_text())
        except ValueError:
            return False
        same = (receipt.get('repo') == self.args.repo and receipt.get('path_in_repo') == target
                and (files is None or receipt.get('files') == files))
        if not same:
            self.log('receipt ignored', item=item, why='it is for another repository, path or set of files')
        return same

    def failed_check(self, item, problem):
        self.tries[item] = self.tries.get(item, 0) + 1
        self.log('check failed', item=item, why=problem, attempt=self.tries[item])
        if self.tries[item] >= TRIES:
            return self.refuse(item, 'the copy on the Hub still differs after %d uploads: %s' % (TRIES, problem))
        return 'pending'

    # ---- step folders ------------------------------------------------------------------------
    def listing(self):
        """step_folders(), without the folders below --first-step; each of those is logged once."""
        folders, unusable = step_folders(self.run)
        if not self.first_step:
            return folders, unusable
        why = 'its step is below --first-step %d: it is left out' % self.first_step
        kept, kept_unusable = {}, []
        for step, row in folders.items():
            if step < self.first_step:
                self.note_once('step folder left out', step, why)
            else:
                kept[step] = row
        for name in unusable:
            step = int(STEP.match(name.split(':')[0]).group(1))
            if step < self.first_step:
                self.note_once('step folder left out', step, why)
            else:
                kept_unusable.append(name)
        return kept, kept_unusable

    def stays_full(self, step):
        """True when a full restart at this step keeps its restart state for good (always, without --full-multiple)."""
        return not self.full_multiple or step % self.full_multiple == 0

    def manifest_files(self, target, manifest):
        return {'%s/%s' % (target, name): dict(bytes=record['bytes'], sha256=record['sha256'])
                for name, record in sorted(manifest['files'].items())}

    def upload_step(self, step, kind, folder, manifest):
        item = 'step-%06d' % step
        target = '%s/%s' % (self.args.prefix, item)
        files = self.manifest_files(target, manifest)
        if self.receipt_ok(item, target, files):
            return 'done'
        if self.marker(item).exists():
            return 'refused'
        if self.tries.get(item, 0) >= TRIES:        # the marker was removed by hand: start counting again
            self.tries[item] = 0
        if self.full_multiple and kind == WEIGHTS:
            left = [name for name in COMPACTED if name not in manifest['files'] and (folder / name).exists()]
            if left:
                # The wrapper rewrites the manifest before it deletes these files, so this folder was caught in
                # between. Its final state is near: look again on the next pass rather than refuse it for good.
                self.waiting[step] = 'half stripped'
                self.note_once('step folder waiting', step, 'its manifest says weights only but it still holds %s: '
                               'it is being stripped to its weights' % ' and '.join(left))
                return 'pending'
        problem = local_problem(folder, manifest)
        expected = {}
        if problem is None:
            for name, record in sorted(manifest['files'].items()):
                hit, sha, blob = scan_file(folder / name, self.needles)
                if hit is not None:
                    problem = '%s contains a private string' % name
                elif sha != record['sha256']:
                    problem = '%s differs from the checksum in its manifest' % name
                if problem:
                    break
                expected['%s/%s' % (target, name)] = dict(bytes=record['bytes'], sha256=sha, blob=blob)
        if problem is None:
            data = (folder / 'manifest.json').read_bytes()
            if private_in_bytes(data, self.needles) is not None:
                problem = 'manifest.json contains a private string'
            expected['%s/manifest.json' % target] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), data=data)
        if problem:
            return self.refuse(item, problem)
        if self.args.dry_run:
            self.log('would upload', item=item, kind=kind, files=len(expected), bytes=sum(want['bytes'] for want in expected.values()))
            return 'would'
        commit = None
        if remote_problem(self.api, self.args.repo, expected) is not None:
            started = time.time()
            done = self.api.upload_folder(
                repo_id=self.args.repo, repo_type='model', folder_path=str(folder), path_in_repo=target,
                allow_patterns=sorted(set(manifest['files']) | {'manifest.json'}),
                commit_message='Add %s (%s, student step %d)' % (target, 'full restart' if kind == FULL else 'weights only',
                                                                 self.step_offset + step))
            commit = getattr(done, 'oid', None)
            self.log('uploaded', item=item, kind=kind, seconds=round(time.time() - started, 1), commit=commit)
        problem = remote_problem(self.api, self.args.repo, expected)
        if problem:
            return self.failed_check(item, problem)
        atomic_json(self.receipts / ('%s.json' % item), dict(
            item=item, step=step, kind=kind, repo=self.args.repo, path_in_repo=target, commit=commit, verified_at_utc=utc_now(),
            files=files, manifest_sha256=expected['%s/manifest.json' % target]['sha256']))
        self.tries.pop(item, None)
        self.log('verified', item=item, kind=kind, files=len(expected))
        return 'done'

    # ---- record files ------------------------------------------------------------------------
    def upload_records(self):
        status_path = self.run / 'status.json'
        try:
            status = json.loads(status_path.read_text())
        except (OSError, ValueError):
            return 'none'
        stage, step = status.get('stage'), status.get('step')
        if stage == 'failed' and step == self.args.total and (self.run / ('step-%06d' % self.args.total)).is_dir():
            if not self.warned_failed:
                self.log('records blocked', why='a job failed after the run had completed; the final record files need a manual look')
                self.warned_failed = True
            return 'blocked'
        if (stage not in ('stopped', 'complete') or not isinstance(step, int)) and not self.args.dry_run:
            return 'none'
        item = 'records-%s-%06d' % (stage, step) if isinstance(step, int) else 'records-now'
        target = self.args.prefix
        if self.marker(item).exists():
            return 'refused'
        if self.tries.get(item, 0) >= TRIES:        # the marker was removed by hand: start counting again
            self.tries[item] = 0
        paths = [self.run / name for name in RECORDS if (self.run / name).is_file()]
        if not self.args.dry_run and time.time() - max(p.stat().st_mtime for p in paths) < self.args.settle:
            return 'pending'
        # One read of each file. Everything below uses these bytes, never the live files.
        snapshot = {p.name: p.read_bytes() for p in paths}
        events = snapshot.get('events.jsonl', b'')
        if not self.args.dry_run:
            # Nothing may have been written while the files were read, and the snapshot must be the
            # record of this stop: status and the last event row name the same update, and that row
            # is the stop row (or the update's own row, if the process died before writing the stop row).
            try:
                last = json.loads(events.splitlines()[-1])
                steady = (all((self.run / name).read_bytes() == data for name, data in snapshot.items() if name != 'events.jsonl')
                          and (self.run / 'events.jsonl').stat().st_size == len(events)
                          and json.loads(snapshot['status.json']) == status
                          and last.get('step') == step and last.get('stage') in (stage, 'train'))
            except (OSError, KeyError, ValueError, IndexError):
                steady = False
            if not steady:
                self.log('records changed while being read', item=item)      # a new job has started; wait for its stop
                return 'pending'
        for name, data in sorted(snapshot.items()):
            if private_in_bytes(data, self.needles) is not None:
                return self.refuse(item, '%s contains a private string' % name)
        expected = {'%s/%s' % (target, name): dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), data=data)
                    for name, data in sorted(snapshot.items())}
        files = {name: dict(bytes=want['bytes'], sha256=want['sha256']) for name, want in sorted(expected.items())}
        if self.receipt_ok(item, target, files):          # a receipt counts only for these exact bytes
            return 'done'
        if self.args.dry_run:
            self.log('would upload', item=item, records=sorted(snapshot), bytes=sum(len(d) for d in snapshot.values()))
            return 'would'
        commit = None
        if remote_problem(self.api, self.args.repo, expected) is not None:
            done = self.api.create_commit(
                repo_id=self.args.repo, repo_type='model',
                operations=[commit_operation(name, want['data']) for name, want in sorted(expected.items())],
                commit_message='Update %s run records (%s at update %d)' % (target, stage, step))
            commit = getattr(done, 'oid', None)
            self.log('uploaded', item=item, commit=commit)
        problem = remote_problem(self.api, self.args.repo, expected)
        if problem:
            return self.failed_check(item, problem)
        atomic_json(self.receipts / ('%s.json' % item), dict(
            item=item, stage=stage, step=step, repo=self.args.repo, path_in_repo=target, commit=commit, verified_at_utc=utc_now(), files=files))
        self.tries.pop(item, None)
        self.log('verified', item=item, records=sorted(snapshot))
        return 'done'

    # ---- one pass ----------------------------------------------------------------------------
    def guarded(self, item, call):
        try:
            return call()
        except Exception as error:      # network or Hub trouble, or a folder that moved: say so and look again next pass
            self.log('error', item=item, why='%s: %s' % (type(error).__name__, str(error)[:300]))
            return 'pending'

    def once(self):
        """One pass. Returns (finished, problems).

        finished: the run is complete and a FRESH look at the run folder shows every step folder
        verified, refused or blocked, and the final records settled (or --no-records). Folders below
        --first-step do not count. problems counts refused and blocked items.
        """
        self.passes += 1
        if not self.run.is_dir():
            return False, 0
        folders, unusable = self.listing()
        for name in unusable:
            self.log('step folder skipped', item=name.split(':')[0], why='its manifest cannot be used (%s)' % name)
        states = {}
        self.waiting = {}
        # Only full restarts that stay full are uploaded as such, and only they let weights-only folders go up.
        full = sorted(step for step, (kind, _, _) in folders.items() if kind == FULL and self.stays_full(step))
        for step in full:
            states[step] = self.guarded('step-%06d' % step, lambda step=step: self.upload_step(step, *folders[step]))
        for step in sorted(step for step, (kind, _, _) in folders.items() if kind == FULL and not self.stays_full(step)):
            # Still full for now: it will be stripped to its weights or deleted. Never published in this state.
            self.waiting[step] = 'still full'
            self.note_once('step folder held', step, 'a full restart at a step that is not a multiple of %d is never uploaded; '
                           'it waits until it is weights only or gone' % self.full_multiple)
            states[step] = 'pending'
        for step in sorted(step for step, (kind, _, _) in folders.items() if kind == WEIGHTS):
            later = [states[other] for other in full if other > step]
            if any(state in ('done', 'would') for state in later):
                # A later full restart is on the Hub and verified, so no resume can replace this folder.
                states[step] = self.guarded('step-%06d' % step, lambda step=step: self.upload_step(step, *folders[step]))
            elif later and all(state == 'refused' for state in later):
                states[step] = 'blocked'        # it waits for a full restart that was refused
            else:
                states[step] = 'pending'
        records = self.guarded('records', self.upload_records) if self.with_records else 'off'
        # Decide from a fresh look, so a checkpoint that appeared during a long upload is not missed.
        fresh, fresh_unusable = self.listing()
        last = fresh.get(self.args.total)
        complete = last is not None and last[0] == FULL
        if self.with_records:
            try:
                status = json.loads((self.run / 'status.json').read_text())
            except (OSError, ValueError):
                status = {}
            complete = (status.get('stage') == 'complete' and status.get('step') == self.args.total) or complete
        settled = ('done', 'refused', 'blocked')
        steps_settled = not fresh_unusable and all(states.get(step) in settled for step in fresh)
        counts = {state: sum(1 for value in states.values() if value == state) for state in ('done', 'would', 'pending', 'refused', 'blocked')}
        problems = counts['refused'] + counts['blocked'] + (records in ('refused', 'blocked'))
        if complete and steps_settled and records == 'none':
            # The last checkpoint is up but status.json never reached "complete": the job died in between.
            self.passes_without_complete += 1
            if self.passes_without_complete == 3:
                self.log('waiting for the complete status', why='the last checkpoint exists and is settled, but status.json does not say '
                         'complete; if no job is running, the final record files need a manual look')
        unsettled = sorted(step for step in fresh if states.get(step) not in settled)
        if complete and unsettled and not fresh_unusable and all(step in self.waiting for step in unsettled):
            # Only saves that still hold their restart state keep the script from ending. The wrapper strips
            # the previous save right after the last one, so this lasting several passes means it never will.
            self.passes_waiting_for_compaction += 1
            if self.passes_waiting_for_compaction == 3:
                self.log('waiting for compaction', items=['step-%06d' % step for step in unsettled],
                         still_full=['step-%06d' % step for step in unsettled if self.waiting[step] == 'still full'],
                         half_stripped=['step-%06d' % step for step in unsettled if self.waiting[step] == 'half stripped'],
                         why='the run is complete, but these saves still hold their restart state (optimizer.pt, state.pt), '
                             'and no job will strip them now: the last one probably stopped between its final save and '
                             'the compaction', remedy=BY_HAND)
        last_name = 'step-%06d' % self.args.total
        if self.full_multiple and any(name.split(':')[0] == last_name for name in fresh_unusable):
            # The wrapper writes the manifest of a save right after the trainer renames it into place, so this
            # lasting several passes means the last job stopped in between, and the next one will not finish it.
            self.passes_without_last_manifest += 1
            if self.passes_without_last_manifest == 3:
                self.log('waiting for the last manifest', item=last_name,
                         why='the save at --total exists but its manifest.json cannot be used, so the run does not count '
                             'as complete: the last job probably stopped between that save and its manifest', remedy=BY_HAND)
        if self.passes % HEARTBEAT_PASSES == 1:
            self.log('heartbeat', steps_done=counts['done'], steps_waiting=counts['pending'], refused=counts['refused'],
                     blocked=counts['blocked'], unusable=len(fresh_unusable), records=records, complete=complete)
        return complete and steps_settled and (records in settled or not self.with_records), problems

    def loop(self):
        while True:
            if (self.receipts / 'STOP').exists():
                self.log('stop file found')
                return 2
            crashed = False
            try:
                finished, problems = self.once()
            except Exception as error:
                self.log('error', item='pass', why='%s: %s' % (type(error).__name__, str(error)[:300]))
                finished, problems, crashed = False, 0, True
            if finished or self.args.once or self.args.dry_run:
                self.log('finished', complete=finished, problems=problems)
                return 4 if crashed else (3 if problems else 0)
            time.sleep(self.args.interval)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--run', required=True, help='the run folder (read only)')
    parser.add_argument('--repo', required=True, help='Hugging Face model repository, USER/NAME')
    parser.add_argument('--prefix', required=True, help='folder inside the repository')
    parser.add_argument('--receipts', required=True, help='folder for receipts, outside the run folder')
    parser.add_argument('--log', default=None, help='append one JSON line per event to this file (outside the run folder)')
    parser.add_argument('--interval', type=float, default=300)
    parser.add_argument('--total', type=int, default=20000, help='the last update of the run')
    parser.add_argument('--settle', type=float, default=120, help='seconds the record files must be unchanged before they are uploaded')
    parser.add_argument('--full-multiple', type=int, default=0, metavar='N',
                        help='only full restarts at multiples of N stay full; never upload any other one while it is full '
                             '(default 0: every full restart is final)')
    parser.add_argument('--first-step', type=int, default=0, metavar='N',
                        help='leave out step folders below N: not uploaded, not waited for (default 0)')
    parser.add_argument('--no-records', action='store_true',
                        help='never read or upload the record files; the run is complete once the step folder at --total '
                             'is a full restart')
    parser.add_argument('--step-offset', type=int, default=20000, metavar='N',
                        help='the commit title gives the student step as N plus the folder step (default 20000)')
    parser.add_argument('--once', action='store_true', help='one pass, then exit')
    parser.add_argument('--dry-run', action='store_true', help='say what would be uploaded; upload nothing')
    parser.add_argument('--private', action='append', default=[],
                        help='one more string that must not appear in any uploaded file (repeatable); '
                             'the account name and the home directory are always searched for')
    args = parser.parse_args(argv)
    args.private = [getpass.getuser(), str(Path.home())] + [value for value in args.private if value]
    return args


def main(argv=None):
    args = parse_args(argv)
    from huggingface_hub import HfApi
    return Uploader(HfApi(), args).loop()


if __name__ == '__main__':
    sys.exit(main())
