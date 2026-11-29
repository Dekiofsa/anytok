#!/usr/bin/env python3
"""Upload finished checkpoints of the online tokenizer run to Hugging Face, from the cluster.

The script reads the run folder and never writes into it.

Step folders. The trainer renames a finished temporary folder into place, so a listed step folder
is complete and never changes. One is uploaded once a later resume can no longer replace it:

  * a full restart checkpoint: as soon as it exists;
  * a weights-only checkpoint: once a full restart at a later step has been uploaded and verified.

Before a folder is uploaded, every file is read once: it is searched for private strings and its
SHA-256 is compared with the folder's manifest.json. After the upload, the Hub's copy is compared
with the manifest again (size and SHA-256 for files the Hub stores with LFS, size and git blob id
for the others). Only then is a receipt written, OUTSIDE the run folder. A folder whose receipt
matches the current repository, path and manifest is never uploaded again.

Record files. Each time the run reports stage "stopped" or "complete", run-config.json,
milestones.json, status.json and events.jsonl are read once into memory. Those exact bytes are
searched for private strings, uploaded in one commit, and compared with the Hub's copy. If a new
job started while they were being read, they are skipped until the next stop.

Trouble with one item never stops the others. An item that must not be published (a private
string, a file that differs from its manifest, an upload that still differs after three tries)
gets a refusal marker in the receipts folder and is skipped from then on; delete the marker to
try it again. Network and Hub errors are retried on the next pass.

The access token is read by huggingface_hub from its own token file. This script never reads,
prints or logs it. It never deletes anything on the Hub, and it never touches jobs.

  python upload_online_run_checkpoints.py --run RUN --repo USER/REPO --prefix online-regret-20k \
      --receipts DIR --log FILE [--once] [--dry-run] [--interval 300]

The script ends only when the run is complete and a fresh look at the run folder shows every
step folder either verified on the Hub or marked as refused.

Exit codes: 0 the run is complete and everything is uploaded (or --once / --dry-run finished
with nothing refused); 2 a stop file (<receipts>/STOP) was found; 3 finished, but at least one
item was refused or blocked; 4 --once or --dry-run ended on a pass that raised an error.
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
        receipts.mkdir(parents=True, exist_ok=True)
        self.api, self.args, self.run, self.receipts = api, args, run, receipts
        self.tries = {}
        self.passes = 0
        self.warned_failed = False
        self.passes_without_complete = 0

    # ---- bookkeeping -------------------------------------------------------------------------
    def log(self, event, **fields):
        line = json.dumps(dict(at_utc=utc_now(), event=event, **fields), sort_keys=True)
        print(line, flush=True)
        if self.args.log:
            with open(self.args.log, 'a') as stream:
                stream.write(line + '\n')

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
                commit_message='Add %s (%s, student step %d)' % (target, 'full restart' if kind == FULL else 'weights only', 20000 + step))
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
        verified, refused or blocked, and the final records settled. problems counts refused and
        blocked items.
        """
        self.passes += 1
        if not self.run.is_dir():
            return False, 0
        folders, unusable = step_folders(self.run)
        for name in unusable:
            self.log('step folder skipped', item=name.split(':')[0], why='its manifest cannot be used (%s)' % name)
        states = {}
        full = sorted(step for step, (kind, _, _) in folders.items() if kind == FULL)
        for step in full:
            states[step] = self.guarded('step-%06d' % step, lambda step=step: self.upload_step(step, *folders[step]))
        for step in sorted(step for step, (kind, _, _) in folders.items() if kind == WEIGHTS):
            later = [states[other] for other in full if other > step]
            if any(state in ('done', 'would') for state in later):
                # A later full restart is on the Hub and verified, so no resume can replace this folder.
                states[step] = self.guarded('step-%06d' % step, lambda step=step: self.upload_step(step, *folders[step]))
            elif later and all(state == 'refused' for state in later):
                states[step] = 'blocked'        # it waits for a full restart that was refused
            else:
                states[step] = 'pending'
        records = self.guarded('records', self.upload_records)
        # Decide from a fresh look, so a checkpoint that appeared during a long upload is not missed.
        fresh, fresh_unusable = step_folders(self.run)
        try:
            status = json.loads((self.run / 'status.json').read_text())
        except (OSError, ValueError):
            status = {}
        last = fresh.get(self.args.total)
        complete = ((status.get('stage') == 'complete' and status.get('step') == self.args.total)
                    or (last is not None and last[0] == FULL))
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
        if self.passes % HEARTBEAT_PASSES == 1:
            self.log('heartbeat', steps_done=counts['done'], steps_waiting=counts['pending'], refused=counts['refused'],
                     blocked=counts['blocked'], unusable=len(fresh_unusable), records=records, complete=complete)
        return complete and steps_settled and records in settled, problems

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
