#!/usr/bin/env python3
"""Publish, once and by hand, what the looping uploader holds back after the run has ended for good.

upload_online_run_checkpoints.py keeps two things back by design: weights-only step folders newer
than the newest full restart (a resume could replace them), and the record files until status.json
says "stopped" or "complete". A job killed at its time limit leaves status.json at "train", so
neither ever goes up. Once nothing will write into the run folder again, this script publishes
exactly the parts named on the command line, with the looping uploader's own checks, receipts,
refusal markers and log (it imports that file, which must sit in the same folder):

  --steps N ...     each step-NNNNNN folder, exactly as the looping uploader publishes one, except
                    that a weights-only folder does not wait for a later full restart;
  --records         run-config.json, milestones.json, status.json and events.jsonl, read once and
                    uploaded as those exact bytes in one commit, whatever the stage;
  --extra DIR       every regular file under DIR, in one commit, under the same prefix;
  --root-readme FILE --expect-root-sha256 HEX
                    the repository's root README.md, replaced only if the one on the Hub now has
                    exactly that SHA-256.

--steps and --records need a quiet run folder: status.json and events.jsonl unchanged for at least
--settle seconds. If it is not quiet, nothing at all is uploaded. The account name, the home
directory and every --private value are searched for in every file and every path to be published;
a hit refuses that part and names the file only.

Parts run in the order above, steps ascending; trouble in one never stops the later ones. The
script reads the run folder and never writes into it, never deletes anything on the Hub or on
disk, never touches jobs, and never reads, prints or logs the access token (huggingface_hub reads
its own token file).

  python publish_online_run_tail.py --run RUN --repo USER/REPO --prefix online-regret-20k \
      --receipts DIR --log FILE [--steps N [N ...]] [--records] [--extra DIR] \
      [--root-readme FILE --expect-root-sha256 HEX] [--settle 120] [--private STRING ...] [--dry-run]

Exit codes: 0 everything asked for is published and verified (or the dry run found nothing wrong);
3 at least one part was refused or failed its check; 4 an unexpected error.
"""
import argparse
import getpass
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import upload_online_run_checkpoints as base

NOTE_NEWER = 'published after the run ended; newer than the newest full restart'
NOTE_ENDED = 'published after the run ended'
NUMBER = re.compile(r'[0-9]{1,6}')
HEX = re.compile(r'[0-9a-f]{64}')
KIND = {base.FULL: 'full restart', base.WEIGHTS: 'weights only'}
SAID = dict(published='published', already='already published', would='would be published',
            refused='refused', failed='failed its check', error='error')


def say(line):
    print(line, flush=True)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def stamp(path):
    info = path.stat()
    return info.st_mtime_ns, info.st_size


def walk_error(error):
    raise error         # a folder that cannot be listed must not silently drop its files


def quiet_problem(run, settle):
    """None when status.json and events.jsonl exist and neither changed in the last settle seconds."""
    for name in ('status.json', 'events.jsonl'):
        path = Path(run) / name
        if not path.is_file():
            return '%s is missing' % name
        age = time.time() - path.stat().st_mtime
        if age < settle:
            return '%s changed %d seconds ago, less than --settle %g' % (name, age, settle)
    return None


def ordered_steps(values):
    """Step numbers ascending, each once, then every value that is not a step number, so it is refused by name."""
    numbers = sorted({int(value) for value in values if NUMBER.fullmatch(value)})
    others = []
    for value in values:
        if not NUMBER.fullmatch(value) and value not in others:
            others.append(value)
    return ['%d' % number for number in numbers] + others


def step_label(value):
    return 'step-%06d' % int(value) if NUMBER.fullmatch(value) else 'step %s' % value


def count_parts(args):
    return len(ordered_steps(args.steps)) + bool(args.records) + bool(args.extra) + bool(args.root_readme)


def result_line(published, refused):
    return 'RESULT: %d parts published, %d refused' % (published, refused)


class TailPublisher(base.Uploader):
    """The looping uploader's checks, receipts, markers and log, run once over the parts asked for."""

    def __init__(self, api, args):
        super().__init__(api, args)
        self.why = {}
        self.states = []
        self.folders, self.newest_full = None, None

    # ---- bookkeeping -------------------------------------------------------------------------
    def log(self, event, **fields):
        # stdout carries one plain line per part, so the JSON lines go to the log file only
        line = json.dumps(dict(at_utc=base.utc_now(), event=event, **fields), sort_keys=True)
        with open(self.args.log, 'a') as stream:
            stream.write(line + '\n')

    def refuse(self, item, why):
        self.why[item] = why            # kept for the plain line
        return super().refuse(item, why)

    def failed_check(self, item, problem):
        self.why[item] = problem
        return super().failed_check(item, problem)

    def refusal(self, item, why, marker=False):
        """Refuse a part. Only content that must not be published gets the looping uploader's marker;
        a marker for a condition that can change (or for a name typed on the command line) would mislead."""
        if marker:
            self.refuse(item, why)
        else:
            self.why[item] = why
            self.log('refused', item=item, why=why)
        return 'refused', why

    def path_hit(self, paths):
        return any(base.private_in_bytes(path.encode(), self.needles) is not None for path in paths)

    def would(self, sizes):
        for target, size in sorted(sizes.items()):
            say('would publish %s (%d bytes)' % (target, size))

    def view(self):
        """The usable step folders and the newest full restart among them, looked up once."""
        if self.folders is None:
            self.folders, _ = base.step_folders(self.run)
            fulls = [step for step, (kind, _, _) in self.folders.items() if kind == base.FULL]
            self.newest_full = max(fulls) if fulls else None
        return self.folders, self.newest_full

    def commit_files(self, item, target, expected, message, fields, guard=None):
        """Upload these exact bytes in one commit unless the Hub has them already, check the Hub's copy, write the receipt.

        guard, if given, runs unless a matching receipt exists; it returns (the head commit it checked, reason to refuse or None).
        """
        files = {name: dict(bytes=want['bytes'], sha256=want['sha256']) for name, want in sorted(expected.items())}
        if self.receipt_ok(item, target, files):
            return 'already', 'a matching receipt is in the receipts folder'
        parent = None
        if guard is not None:
            parent, why = guard()
            if why:
                return self.refusal(item, why)
            if not parent:          # without it the commit could replace an edit made after the check
                return self.refusal(item, 'the Hub did not name its head commit, so nothing was committed')
        if self.args.dry_run:
            self.would({name: want['bytes'] for name, want in expected.items()})
            self.log('would upload', item=item, files=len(expected), bytes=sum(want['bytes'] for want in expected.values()))
            return 'would', '%d files' % len(expected)
        commit = None
        if base.remote_problem(self.api, self.args.repo, expected) is not None:
            guarded = {} if parent is None else dict(parent_commit=parent)
            done = self.api.create_commit(
                repo_id=self.args.repo, repo_type='model', commit_message=message,
                operations=[base.commit_operation(name, want['data']) for name, want in sorted(expected.items())], **guarded)
            commit = getattr(done, 'oid', None)
            self.log('uploaded', item=item, commit=commit)
        problem = base.remote_problem(self.api, self.args.repo, expected)
        if problem:
            self.failed_check(item, problem)
            return 'failed', problem
        base.atomic_json(self.receipts / ('%s.json' % item), dict(
            item=item, repo=self.args.repo, path_in_repo=target, commit=commit, verified_at_utc=base.utc_now(), files=files, **fields))
        self.log('verified', item=item, files=len(expected))
        return 'published', 'commit %s' % commit if commit else 'it was already on the Hub; verified'

    # ---- the parts ---------------------------------------------------------------------------
    def publish_step(self, value):
        if not NUMBER.fullmatch(value):
            return self.refusal(step_label(value), 'not a step number')
        step = int(value)
        item = 'step-%06d' % step
        if (self.run / item).is_symlink() or not (self.run / item).is_dir():
            return self.refusal(item, 'there is no folder %s directly inside the run folder' % item)
        folders, newest_full = self.view()
        if step not in folders:
            return self.refusal(item, 'its manifest cannot be used')
        kind, folder, manifest = folders[step]
        target = '%s/%s' % (self.args.prefix, item)
        names = sorted(set(manifest['files']) | {'manifest.json'})
        if self.path_hit('%s/%s' % (target, name) for name in names):       # no marker: --prefix may be the cause
            return self.refusal(item, 'a path to publish contains a private string')
        receipt = self.receipts / ('%s.json' % item)
        before = receipt.read_bytes() if receipt.is_file() else None
        state = self.upload_step(step, kind, folder, manifest)
        summary = '%s, %d files' % (KIND[kind], len(names))
        if state == 'would':
            self.would({'%s/%s' % (target, name): (folder / name).stat().st_size for name in names})
            return 'would', summary
        if state == 'refused':
            return 'refused', self.why.get(item, 'a refusal marker for it is in the receipts folder; delete the marker to try again')
        if state != 'done':
            return 'failed', self.why.get(item, 'the copy on the Hub differs from the manifest')
        data = receipt.read_bytes()
        record = json.loads(data.decode('utf-8'))
        written = data != before
        newer = newest_full is None or step > newest_full
        # Only this script publishes a weights-only folder newer than the newest full restart, so such a
        # receipt without the note was cut short between the two writes.
        if 'note' not in record and (written or newer) and not self.args.dry_run:
            record['note'] = NOTE_NEWER if newer else NOTE_ENDED
            base.atomic_json(receipt, record)
        if not written:
            return 'already', 'a matching receipt is in the receipts folder'
        return 'published', '%s, %s' % (summary, 'commit %s' % record['commit'] if record.get('commit') else 'it was already on the Hub; verified')

    def publish_records(self):
        problem = quiet_problem(self.run, self.args.settle)      # again: the step uploads may have taken a while
        if problem:
            return self.refusal('records', 'the run folder is not quiet (%s)' % problem)
        paths = [self.run / name for name in base.RECORDS if (self.run / name).is_file()]
        stamps = {path.name: stamp(path) for path in paths}
        # One read of each file. Everything below uses these bytes, never the live files.
        snapshot = {path.name: path.read_bytes() for path in paths}
        if any(stamp(self.run / name) != value for name, value in stamps.items()):
            return self.refusal('records', 'a record file changed while it was read')
        try:
            status = json.loads(snapshot['status.json'].decode('utf-8'))
        except (KeyError, ValueError):
            return self.refusal('records', 'status.json is missing or is not JSON')
        step = status.get('step') if isinstance(status, dict) else None
        if type(step) is not int or not 0 <= step <= 999999:
            return self.refusal('records', 'status.json does not name the update the run ended at')
        item, target = 'records-ended-%06d' % step, self.args.prefix
        events = snapshot.get('events.jsonl', b'')
        if not events.endswith(b'\n'):
            return self.refusal(item, 'events.jsonl does not end with a newline')
        try:
            last = json.loads(events[:-1].rsplit(b'\n', 1)[-1].decode('utf-8'))
        except ValueError:
            last = None
        if last != status:
            return self.refusal(item, 'the last row of events.jsonl differs from status.json')
        expected = {'%s/%s' % (target, name): dict(bytes=len(data), sha256=sha256(data), data=data) for name, data in sorted(snapshot.items())}
        if self.path_hit(expected):                                         # no marker: --prefix may be the cause
            return self.refusal(item, 'a path to publish contains a private string')
        for name, data in sorted(snapshot.items()):
            if base.private_in_bytes(data, self.needles) is not None:
                return self.refusal(item, '%s contains a private string' % name, marker=True)
        stage = status.get('stage')
        return self.commit_files(item, target, expected, 'Add %s run records (the run ended at update %d, stage %s)' % (target, step, stage),
                                 dict(stage=stage, step=step, note=NOTE_ENDED))

    def publish_extra(self, folder):
        if folder.is_symlink() or not folder.is_dir():
            return self.refusal('extra', '--extra is not a folder')
        if base.inside(folder, self.run) or base.inside(self.run, folder):
            return self.refusal('extra', '--extra must neither lie inside the run folder nor hold it')
        if base.inside(self.args.log, folder) or base.inside(self.receipts, folder):
            # they change on every run, so the same command would publish them again each time
            return self.refusal('extra', '--extra must not hold the log or the receipts folder')
        found = []
        for top, dirs, names in os.walk(str(folder), onerror=walk_error):
            for name in sorted(dirs + names):
                if os.path.islink(os.path.join(top, name)):
                    return self.refusal('extra', '%s is a symlink' % Path(top, name).relative_to(folder).as_posix())
            found += [Path(top, name) for name in names if Path(top, name).is_file()]
        found.sort()
        rels = [path.relative_to(folder).as_posix() for path in found]
        if not rels:
            return self.refusal('extra', 'there are no files under --extra')
        for rel in rels:
            if rel.split('/')[0] in base.RECORDS:           # a file below status.json/ would collide with the record too
                return self.refusal('extra', '%s would land on the run record %s' % (rel, rel.split('/')[0]))
            if rel.split('/')[0].startswith('step-'):
                return self.refusal('extra', '%s would land inside a step folder' % rel)
        targets = ['%s/%s' % (self.args.prefix, rel) for rel in rels]
        if self.path_hit(targets):
            return self.refusal('extra', 'a path to publish contains a private string')
        snapshot = [path.read_bytes() for path in found]           # one read; these bytes are what goes up
        expected = {target: dict(bytes=len(data), sha256=sha256(data), data=data) for target, data in zip(targets, snapshot)}
        # The receipt is named after the paths in the repository and the contents, so other files get a new receipt.
        lines = ''.join('%s %s\n' % (target, expected[target]['sha256']) for target in sorted(expected))
        item = 'extra-%s' % sha256(lines.encode('utf-8'))[:12]
        for rel, data in zip(rels, snapshot):
            if base.private_in_bytes(data, self.needles) is not None:
                return self.refusal(item, '%s contains a private string' % rel, marker=True)
        return self.commit_files(item, self.args.prefix, expected, 'Add %d files to %s' % (len(expected), self.args.prefix), {})

    def hub_readme(self):
        """(head commit, SHA-256 of README.md at that commit, or None when there is none)."""
        head = self.api.repo_info(self.args.repo, repo_type='model').sha
        if not self.api.get_paths_info(self.args.repo, ['README.md'], repo_type='model'):
            return head, None
        local = self.api.hf_hub_download(repo_id=self.args.repo, filename='README.md', repo_type='model', revision=head)
        return head, sha256(Path(local).read_bytes())

    def publish_root_readme(self, path, expect):
        if not path.is_file():
            return self.refusal('root README', '--root-readme is not a file')
        data = path.read_bytes()
        digest = sha256(data)
        item = 'root-readme-%s' % digest[:12]
        if base.private_in_bytes(data, self.needles) is not None:
            return self.refusal(item, '%s contains a private string' % path.name, marker=True)
        expected = {'README.md': dict(bytes=len(data), sha256=digest, data=data)}

        def guard():
            # Checked even when the Hub has FILE already: a receipt must never record an expected hash nobody checked.
            head, current = self.hub_readme()
            if current != expect:
                if current is None:
                    found = 'there is no README.md on the Hub'
                elif current == digest:
                    found = 'the README.md on the Hub is already the --root-readme file (SHA-256 %s)' % current
                else:
                    found = 'the README.md on the Hub has SHA-256 %s' % current
                return None, '%s, not the expected %s, so it was left alone' % (found, expect)
            return head, None                   # the commit fails if anyone commits after this check

        return self.commit_files(item, 'README.md', expected, 'Replace the root README', dict(expected_root_sha256=expect), guard=guard)

    # ---- one run -----------------------------------------------------------------------------
    def part(self, label, call):
        try:
            state, detail = call()
        except Exception as error:      # network or Hub trouble: say so and go on with the next part
            state, detail = 'error', '%s: %s' % (type(error).__name__, str(error)[:300])
            self.log('error', item=label, why=detail)
        self.log('outcome', item=label, state=state, detail=detail)
        say('%s: %s: %s' % (label, SAID[state], detail))
        return state

    def finish(self, states):
        published = sum(state in ('published', 'already') for state in states)
        refused = sum(state in ('refused', 'failed', 'error') for state in states)
        would = states.count('would')
        self.log('finished', published=published, refused=refused, would=would)
        if self.args.dry_run:
            say('dry run: %d parts would be published' % would)
        say(result_line(published, refused))
        return 4 if 'error' in states else (3 if refused else 0)

    def publish(self):
        args = self.args
        parts = [(step_label(value), lambda value=value: self.publish_step(value)) for value in ordered_steps(args.steps)]
        if args.records:
            parts.append(('records', self.publish_records))
        if args.extra:
            parts.append(('extra', lambda: self.publish_extra(Path(args.extra))))
        if args.root_readme:
            parts.append(('root README', lambda: self.publish_root_readme(Path(args.root_readme), args.expect_root_sha256)))
        self.log('started', parts=[label for label, _ in parts], dry_run=args.dry_run)
        if args.steps or args.records:
            problem = quiet_problem(self.run, args.settle)
            if problem:
                why = 'the run folder is not quiet (%s), so nothing was uploaded' % problem
                self.log('refused', item='run folder', why=why)
                for label, _ in parts:
                    self.log('outcome', item=label, state='refused', detail=why)
                    say('%s: refused: %s' % (label, why))
                return self.finish(['refused'] * len(parts))
        self.states = []                # kept as they come, so an error that escapes still gets a RESULT line
        for label, call in parts:
            self.states.append(self.part(label, call))
        return self.finish(self.states)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--run', required=True, help='the run folder (read only)')
    parser.add_argument('--repo', required=True, help='Hugging Face model repository, USER/REPO')
    parser.add_argument('--prefix', required=True, help='folder inside the repository')
    parser.add_argument('--receipts', required=True, help="the looping uploader's receipts folder, outside the run folder")
    parser.add_argument('--log', required=True, help='append one JSON line per event to this file (outside the run folder)')
    parser.add_argument('--steps', nargs='+', action='extend', default=[], metavar='N',
                        help='publish these step-NNNNNN folders, even weights-only ones newer than the newest full restart')
    parser.add_argument('--records', action='store_true', help='publish the four record files, whatever stage status.json names')
    parser.add_argument('--extra', metavar='DIR', help='publish every regular file under DIR, under the prefix')
    parser.add_argument('--root-readme', metavar='FILE', help="replace the repository's root README.md with FILE")
    parser.add_argument('--expect-root-sha256', metavar='HEX', help='the SHA-256 the README.md on the Hub must have now')
    parser.add_argument('--settle', type=float, default=120,
                        help='seconds status.json and events.jsonl must be unchanged for --steps and --records')
    parser.add_argument('--private', nargs='+', action='extend', default=[], metavar='STRING',
                        help='more strings that must not appear in any published file or path; '
                             'the account name and the home directory are always searched for')
    parser.add_argument('--dry-run', action='store_true', help='check everything and list what would be published; upload nothing')
    args = parser.parse_args(argv)
    if (args.root_readme is None) != (args.expect_root_sha256 is None):
        parser.error('--root-readme and --expect-root-sha256 must be given together')
    if args.expect_root_sha256 is not None:
        args.expect_root_sha256 = args.expect_root_sha256.lower()
        if not HEX.fullmatch(args.expect_root_sha256):
            parser.error('--expect-root-sha256 must be 64 hex digits')
    if not (args.steps or args.records or args.extra or args.root_readme):
        parser.error('name at least one part: --steps, --records, --extra or --root-readme')
    if any(part in ('', '.', '..') for part in args.prefix.split('/')):
        parser.error('--prefix must be a plain relative folder, such as online-regret-20k')
    args.private = [getpass.getuser(), str(Path.home())] + [value for value in args.private if value]
    return args


def main(argv=None, api=None):
    args = parse_args(argv)
    run = Path(args.run)
    problem = None
    if not run.is_dir():
        problem = '--run is not a folder'
    elif base.inside(args.receipts, run):
        problem = 'the receipts folder must live outside the run folder'
    elif base.inside(args.log, run):
        problem = 'the log must live outside the run folder'
    else:
        try:
            open(args.log, 'a').close()         # a log that cannot be written would only fail later, after an upload
        except OSError as error:
            problem = 'the log cannot be written (%s)' % type(error).__name__      # the message would show the path
    if problem is None:
        try:
            if api is None:
                from huggingface_hub import HfApi
                api = HfApi()
            publisher = TailPublisher(api, args)
        except SystemExit as error:          # the looping uploader's own refusals
            problem = str(error)
        except Exception as error:
            say('ERROR: %s: %s' % (type(error).__name__, str(error)[:300]))
            say(result_line(0, count_parts(args)))
            return 4
    if problem is not None:
        say('command: refused: %s; nothing was done' % problem)
        say(result_line(0, count_parts(args)))
        return 3
    try:
        return publisher.publish()
    except Exception as error:
        why = '%s: %s' % (type(error).__name__, str(error)[:300])
        try:
            publisher.log('error', item='run', why=why)
        except Exception:
            pass                            # the log may be what failed; stdout still gets the lines
        say('ERROR: %s' % why)
        published = sum(state in ('published', 'already') for state in publisher.states)
        say(result_line(published, count_parts(args) - published - publisher.states.count('would')))
        return 4


if __name__ == '__main__':
    sys.exit(main())
