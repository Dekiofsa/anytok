#!/usr/bin/env python3
"""Read-only mirror of the online tokenizer run's status and event log from Tillicum.

Every --interval seconds this runs ONE ssh command through an existing SSH master
connection (BatchMode, so it never prompts). The command only reads: the run's
status.json, the new bytes of its events.jsonl, and squeue. Locally it writes

  <local-state>/status.json   atomically, for the dashboard's progress_json adapter
  <local-state>/events.jsonl  every event row of the run, appended as they arrive
  <local-state>/observer.log  one JSON line per poll

It never submits, cancels or signals a job and never writes on the cluster.

Exit codes
   0  the run reports stage "complete" at the last update
   2  the run failed, or it reports work in progress while no job is running
   3  lost contact with the cluster (--max-ssh-failures polls in a row)
  10  the update named by --exit-at-step was reached
  11  --exit-when-idle: a job of this run was seen and none is queued or running now

Standard library only; Python 3.9 or newer.
"""
import argparse
import glob
import json
import os
import shlex
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOTAL = 20000
MARKS = (b'###STATUS\n', b'###QUEUE\n', b'###SIZE\n', b'###EVENTS\n')
ACTIVE = ('RUNNING', 'COMPLETING', 'CONFIGURING', 'STAGE_OUT', 'SIGNALING')
STALLED_POLLS = 3


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(str(temporary), str(path))


def find_socket(pattern):
    paths = [p for p in glob.glob(os.path.expanduser(pattern)) if stat.S_ISSOCK(os.stat(p).st_mode)]
    if len(paths) != 1:
        raise SystemExit('Expected exactly one SSH control socket matching %s, found %d' % (pattern, len(paths)))
    return paths[0]


def remote_command(run, offset, job_name):
    """One read-only command: status, queue, size of the event log, and its bytes after offset."""
    folder = shlex.quote(run)
    return ('echo "###STATUS"; cat {f}/status.json 2>/dev/null; echo; '
            'echo "###QUEUE"; squeue -h -u "$USER" -n {j} -o "%i|%T|%M|%l|%S|%R" 2>/dev/null; '
            'echo "###SIZE"; stat -c %s {f}/events.jsonl 2>/dev/null || echo -1; '
            'echo "###EVENTS"; tail -c +{o} {f}/events.jsonl 2>/dev/null | head -c 4000000'
            ).format(f=folder, j=shlex.quote(job_name), o=int(offset) + 1)


def parse_poll(raw):
    """Split the command's output into (status dict or None, job dicts, event-log size, new event bytes)."""
    positions = []
    start = 0
    for mark in MARKS:
        index = raw.find(mark, start)
        if index < 0:
            raise ValueError('Unexpected reply from the cluster')
        positions.append(index)
        start = index + len(mark)
    status_text = raw[positions[0] + len(MARKS[0]):positions[1]].strip()
    queue_text = raw[positions[1] + len(MARKS[1]):positions[2]].decode('utf-8', 'replace')
    size_text = raw[positions[2] + len(MARKS[2]):positions[3]].strip()
    events = raw[positions[3] + len(MARKS[3]):]
    status = None
    if status_text:
        try:
            status = json.loads(status_text.decode('utf-8'))
        except ValueError:
            status = None   # read while it was being replaced; the next poll gets it
    jobs = []
    for line in queue_text.splitlines():
        parts = line.strip().split('|')
        if len(parts) == 6:
            jobs.append(dict(id=parts[0], state=parts[1], elapsed=parts[2], limit=parts[3], start=parts[4], reason=parts[5]))
    try:
        size = int(size_text)
    except ValueError:
        size = -1
    return status, jobs, size, events


def complete_rows(chunk):
    """Return (bytes of whole lines, parsed rows); a trailing partial line is left for the next poll."""
    end = chunk.rfind(b'\n') + 1
    whole = chunk[:end]
    rows = []
    for line in whole.splitlines():
        if line.strip():
            rows.append(json.loads(line.decode('utf-8')))
    return whole, rows


def replays(rows, last_train_step):
    """True when a new training row repeats or precedes a step already mirrored (a resume rolled the log back)."""
    for row in rows:
        if row.get('stage') == 'train':
            if last_train_step is not None and row.get('step', 0) <= last_train_step:
                return True
            last_train_step = row.get('step', 0)
    return False


def compose_status(status, jobs, stalled_polls, now):
    """The dashboard's view: the run's own status plus what the queue says."""
    running = [job for job in jobs if job['state'] in ACTIVE]
    pending = [job for job in jobs if job['state'] == 'PENDING']
    out = dict(status or {})
    out.setdefault('total', TOTAL)
    if status is None:
        out.update(stage='Queued' if pending else ('Starting' if running else 'Waiting for the first job'), step=0, workers=[])
    step = out.get('step') if isinstance(out.get('step'), int) else 0
    out['step'] = step
    out['completed'] = step
    out['mirrored_at_utc'] = now
    out['queue'] = jobs
    stage = out.get('stage')
    if stage in ('stopped', 'failed'):
        out['state'] = stage
        if stage == 'stopped' and pending:
            out['note'] = 'The next job is queued.'
    elif status is not None and stage != 'complete' and not running and stalled_polls >= STALLED_POLLS:
        out['state'] = 'failed'
        out['error'] = 'The run reports stage %r at update %d, but no job is running. It was stopped hard or lost its node.' % (stage, step)
        out['workers'] = []
    return out


def verdict(view, args, seen_job):
    """Exit code for this poll, or None to keep watching."""
    if view.get('stage') == 'complete' and view['step'] >= view.get('total', TOTAL):
        return 0
    if view.get('state') == 'failed':
        return 2
    if args.exit_at_step is not None and view['step'] >= args.exit_at_step:
        return 10
    if args.exit_when_idle and seen_job and not view['queue']:
        return 11
    return None


class Mirror:
    def __init__(self, args):
        self.args = args
        self.local = Path(args.local_state)
        self.local.mkdir(parents=True, exist_ok=True)
        self.events = self.local / 'events.jsonl'
        self.offset = self.events.stat().st_size if self.events.exists() else 0
        self.last_train_step = None
        if self.events.exists():
            for line in self.events.read_bytes().splitlines():
                if line.strip():
                    row = json.loads(line.decode('utf-8'))
                    if row.get('stage') == 'train':
                        self.last_train_step = row.get('step', 0)
        self.failures = 0
        self.stalled = 0
        self.idle = 0
        self.seen_job = False
        self.socket = find_socket(args.control_path)

    def log(self, **fields):
        with (self.local / 'observer.log').open('a') as stream:
            stream.write(json.dumps(dict(at_utc=utc_now(), **fields), sort_keys=True) + '\n')

    def ssh(self):
        command = ['ssh', '-o', 'ControlPath=' + self.socket, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
                   self.args.host, remote_command(self.args.remote_run, self.offset, self.args.job_name)]
        try:
            done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        except subprocess.TimeoutExpired:
            return None
        return done.stdout if done.returncode == 0 else None

    def restart_events(self, why):
        if self.events.exists():
            self.events.rename(self.local / ('events.before-%s.jsonl' % utc_now().replace(':', '').replace('+0000', 'Z')))
        self.offset, self.last_train_step = 0, None
        self.log(event='event log restarted', why=why)

    def poll(self):
        raw = self.ssh()
        if raw is None:
            self.failures += 1
            self.log(event='no reply', failures=self.failures)
            return 3 if self.failures >= self.args.max_ssh_failures else None
        self.failures = 0
        status, jobs, size, chunk = parse_poll(raw)
        if 0 <= size < self.offset:
            self.restart_events('the cluster log is shorter than the mirror (%d < %d bytes)' % (size, self.offset))
            return None
        whole, rows = complete_rows(chunk)
        if replays(rows, self.last_train_step):
            self.restart_events('a training step arrived again after a resume')
            return None
        if whole:
            with self.events.open('ab') as stream:
                stream.write(whole)
            self.offset += len(whole)
            for row in rows:
                if row.get('stage') == 'train':
                    self.last_train_step = row.get('step', 0)
        running = any(job['state'] in ACTIVE for job in jobs)
        self.seen_job = self.seen_job or bool(jobs)
        working = status is not None and status.get('stage') not in ('stopped', 'failed', 'complete')
        self.stalled = self.stalled + 1 if working and not running else 0
        self.idle = self.idle + 1 if not jobs else 0
        view = compose_status(status, jobs, self.stalled, utc_now())
        atomic_json(self.local / 'status.json', view)
        code = verdict(view, self.args, self.seen_job and self.idle >= 2)
        self.log(event='poll', stage=view.get('stage'), step=view['step'], state=view.get('state'),
                 jobs=['%s %s %s' % (job['id'], job['state'], job['elapsed']) for job in jobs],
                 new_rows=len(rows), exit=code)
        return code

    def run(self):
        while True:
            code = self.poll()
            if code is not None:
                return code
            time.sleep(self.args.interval)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--host', required=True, help='user@host of the cluster login node')
    parser.add_argument('--control-path', default='~/.ssh/cm-tillicum-*',
                        help='SSH ControlPath socket; a glob must match exactly one socket')
    parser.add_argument('--remote-run', required=True, help='the run folder on the cluster (the launcher\'s --output)')
    parser.add_argument('--job-name', default='anytok-online-regret', help='Slurm job name of the run\'s jobs')
    parser.add_argument('--local-state', default=str(ROOT / 'modal_results' / 'online_tokenizer_regret_20k'))
    parser.add_argument('--interval', type=float, default=60)
    parser.add_argument('--max-ssh-failures', type=int, default=5)
    parser.add_argument('--exit-at-step', type=int, default=None, help='exit 10 once this update is committed')
    parser.add_argument('--exit-when-idle', action='store_true', help='exit 11 once no job of the run is queued or running')
    return parser.parse_args(argv)


def main(argv=None):
    return Mirror(parse_args(argv)).run()


if __name__ == '__main__':
    sys.exit(main())
