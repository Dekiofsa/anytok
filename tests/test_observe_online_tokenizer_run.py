import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import observe_online_tokenizer_run as observer


def reply(status, queue_lines, size, events):
    text = '' if status is None else json.dumps(status)
    return ('###STATUS\n%s\n###QUEUE\n%s\n###SIZE\n%d\n###EVENTS\n' % (text, '\n'.join(queue_lines), size)).encode() + events


def train_row(step):
    return (json.dumps(dict(stage='train', step=step, result=dict(step=step))) + '\n').encode()


def test_remote_command_only_reads():
    command = observer.remote_command('/gpfs/scrubbed/me/run folder', 120, 'anytok-online-regret')
    assert "'/gpfs/scrubbed/me/run folder'/status.json" in command
    assert 'tail -c +121 ' in command and 'squeue -h -u "$USER" -n anytok-online-regret' in command
    for word in ('sbatch', 'scancel', 'scontrol', 'rm ', 'mv ', 'cp ', '>', 'touch', 'kill'):
        assert word not in command.replace('2>/dev/null', '')


def test_parse_poll_splits_sections_and_keeps_event_bytes():
    events = train_row(7) + b'{"stage": "tra'
    raw = reply(dict(stage='train', step=7), ['535900|RUNNING|1:02:03|1-00:00:00|2026-11-28T15:00:00|g011',
                                               '535901|PENDING|0:00|1-00:00:00|N/A|(Dependency)'], 4321, events)
    status, jobs, size, chunk = observer.parse_poll(raw)
    assert status == dict(stage='train', step=7) and size == 4321 and chunk == events
    assert [job['id'] for job in jobs] == ['535900', '535901'] and jobs[0]['state'] == 'RUNNING' and jobs[1]['reason'] == '(Dependency)'
    whole, rows = observer.complete_rows(chunk)
    assert whole == train_row(7) and [row['step'] for row in rows] == [7]


def test_parse_poll_tolerates_a_missing_or_half_written_status():
    assert observer.parse_poll(reply(None, [], -1, b''))[0] is None
    raw = b'###STATUS\n{"stage": "tr\n###QUEUE\n###SIZE\n0\n###EVENTS\n'
    assert observer.parse_poll(raw)[0] is None
    with pytest.raises(ValueError):
        observer.parse_poll(b'Connection closed')


def test_replays_detects_a_step_that_arrives_again():
    rows = [json.loads(train_row(step)) for step in (5, 6)]
    assert not observer.replays(rows, 4)
    assert observer.replays(rows, 5)
    assert observer.replays([json.loads(train_row(3)), json.loads(train_row(3))], None)
    assert not observer.replays([dict(stage='stopped', step=3)], 9)


def test_compose_status_covers_queue_work_stop_and_stall():
    running = [dict(id='1', state='RUNNING', elapsed='0:10', limit='1-00:00:00', start='x', reason='g001')]
    pending = [dict(id='2', state='PENDING', elapsed='0:00', limit='1-00:00:00', start='N/A', reason='(Priority)')]
    queued = observer.compose_status(None, pending, 0, 'now')
    assert queued['stage'] == 'Queued' and queued['completed'] == 0 and queued['total'] == 20000 and 'state' not in queued
    working = observer.compose_status(dict(stage='train', step=900, total=20000, workers=[dict(id='1')]), running, 0, 'now')
    assert working['completed'] == 900 and 'state' not in working and working['workers'] == [dict(id='1')]
    # No job for fewer polls than the threshold: not yet called a failure.
    assert 'state' not in observer.compose_status(dict(stage='train', step=900), [], observer.STALLED_POLLS - 1, 'now')
    stalled = observer.compose_status(dict(stage='train', step=900, workers=[dict(id='1')]), [], observer.STALLED_POLLS, 'now')
    assert stalled['state'] == 'failed' and 'no job is running' in stalled['error'] and stalled['workers'] == []
    stopped = observer.compose_status(dict(stage='stopped', step=19700), pending, 9, 'now')
    assert stopped['state'] == 'stopped' and stopped['note'] == 'The next job is queued.'
    done = observer.compose_status(dict(stage='complete', step=20000), [], 9, 'now')
    assert 'state' not in done and done['completed'] == 20000


def test_verdict_exit_codes():
    args = SimpleNamespace(exit_at_step=500, exit_when_idle=True)
    view = lambda **fields: dict(dict(stage='train', step=10, total=20000, queue=[1]), **fields)
    assert observer.verdict(view(), args, True) is None
    assert observer.verdict(view(stage='complete', step=20000), args, True) == 0
    assert observer.verdict(view(state='failed'), args, True) == 2
    assert observer.verdict(view(step=500), args, True) == 10
    assert observer.verdict(view(queue=[]), args, True) == 11
    assert observer.verdict(view(queue=[]), args, False) is None
    assert observer.verdict(view(step=900, queue=[]), SimpleNamespace(exit_at_step=None, exit_when_idle=False), True) is None


def test_mirror_appends_rows_restarts_after_a_rollback_and_reports_lost_contact(tmp_path, monkeypatch):
    monkeypatch.setattr(observer, 'find_socket', lambda pattern: 'socket')
    args = observer.parse_args(['--host', 'me@cluster', '--remote-run', '/run', '--local-state', str(tmp_path),
                                '--max-ssh-failures', '2', '--exit-at-step', '3'])
    mirror = observer.Mirror(args)
    running = ['9|RUNNING|0:01|1-00:00:00|x|g001']
    replies = iter([
        reply(dict(stage='train', step=1, total=20000), running, 60, train_row(1) + b'{"stage": "train", "st'),
        reply(dict(stage='train', step=2, total=20000), running, 60, train_row(2)),
        None,
        reply(dict(stage='train', step=2, total=20000), running, 60, train_row(2)),
    ])
    monkeypatch.setattr(mirror, 'ssh', lambda: next(replies))
    assert mirror.poll() is None
    assert mirror.events.read_bytes() == train_row(1) and mirror.offset == len(train_row(1))
    assert json.loads((tmp_path / 'status.json').read_text())['completed'] == 1
    assert mirror.poll() is None
    assert mirror.events.read_bytes() == train_row(1) + train_row(2) and mirror.last_train_step == 2
    assert mirror.poll() is None and mirror.failures == 1          # one missed reply is tolerated
    assert mirror.poll() is None                                    # step 2 arrives again: start the mirror over
    assert not mirror.events.exists() and mirror.offset == 0 and len(list(tmp_path.glob('events.before-*.jsonl'))) == 1
    lines = [json.loads(line) for line in (tmp_path / 'observer.log').read_text().splitlines()]
    assert [line['event'] for line in lines] == ['poll', 'poll', 'no reply', 'event log restarted']
    monkeypatch.setattr(mirror, 'ssh', lambda: None)
    assert mirror.poll() is None and mirror.poll() == 3             # two misses in a row: lost contact
    monkeypatch.setattr(mirror, 'ssh', lambda: reply(dict(stage='train', step=3, total=20000), running, 200,
                                                     train_row(1) + train_row(2) + train_row(3)))
    assert mirror.poll() == 10 and mirror.last_train_step == 3
