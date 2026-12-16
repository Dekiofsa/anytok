"""Tests of the tuning-regret kit (hyak/online-tuning-regret/), part 3: the run check, the pilot-value check, the
submit helper, the batch file and the upload starter.

No GPU, no torch and no cluster. The run check reads stand-in run folders whose rows are Online-RL's own first
updates (from the published log on this machine; skipped loudly where it is missing) with the tuning-regret
fields a book of tuning_regret.py writes; its replay runs a stand-in policy with the real launcher's propose().
The shell scripts run against stand-in Slurm, git, quota, flock and Python commands.
"""

import ast
import copy
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import textwrap
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / 'hyak' / 'online-tuning-regret'
FROM_SCRATCH = ROOT / 'hyak' / 'online-from-scratch'
EVENTS = ROOT / 'modal_results' / 'online_tokenizer_regret_20k' / 'events.jsonl'
LAUNCHER = ROOT / 'modal_results' / 'worktrees' / 'online-regret' / 'scripts' / 'run_online_tokenizer_training.py'
UPLOADER = ROOT / 'scripts' / 'upload_online_run_checkpoints.py'
REFERENCE = json.loads((KIT / 'online-run-config.json').read_text())
PART_3 = ('online_tuning_regret.sbatch', 'submit_tuning_regret.sh', 'check_tuning_regret_run.py', 'check_pilot_values.py',
          'start_upload_tuning_regret.sh')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load(KIT / 'check_tuning_regret_run.py', 'tuning_regret_check_under_test')
tr = check.tr
WRAPPER_SHA = check.wrapper.file_sha256(KIT / 'run_online_tuning_regret.py')
MODULE_SHA = check.wrapper.file_sha256(KIT / 'tuning_regret.py')


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else Path(data).read_bytes()).hexdigest()


def script(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('#!/bin/bash\n' + textwrap.dedent(body).strip() + '\n')
    path.chmod(0o755)
    return path


_CACHE = {}


def online_rows():
    if 'online' not in _CACHE:
        if not EVENTS.is_file():
            pytest.skip(f'SKIPPED, NOT TESTED: Online-RL\'s published log ({EVENTS.relative_to(ROOT)}) is not present here')
        _CACHE['online'] = tr.training_rows(EVENTS)
    return _CACHE['online']


# ---------------------------------------------------------------------------------------------------------
# Stand-in run folders: Online-RL's first updates with the rows a tuning-regret book writes


DROPS = ({'10': 0.004}, {'10': 0.0004, '25': 0.0015}, {'10': 0.0002, '25': 0.0006}, {'10': -0.0001, '25': -0.0003})
WRAPS_FROM = 3            # the fourth measurement is the first whose text was drawn after web-hi wrapped


def measured(update, wanted):
    """What measure.measure returns for one measurement with these drops (the readings make them exactly)."""
    readings = {'0': 0.9}
    readings.update({key: 0.9 - value for key, value in wanted.items()})
    drops = {key: readings['0'] - readings[key] for key in wanted}
    stopped_at = 10 if drops['10'] >= tr.STOP_DROP_BPB else 25
    steps = [dict(step=i, batch=i - 1, transferred_nats=2.0 - i / 100, gap_bpb=0.05, lexical_loss=1.7, gradient_norm=20.,
                  hn_lr=tr.tuning_learning_rate(update, i), paired_batch_sha256=f'pairs-{update}-{i}')
             for i in range(1, stopped_at + 1)]
    return dict(readings=readings, drops=drops, stopped_at=stopped_at, steps=steps,
                seconds=dict(total=30.0, steps=25.0), examples=2048, rejected_examples=0, scored_bytes=1_000_000,
                skipped_tuning_batches=0, unused_text_error=None, copied_gib=1.4,
                memory=dict(allocated_gib=86.4 + update / 1000, reserved_gib=110.0))


def proof():
    return dict(dict.fromkeys(check.PROOF_CHECKS, True), passed=True, tensors=400, checksummed=900,
                before_sha256='a' * 64, after_sha256='a' * 64, seconds=1.2)


def extra(update, row, stopped_at):
    return dict(tokenizer_sha256=row['tokenizer_sha256'], vocab_size=row['settings']['vocab_size'], base_updates=stopped_at,
                held_back_paired_sha256=f'held-back-{update}', rebuild=dict.fromkeys(check.REBUILD_CHECKS, True),
                proof=proof(), wrapper_seconds=dict(all=40.0 + update / 100, rebuild=1.3, proof=1.2))


def build_rows(count, *, smoke=False):
    """The rows of updates 1..count, the book's state after every update and the measured updates in order."""
    online = online_rows()
    book = tr.RegretBook()
    rows, states, measurements = [], {0: book.state_dict()}, []
    for update in range(1, count + 1):
        base = copy.deepcopy(online[update])
        if smoke:
            base['settings'] = dict(mixture=dict.fromkeys(base['settings']['mixture'], 1.), vocab_size=128000,
                                    pretokenizer='no-regex', seed=71)
            base['policy_advantage_bpb'] = None
        kind = tr.row_kind(base)
        book.begin(update)
        if book.due(kind, update):
            result = measured(update, DROPS[len(measurements) % len(DROPS)])
            cursor = book.tuning['cursor']
            tuning = dict(first=cursor, used=result['stopped_at'], skipped=0, handed=35, drawn=cursor + 35,
                          carry=35 - result['stopped_at'], sha256=f'tuning-{update}',
                          wrapped_buckets=['web-hi'] if len(measurements) >= WRAPS_FROM else [])
            book.store(kind, update, tr.measurement_record(result, update=update, kind=kind, tuning=tuning,
                                                           extra=extra(update, base, result['stopped_at'])))
            measurements.append(update)
        paid = book.pay(kind, update)
        if not smoke:
            book.take_pay(paid)
        fields = book.finish(update, smoke=smoke)
        fields['regret_text'] = dict(raw_equal_online=True, horizon=None, names_equal=True, seed_equal=True,
                                     run_lead_bytes=5_000_000 - update, run_lead_bucket='web-hi')
        rows.append(json.loads(json.dumps(dict(base, **fields), allow_nan=False)))
        states[update] = book.state_dict()
    return rows, states, measurements


def write_run(run, rows, *, stops=(73,), smoke=False, config=None, final=None):
    """A folder as the launcher and the wrapper leave it: stopped at each stop and resumed from its full save,
    stopped (or complete) at the last row."""
    run.mkdir(parents=True, exist_ok=True)
    stored = config or tr.to_tuning_regret(dict(REFERENCE, smoke=smoke), REFERENCE, WRAPPER_SHA, MODULE_SHA)
    (run / 'run-config.json').write_text(json.dumps(stored, indent=2, sort_keys=True) + '\n')
    last = rows[-1]['step']
    final = final or ('complete' if smoke or last == tr.TOTAL_UPDATES else 'stopped')
    moment = [1_765_600_000.0]

    def at():
        moment[0] += 10.0
        from datetime import datetime, timezone
        return datetime.fromtimestamp(moment[0], timezone.utc).isoformat()

    lines = [dict(at_utc=at(), stage='Loading Uniform student and optimizer', step=0)]
    for row in rows:
        lines.append(dict(at_utc=at(), stage='train', step=row['step'], result=row))
        if row['step'] in stops and row['step'] != last:
            lines.append(dict(at_utc=at(), stage='stopped', step=row['step']))
            lines.append(dict(at_utc=at(), stage='Loading Uniform student and optimizer', step=row['step']))
    lines.append(dict(at_utc=at(), stage=final, step=last))
    (run / 'events.jsonl').write_text(''.join(json.dumps(line) + '\n' for line in lines))
    (run / 'status.json').write_text(json.dumps(dict(stage=final, step=last)))
    if not smoke:
        full = {*[step for step in stops if step < last], last, *range(2000, last + 1, 2000)}
        for step in sorted({*range(500, last + 1, 500), *full}):
            folder = run / f'step-{step:06d}'
            folder.mkdir(exist_ok=True)
            for name in ('manifest.json', 'policy.pt', 'lm.pt') + (('state.pt', 'optimizer.pt') if step in full else ()):
                (folder / name).write_text('')
    wanted = [1] if smoke else [prefix for prefix in REFERENCE['milestones'] if prefix <= last]
    if wanted:
        gaps = {row['step']: row['gap_bpb'] for row in rows}
        winner = lambda prefix: -max((gaps[step], -step) for step in gaps if step <= prefix)[1]
        (run / 'milestones.json').write_text(json.dumps([dict(prefix=prefix, student_step=20000 + prefix,
                                                              winner=dict(step=winner(prefix))) for prefix in wanted]))
    return run


COUNT = 130


@pytest.fixture
def bench(tmp_path):
    rows, states, measurements = build_rows(COUNT)
    run = write_run(tmp_path / 'tuning-regret-rehearsal', rows)
    return types.SimpleNamespace(rows=rows, states=states, measurements=measurements, run=run, tmp=tmp_path)


def verdict(capsys, run, *extra_arguments, last=COUNT):
    status = check.main([str(argument) for argument in ['--run', run, '--expect-last', last, '--online-events', EVENTS,
                                                        *extra_arguments]])
    return status, json.loads(capsys.readouterr().out)


def failed_with(summary, words):
    return any(words in failure for failure in summary['failures'])


def rewrite(bench, change, **options):
    rows = copy.deepcopy(bench.rows)
    changed = change(rows)
    shutil.rmtree(bench.run)
    write_run(bench.run, rows if changed is None else changed, **options)


def test_the_pinned_digests_are_online_rls_log():
    rows = online_rows()
    failures = []
    assert check.load_online(EVENTS, failures) is not None and failures == []
    assert check.ONLINE_LEARNING_RATES_DIGEST.startswith('d88b6aec') and check.ONLINE_FIRST_PROPOSALS_DIGEST.startswith('41f4ac3d')
    assert check.ONLINE_FIRST_FORWARD_DIGEST == check.content_digest([check.forward(rows[1])])
    assert check.FORWARD_FIELDS == ('gap_bpb', 'raw_bpb', 'canonical_bpb', 'transferred_nats', 'canonical_nats')
    assert check.ONLINE_RAW_BATCHES_DIGEST == 'f182182cb91ce67fd25e2769623769f81a4c6ded3454426ce77e61eb6d937d3e'
    assert len(check.PROPOSAL_FIELDS) == 14
    # Online-RL's rates are the closed form at 20,000 + update - 1 within 1e-12 (exactly at most updates)
    summary = check.check_learning_rates(rows, rows, [])
    assert summary['equal_to_online_rl'] and summary['largest_relative_difference_from_the_closed_form'] < 1e-15


def test_a_sound_rehearsal_folder_passes(bench, capsys):
    assert len(bench.measurements) >= 5
    status, summary = verdict(capsys, bench.run)
    assert status == 0, summary['failures']
    assert summary['passed'] and summary['reported_not_judged'] == []
    assert summary['config'] == dict(wrapper=WRAPPER_SHA, module=MODULE_SHA, smoke=False, reward=tr.REWARD)
    assert summary['progress'] == dict(training_rows=COUNT, starts=2, stops=[73, COUNT], stops_off_the_500_grid=[73, COUNT],
                                       failed_jobs_recovered_from=[], superseded_folder=False, status='stopped')
    assert summary['learning_rates']['equal_to_online_rl']
    assert summary['proposals'] == dict(first_proposal_that_differs_from_online_rl=None,
                                        update_2_forward_largest_relative_difference=0.0)
    assert summary['book']['measurements'] == len(bench.measurements) and summary['book']['horizon'] is None
    assert summary['book']['smallest_lead_of_the_second_stream'] == dict(bytes=5_000_000 - COUNT, update=COUNT, bucket='web-hi')
    assert summary['proofs'] == dict(measured_rows_with_a_passed_proof=len(bench.measurements))
    assert summary['wraps'] == dict(first_measurement_after_each_wrap={'web-hi': bench.measurements[WRAPS_FROM]})
    assert summary['saves'] == dict(step_folders=2, milestone_checks=1)
    reported = summary['reported']
    assert sum(reported['measurements_by_stop'].values()) == len(bench.measurements)
    assert reported['capped_values'] >= 1 and reported['negative_values'] >= 1
    assert [job['first_update'] for job in reported['pace_per_job']] == [1, 74]
    assert summary['checks_not_run'] == ['replay of every proposal (--replay)',
                                         'full saves, replicas and optimizer counters (--weights)']


def test_the_pay_rule_and_the_refresh_rule_are_what_the_rows_show(bench):
    """Every pay is the stored value of its kind by decision D3, and the measured updates are decision D1's."""
    kinds = [row['regret_kind'] for row in bench.rows]
    assert [update for update, _ in tr.measured_updates(kinds)] == bench.measurements
    values = {}
    for row in bench.rows:
        if row['regret_measured']:
            record = row['regret_measurement']
            values[row['regret_kind']] = tr.stored_value(record['drops_bpb'], record['stopped_at'])[0]
            assert record['value_bpb'] == values[row['regret_kind']]
            if record['stopped_at'] == 25:
                assert record['value_bpb'] <= tr.STOP_DROP_BPB
        assert row['regret_pay_bpb'] == values[row['regret_kind']]


def shifted(rows, step, **change):
    rows[step - 1] = dict(rows[step - 1], **change)


def measurement_of(rows, index, change):
    step = [row['step'] for row in rows if row['regret_measured']][index]
    change(rows[step - 1]['regret_measurement'])


def first_paid(rows):
    return next(row['step'] for row in rows if not row['regret_measured'] and row['step'] > 5)


@pytest.mark.parametrize('change, words', [
    (lambda rows: shifted(rows, first_paid(rows), regret_pay_bpb=rows[first_paid(rows) - 1]['regret_pay_bpb'] + 1e-12),
     'bookkeeping: update'),
    (lambda rows: shifted(rows, first_paid(rows), regret_measured=True, regret_reason='age'), 'replayed None'),
    (lambda rows: measurement_of(rows, 1, lambda record: record.update(value_bpb=record['drop_25_bpb'])),
     'is not 0.001'),
    (lambda rows: measurement_of(rows, 0, lambda record: record['proof'].update(numpy_random_equal=False)),
     'a restore proof with a check that is not true'),
    (lambda rows: measurement_of(rows, 0, lambda record: record['proof'].update(after_sha256='b' * 64)),
     'checksums before and after differ'),
    (lambda rows: measurement_of(rows, 2, lambda record: record['rebuild'].update(priors_equal=False)),
     'a rebuilt tokenizer that is not the trained one'),
    (lambda rows: measurement_of(rows, WRAPS_FROM + 1, lambda record: record['tuning'].update(wrapped_buckets=[])),
     'web-hi wrapped earlier but is not listed'),
    (lambda rows: measurement_of(rows, 0, lambda record: record['tuning'].update(wrapped_buckets=['wiki-ja'])),
     'lists a bucket left out of the tuning text'),
    (lambda rows: measurement_of(rows, 1, lambda record: record['tuning'].update(first=0, drawn=35)),
     'did not read the next tuning text'),
    (lambda rows: shifted(rows, 9, regret_text=dict(rows[8]['regret_text'], names_equal=False)), 'bucket-name or seed check'),
    (lambda rows: shifted(rows, 12, raw_batch_sha256='f' * 64, regret_text=dict(rows[11]['regret_text'], raw_equal_online=False)),
     'differs from Online-RL\'s before the horizon'),
    (lambda rows: shifted(rows, 8, hn_lr=rows[7]['hn_lr'] * (1 + 1e-9)), 'not the schedule at position 20,000 + update - 1'),
    (lambda rows: shifted(rows, 8, lm_lr=math.nextafter(rows[7]['lm_lr'], 1.)), 'differ from Online-RL\'s, the first is update 8'),
    (lambda rows: shifted(rows, 3, settings=dict(rows[2]['settings'], seed=1)), 'not the next draw of Random(45)'),
    (lambda rows: shifted(rows, 9, student_step=9), 'student_step other than 20,000 + their update'),
    (lambda rows: shifted(rows, 1, policy_advantage_bpb=0.01), 'the policy advantage at update 1 is 0.01'),
    (lambda rows: shifted(rows, 6, policy_advantage_bpb=None), 'have no policy advantage, the first is update 6'),
    (lambda rows: shifted(rows, 2, paired_batch_sha256='other'), 'update 2: paired_batch_sha256 differs from Online-RL\'s'),
    (lambda rows: shifted(rows, 1, gap_bpb=math.nextafter(rows[0]['gap_bpb'], 1.)),
     'update 1: gap_bpb differs from Online-RL\'s (the measurement before it must leave the run\'s own update as it was)'),
    (lambda rows: shifted(rows, 1, canonical_nats=rows[0]['canonical_nats'] + 1e-6), 'update 1: canonical_nats differs'),
    (lambda rows: rows[:60] + rows[61:], 'row 61 is update 62'),
])
def test_each_fault_in_the_rows_fails_the_check(bench, capsys, change, words):
    rewrite(bench, change)
    status, summary = verdict(capsys, bench.run)
    assert status == 1 and not summary['passed']
    assert failed_with(summary, words), summary['failures']


def test_a_horizon_is_recomputed_and_the_text_may_part_after_it(bench, capsys):
    online = online_rows()

    def part(rows):
        for row in rows[39:]:
            row['regret_text'].update(horizon=40)
        rows[39].update(tokenizer_sha256='mine-40', rejected_examples=1)
        for row in rows[44:]:
            row.update(raw_batch_sha256='moved-' + str(row['step']))
            row['regret_text'].update(raw_equal_online=False)

    rewrite(bench, part)
    status, summary = verdict(capsys, bench.run)
    assert online[40]['rejected_examples'] == 0 and online[40]['tokenizer_sha256'] != 'mine-40'
    assert status == 0, summary['failures']
    assert summary['book']['horizon'] == 40 and summary['book']['first_text_batch_that_differs_from_online_rl'] == 45
    rewrite(bench, lambda rows: (part(rows), [row['regret_text'].update(horizon=None) for row in rows[39:]]) and None)
    status, summary = verdict(capsys, bench.run)
    assert status == 1 and failed_with(summary, 'horizon None, replayed True and 40'), summary['failures']
    # text that leaves Online-RL's one update too early fails
    rewrite(bench, lambda rows: (part(rows), rows[38].update(raw_batch_sha256='moved-39'),
                                 rows[38]['regret_text'].update(raw_equal_online=False)) and None)
    status, summary = verdict(capsys, bench.run)
    assert status == 1 and failed_with(summary, 'update 39: the text differs from Online-RL\'s before the horizon')


def test_config_progress_and_save_faults(bench, capsys):
    run = bench.run
    good = json.loads((run / 'run-config.json').read_text())
    for stored, words in ((REFERENCE, 'not started by the tuning-regret wrapper'),
                          (dict(good, tuning_regret_wrapper='0' * 64), 'another tuning-regret wrapper'),
                          (dict(good, regret_pay=dict(good['regret_pay'], cap_bpb=0.002)), 'regret_pay'),
                          (dict(good, seed=7), 'differs from Online-RL\'s in more than the pay'),
                          (dict(good, smoke=True), 'says smoke True, not False')):
        (run / 'run-config.json').write_text(json.dumps(stored))
        status, summary = verdict(capsys, run)
        assert status == 1 and failed_with(summary, words), (words, summary['failures'])
    (run / 'run-config.json').write_text(json.dumps(good))
    with (run / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(stage='failed', step=COUNT, error='CUDA out of memory')) + '\n')
    status, summary = verdict(capsys, run)
    assert status == 1 and failed_with(summary, 'after its last start, the first says: CUDA out of memory')
    rewrite(bench, lambda rows: None)
    (run / 'status.json').write_text(json.dumps(dict(stage='train', step=COUNT)))
    status, summary = verdict(capsys, run)
    assert status == 1 and failed_with(summary, "not 'stopped' at 130")
    rewrite(bench, lambda rows: None)
    (run / 'step-000073' / 'state.pt').unlink()
    status, summary = verdict(capsys, run)
    assert failed_with(summary, 'step-000073 lacks state.pt') and failed_with(summary, 'a job started at update 73')
    rewrite(bench, lambda rows: None)
    entries = json.loads((run / 'milestones.json').read_text())
    (run / 'milestones.json').write_text(json.dumps([dict(entries[0], student_step=100)]))
    status, summary = verdict(capsys, run)
    assert failed_with(summary, 'the check at 100 is labelled student_step 100, not 20100')
    (run / 'milestones.json').write_text(json.dumps([dict(entries[0], winner=dict(step=1))]))
    status, summary = verdict(capsys, run)
    assert failed_with(summary, 'the check at 100 is not on the tokenizer with the highest gap')
    status, summary = verdict(capsys, run, last=120)
    assert failed_with(summary, 'the last training row is update 130, not 120')


def test_update_2s_forward_numbers_are_reported_not_judged(bench, capsys):
    """Update 2 starts from weights one update on, and the backward is not bit-repeatable: reported only."""
    rewrite(bench, lambda rows: shifted(rows, 2, gap_bpb=rows[1]['gap_bpb'] * (1 + 1e-7)))
    status, summary = verdict(capsys, bench.run)
    assert status == 0, summary['failures']
    assert summary['proposals']['update_2_forward_largest_relative_difference'] == pytest.approx(1e-7, rel=1e-3)


def test_a_damaged_online_rl_log_is_refused(bench, capsys, tmp_path):
    damaged = tmp_path / 'events.jsonl'
    lines = EVENTS.read_text().splitlines()
    last = max(index for index, line in enumerate(lines) if json.loads(line).get('stage') == 'train')
    row = json.loads(lines[last])
    assert row['step'] == 20000
    lines[last] = json.dumps(dict(row, result=dict(row['result'], lm_lr=row['result']['lm_lr'] * 2)))
    damaged.write_text('\n'.join(lines) + '\n')
    status = check.main(['--run', str(bench.run), '--expect-last', str(COUNT), '--online-events', str(damaged)])
    summary = json.loads(capsys.readouterr().out)
    assert status == 1 and failed_with(summary, 'is not Online-RL\'s log: its learning rates do not have the pinned digest')
    lines = EVENTS.read_text().splitlines()
    first = min(index for index, line in enumerate(lines) if json.loads(line).get('stage') == 'train'
                and json.loads(line)['step'] == 1)
    row = json.loads(lines[first])
    lines[first] = json.dumps(dict(row, result=dict(row['result'], canonical_bpb=row['result']['canonical_bpb'] + 1e-9)))
    damaged.write_text('\n'.join(lines) + '\n')
    status = check.main(['--run', str(bench.run), '--expect-last', str(COUNT), '--online-events', str(damaged)])
    summary = json.loads(capsys.readouterr().out)
    assert status == 1 and failed_with(summary, 'its forward numbers of update 1 do not have the pinned digest')


def test_a_smoke_folder(tmp_path, capsys):
    rows, _, measurements = build_rows(1, smoke=True)
    assert measurements == [1]
    run = write_run(tmp_path / 'tuning-regret-smoke', rows, stops=(), smoke=True)
    status, summary = verdict(capsys, run, '--smoke', last=1)
    assert status == 0, summary['failures']
    assert summary['progress']['status'] == 'complete' and summary['saves'] == dict(step_folders=0, milestone_checks=1)
    assert summary['reported']['peak_measurement_gib'] == dict(allocated=86.4, reserved=110.0)
    assert summary['checks_not_run'] == ['replay of every proposal (--replay)',
                                         'full saves, replicas and optimizer counters (--weights)']
    status, summary = verdict(capsys, run, last=1)
    assert status == 1 and failed_with(summary, 'says smoke True, not False')
    (run / 'step-000001').mkdir()
    status, summary = verdict(capsys, run, '--smoke', last=1)
    assert status == 1 and failed_with(summary, 'the smoke folder holds a step folder')
    with pytest.raises(SystemExit):
        check.main(['--run', str(run), '--expect-last', '2', '--online-events', str(EVENTS), '--smoke'])


# ---------------------------------------------------------------------------------------------------------
# The run check: the full saves (stand-in torch files)


class Saves:
    """The bench's full saves as dictionaries; load(path, mmap) returns them."""

    def __init__(self, bench):
        self.bench, self.files = bench, {}
        for step in (73, COUNT):
            self.add(step)

    def wrapped(self, step):
        update = self.bench.measurements[WRAPS_FROM]
        row = self.bench.rows[update - 1]
        return {'web-hi': [row['regret_measurement']['tuning']['first'], update]} if step >= update else {}

    def add(self, step, change=None, counters=None):
        book = copy.deepcopy(self.bench.states[step])
        seeds, data = random.Random(45), random.Random(42)
        for _ in range(step):
            seeds.getrandbits(64)
            data.choices('abc', k=128)
        version, internal, gauss = seeds.getstate()
        tuning = book['tuning']
        start = {'web-en': 0, 'web-hi': 0, 'wiki-zh': 1, 'wiki-ja': 1, 'code': 0}      # as at Uniform's step 20,000
        epochs = dict(start, **{name: start[name] + 1 for name in self.wrapped(step)})
        book.update(stream=dict(cursor=tuning['cursor'], drawn=tuning['drawn'],
                                carry=[[[['web-en', 'text']], 7]] * (tuning['drawn'] - tuning['cursor']),
                                excluded=['wiki-ja', 'wiki-zh'], wrapped=self.wrapped(step), start_epochs=start, rng=None,
                                corpus=dict(cursors={}, epochs=epochs)),
                    replicas=dict(data=data.getstate(), seeds=seeds.getstate()), horizon=None)
        state = dict(step=step, python_rng=data.getstate(),
                     bandit=dict(model={}, optimizer={}, baseline=0.05, seed_rng=(version, list(internal), gauss), regret=book))
        if change:
            change(state)
        folder = self.bench.run / f'step-{step:06d}'
        self.files[folder / 'state.pt'] = state
        self.files[folder / 'optimizer.pt'] = dict(state={index: dict(step=float(value)) for index, value in
                                                          enumerate(counters or [20000 + step, 20000 + step - 2])})

    def load(self, path, mmap):
        return self.files[path]

    def judged(self):
        failures = []
        ordered = [dict(row) for row in self.bench.rows]
        return check.check_saved_states(self.bench.run, ordered, check.wrapper.load_online_text(), self.load, failures), failures


def test_the_full_saves_equal_the_replay_of_the_rows(bench):
    saves = Saves(bench)
    checked, failures = saves.judged()
    assert failures == []
    assert checked == dict(full_saves=2, optimizer_files=2, counters_below_the_update=2)
    for change, counters, words in (
            (lambda state: state['bandit']['regret']['table'][next(iter(state['bandit']['regret']['table']))].update(picks=99),
             None, "the saved book's table is not the replay"),
            (lambda state: state['bandit']['regret'].update(measurements=1), None, "book's measurements is not the replay"),
            (lambda state: state['bandit']['regret'].update(horizon=5), None, 'the saved horizon 5 is not None'),
            (lambda state: state.update(step=72), None, 'state.pt is the state after update 72'),
            (lambda state: state['bandit'].pop('regret'), None, 'has no tuning-regret book'),
            (lambda state: state['bandit']['regret']['replicas'].update(data=random.Random(42).getstate()), None,
             'the bucket-name replica is not the launcher\'s data stream'),
            (lambda state: state['bandit'].update(seed_rng=random.Random(45).getstate()), None, 'the seed replica is not'),
            (lambda state: state['bandit']['regret']['stream'].update(wrapped={'web-hi': [0, 1]}), None,
             'the save\'s wrap positions say'),
            (lambda state: state['bandit']['regret']['stream'].update(excluded=['wiki-ja']), None, 'leaves out'),
            (lambda state: state['bandit']['regret']['stream'].update(carry=[]), None, 'not in step with its book'),
            # the wrap record against the saved corpus reader's own epochs (decision D4)
            (lambda state: state['bandit']['regret']['stream']['corpus']['epochs'].update(code=1), None,
             "its corpus reader shows ['code', 'web-hi'] wrapped since the start, its wrap record names ['web-hi']"),
            (lambda state: state['bandit']['regret']['stream']['corpus']['epochs'].update({'web-hi': 0}), None,
             "its corpus reader shows [] wrapped since the start, its wrap record names ['web-hi']"),
            (lambda state: state['bandit']['regret']['stream']['corpus']['epochs'].update({'wiki-ja': 2}), None,
             'a bucket left out of the tuning text was read'),
            (lambda state: state['bandit']['regret']['stream']['wrapped']['web-hi'].__setitem__(0, 10 ** 6), None,
             'is not at a batch already drawn by update 130'),
            (lambda state: state['bandit']['regret']['stream'].update(corpus={}), None,
             'has no readable epochs of its corpus reader'),
            (None, [40000 + COUNT, 20000 + COUNT], 'reach 40130, not 20,000 + its update (20130)'),
            (None, [COUNT, COUNT], 'reach 130, not 20,000 + its update')):
        saves.add(COUNT, change, counters)
        failures = saves.judged()[1]
        assert any(words in failure for failure in failures), (words, failures)
        saves.add(COUNT)
    assert saves.judged()[1] == []


# ---------------------------------------------------------------------------------------------------------
# The run check: the replay of the proposals, paid the logged pays


class Model:
    def __init__(self):
        self.preference = 0.

    def state_dict(self):
        return dict(preference=[self.preference])

    def draw(self, rng):
        share = min(1., float(rng.random()) + self.preference)
        size = 32000 + int(rng.integers(96001))
        rule = ('regex', 'line256', 'no-regex')[int(rng.integers(3))]
        mixture = dict(web=share, code=1. - share) if size % 5 else dict(code=1.)
        language = dict(web=dict(en=.25, fr=.75)) if 'web' in mixture else {}
        return dict(mixture=mixture, language_mix=language, vocab_size=size, pretokenizer=rule), -share


class PolicyState:
    """The launcher's PolicyState without torch: a baseline and one parameter that moves with the advantage."""

    def __init__(self):
        self.model = Model()
        self.baseline = None
        self.seed_rng = random.Random(45)

    def observe(self, log_prob, reward_bpb):
        advantage = 0. if self.baseline is None else reward_bpb - self.baseline
        self.model.preference += advantage * abs(log_prob)
        self.baseline = reward_bpb if self.baseline is None else .99 * self.baseline + .01 * reward_bpb
        return advantage

    def weights_dict(self):
        return self.model.state_dict()


def launcher_propose():
    """The real launcher's propose(), taken from its source, with the log-probabilities summed without torch."""
    if not LAUNCHER.is_file():
        pytest.skip('SKIPPED, NOT TESTED: Online-RL\'s launcher is not present here')
    tree = ast.parse(LAUNCHER.read_text())
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'propose')
    source = ast.unparse(node)
    assert source.count('torch.stack(log_probs).sum()') == 1
    namespace = {}
    exec(source.replace('torch.stack(log_probs).sum()', 'sum(log_probs)'), namespace)
    return namespace['propose']


class Scorer:
    def __init__(self, step):
        self.step, self.calls, self.accepted = step, 0, None

    def prepare(self, settings, shared):
        self.calls += 1
        if self.step == 4 and self.calls == 1:
            raise ValueError('wiki-hi needs 131,286,328 bytes; this corpus provides 125,000,000')
        self.accepted = dict(settings)
        return 'batch'


def test_the_replay_pays_the_policy_the_logged_pays():
    numpy = pytest.importorskip('numpy')
    module = types.SimpleNamespace(PolicyState=PolicyState, propose=launcher_propose())
    policy, action_rng, training = PolicyState(), numpy.random.default_rng(43), []
    for step in range(1, 13):
        scorer = Scorer(step)
        _, log_prob, rejected = module.propose(scorer, policy, action_rng, None)
        pay = (0.004, 0.001, -0.0002)[step % 3]
        advantage = policy.observe(log_prob, pay)
        training.append((step, dict(settings=scorer.accepted, rejected_settings=rejected, regret_pay_bpb=pay,
                                    gap_bpb=0.3, policy_advantage_bpb=advantage)))
    training = json.loads(json.dumps(training))
    summary = check.replay(module, training, 43)
    assert summary == dict(replayed_draws=13, replayed_updates=12, within_tolerance_before=None, first_difference=None)
    # paid the gap instead of the logged pay, the advantages are not the logged ones
    gap_paid = [[step, dict(row, regret_pay_bpb=row['gap_bpb'])] for step, row in training]
    difference = check.replay(module, gap_paid, 43)['first_difference']
    assert difference['update'] == 2 and difference['kind'] == 'reward'
    failures, reported = [], []
    check.judge_replay(check.replay(module, gap_paid, 43), failures, reported)
    assert len(failures) == 1 and reported == []
    # a share off in the last bits is reported, one far off fails
    for size, last_bits in ((1e-10, True), (1e-6, False)):
        changed = json.loads(json.dumps(training))
        mixture = changed[6][1]['settings']['mixture']
        mixture[next(iter(mixture))] += size
        failures, reported = [], []
        check.judge_replay(check.replay(module, changed, 43), failures, reported)
        assert (len(reported), len(failures)) == ((1, 0) if last_bits else (0, 1))


# ---------------------------------------------------------------------------------------------------------
# The pilot-value check (decision D7)


pilot_script = load(KIT / 'check_pilot_values.py', 'pilot_value_check_under_test')


class Calls(list):
    def note(self, name, *values):
        self.append((name, values))


def stand_in_module(calls, device='NVIDIA H200', version='2.15.0+cu132'):
    torch = types.SimpleNamespace(
        __version__=version, set_num_threads=lambda n: calls.note('set_num_threads', n),
        manual_seed=lambda n: calls.note('manual_seed', n),
        cuda=types.SimpleNamespace(get_device_name=lambda: device, manual_seed_all=lambda n: calls.note('cuda_seed', n)),
        load=lambda path, **options: (calls.note('load', Path(path).name, options), {'state': 'uniform'})[1])

    class Optimizer:
        def __init__(self, groups, **options):
            calls.note('AdamW', tuple(groups), options)

        def load_state_dict(self, state):
            calls.note('load_state_dict', state['state'])

    torch.optim = types.SimpleNamespace(AdamW=Optimizer)

    class Trainer:
        @staticmethod
        def make_optimizer_groups(model, rate):
            return [f'{model} groups at {rate}']

    class Scorer:
        def __init__(self, trainer, inputs, checkpoint, recipe):
            calls.note('JointScorer', inputs.name, checkpoint.name, recipe)
            self.hn, self.lm = 'hn', 'lm'

    return types.SimpleNamespace(
        torch=torch, verify_inputs=lambda inputs, checkpoint: calls.note('verify_inputs', inputs.name, checkpoint.name),
        prepare_code=lambda staged: (calls.note('prepare_code', staged.name), 'code')[1],
        load_trainer=lambda code: (calls.note('load_trainer', code), Trainer)[1], JointScorer=Scorer,
        read=lambda path: (calls.note('read', path.name), 'recipe')[1],
        verify_optimizer=lambda scorer, optimizer: calls.note('verify_optimizer'))


def test_the_pilot_check_loads_uniform_as_the_launcher_does_and_runs_the_wrappers_check(tmp_path):
    calls = Calls()
    run = types.SimpleNamespace(pilot_check=lambda scorer, optimizer, step, corpus: calls.note(
        'pilot_check', type(scorer).__name__, type(optimizer).__name__, step, corpus))
    pilot_script.measure_pilot(stand_in_module(calls), run, tmp_path / 'inputs', tmp_path / 'step-020000', tmp_path / 'work')
    assert [name for name, _ in calls] == ['set_num_threads', 'manual_seed', 'cuda_seed', 'verify_inputs', 'prepare_code',
                                           'load_trainer', 'read', 'JointScorer', 'AdamW', 'load', 'load_state_dict',
                                           'verify_optimizer', 'pilot_check']
    assert calls[8][1] == (('hn groups at 0.0', 'lm groups at 0.0'), dict(betas=(.9, .95), eps=1e-8, fused=True))
    assert calls[9][1] == ('optimizer.pt', dict(map_location='cpu', weights_only=True, mmap=True))
    assert calls[-1][1] == ('Scorer', 'Optimizer', 1, None)
    for module in (stand_in_module(Calls(), device='NVIDIA A100'), stand_in_module(Calls(), version='2.9.0')):
        with pytest.raises(ValueError, match='Expected a Tillicum H200'):
            pilot_script.measure_pilot(module, run, tmp_path, tmp_path, tmp_path)


def test_the_wrappers_pilot_check_is_the_one_called():
    parameters = list(inspect.signature(check.wrapper.Run.pilot_check).parameters)
    assert parameters == ['self', 'scorer', 'optimizer', 'step', 'corpus']
    source = inspect.getsource(check.wrapper.Run.pilot_check)
    assert 'tr.pilot_value_problems' in source and 'self.pilot_done = True' in source
    assert check.wrapper.PILOT_UNIT_SHA256.keys() == {'u00813-O', 'u00166-R'}


def pilot_main(tmp_path, capsys, monkeypatch, measure):
    wrapper = load(KIT / 'run_online_tuning_regret.py', 'wrapper_for_the_pilot_script_test')
    run = types.SimpleNamespace(pilot_done=False)
    monkeypatch.setattr(pilot_script, 'prepare', lambda *arguments: ('module', run))
    monkeypatch.setattr(pilot_script, 'measure_pilot', lambda module, run_, inputs, checkpoint, staged: measure(wrapper, run_))
    report = tmp_path / 'logs' / 'pilot-check-smoke-700001.json'
    status = pilot_script.main(['--launcher', 'L', '--inputs', 'I', '--checkpoint', 'C', '--text-state', 'T', '--units', 'U',
                                '--staged', 'W', '--report', str(report)], wrapper=wrapper)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{')]
    return status, json.loads(report.read_text()), lines, wrapper


def test_the_pilot_check_reports_its_numbers_and_its_verdict(tmp_path, capsys, monkeypatch):
    numbers = {'u00813-O': dict(stopped_at=10, problems=[]), 'u00166-R': dict(stopped_at=25, problems=[]), 'passed': True}

    def passes(wrapper, run):
        wrapper.say(tuning_regret_pilot_check=numbers)
        run.pilot_done = True

    status, report, lines, wrapper = pilot_main(tmp_path, capsys, monkeypatch, passes)
    assert status == 0 and report['passed'] and report['error'] is None and report['tokenizers'] == numbers
    assert lines[-1]['pilot_value_check'] == 'passed' and {'tuning_regret_pilot_check': numbers} in lines
    assert wrapper.say.__name__ == 'say' and wrapper.say.__module__ == wrapper.__name__     # put back

    def fails(wrapper, run):
        wrapper.say(tuning_regret_pilot_check=dict(numbers, passed=False))
        raise ValueError('tuning regret: the measured values are not the pilot\'s: u00166-R: the reading at step 0 is 0.9')

    status, report, lines, _ = pilot_main(tmp_path, capsys, monkeypatch, fails)
    assert status == 1 and not report['passed'] and 'not the pilot\'s' in report['error']
    assert report['tokenizers']['passed'] is False and lines[-1]['pilot_value_check'] == 'failed'


def test_the_pilot_check_refuses_before_measuring_without_the_pinned_units(tmp_path, capsys):
    report = tmp_path / 'report.json'
    status = pilot_script.main(['--launcher', str(LAUNCHER), '--inputs', str(tmp_path), '--checkpoint', str(tmp_path),
                                '--text-state', str(tmp_path / 'state.pt'), '--units', str(tmp_path / 'units'),
                                '--staged', str(tmp_path), '--report', str(report)])
    capsys.readouterr()
    found = json.loads(report.read_text())
    assert status == 1 and 'is not the pilot\'s unit file' in found['error'] and 'text state' in found['error']


# ---------------------------------------------------------------------------------------------------------
# The submit helper, against stand-in Slurm commands


HELPER = KIT / 'submit_tuning_regret.sh'
CODE_FILES = ('run_online_tuning_regret.py', 'tuning_regret.py', 'measure.py', 'tune_probe.py', 'online-run-config.json',
              'online-rl-text.json', 'online_tuning_regret.sbatch', 'submit_tuning_regret.sh', 'check_tuning_regret_run.py',
              'check_pilot_values.py', 'start_upload_tuning_regret.sh')
START_FILES = ('manifest.json', 'lm.pt', 'optimizer.pt', 'hypernet/config.json', 'hypernet/model.safetensors')
SCRUBBED = 'mmfs1 FILESET {used} 1300000 1300000 36 {grace} | 1323981039 0 0 4336 none'
MINE = 'mmfs1 scrubbed USR {used} 102400 112640 0 {grace} | 10234 0 0 0 none'
COMMIT = '384350b4bb1f9dcd7b299ae81fec8d592236d34f'
KEPT = ('ANYTOK_PYTHON', 'ANYTOK_TUNING_REGRET_WRAPPER', 'HF_HUB_OFFLINE', 'HF_HOME', 'PYTHONDONTWRITEBYTECODE',
        'PYTHONNOUSERSITE', 'ANYTOK_PILOT_CHECK', 'ANYTOK_INPUTS', 'ANYTOK_START', 'ANYTOK_TEXT_STATE', 'ANYTOK_PILOT_UNITS',
        'ANYTOK_STAGED', 'ANYTOK_PILOT_REPORT', 'SBATCH_ACCOUNT')


class Cluster:
    def __init__(self, tmp):
        self.tmp = tmp
        self.p, self.s, self.bin = tmp / 'projects' / 'stf' / 'me', tmp / 'scrubbed' / 'me', tmp / 'bin'
        self.home = self.p / 'anytok-online-tuning-regret'
        self.work = self.s / 'anytok-online-20k'
        self.clone = self.p / 'anytok-online-regret'
        self.setup = self.p / 'anytok-online-setup'
        self.inputs = self.p / 'anytok-data' / 'input'
        self.text = self.p / 'anytok-data' / 'tuning-regret-text' / 'uniform-step-020000-state.pt'
        self.pilot = self.p / 'anytok-paired-pilot' / 'run' / 'units' / 'uniform20k'
        self.uniform = self.work / 'uniform-init' / 'checkpoints' / 'step-020000'
        self.online = self.work / 'regret-run' / 'events.jsonl'
        self.queues = tmp / 'queues'
        interpreter = self.p / 'anytok-data' / 'env' / 'train' / 'bin' / 'python'
        for folder in (self.home, self.clone / 'scripts', self.inputs / 'corpus', interpreter.parent, self.setup,
                       self.uniform / 'hypernet', self.text.parent, self.online.parent, self.bin, self.queues,
                       self.pilot / 'u00813-O', self.pilot / 'u00166-R'):
            folder.mkdir(parents=True, exist_ok=True)
        for name in CODE_FILES:
            shutil.copy(KIT / name, self.home / name)
        self.wrapper_sha, self.module_sha = sha256(self.home / 'run_online_tuning_regret.py'), sha256(self.home / 'tuning_regret.py')
        (self.clone / 'scripts' / 'run_online_tokenizer_training.py').write_text('the launcher\n')
        for path in (self.inputs / 'recipe.json', self.text, self.online, self.pilot / 'u00813-O' / 'seed-1.json',
                     self.pilot / 'u00166-R' / 'seed-1.json', *(self.uniform / name for name in START_FILES)):
            path.write_text('{}')
        (self.setup / 'pip-freeze-regret-run.txt').write_text('numpy==2.4.1\ntorch==2.15.0+cu132\n')
        (self.setup / 'online-regret.sha256').write_text('0  scripts/run_online_tokenizer_training.py\n')
        self.calls = tmp / 'sbatch-calls.jsonl'
        self.python_calls = tmp / 'python-calls.txt'
        self.counter = tmp / 'job-counter'
        script(interpreter, f'''
            echo "$*" >> "{self.python_calls}"
            case " $* " in
              *" -m pip freeze --all "*) cat "${{FAKE_FREEZE:-{self.setup}/pip-freeze-regret-run.txt}}";;
              *" --preflight "*)
                if [ -n "${{FAKE_PREFLIGHT_FAILS:-}}" ]; then echo '{{"preflight": "failed", "problems": ["x differs"]}}'; exit 1; fi
                echo "a warning printed before the answer"
                printf '{{\\n  "expected_run_config": {{"reward": "stand-in", "regret_pay": {{"cap_bpb": 0.001}}}},\\n  "preflight": "passed",\\n  "problems": []\\n}}\\n';;
            esac
        ''')
        script(self.bin / 'sbatch', f'''
            "{sys.executable}" - "$@" <<'PY'
            import json, os, sys
            with open({str(self.calls)!r}, 'a') as stream:
                stream.write(json.dumps(dict(arguments=sys.argv[1:], cwd=os.getcwd(),
                                             environment={{name: os.environ.get(name) for name in {KEPT!r}}})) + '\\n')
            PY
            [ -z "${{FAKE_SBATCH_FAILS:-}}" ] || {{ echo "sbatch: error: no" >&2; exit 1; }}
            case " $* " in
              *" --test-only "*) echo "sbatch: Job 1 to start at 2026-12-14T08:00:00" >&2;;
              *) number=$(cat "{self.counter}" 2>/dev/null || echo 700000); number=$((number + 1)); echo "$number" > "{self.counter}"
                 echo "${{FAKE_SBATCH_ANSWER:-$number}}";;
            esac
        ''')
        script(self.bin / 'squeue', f'''
            [ -z "${{FAKE_SQUEUE_FAILS:-}}" ] || {{ echo "squeue: error: timeout" >&2; exit 1; }}
            cat "{self.queues}/anytok-tuning-regret" 2>/dev/null || true
        ''')
        script(self.bin / 'sacct', f'''
            [ -z "${{FAKE_SACCT_FAILS:-}}" ] || exit 1
            echo "$*" > "{tmp}/sacct-arguments.txt"
            if [ -n "${{FAKE_SACCT_FILE:-}}" ]; then cat "$FAKE_SACCT_FILE"; exit 0; fi
            "{sys.executable}" - "{self.home}/submissions.jsonl" <<'PY'
            import json, os, sys
            if os.path.isfile(sys.argv[1]):
                for line in open(sys.argv[1]):
                    row = json.loads(line)
                    hours, minutes, _ = map(int, row['limit'].split(':'))
                    print(f"{{row['job']}}|PENDING|0|{{hours * 60 + minutes}}")
            PY
        ''')
        script(self.bin / 'flock', '[ -z "${FAKE_LOCKED:-}" ] || exit 1')
        script(self.bin / 'git', f'''
            case " $* " in
              *" rev-parse HEAD "*) echo "${{FAKE_HEAD:-{COMMIT}}}";;
              *" status --short "*)
                printf ' M docs/online-tokenizer-handoff/README.md\\n M scripts/online_tokenizer_training.py\\n'
                printf ' M scripts/run_online_tokenizer_training.py\\n M tests/test_online_tokenizer_training.py\\n';;
            esac
        ''')
        script(self.bin / 'sha256sum', f'''
            case "${{1}}" in
              --quiet) [ -z "${{FAKE_PATCH_CHANGED:-}}" ] || exit 1; exit 0;;
              */scripts/run_online_tokenizer_training.py) echo "${{FAKE_SHA:-{check.wrapper.LAUNCHER_SHA256}}}  ${{1}}";;
              *) "{sys.executable}" -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest() + "  " + sys.argv[1])' "${{1}}";;
            esac
        ''')
        script(self.bin / 'mmlsquota', f'''
            case " $* " in
              *" -u "*) echo "${{FAKE_MINE:-{MINE.format(used=1150, grace='none')}}}";;
              *) echo "${{FAKE_SCRUBBED:-{SCRUBBED.format(used=1200000, grace='none')}}}";;
            esac
        ''')
        self.environment = dict(os.environ, PATH=f'{self.bin}:{os.environ["PATH"]}', USER='me', SCRATCH_P=str(self.p),
                                SCRATCH_S=str(self.s), SCRATCH_JSON_PYTHON=sys.executable,
                                SCRATCH_MMLSQUOTA=str(self.bin / 'mmlsquota'))
        # the smoke job's pilot-value check passed with this wrapper and module (check_pilot_values.py's report)
        self.pilot_report = self.work / 'logs' / 'pilot-check-smoke-699999.json'
        self.pilot_report.parent.mkdir(parents=True, exist_ok=True)
        self.pilot_report.write_text(json.dumps(dict(passed=True, wrapper=self.wrapper_sha, module=self.module_sha)))

    def submit(self, *arguments, **environment):
        return subprocess.run(['bash', str(self.home / 'submit_tuning_regret.sh'), *map(str, arguments)], capture_output=True,
                              text=True, env=dict(self.environment, **environment), cwd=self.tmp)

    def queued(self, *jobs):
        (self.queues / 'anytok-tuning-regret').write_text(''.join(f'{job}\n' for job in jobs))

    def sbatch_calls(self):
        return [json.loads(line) for line in self.calls.read_text().splitlines()] if self.calls.exists() else []

    def rows(self):
        path = self.home / 'submissions.jsonl'
        return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []

    def folder_at(self, folder, step, stage='stopped', full_saves=None, wrapper=None, module=None):
        run = self.work / f'tuning-regret-{folder}'
        run.mkdir(parents=True, exist_ok=True)
        (run / 'status.json').write_text(json.dumps(dict(stage=stage, step=step)))
        (run / 'run-config.json').write_text(json.dumps(dict(tuning_regret_wrapper=wrapper or self.wrapper_sha,
                                                             tuning_regret_module=module or self.module_sha)))
        for save in ([step] if full_saves is None else full_saves):
            (run / f'step-{save:06d}').mkdir(exist_ok=True)
            (run / f'step-{save:06d}' / 'state.pt').write_text('')
        return run

    def line_of(self, folder, kind, stop, limit, *extra, qos='debug'):
        return ['--parsable', '--account=stf', f'--qos={qos}', f'--time={limit}', '--job-name=anytok-tuning-regret',
                f'--output={self.work}/logs/tuning-regret-{folder}-%j.log', *extra, '--no-requeue',
                f'{self.home}/online_tuning_regret.sbatch', '--text-state', str(self.text)]


@pytest.fixture
def cluster(tmp_path):
    return Cluster(tmp_path)


def test_check_runs_every_gate_asks_slurm_and_submits_nothing(cluster):
    done = cluster.submit('check', 'smoke', 'fresh', 1, 'debug', '01:00:00')
    assert done.returncode == 0, done.stderr
    assert 'RESULT: every gate passed; nothing was submitted' in done.stdout and 'Job 1 to start at' in done.stdout
    assert '"cap_bpb": 0.001' in done.stdout                                    # the run description is shown
    assert 'the pilot-value check first' in done.stdout
    assert 'of the cap of 62' in done.stdout and 'pace: updates 1 to 1 need about 2700 s of the 3600 s limit' in done.stdout
    (call,) = cluster.sbatch_calls()
    assert call['arguments'][0] == '--test-only'
    assert cluster.python_calls.read_text().splitlines() == [
        '-m pip freeze --all',
        f'{cluster.home}/run_online_tuning_regret.py --preflight --launcher {cluster.clone}/scripts/run_online_tokenizer_training.py '
        f'--text-state {cluster.text} --inputs {cluster.inputs} --staged {cluster.work} --online-events {cluster.online} '
        f'--pilot-check {cluster.pilot}']
    assert (cluster.tmp / 'sacct-arguments.txt').read_text().split() == [
        '-X', '-D', '-n', '-P', '-u', 'me', '--name=anytok-tuning-regret', '-S', '2026-12-13', '-o',
        'JobID,State,ElapsedRaw,TimelimitRaw']
    assert cluster.rows() == [] and not (cluster.home / 'submit-attempts.jsonl').exists()
    assert not (cluster.work / 'logs' / 'tuning-regret-code').exists()


def test_the_smoke_job_runs_the_pilot_check_then_one_smoke_update(cluster):
    done = cluster.submit('submit', 'smoke', 'fresh', 1, 'debug', '01:00:00', SBATCH_ACCOUNT='otherlab')
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[-1] == '700001'
    (call,) = cluster.sbatch_calls()
    home, work = cluster.home, cluster.work
    assert call['arguments'] == cluster.line_of('smoke', 'fresh', 1, '01:00:00') + [
        '--job-limit-seconds', '3600', '--inputs', str(cluster.inputs), '--checkpoint', str(cluster.uniform),
        '--output', f'{work}/tuning-regret-smoke', '--smoke']
    assert Path(call['cwd']).resolve() == cluster.clone.resolve()
    assert call['environment'] == dict(
        ANYTOK_PYTHON=f'{cluster.p}/anytok-data/env/train/bin/python', ANYTOK_TUNING_REGRET_WRAPPER=f'{home}/run_online_tuning_regret.py',
        HF_HUB_OFFLINE='1', HF_HOME=f'{work}/.hf-home', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', ANYTOK_PILOT_CHECK='1',
        ANYTOK_INPUTS=str(cluster.inputs), ANYTOK_START=str(cluster.uniform), ANYTOK_TEXT_STATE=str(cluster.text),
        ANYTOK_PILOT_UNITS=str(cluster.pilot), ANYTOK_STAGED=str(work), ANYTOK_PILOT_REPORT=f'{work}/logs/pilot-check-smoke',
        SBATCH_ACCOUNT=None)
    (record,) = cluster.rows()
    assert {key: record[key] for key in record if key != 'at'} == dict(
        job='700001', account='stf', folder='smoke', kind='fresh', start=0, stop=1, qos='debug', limit='01:00:00', after='',
        guard_test=None, pilot_check=True, recovered_from_update=None, wrapper=cluster.wrapper_sha, module=cluster.module_sha)
    attempts = [json.loads(line) for line in (home / 'submit-attempts.jsonl').read_text().splitlines()]
    assert [row['state'] for row in attempts] == ['calling sbatch', 'submitted'] and attempts[1]['job'] == '700001'
    kept = work / 'logs' / 'tuning-regret-code' / '700001'
    assert {path.name: sha256(path) for path in kept.iterdir()} == {name: sha256(home / name) for name in CODE_FILES}
    everything = ' '.join(call['arguments'] + [value for value in call['environment'].values() if value] + [call['cwd']])
    assert 'otherlab' not in everything and '/gpfs/projects/' not in everything
    # a second smoke in the same folder, or a smoke that is not fresh 1, is refused
    (work / 'tuning-regret-smoke').mkdir()
    (work / 'tuning-regret-smoke' / 'status.json').write_text('{}')
    refused = cluster.submit('check', 'smoke', 'fresh', 1, 'debug', '01:00:00')
    assert refused.returncode == 1 and 'is not empty' in refused.stderr and 'smoke-2' in refused.stderr
    for arguments in (('smoke', 'fresh', 2, 'debug', '01:00:00'), ('smoke', 'resume', 1, 'debug', '01:00:00')):
        refused = cluster.submit('check', *arguments)
        assert refused.returncode == 1 and 'a smoke folder takes one job: fresh 1' in refused.stderr
    assert cluster.submit('check', 'smoke-2', 'fresh', 1, 'debug', '01:00:00').returncode == 0


def test_the_rehearsal_chain_and_the_guard_test(cluster):
    done = cluster.submit('submit', 'rehearsal', 'fresh', 60, 'debug', '01:00:00')
    assert done.returncode == 0, done.stderr
    assert 'no pilot-value check' in done.stdout
    first = cluster.sbatch_calls()[-1]
    assert first['arguments'][-2:] == ['--stop-after', '60'] and first['environment']['ANYTOK_PILOT_CHECK'] == '0'
    assert first['environment']['ANYTOK_PILOT_UNITS'] is None and '--resume' not in first['arguments']
    assert '--pilot-check' not in cluster.python_calls.read_text()
    cluster.queued(700001)
    done = cluster.submit('submit', 'rehearsal', 'resume', 200, 'debug', '01:00:00', 700001)
    assert done.returncode == 0, done.stderr
    arguments = cluster.sbatch_calls()[-1]['arguments']
    assert arguments[6:8] == ['--dependency=afterok:700001', '--kill-on-invalid-dep=yes']
    assert arguments[-3:] == ['--resume', '--stop-after', '200'] and cluster.rows()[-1]['start'] == 60
    cluster.queued(700002)
    done = cluster.submit('submit', 'rehearsal', 'resume', 2000, 'debug', '01:00:00', 700002, '--guard-test', 900)
    assert done.returncode == 0, done.stderr
    arguments = cluster.sbatch_calls()[-1]['arguments']
    assert arguments[arguments.index('--text-state') + 2:arguments.index('--text-state') + 4] == ['--stop-before-seconds', '900']
    assert '--job-limit-seconds' not in arguments and cluster.rows()[-1]['guard_test'] == 900
    assert 'guard test: the wrapper stops the job itself 900 s after it started' in done.stdout
    # nothing may be queued after a guard test: its stop is not known
    cluster.queued(700003)
    refused = cluster.submit('check', 'rehearsal', 'resume', 2060, 'debug', '01:00:00', 700003)
    assert refused.returncode == 1 and 'is a guard test' in refused.stderr
    # once it has stopped itself off the grid, the next job continues from there
    cluster.queued()
    cluster.folder_at('rehearsal', 263)
    done = cluster.submit('submit', 'rehearsal', 'resume', 323, 'debug', '01:00:00')
    assert done.returncode == 0, done.stderr
    assert cluster.rows()[-1]['start'] == 263 and cluster.sbatch_calls()[-1]['arguments'][-3:] == ['--resume', '--stop-after', '323']


@pytest.mark.parametrize('arguments, fits', [
    (('run', 'fresh', 6000, 'normal', '24:00:00'), True),
    (('run', 'fresh', 7500, 'normal', '24:00:00'), True),
    (('run', 'fresh', 8000, 'normal', '24:00:00'), False),
    (('rehearsal', 'fresh', 60, 'debug', '01:00:00'), True),
    (('rehearsal', 'fresh', 200, 'debug', '01:00:00'), False),
    (('smoke', 'fresh', 1, 'debug', '00:20:00'), False),
])
def test_the_pace_gate(cluster, arguments, fits):
    done = cluster.submit('check', *arguments)
    assert (done.returncode == 0) == fits, done.stdout + done.stderr
    if not fits:
        assert 'at the planned pace, more than the limit' in done.stderr


def test_the_pace_of_the_follow_ups_and_the_time_guards_reserve(cluster):
    cluster.folder_at('run', 6000)
    done = cluster.submit('check', 'run', 'resume', 14000, 'normal', '24:00:00')
    assert done.returncode == 0 and 'updates 6001 to 14000 need about 66100 s of the 86400 s limit' in done.stdout
    assert 'the time guard stops the job 1500 s before the limit' in done.stdout
    arguments = cluster.sbatch_calls()[-1]['arguments']
    assert arguments[arguments.index('--job-limit-seconds') + 1] == '86400'
    refused = cluster.submit('check', 'run', 'resume', 20000, 'normal', '24:00:00')
    assert refused.returncode == 1 and 'updates 6001 to 20000 need about 114100 s' in refused.stderr
    cluster.folder_at('run', 14000)
    done = cluster.submit('check', 'run', 'resume', 20000, 'normal', '14:00:00')
    assert done.returncode == 0 and 'need about 50100 s of the 50400 s limit' in done.stdout
    assert '--stop-after' not in cluster.sbatch_calls()[-1]['arguments']


def test_the_cap_reads_sacct(cluster, tmp_path):
    assert cluster.submit('submit', 'run', 'fresh', 6000, 'normal', '24:00:00').returncode == 0
    cluster.queued(700001)
    done = cluster.submit('submit', 'run', 'resume', 14000, 'normal', '24:00:00', 700001)
    assert done.returncode == 0, done.stderr
    assert '24.00 held by queued or running jobs at their limits; with this job\'s limit 48.00 of the cap of 62' in done.stdout
    cluster.queued(700002)
    refused = cluster.submit('check', 'run', 'resume', 20000, 'normal', '24:00:00', 700002)
    assert refused.returncode == 1 and 'to 72.00 H200-hours, more than the cap of 62' in refused.stderr
    listing = tmp_path / 'sacct.txt'
    for lines, passes, words in (
            (['700001|COMPLETED|90000|1440', '700002|RUNNING|36000|1440'], False, 'to 63.00 H200-hours'),
            (['700001|COMPLETED|86400|1440', '700002|COMPLETED|86400|1440', '699000|CANCELLED by 7|0|60'], True,
             'with this job\'s limit 62.00 of the cap of 62'),
            (['700001|COMPLETED|86400|1440', '700002|TIMEOUT|86500|1440'], False, 'to 62.03 H200-hours'),
            (['700001|COMPLETED|72000|1440'], False, 'sacct does not list jobs 700002')):
        listing.write_text('\n'.join(lines) + '\n')
        cluster.queued()
        cluster.folder_at('run', 14000)
        done = cluster.submit('check', 'run', 'resume', 20000, 'normal', '14:00:00', FAKE_SACCT_FILE=str(listing))
        assert (done.returncode == 0) == passes, done.stdout + done.stderr
        assert words in done.stdout + done.stderr
    refused = cluster.submit('check', 'run', 'resume', 20000, 'normal', '14:00:00', FAKE_SACCT_FAILS='1')
    assert refused.returncode == 1 and 'sacct failed' in refused.stderr


def test_resume_and_recover_gates(cluster):
    cluster.folder_at('rehearsal', 60)
    done = cluster.submit('submit', 'rehearsal', 'resume', 120, 'debug', '01:00:00')
    assert done.returncode == 0, done.stderr
    for folder_options, words in ((dict(wrapper='0' * 64), 'another version of the wrapper'),
                                  (dict(module='0' * 64), 'another version of the module')):
        cluster.folder_at('rehearsal', 60, **folder_options)
        refused = cluster.submit('check', 'rehearsal', 'resume', 120, 'debug', '01:00:00')
        assert refused.returncode == 1 and words in refused.stderr
    for stage in ('complete', 'failed', 'train'):
        cluster.folder_at('run', 6000, stage=stage)
        refused = cluster.submit('check', 'run', 'resume', 14000, 'normal', '24:00:00')
        assert refused.returncode == 1 and f"status is '{stage}', not 'stopped'" in refused.stderr
    cluster.folder_at('run-3', 6000, full_saves=[])
    refused = cluster.submit('check', 'run-3', 'resume', 14000, 'normal', '24:00:00')
    assert refused.returncode == 1 and 'no full save at update 6000' in refused.stderr
    # recover from the newest full save; the same failure after a recover stops and asks
    cluster.folder_at('run-2', 5234, stage='failed', full_saves=[2000, 4000])
    done = cluster.submit('submit', 'run-2', 'recover', 10000, 'normal', '24:00:00')
    assert done.returncode == 0 and 'recovering from the full save at update 4000' in done.stdout
    assert cluster.rows()[-1]['recovered_from_update'] == 5234 and cluster.rows()[-1]['start'] == 4000
    assert '--resume' in cluster.sbatch_calls()[-1]['arguments']
    refused = cluster.submit('check', 'run-2', 'recover', 10000, 'normal', '24:00:00')
    assert refused.returncode == 1 and 'ended at update 5234 again after job' in refused.stderr
    cluster.folder_at('run-2', 5301, stage='failed', full_saves=[2000, 4000])
    assert cluster.submit('check', 'run-2', 'recover', 10000, 'normal', '24:00:00').returncode == 0
    cluster.folder_at('run-2', 6000, stage='stopped')
    refused = cluster.submit('check', 'run-2', 'recover', 10000, 'normal', '24:00:00')
    assert refused.returncode == 1 and "recover is for a killed job" in refused.stderr


def test_a_repeated_failure_is_refused_even_with_a_follow_up_queued_after_the_recover(cluster):
    cluster.folder_at('run', 7321, stage='failed', full_saves=[6000])
    done = cluster.submit('submit', 'run', 'recover', 14000, 'normal', '24:00:00')
    assert done.returncode == 0 and cluster.rows()[-1]['recovered_from_update'] == 7321, done.stderr
    cluster.queued(700001)
    done = cluster.submit('submit', 'run', 'resume', 20000, 'normal', '14:00:00', 700001)
    assert done.returncode == 0 and cluster.rows()[-1]['kind'] == 'resume', done.stderr
    # the recover fails at 7321 again and Slurm cancels the follow-up: the folder's last row is the resume's
    cluster.queued()
    cluster.folder_at('run', 7321, stage='failed', full_saves=[6000])
    refused = cluster.submit('check', 'run', 'recover', 14000, 'normal', '24:00:00')
    assert refused.returncode == 1 and 'ended at update 7321 again after job 700001 recovered it' in refused.stderr
    cluster.folder_at('run', 7400, stage='failed', full_saves=[6000])            # a failure elsewhere: allowed
    done = cluster.submit('check', 'run', 'recover', 10000, 'normal', '10:00:00')
    assert done.returncode == 0, done.stderr


def test_a_rehearsal_or_run_starts_only_after_a_passed_pilot_check_of_this_wrapper_and_module(cluster):
    report = cluster.pilot_report
    for content in (None, dict(passed=False, wrapper=cluster.wrapper_sha, module=cluster.module_sha),
                    dict(passed=True, wrapper='0' * 64, module=cluster.module_sha),
                    dict(passed=True, wrapper=cluster.wrapper_sha, module='0' * 64), 'not a report'):
        if content is None:
            report.unlink()
        else:
            report.write_text(content if isinstance(content, str) else json.dumps(content))
        for arguments in (('rehearsal', 'fresh', 60, 'debug', '01:00:00'), ('run-2', 'fresh', 6000, 'normal', '24:00:00')):
            refused = cluster.submit('submit', *arguments)
            assert refused.returncode == 1, (content, refused.stdout)
            assert 'no pilot-value check has passed with this wrapper and module' in refused.stderr
    assert cluster.sbatch_calls() == [] and cluster.rows() == []
    # the smoke job needs none (it runs the check), nor does a folder that already started
    assert cluster.submit('check', 'smoke', 'fresh', 1, 'debug', '01:00:00').returncode == 0
    cluster.folder_at('rehearsal', 60)
    assert cluster.submit('check', 'rehearsal', 'resume', 120, 'debug', '01:00:00').returncode == 0
    # a suffixed smoke folder's passed report counts
    (cluster.work / 'logs' / 'pilot-check-smoke-2-700005.json').write_text(
        json.dumps(dict(passed=True, wrapper=cluster.wrapper_sha, module=cluster.module_sha)))
    done = cluster.submit('check', 'run', 'fresh', 6000, 'normal', '24:00:00')
    assert done.returncode == 0 and 'the pilot-value check passed with this wrapper and module' in done.stdout
    assert 'pilot-check-smoke-2-700005.json' in done.stdout


def test_each_open_attempt_gets_its_own_resolved_line(cluster):
    attempts = cluster.home / 'submit-attempts.jsonl'
    ids = ('20261213T120000Z-11', '20261213T130000Z-12')
    attempts.write_text(''.join(json.dumps(dict(state='calling sbatch', attempt=one)) + '\n' for one in ids))
    blocked = cluster.submit('check', 'rehearsal', 'fresh', 60, 'debug', '01:00:00')
    assert blocked.returncode == 1 and 'called sbatch and never wrote its line' in blocked.stderr
    for one in ids:
        line = blocked.stderr.split(f'"attempt": "{one}"')[0].rsplit('{', 1)[1] + f'"attempt": "{one}"'
        assert line == f'"state": "resolved", "attempt": "{one}"'
    assert '{"state": "resolved", "attempt": "<id>", "note": "..."}' in HELPER.read_text()
    with attempts.open('a') as stream:
        for one in ids:
            stream.write(json.dumps(dict(state='resolved', attempt=one, note='squeue showed no job')) + '\n')
    assert cluster.submit('check', 'rehearsal', 'fresh', 60, 'debug', '01:00:00').returncode == 0


def test_an_attempt_that_called_sbatch_without_its_line_blocks_until_resolved(cluster):
    failed = cluster.submit('submit', 'rehearsal', 'fresh', 60, 'debug', '01:00:00', FAKE_SBATCH_FAILS='1')
    assert failed.returncode == 3 and 'stays open' in failed.stderr
    blocked = cluster.submit('check', 'rehearsal', 'fresh', 60, 'debug', '01:00:00')
    assert blocked.returncode == 1 and 'called sbatch and never wrote its line' in blocked.stderr
    attempts = cluster.home / 'submit-attempts.jsonl'
    attempt = json.loads(attempts.read_text().splitlines()[0])['attempt']
    with attempts.open('a') as stream:
        stream.write(json.dumps(dict(state='resolved', attempt=attempt, note='squeue showed no job')) + '\n')
    assert cluster.submit('check', 'rehearsal', 'fresh', 60, 'debug', '01:00:00').returncode == 0
    odd = cluster.submit('submit', 'rehearsal', 'fresh', 60, 'debug', '01:00:00', FAKE_SBATCH_ANSWER='Submitted')
    assert odd.returncode == 3 and "answered 'Submitted', not a job id" in odd.stderr
    assert cluster.rows() == []


def test_a_busy_lock_stops_the_submit(cluster):
    locked = cluster.submit('submit', 'rehearsal', 'fresh', 60, 'debug', '01:00:00', FAKE_LOCKED='1')
    assert locked.returncode == 1 and 'another submit is in progress' in locked.stderr
    assert cluster.sbatch_calls() == [] and not (cluster.home / 'submit-attempts.jsonl').exists()
    assert (cluster.home / '.submit.lock').is_file()                 # the lock file stays; nothing removes it


@pytest.mark.parametrize('missing, folder', [
    *((f'uniform/{name}', 'rehearsal') for name in START_FILES), ('text', 'rehearsal'), ('online', 'rehearsal'),
    ('pilot/u00813-O/seed-1.json', 'smoke'), ('pilot/u00166-R/seed-1.json', 'smoke'),
    *((f'home/{name}', 'rehearsal') for name in CODE_FILES if name != 'submit_tuning_regret.sh')])
def test_each_file_the_job_needs_is_gated(cluster, missing, folder):
    where, _, name = missing.partition('/')
    path = dict(uniform=cluster.uniform, pilot=cluster.pilot, home=cluster.home).get(where)
    path = cluster.text if where == 'text' else cluster.online if where == 'online' else path / name
    path.unlink()
    refused = cluster.submit('submit', folder, 'fresh', 1 if folder == 'smoke' else 60, 'debug', '01:00:00')
    assert refused.returncode == 1 and f'missing {path}' in refused.stderr, refused.stderr
    assert cluster.sbatch_calls() == []


def test_the_pilot_units_are_needed_only_by_the_smoke_job(cluster):
    shutil.rmtree(cluster.pilot)
    assert cluster.submit('check', 'rehearsal', 'fresh', 60, 'debug', '01:00:00').returncode == 0


@pytest.mark.parametrize('arguments, environment, words', [
    (('run', 'fresh', 6001, 'normal', '24:00:00'), {}, 'multiple of 500'),
    (('run-2', 'fresh', 6100, 'normal', '24:00:00'), {}, 'multiple of 500'),
    (('run', 'fresh', 20500, 'normal', '24:00:00'), {}, 'between 1 and 20000'),
    (('rehearsal', 'fresh', 60, 'debug', '02:00:00'), {}, 'at most 01:00:00'),
    (('run', 'fresh', 2000, 'normal', '30:00:00'), {}, 'at most 24:00:00'),
    (('run', 'recover', 2000, 'normal', '10:00:00', 5), {}, 'AFTER_JOB goes with resume only'),
    (('rehearsal', 'resume', 120, 'debug', '01:00:00'), {}, 'nothing to continue'),
    (('rehearsal', 'resume', 120, 'debug', '01:00:00', 5), {}, 'is not the one job of this kit'),
    (('run', 'resume', 4000, 'normal', '24:00:00', '--guard-test', 900), {}, '--guard-test goes with a rehearsal folder only'),
    (('rehearsal', 'fresh', 60, 'debug', '01:00:00', '--guard-test', 2800), {}, 'needs 900 s more before the limit'),
    (('rehearsal', 'fresh', 20, 'debug', '01:00:00', '--guard-test', 900), {}, 'may finish before the guard fires'),
    (('rehearsal', 'fresh', 60, 'debug', '01:00:00'), dict(FAKE_SHA='0' * 64), 'not the one Online-RL used'),
    (('rehearsal', 'fresh', 60, 'debug', '01:00:00'), dict(SOME_CACHE='/gpfs/projects/otherlab/cache'),
     "point into another group's project folder: SOME_CACHE"),
    (('rehearsal', 'fresh', 60, 'debug', '01:00:00'), dict(SCRATCH_P='/gpfs/projects/otherlab/me'),
     "is in another group's project folder"),
    (('rehearsal', 'fresh', 60, 'debug', '01:00:00'), dict(FAKE_FREEZE='/dev/null'), 'packages differ'),
    (('rehearsal', 'fresh', 60, 'debug', '01:00:00'), dict(FAKE_PREFLIGHT_FAILS='1'), 'the kit, the text state'),
    (('run', 'fresh', 6000, 'normal', '24:00:00'), dict(FAKE_SCRUBBED=SCRUBBED.format(used=1299500, grace='none')),
     'only 464 GiB are free'),
    (('rehearsal', 'fresh', 60, 'debug', '01:00:00'), dict(FAKE_SQUEUE_FAILS='1'), 'squeue failed'),
    (('rehearsal', 'fresh', 60, 'debug', '01:00:00'), dict(FAKE_HEAD='0' * 40), 'the clone is not at commit'),
    (('rehearsal', 'fresh', 60, 'debug', '01:00:00'), dict(FAKE_PATCH_CHANGED='1'), 'reviewed patch'),
    (('run', 'fresh', 6000, 'normal', '24:00:00'), dict(FAKE_MINE=MINE.format(used=102000, grace='none')),
     'only 400 GiB are left of my own scrubbed quota'),
])
def test_refusals_submit_nothing(cluster, arguments, environment, words):
    refused = cluster.submit('submit', *arguments, **environment)
    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert words in refused.stderr
    assert cluster.sbatch_calls() == [] and cluster.rows() == []
    assert not (cluster.home / 'submit-attempts.jsonl').exists()


@pytest.mark.parametrize('arguments', [
    ('submit', 'elsewhere', 'fresh', 60, 'debug', '01:00:00'),
    ('submit', 'rehearsal-B', 'fresh', 60, 'debug', '01:00:00'),
    ('submit', 'rehearsal-a-b', 'fresh', 60, 'debug', '01:00:00'),
    ('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '01:00:00'),
    ('submit', 'rehearsal', 'restart', 60, 'debug', '01:00:00'),
    ('submit', 'rehearsal', 'fresh', 'many', 'debug', '01:00:00'),
    ('submit', 'rehearsal', 'fresh', 60, 'debug', '1h'),
    ('submit', 'rehearsal', 'fresh', 60, 'long', '01:00:00'),
    ('submit', 'rehearsal', 'resume', 120, 'debug', '01:00:00', 'job7'),
    ('submit', 'rehearsal', 'fresh', 60, 'debug', '01:00:00', '--guard-test', 'soon'),
])
def test_wrong_usage_is_refused(cluster, arguments):
    refused = cluster.submit(*arguments)
    assert refused.returncode == 2 and 'usage: submit_tuning_regret.sh' in refused.stderr
    assert '--guard-test SECONDS   rehearsal only' in refused.stderr and 'check runs every gate' not in refused.stderr
    assert cluster.sbatch_calls() == []


def test_a_suffixed_folder_is_its_own_folder(cluster):
    cluster.folder_at('rehearsal', 60)
    done = cluster.submit('submit', 'rehearsal-2', 'fresh', 60, 'debug', '01:00:00')
    assert done.returncode == 0, done.stderr
    arguments = cluster.sbatch_calls()[-1]['arguments']
    assert arguments[arguments.index('--output') + 1] == f'{cluster.work}/tuning-regret-rehearsal-2'
    assert arguments[5] == f'--output={cluster.work}/logs/tuning-regret-rehearsal-2-%j.log'
    assert cluster.rows()[-1]['folder'] == 'rehearsal-2'


# ---------------------------------------------------------------------------------------------------------
# The batch file


SBATCH = KIT / 'online_tuning_regret.sbatch'


def test_the_batch_file_is_the_from_scratch_one_with_the_pilot_check_in_place_of_the_start_check():
    ours, theirs = SBATCH.read_text().splitlines(), (FROM_SCRATCH / 'online_from_scratch.sbatch').read_text().splitlines()
    directives = lambda lines: [line for line in lines if line.startswith('#SBATCH')]
    assert [line for line in directives(ours) if 'job-name' not in line] == [line for line in directives(theirs) if 'job-name' not in line]
    assert '#SBATCH --job-name=anytok-tuning-regret' in ours
    assert not any(re.search(r'--mem|--cpus|--ntasks|^#SBATCH -[cn]\b', line) for line in ours)
    commands = lambda lines: [line for line in lines if line and not line.startswith('#')]
    assert commands(ours)[:4] == [line.replace('ANYTOK_SCRATCH_WRAPPER', 'ANYTOK_TUNING_REGRET_WRAPPER')
                                  .replace('run_online_from_scratch.py', 'run_online_tuning_regret.py') for line in commands(theirs)[:4]]
    assert commands(ours)[-1] == commands(theirs)[-1]
    assert any('exit "$status"' in line for line in commands(ours))


def run_batch_file(tmp_path, pilot_check, check_exit=0):
    calls = tmp_path / 'runner-calls.txt'
    if calls.exists():
        calls.unlink()
    runner = script(tmp_path / 'bin' / 'python', f'''
        case "${{1}}" in
          -c) echo /stand-in/lib;;
          *) echo "$*" >> "{calls}"
             case "$*" in *check_pilot_values.py*) exit "${{FAKE_CHECK_EXIT:-0}}";; esac;;
        esac
    ''')
    environment = dict(os.environ, ANYTOK_PYTHON=str(runner), ANYTOK_TUNING_REGRET_WRAPPER='/kit/run_online_tuning_regret.py',
                       ANYTOK_PILOT_CHECK=pilot_check, ANYTOK_INPUTS='/data/input', ANYTOK_START='/work/uniform',
                       ANYTOK_TEXT_STATE='/data/state.pt', ANYTOK_PILOT_UNITS='/pilot/units', ANYTOK_STAGED='/work',
                       ANYTOK_PILOT_REPORT='/work/logs/pilot-check-smoke', SLURM_JOB_ID='700001', FAKE_CHECK_EXIT=str(check_exit))
    done = subprocess.run(['bash', str(SBATCH), '--text-state', '/data/state.pt', '--smoke'], capture_output=True, text=True,
                          env=environment)
    return done, calls.read_text().splitlines() if calls.exists() else []


def test_the_batch_file_runs_the_pilot_check_first_and_trains_nothing_unless_it_passed(tmp_path):
    wrapped = '-u /kit/run_online_tuning_regret.py --launcher scripts/run_online_tokenizer_training.py --text-state /data/state.pt --smoke'
    pilot = ('-u /kit/check_pilot_values.py --launcher scripts/run_online_tokenizer_training.py --inputs /data/input '
             '--checkpoint /work/uniform --text-state /data/state.pt --units /pilot/units --staged /work '
             '--report /work/logs/pilot-check-smoke-700001.json')
    done, calls = run_batch_file(tmp_path, '1')
    assert done.returncode == 0, done.stderr
    assert calls == [pilot, wrapped]
    for status in (1, 2):
        done, calls = run_batch_file(tmp_path, '1', check_exit=status)
        assert done.returncode == status and calls == [pilot]
        assert f'the pilot-value check did not pass (exit {status}); nothing was trained' in done.stderr
    done, calls = run_batch_file(tmp_path, '0', check_exit=1)
    assert done.returncode == 0 and calls == [wrapped]


# ---------------------------------------------------------------------------------------------------------
# The upload starter


UPLOAD = KIT / 'start_upload_tuning_regret.sh'


def test_the_upload_starter_pins_the_repositorys_uploader_and_its_options():
    text = UPLOAD.read_text()
    if UPLOADER.is_file():
        assert f'UPLOADER_SHA256={sha256(UPLOADER)}' in text
    assert 'UPLOADER_SHA256=e016e30ee3d8430655c7ab1cac8e2728f5b4d93fe1f1ff16553c37433f56d849' in text
    for piece in ('PREFIX=online-tuning-regret-20k', '--interval 300 --total 20000', '--no-records', 'HF_XET_CHUNK_CACHE_SIZE_BYTES=0',
                  'REPO=Dekiofsa/RLtokenizers'):
        assert piece in text
    assert '--step-offset' not in text.split('nice -n 10', 1)[1]          # the default 20000: student steps 20,500 ...


@pytest.mark.parametrize('folder', [None, 'run-2'])
def test_the_upload_starter_runs_the_uploader_on_the_run_folder(tmp_path, folder):
    if not UPLOADER.is_file():
        pytest.skip('SKIPPED, NOT TESTED: scripts/upload_online_run_checkpoints.py is not present here')
    p, s = tmp_path / 'projects' / 'stf' / 'me', tmp_path / 'scrubbed' / 'me'
    home, work = p / 'anytok-online-tuning-regret', s / 'anytok-online-20k'
    home.mkdir(parents=True)
    calls = tmp_path / 'uploader-calls.txt'
    runner = script(tmp_path / 'bin' / 'python', f'echo "$*" >> "{calls}"')
    environment = dict(os.environ, USER='me', SCRATCH_P=str(p), SCRATCH_S=str(s), SCRATCH_UPLOAD_PYTHON=str(runner),
                       REPO='someone-else/another-repository')
    start = lambda *arguments: subprocess.run(['bash', str(UPLOAD), *arguments], capture_output=True, text=True, env=environment)
    given = [folder] if folder else []
    refused = start(*given)
    assert refused.returncode == 1 and 'is not the pinned uploader' in refused.stderr and not calls.exists()
    shutil.copy(UPLOADER, home)
    done = start(*given)
    assert done.returncode == 0, done.stderr
    name = folder or 'run'
    assert calls.read_text().splitlines() == [
        f'{home}/upload_online_run_checkpoints.py --run {work}/tuning-regret-{name} --repo Dekiofsa/RLtokenizers '
        f'--prefix online-tuning-regret-20k --receipts {work}/upload-receipts/tuning-regret-{name} '
        f'--log {work}/logs/upload-tuning-regret-{name}.log --interval 300 --total 20000 --no-records']
    assert (work / 'logs' / f'upload-tuning-regret-{name}.state').read_text().startswith('exit=0 at ')
    # its own receipts never block it; another run folder's receipts for the same Hugging Face folder do
    (work / 'upload-receipts' / f'tuning-regret-{name}').mkdir(parents=True)
    (work / 'upload-receipts' / f'tuning-regret-{name}' / 'options.json').write_text('{}')
    (work / 'upload-receipts' / 'tuning-regret-run-9').mkdir()
    assert start(*given).returncode == 0 and len(calls.read_text().splitlines()) == 2
    other = 'run-3' if folder else 'run-4'
    (work / 'upload-receipts' / f'tuning-regret-{other}').mkdir()
    (work / 'upload-receipts' / f'tuning-regret-{other}' / 'options.json').write_text('{}')
    refused = start(*given)
    assert refused.returncode == 1 and f'tuning-regret-{other} holds receipts of another run folder' in refused.stderr
    assert "a restarted run needs the user's word on the Hugging Face folder" in refused.stderr
    assert len(calls.read_text().splitlines()) == 2
    for wrong in ('rehearsal', 'run-B', 'run-'):
        usage = start(wrong)
        assert usage.returncode == 2 and 'usage: start_upload_tuning_regret.sh' in usage.stderr


# ---------------------------------------------------------------------------------------------------------
# The whole kit


def kit_files():
    return sorted(path for path in KIT.iterdir() if path.is_file())


def test_the_helper_copies_exactly_the_kit_and_shares_its_constants():
    # a README.md may sit next to the code; the helper copies only CODE_FILES
    assert {path.name for path in kit_files()} - {'README.md'} == set(CODE_FILES)
    text = HELPER.read_text()
    assert f'CODE_FILES="{" ".join(CODE_FILES)}"' in text
    assert 'ACCOUNT=stf ' in text and 'CAP_HOURS=62 ' in text and '--account="$ACCOUNT"' in text
    assert re.search(r'then RESERVE=(\d+); else RESERVE=(\d+); fi', text).groups() == (
        str(tr.GUARD_RESERVE_SHORT), str(tr.GUARD_RESERVE_LONG))
    assert f'-le {tr.GUARD_SHORT_LIMIT} ]; then RESERVE' in text
    assert tr.time_guard_seconds(3600) == 2700 and tr.time_guard_seconds(86400) == 84900


def test_the_kit_deletes_nothing_and_requests_no_cpu_or_memory():
    # measure.py and tune_probe.py are pinned byte copies of earlier tools; the kit runs measure() and
    # build_tokenizer of the first and only BucketView and FrozenShared of the second (never its lock handling)
    wrapper_text = (KIT / 'run_online_tuning_regret.py').read_text()
    assert set(re.findall(r'self\.probe\.(\w+)', wrapper_text)) == {'FrozenShared', 'BucketView'}
    for path in kit_files():
        if path.suffix in ('.json', '.md') or path.name in ('measure.py', 'tune_probe.py'):
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split('#')[0] if path.suffix in ('.sh', '.sbatch') else line
            assert not re.search(r'\brm\s|\brmdir\b|rmtree|\.unlink\(|os\.remove|\bmv\s|\bshred\b|git\s+clean|\.rename\(',
                                 code), (path.name, number, line)
        if path.suffix in ('.sh', '.sbatch'):
            assert subprocess.run(['bash', '-n', str(path)], capture_output=True).returncode == 0, path.name
            assert not re.search(r'--mem\b|--mem-per|--cpus-per|--ntasks|#SBATCH -c', path.read_text()), path.name


def test_the_part_3_python_files_compile_and_import_no_torch_at_module_level(tmp_path):
    for name in ('check_tuning_regret_run.py', 'check_pilot_values.py'):
        import py_compile
        py_compile.compile(str(KIT / name), cfile=str(tmp_path / (name + 'c')), doraise=True)
        tree = ast.parse((KIT / name).read_text())
        top = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
        assert not any('torch' in ast.unparse(node) or 'numpy' in ast.unparse(node) for node in top), name


def own_files():
    return [KIT / name for name in PART_3] + [Path(__file__).resolve()]


def test_no_paths_addresses_amounts_or_attribution():
    patterns = [re.escape('/' + 'Users' + '/'), r'[\w.+-]+@[\w-]+\.[a-z]{2,}', r'\$\d', '(?i)dol' + 'lar', r'\bU' + r'SD\b',
                '(?i)co-author' + 'ed-by', '(?i)generated' + ' with', '(?i)cla' + 'ude', '(?i)an' + 'thropic',
                r'\bhf_[A-Za-z0-9]{20,}', r'\bgh[pousr]_[A-Za-z0-9]{20,}']
    for path in own_files():
        text = path.read_text()
        for pattern in patterns:
            assert not re.search(pattern, text), (path.name, pattern)


def private_words():
    """The private names to search for. They are never written in this file: they come from the environment
    (ANYTOK_PRIVATE_WORDS, comma-separated, or ANYTOK_PRIVATE_WORDS_FILE, one per line) and from the 'profiles'
    lists of the git-ignored status.json mirrors under modal_results/. 'stf' is public and never counts."""
    words = os.environ.get('ANYTOK_PRIVATE_WORDS', '').split(',')
    if os.environ.get('ANYTOK_PRIVATE_WORDS_FILE'):
        words += Path(os.environ['ANYTOK_PRIVATE_WORDS_FILE']).read_text().splitlines()
    for status in sorted((ROOT / 'modal_results').glob('*/status.json')):
        try:
            profiles = json.loads(status.read_text()).get('profiles') or []
            words += [name for name in profiles if isinstance(name, str)]
        except (OSError, ValueError, AttributeError):
            pass
    return sorted({squeezed(word) for word in words} - {'', 'stf'})


def squeezed(text):
    """Lower case with every separator removed, so a name cut up by quotes, '+' or spaces is still found."""
    return re.sub(r'[\W_]+', '', text.lower())


def private_name_files():
    """Every file of the kit folder (a README.md included, whenever it is there) and the four test files."""
    tests = Path(__file__).resolve().parent
    return kit_files() + [tests / name for name in ('test_online_tuning_regret.py', 'test_online_tuning_regret_jobs.py',
                                                    'test_online_tuning_regret_torch.py', 'cheap_regret_fakes.py')]


def test_the_private_name_search_ignores_separators_and_never_counts_stf(monkeypatch):
    monkeypatch.setenv('ANYTOK_PRIVATE_WORDS', 'Some-Name, stf ,STF,')
    monkeypatch.delenv('ANYTOK_PRIVATE_WORDS_FILE', raising=False)
    words = private_words()
    assert 'somename' in words and 'stf' not in words and '' not in words
    assert 'somename' in squeezed("x = 'some' + 'Na' 'me'  # Some_Name") and 'somename' in squeezed('SOME name')
    assert 'somename' not in squeezed('some other name')


def test_no_private_name_in_the_kit_or_its_tests():
    words = private_words()
    if not words:
        pytest.skip('SKIPPED, NOT TESTED: no private names supplied (set ANYTOK_PRIVATE_WORDS or '
                    'ANYTOK_PRIVATE_WORDS_FILE, or have the git-ignored status.json mirrors under modal_results/)')
    files = private_name_files()
    assert set(CODE_FILES) | {Path(__file__).name} <= {path.name for path in files}
    for path in files:
        raw = path.read_bytes().decode('utf-8', 'replace')
        text, lowered = squeezed(raw), raw.lower()
        # only the position of a hit is reported, never the name itself
        found = [number for number, word in enumerate(words) if word in text]
        assert not found, (path.name, 'private name number(s)', found)
        found = [number for number, word in enumerate(words)
                 if hashlib.sha256(word.encode()).hexdigest() in lowered]
        assert not found, (path.name, 'hash of private name number(s)', found)
