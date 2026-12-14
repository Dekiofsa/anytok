"""Tests of the from-scratch kit (hyak/online-from-scratch/), part 2: the run check, the submit helper, the batch
file, the fetch of the start and the upload starter.

They need no GPU, no torch and no cluster. The checker's log checks run on stand-in run folders and stand-in
reference logs (its pinned digests are swapped for the stand-ins' in each test, and checked against the real logs
where the Mac holds them); its replay runs a stand-in launcher module with the real one's propose(); the shell
scripts run against stand-in Slurm, git, quota and Python commands.
"""

import ast
import hashlib
import importlib.util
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
FOLDER = ROOT / 'hyak' / 'online-from-scratch'
NO_POLICY_FOLDER = ROOT / 'hyak' / 'online-no-policy'
MIRRORS = ROOT / 'modal_results'
ONLINE_COMMIT = 'd60ee75'
REFERENCE = json.loads((FOLDER / 'online-run-config.json').read_text())
TOTAL = 120            # the stand-in runs' length (the checker's TOTAL_UPDATES in these tests)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wrapper = load(FOLDER / 'run_online_from_scratch.py', 'from_scratch_wrapper_for_jobs')


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else Path(data).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def online_source(name):
    done = subprocess.run(['git', '-C', str(ROOT), 'show', f'{ONLINE_COMMIT}:scripts/{name}'], capture_output=True)
    if done.returncode == 0:
        return done.stdout
    copy = ROOT / 'modal_results' / 'worktrees' / 'online-regret' / 'scripts' / name
    if copy.is_file():
        return copy.read_bytes()
    pytest.skip(f'Online-RL\'s code (commit {ONLINE_COMMIT}) is not available here')


def script(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('#!/bin/bash\n' + textwrap.dedent(body).strip() + '\n')
    path.chmod(0o755)
    return path


# ---------------------------------------------------------------------------------------------------------
# The run check: stand-in logs


def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(FOLDER))
    monkeypatch.delitem(sys.modules, 'run_online_from_scratch', raising=False)
    check = load(FOLDER / 'check_from_scratch_run.py', 'from_scratch_check_under_test')
    monkeypatch.setattr(check.wrapper, 'TOTAL_UPDATES', TOTAL)
    return check


def seeds(count):
    stream = random.Random(45)
    return [stream.getrandbits(64) for _ in range(count)]


SEEDS = seeds(TOTAL)


def settings(step, kind):
    """The proposal of an update: the online run's own from update 3 on differs from a frozen policy's, and a
    learning run from scratch draws yet other ones."""
    vocab = {'frozen': 40000, 'online': 80000, 'scratch': 60000}['frozen' if step <= 2 else kind]
    return dict(mixture=dict.fromkeys('abcdefghi', 1 / 9) if step % 4 else dict(a=1.), language_mix={},
                vocab_size=vocab + step, pretokenizer=('regex', 'line256', 'no-regex')[step % 3], seed=SEEDS[step - 1])


def proposal_fields(step, kind):
    tokenizer = 'frozen' if step <= 2 else kind
    return dict(settings=settings(step, kind), rejected_settings=[], tokenizer_sha256=f'{tokenizer}-tokenizer-{step}',
                raw_batch_sha256=f'text-{step}', paired_batch_sha256=f'{tokenizer}-pairs-{step}', actual_quotas={'a': 1},
                used_bytes=100 + step, valid_examples=128, rejected_examples=0, scored_bytes=1000 + step,
                scored_tokens=300, truncated_forms=2, maximum_positions=128, total_prefix_bytes=50)


def run_row(step, mode):
    """A training row of a from-scratch run: run A (none) proposes as the no-policy run, run B (learning) as
    Online-RL in updates 1 and 2 and on its own afterwards."""
    row = proposal_fields(step, 'frozen' if mode == 'none' else 'scratch')
    row.update(step=step, student_step=step, hn_lr=wrapper.schedule(step - 1, 6e-5), lm_lr=wrapper.schedule(step - 1, 1e-6),
               raw_bpb=1.2 - step / 1000, canonical_bpb=.85, gap_bpb=.3 - step / 10000, lexical_loss=1.7,
               gradient_norm=20., policy_advantage_bpb=None if mode == 'none' else (0. if step == 1 else .01 * step))
    return row


def write_log(path, results, extra=(), first='Loading Uniform student and optimizer'):
    pairs = list(results.items()) if isinstance(results, dict) else list(results)
    with path.open('w') as stream:
        stream.write(json.dumps(dict(stage=first, step=0)) + '\n')
        for step, result in pairs:
            stream.write(json.dumps(dict(stage='train', step=step, result=result)) + '\n')
        for row in extra:
            stream.write(json.dumps(row) + '\n')
        stream.write(json.dumps(dict(stage='stopped', step=pairs[-1][0])) + '\n')


def references(folder):
    """Stand-ins for Online-RL's log, the no-policy run's log and the raw-BPB run's log, with their digests."""
    folder.mkdir(exist_ok=True)
    online = {step: dict(proposal_fields(step, 'online'), policy_advantage_bpb=.01) for step in range(1, TOTAL + 1)}
    frozen = {step: dict(proposal_fields(step, 'frozen'), policy_advantage_bpb=None) for step in range(1, TOTAL + 1)}
    write_log(folder / 'online.jsonl', online)
    write_log(folder / 'no-policy.jsonl', frozen)
    with (folder / 'raw-bpb.jsonl').open('w') as stream:
        stream.write(json.dumps(dict(stage='initial_eval')) + '\n')
        for step in [*range(1, 61), *range(41, TOTAL + 1)]:          # a resume repeats updates 41 to 60
            stream.write(json.dumps(dict(stage='train', step=step, hn_lr=wrapper.schedule(step - 1, 6e-5),
                                         lm_lr=wrapper.schedule(step - 1, 1e-6))) + '\n')
    fields = lambda row: {name: row[name] for name in (
        'settings', 'rejected_settings', 'tokenizer_sha256', 'raw_batch_sha256', 'paired_batch_sha256', 'actual_quotas',
        'used_bytes', 'valid_examples', 'rejected_examples', 'scored_bytes', 'scored_tokens', 'truncated_forms',
        'maximum_positions', 'total_prefix_bytes')}
    pins = dict(RAW_BATCHES_DIGEST=digest([online[step]['raw_batch_sha256'] for step in range(1, TOTAL + 1)]),
                ONLINE_FIRST_PROPOSALS_DIGEST=digest([fields(online[1]), fields(online[2])]),
                NO_POLICY_PROPOSALS_DIGEST=digest([fields(frozen[step]) for step in range(1, TOTAL + 1)]),
                LEARNING_RATES_DIGEST=digest([[wrapper.schedule(step - 1, 6e-5), wrapper.schedule(step - 1, 1e-6)]
                                              for step in range(1, TOTAL + 1)]))
    return pins


def build_run(run, check, mode, count, results=None):
    """A folder as a from-scratch run stopped (or, at TOTAL, complete) at its last update would leave it."""
    run.mkdir(exist_ok=True)
    this_wrapper = check.wrapper.file_sha256(check.wrapper.__file__)
    config = check.wrapper.to_from_scratch(check.wrapper.expected_identity(REFERENCE, False), this_wrapper, REFERENCE, mode)
    (run / 'run-config.json').write_text(json.dumps(config))
    results = results or {step: run_row(step, mode) for step in range(1, count + 1)}
    write_log(run / 'events.jsonl', results)
    last = max(results)
    (run / 'status.json').write_text(json.dumps(dict(stage='complete' if last == TOTAL else 'stopped', step=last)))
    for step in sorted({*range(500, last + 1, 500), last}):
        folder = run / f'step-{step:06d}'
        folder.mkdir(exist_ok=True)
        for name in ('manifest.json', 'policy.pt', 'state.pt', 'optimizer.pt'):
            (folder / name).write_text('')
    wanted = [prefix for prefix in REFERENCE['milestones'] if prefix <= last]
    if wanted:
        winner = lambda prefix: -max((results[step]['gap_bpb'], -step) for step in results if step <= prefix)[1]
        (run / 'milestones.json').write_text(json.dumps([dict(prefix=prefix, student_step=prefix, winner=dict(step=winner(prefix)))
                                                          for prefix in wanted]))
    return run


@pytest.fixture
def bench(tmp_path, monkeypatch):
    check = checker(monkeypatch)
    for name, value in references(tmp_path / 'references').items():
        monkeypatch.setattr(check, name, value)
    runs = {mode: build_run(tmp_path / f'scratch-{mode}', check, mode, 10) for mode in ('none', 'learning')}
    return types.SimpleNamespace(check=check, runs=runs, refs=tmp_path / 'references', tmp=tmp_path)


def verdict(bench, capsys, mode, *extra, last=10, run=None, lr=True):
    arguments = ['--run', run or bench.runs[mode], '--policy', mode, '--expect-last', last,
                 '--online-events', bench.refs / 'online.jsonl', '--no-policy-events', bench.refs / 'no-policy.jsonl',
                 *(['--lr-events', bench.refs / 'raw-bpb.jsonl'] if lr else []), *extra]
    status = bench.check.main([str(argument) for argument in arguments])
    return status, json.loads(capsys.readouterr().out)


def failed_with(summary, message):
    return any(message in failure for failure in summary['failures'])


def rewrite(bench, mode, change, count=10):
    results = {step: run_row(step, mode) for step in range(1, count + 1)}
    changed = change(results)
    write_log(bench.runs[mode] / 'events.jsonl', results if changed is None else changed)


def test_the_pinned_digests_are_the_design_values_and_the_real_logs_have_them(monkeypatch):
    check = checker(monkeypatch)
    assert check.RAW_BATCHES_DIGEST.startswith('f182182c') and check.NO_POLICY_PROPOSALS_DIGEST.startswith('06843b96')
    assert check.ONLINE_FIRST_PROPOSALS_DIGEST.startswith('41f4ac3d') and check.LEARNING_RATES_DIGEST.startswith('7c4b52ef')
    assert len(check.PROPOSAL_FIELDS) == 14
    logs = dict(online=MIRRORS / 'online_tokenizer_regret_20k' / 'events.jsonl',
                no_policy=MIRRORS / 'online_no_policy_20k' / 'events.jsonl',
                rates=next(iter(sorted((MIRRORS / 'regret_rl_20k_continuation' / 'report-inputs').glob('*/raw-bpb-rl-20k/events.jsonl'))), None)
                if (MIRRORS / 'regret_rl_20k_continuation' / 'report-inputs').is_dir() else None)
    if not all(path is not None and path.is_file() for path in logs.values()):
        pytest.skip('the reference logs are not on this machine')
    monkeypatch.setattr(check.wrapper, 'TOTAL_UPDATES', 20000)
    arguments = types.SimpleNamespace(online_events=logs['online'], no_policy_events=logs['no_policy'], lr_events=logs['rates'])
    failures = []
    found, used = check.load_references(arguments, failures)
    assert failures == [] and set(used) == {'online', 'no_policy', 'learning_rates'}
    assert found['learning_rates'][1] == [0.0, 0.0] and len(found['online']) == 20000


@pytest.mark.parametrize('mode', ['none', 'learning'])
def test_a_sound_folder_passes_in_each_mode(bench, capsys, mode):
    other = 'learning' if mode == 'none' else 'none'
    status, summary = verdict(bench, capsys, mode, '--partner', bench.runs[other])
    assert status == 0, summary['failures']
    assert summary['passed'] and summary['reported_not_judged'] == []
    assert summary['config']['policy_mode'] == mode and summary['config']['written_by_this_wrapper']
    assert summary['progress'] == dict(training_rows=10, status='stopped', starts=1, failed_jobs_recovered_from=[],
                                       superseded_folder=False)
    assert summary['learning_rates'] == dict(equal_to_the_closed_form_exactly=10,
                                             largest_relative_difference_from_the_closed_form=0.,
                                             compared_with_the_raw_bpb_log=True)
    assert summary['text'] == dict(compared=True, text_batches_equal_to_online_rl=10, first_text_batch_that_differs=None)
    assert summary['log']['first_proposal_that_differs_from_online_rl'] == 3
    if mode == 'none':
        assert summary['log']['proposals_equal_to_the_no_policy_run'] == 10
    assert summary['partner']['largest_difference_in_updates_1_and_2'] == 0
    assert summary['saves'] == dict(step_folders=1, milestone_checks=0)
    assert summary['checks_not_run'] == ['replay of every proposal (--replay)',
                                         'saved policies, seed streams and optimizer counters (--weights)']


def test_a_complete_run_with_its_milestone_checks(bench, capsys):
    for mode in ('none', 'learning'):
        build_run(bench.runs[mode], bench.check, mode, TOTAL)
        status, summary = verdict(bench, capsys, mode, last=TOTAL)
        assert status == 0, summary['failures']
        assert summary['progress']['status'] == 'complete' and summary['saves']['milestone_checks'] == 1
    milestones = bench.runs['none'] / 'milestones.json'
    entries = json.loads(milestones.read_text())
    milestones.write_text(json.dumps([dict(entries[0], student_step=20100)]))
    status, summary = verdict(bench, capsys, 'none', last=TOTAL)
    assert status == 1 and failed_with(summary, 'the check at 100 is labelled student_step 20100, not 100')
    milestones.write_text(json.dumps([dict(entries[0], winner=dict(step=7))]))
    status, summary = verdict(bench, capsys, 'none', last=TOTAL)
    assert status == 1 and failed_with(summary, 'the check at 100 is not on the tokenizer with the highest gap')
    (bench.runs['none'] / f'step-{TOTAL:06d}' / 'optimizer.pt').unlink()
    status, summary = verdict(bench, capsys, 'none', last=TOTAL)
    assert status == 1 and failed_with(summary, f'step-{TOTAL:06d} lacks optimizer.pt')


def shifted(rows, step, **change):
    rows[step] = dict(rows[step], **change)


@pytest.mark.parametrize('mode, change, message', [
    ('none', lambda rows: shifted(rows, 7, policy_advantage_bpb=.02), 'rows have a policy advantage, the first is update 7'),
    ('none', lambda rows: shifted(rows, 7, settings=dict(rows[7]['settings'], vocab_size=1)),
     "the proposal differs from the no-policy run's at 1 updates, the first is update 7"),
    ('none', lambda rows: shifted(rows, 5, tokenizer_sha256='other'), "differs from the no-policy run's at 1 updates, the first is update 5"),
    ('none', lambda rows: shifted(rows, 4, raw_batch_sha256='other'),
     "the text batch differs from Online-RL's at 1 updates, the first is update 4"),
    ('learning', lambda rows: shifted(rows, 2, settings=dict(rows[2]['settings'], vocab_size=1)),
     "update 2: settings differs from Online-RL's"),
    ('learning', lambda rows: shifted(rows, 1, paired_batch_sha256='other'), "update 1: paired_batch_sha256 differs from Online-RL's"),
    ('learning', lambda rows: shifted(rows, 6, policy_advantage_bpb=None), 'rows after update 1 have no policy advantage, the first is update 6'),
    ('learning', lambda rows: shifted(rows, 6, policy_advantage_bpb=math.nan), 'have no policy advantage, the first is update 6'),
    ('learning', lambda rows: shifted(rows, 1, policy_advantage_bpb=None), 'the policy advantage at update 1 is None, not 0.0'),
    ('none', lambda rows: shifted(rows, 3, settings=dict(rows[3]['settings'], seed=1)),
     'the generator seed is not the next draw of Random(45) at 1 updates, the first is update 3'),
    ('learning', lambda rows: shifted(rows, 9, student_step=20009), 'have a student_step other than their update, the first is update 9'),
    ('none', lambda rows: shifted(rows, 1, hn_lr=wrapper.schedule(20000, 6e-5)),
     'the learning rates of 1 updates are not the schedule at position update - 1, the first is update 1'),
    ('learning', lambda rows: [rows[step].update(hn_lr=wrapper.schedule(step, 6e-5), lm_lr=wrapper.schedule(step, 1e-6))
                               for step in rows] and None,
     'the learning rates of 10 updates are not the schedule at position update - 1, the first is update 1'),
    ('none', lambda rows: shifted(rows, 8, lm_lr=wrapper.schedule(7, 1e-6) * (1 + 1e-9)), 'not the schedule at position update - 1, the first is update 8'),
    ('none', lambda rows: [(step, row) for step, row in rows.items() if step != 6], 'row 6 is update 7'),
    ('learning', lambda rows: list(rows.items())[:9], 'the last training row is update 9, not 10'),
])
def test_each_fault_in_the_log_fails_the_check(bench, capsys, mode, change, message):
    rewrite(bench, mode, change)
    status, summary = verdict(bench, capsys, mode)
    assert status == 1 and not summary['passed']
    assert failed_with(summary, message), summary['failures']


def test_rates_off_in_the_last_bit_pass_the_closed_form_but_not_the_raw_bpb_log(bench, capsys):
    rewrite(bench, 'none', lambda rows: shifted(rows, 8, lm_lr=math.nextafter(wrapper.schedule(7, 1e-6), 1.)))
    status, summary = verdict(bench, capsys, 'none', lr=False)
    assert status == 0, summary['failures']
    assert summary['learning_rates']['equal_to_the_closed_form_exactly'] == 9
    assert 0 < summary['learning_rates']['largest_relative_difference_from_the_closed_form'] < 1e-15
    assert 'exact comparison with the raw-BPB run\'s learning rates (--lr-events)' in summary['checks_not_run']
    status, summary = verdict(bench, capsys, 'none')
    assert status == 1 and failed_with(summary, "differ from the raw-BPB run's, the first is update 8")


def test_a_text_divergence_fails_run_a_and_is_reported_for_run_b(bench, capsys):
    for mode in ('none', 'learning'):
        rewrite(bench, mode, lambda rows: [shifted(rows, step, raw_batch_sha256=f'moved-{step}') for step in range(6, 11)] and None)
        status, summary = verdict(bench, capsys, mode)
        assert summary['text']['first_text_batch_that_differs'] == 6
        message = "the text batch differs from Online-RL's at 5 updates, the first is update 6"
        if mode == 'none':
            assert status == 1 and failed_with(summary, message)
        else:
            assert status == 0 and summary['reported_not_judged'] == [message], summary['failures']


def test_the_partner_must_be_the_other_mode_and_agree_in_updates_1_and_2(bench, capsys):
    partner = bench.runs['learning']
    rewrite(bench, 'learning', lambda rows: shifted(rows, 2, gap_bpb=rows[2]['gap_bpb'] + 1e-3))
    status, summary = verdict(bench, capsys, 'none', '--partner', partner)
    assert status == 1 and failed_with(summary, "update 2: gap_bpb differs from the partner run's by 0.001")
    rewrite(bench, 'learning', lambda rows: shifted(rows, 1, gradient_norm=20. + 5e-7))
    status, summary = verdict(bench, capsys, 'none', '--partner', partner)
    assert status == 0 and summary['partner']['largest_difference_in_updates_1_and_2'] == pytest.approx(5e-7)
    rewrite(bench, 'learning', lambda rows: shifted(rows, 1, tokenizer_sha256='other'))
    status, summary = verdict(bench, capsys, 'none', '--partner', partner)
    assert status == 1 and failed_with(summary, "update 1: tokenizer_sha256 differs from the partner run's")
    status, summary = verdict(bench, capsys, 'none', '--partner', bench.runs['none'])
    assert status == 1 and failed_with(summary, 'was not started with --policy learning')


@pytest.mark.parametrize('name, damage, message', [
    ('online.jsonl', lambda text: text.replace('"text-17"', '"text-x"'), 'its text batches do not have the pinned digest'),
    ('online.jsonl', lambda text: text.replace('frozen-tokenizer-2"', 'frozen-tokenizer-x"'), 'its proposals of updates 1 and 2'),
    ('no-policy.jsonl', lambda text: text.replace('frozen-pairs-50"', 'frozen-pairs-x"'), 'its proposals do not have the pinned digest'),
    ('raw-bpb.jsonl', lambda text: text.replace('"step": 120,', '"step": 119,'), 'its learning rates do not have the pinned digest'),
])
def test_a_damaged_or_other_reference_log_is_refused(bench, capsys, name, damage, message):
    path = bench.refs / name
    path.write_text(damage(path.read_text()))
    status, summary = verdict(bench, capsys, 'none')
    assert status == 1 and failed_with(summary, f'{path} is not the reference this check pins: {message}'), summary['failures']


def test_config_progress_and_usage_faults(bench, capsys):
    run = bench.runs['none']
    good = (run / 'run-config.json').read_text()
    for stored, message in ((REFERENCE, 'not started by the from-scratch wrapper'),
                            (json.loads(good) | dict(seed=7), "differs from Online-RL's in more than the start"),
                            (json.loads(good) | dict(smoke=True), "is a smoke test's"),
                            (json.loads(good) | dict(policy_mode='learning'), 'started with --policy learning, not --policy none')):
        (run / 'run-config.json').write_text(json.dumps(stored))
        status, summary = verdict(bench, capsys, 'none')
        assert status == 1 and failed_with(summary, message), summary['failures']
    # a folder started by another version of the wrapper is reported (the kit must not change during a run)
    (run / 'run-config.json').write_text(json.dumps(json.loads(good) | dict(from_scratch_wrapper='0' * 64)))
    status, summary = verdict(bench, capsys, 'none')
    assert status == 0 and summary['config']['written_by_this_wrapper'] is False
    (run / 'run-config.json').write_text(good)
    rewrite(bench, 'none', lambda rows: None)
    with (run / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(stage='failed', step=10, error='Disk quota exceeded')) + '\n')
    status, summary = verdict(bench, capsys, 'none')
    assert status == 1 and failed_with(summary, 'after its last start, the first says: Disk quota exceeded')
    rewrite(bench, 'none', lambda rows: None)
    (run / 'status.json').write_text(json.dumps(dict(stage='train', step=10)))
    status, summary = verdict(bench, capsys, 'none')
    assert status == 1 and failed_with(summary, "not 'stopped' at 10")
    with pytest.raises(SystemExit) as caught:
        bench.check.main(['--run', str(run), '--policy', 'none', '--expect-last', '10',
                          '--online-events', str(bench.refs / 'online.jsonl')])
    assert caught.value.code == 2


# ---------------------------------------------------------------------------------------------------------
# The run check: the replay through a stand-in launcher module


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


class PolicyOptimizer:
    def __init__(self):
        self.state = {}

    def state_dict(self):
        return dict(state=dict(self.state))


class PolicyState:
    """The launcher's PolicyState without torch: a baseline, one parameter that moves with the advantage."""

    def __init__(self):
        self.model = Model()
        self.optimizer = PolicyOptimizer()
        self.baseline = None
        self.seed_rng = random.Random(45)

    def observe(self, log_prob, reward_bpb):
        advantage = 0. if self.baseline is None else reward_bpb - self.baseline
        self.model.preference += advantage * abs(log_prob)
        self.optimizer.state['steps'] = self.optimizer.state.get('steps', 0) + 1
        self.baseline = reward_bpb if self.baseline is None else .99 * self.baseline + .01 * reward_bpb
        return advantage

    def weights_dict(self):
        return self.model.state_dict()


def launcher_propose():
    """The real launcher's propose(), taken from its source, with the log-probabilities summed without torch."""
    tree = ast.parse(online_source('run_online_tokenizer_training.py'))
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'propose')
    source = ast.unparse(node)
    assert source.count('torch.stack(log_probs).sum()') == 1
    namespace = {}
    exec(source.replace('torch.stack(log_probs).sum()', 'sum(log_probs)'), namespace)
    return namespace['propose']


def stand_in_launcher():
    return types.SimpleNamespace(PolicyState=PolicyState, propose=launcher_propose())


REJECTED = {4: 'wiki-hi needs 131,286,328 bytes; this corpus provides 125,000,000',
            7: 'only 3 distinct eligible pieces for this request'}


class LoggingScorer:
    """What the launcher's scorer does for propose(): reject the first draw of some updates; keep the accepted one."""

    def __init__(self, step):
        self.step, self.calls, self.accepted = step, 0, None

    def prepare(self, settings, shared):
        self.calls += 1
        if self.step in REJECTED and self.calls == 1:
            raise ValueError(REJECTED[self.step])
        self.accepted = dict(settings)
        return 'batch'


def logged_run(module, mode, count=12):
    """The training rows a run of the stand-in launcher logs, in the launcher's order: propose, train, observe."""
    import numpy

    policy = (module.PolicyState if mode == 'learning' else wrapper.make_no_policy_state(module.PolicyState))()
    action_rng, training = numpy.random.default_rng(43), []
    for step in range(1, count + 1):
        scorer = LoggingScorer(step)
        _, log_prob, rejected = module.propose(scorer, policy, action_rng, None)
        gap = .3 - step / 100
        advantage = policy.observe(log_prob, gap)
        training.append((step, dict(settings=scorer.accepted, rejected_settings=rejected, gap_bpb=gap,
                                    policy_advantage_bpb=advantage)))
    return json.loads(json.dumps(training))


@pytest.fixture
def replaying(monkeypatch):
    pytest.importorskip('numpy')
    check = checker(monkeypatch)
    module = stand_in_launcher()
    return check, module, {mode: logged_run(module, mode) for mode in ('none', 'learning')}


def test_the_real_launchers_propose_and_observe_are_what_the_replay_drives():
    text = online_source('run_online_tokenizer_training.py').decode()
    tree = ast.parse(text)
    top = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    propose = ast.get_source_segment(text, top['propose'])
    assert [argument.arg for argument in top['propose'].args.args] == ['scorer', 'policy', 'action_rng', 'shared']
    for piece in ('seed = policy.seed_rng.getrandbits(64)', 'settings, log_prob = policy.model.draw(action_rng)',
                  "settings['seed'] = seed", 'batch = scorer.prepare(settings, shared)', 'except ValueError as exc:',
                  "rejected.append(dict(settings=settings, reason=str(exc)))"):
        assert piece in propose
    train = ast.get_source_segment(text, top['train'])
    assert 'advantage = None if args.smoke else policy.observe(log_prob, gap_bpb)' in train
    assert 'policy_advantage_bpb=advantage' in train and 'rejected_settings=rejected' in train
    assert 'data_rng, action_rng = random.Random(42), np.random.default_rng(43)' in train
    assert REFERENCE['action_seed'] == 43 and REFERENCE['generation_seed'] == 45


@pytest.mark.parametrize('mode', ['none', 'learning'])
def test_every_logged_draw_replays_in_each_mode(replaying, mode):
    check, module, logs = replaying
    summary = check.replay(module, logs[mode], mode, 43)
    assert summary == dict(replayed_draws=14, replayed_updates=12, within_tolerance_before=None, first_difference=None)
    assert [row['policy_advantage_bpb'] is None for _, row in logs[mode]] == [mode == 'none'] * 12
    # the frozen and the learning policy draw alike until the policy first moves
    frozen, learning = (logs[name] for name in ('none', 'learning'))
    assert [row['settings'] for _, row in frozen[:2]] == [row['settings'] for _, row in learning[:2]]
    assert frozen[2][1]['settings'] != learning[2][1]['settings']
    # each mode's log is refused by the other mode's replay, at the first advantage
    other = check.replay(module, logs['learning' if mode == 'none' else 'none'], mode, 43)
    assert other['first_difference']['update'] == 1 and 'policy advantage' in other['first_difference']['what']
    # without the advantages, the frozen policy's replay of the learning log first differs at update 3
    unjudged = [[step, dict(row, policy_advantage_bpb=None)] for step, row in logs['learning']]
    assert check.replay(module, unjudged, 'none', 43)['first_difference']['update'] == 3


@pytest.mark.parametrize('mode', ['none', 'learning'])
def test_a_replay_difference_fails_run_a_and_only_a_last_bit_one_is_reported_for_run_b(replaying, mode):
    check, module, logs = replaying

    def judged(training):
        failures, reported = [], []
        summary = check.replay(module, training, mode, 43)
        check.judge_replay(summary, mode, failures, reported)
        return summary, failures, reported

    changed = json.loads(json.dumps(logs[mode]))
    changed[6][1]['settings']['vocab_size'] += 1                           # update 7
    summary, failures, reported = judged(changed)
    assert summary['first_difference'] == dict(update=7, kind='discrete', what=summary['first_difference']['what'],
                                               size=None)
    assert 'vocab_size is' in summary['first_difference']['what']
    # a discrete difference with no earlier share difference is no last-bit effect: it fails in both modes
    assert failures[0].startswith('update 7: the replay of the') and reported == []
    # after a share that differed within 1e-12 (update 5), the same discrete difference is reported for run B
    drifted = json.loads(json.dumps(changed))
    mixture = drifted[4][1]['settings']['mixture']
    mixture[next(iter(mixture))] += 1e-13
    summary, failures, reported = judged(drifted)
    assert summary['within_tolerance_before']['update'] == 5
    assert summary['within_tolerance_before']['largest'] == pytest.approx(1e-13, rel=1e-2)
    assert (failures, reported)[mode == 'learning'][0].startswith('update 7: the replay of the')
    assert (failures, reported)[mode == 'none'] == []
    if mode == 'learning':
        assert 'after earlier shares differed within 1e-12' in reported[0]
    # a share in the last bits is the same draw; one off by more than 1e-12 is not, and for run B it is reported
    # up to 1e-9 and fails above
    for size, same, last_bits in ((1e-13, True, None), (1e-10, False, True), (1e-6, False, False)):
        changed = json.loads(json.dumps(logs[mode]))
        mixture = changed[4][1]['settings']['mixture']
        mixture[next(iter(mixture))] += size
        summary, failures, reported = judged(changed)
        assert (summary['first_difference'] is None) == same
        if not same:
            assert summary['first_difference']['kind'] == 'continuous' and summary['first_difference']['update'] == 5
            assert summary['first_difference']['size'] == pytest.approx(size, rel=1e-2)
            assert (len(reported), len(failures)) == ((1, 0) if mode == 'learning' and last_bits else (0, 1))
    # a rejected draw that is missing from the log puts every later draw out of step
    changed = json.loads(json.dumps(logs[mode]))
    changed[3][1]['rejected_settings'] = []
    assert judged(changed)[0]['first_difference']['update'] == 4
    # an advantage that is not the replayed one
    changed = json.loads(json.dumps(logs[mode]))
    changed[8][1]['policy_advantage_bpb'] = .5
    summary, failures, reported = judged(changed)
    assert summary['first_difference']['update'] == 9 and 'policy advantage' in summary['first_difference']['what']
    assert summary['first_difference']['kind'] == 'reward' and len(failures) == 1 and reported == []
    if mode == 'learning':
        # off in the last bit only, it is the same advantage
        changed[8][1]['policy_advantage_bpb'] = logs[mode][8][1]['policy_advantage_bpb'] * (1 + 1e-14)
        assert judged(changed)[0]['first_difference'] is None
        # off by more than 1e-12 relative it fails even when small: the advantage is plain float arithmetic
        changed[8][1]['policy_advantage_bpb'] = logs[mode][8][1]['policy_advantage_bpb'] * (1 + 1e-10)
        summary, failures, reported = judged(changed)
        assert summary['first_difference']['kind'] == 'reward' and len(failures) == 1 and reported == []
    # a logged rejection the launcher would not have retried is a fault of the log in both modes
    changed = json.loads(json.dumps(logs[mode]))
    changed[6][1]['rejected_settings'][0]['reason'] = 'Unexpected realized vocabulary or byte budget'
    with pytest.raises(ValueError, match='update 7: the logged rejection'):
        check.replay(module, changed, mode, 43)


@pytest.mark.parametrize('mode', ['none', 'learning'])
def test_a_flipped_choice_is_reported_for_run_b_only_when_its_draws_shares_are_in_the_last_bits(replaying, mode):
    check, module, logs = replaying

    def judged(web=0., code=0., drift=True, rejected=0., flip='vocab_size'):
        """Update 7 (web and code shares, one rejected draw before it) with `flip` changed, after a share that
        differed by 1e-13 at update 5 when `drift`."""
        training = json.loads(json.dumps(logs[mode]))
        if drift:
            training[4][1]['settings']['mixture']['web'] += 1e-13
        settings = training[6][1]['settings']
        settings['mixture']['web'] += web
        settings['mixture']['code'] += code
        if flip == 'vocab_size':
            settings['vocab_size'] += 1
        elif flip == 'pretokenizer':
            settings['pretokenizer'] = 'line256' if settings['pretokenizer'] != 'line256' else 'regex'
        elif flip == 'mixture':
            settings['mixture'] = dict(code=1.)
        training[6][1]['rejected_settings'][0]['settings']['mixture']['web'] += rejected
        failures, reported = [], []
        summary = check.replay(module, training, mode, 43)
        check.judge_replay(summary, mode, failures, reported)
        assert summary['first_difference']['update'] == 7 and len(failures) + len(reported) == 1
        return summary['first_difference'], bool(reported)

    # a real divergence: the choice flipped and a share is far beyond the last bits; it fails in both modes,
    # also when the share far off is not the first of the draw that differs, and for either flipped field
    for flip in ('vocab_size', 'pretokenizer'):
        difference, only_reported = judged(web=1e-3, flip=flip)
        assert difference['kind'] == 'continuous' and difference['size'] == pytest.approx(1e-3, rel=1e-6)
        assert not only_reported
    difference, only_reported = judged(web=1e-10, code=1e-3)
    assert difference['size'] == pytest.approx(1e-3, rel=1e-6) and 'mixture[code]' in difference['what']
    assert not only_reported
    # the same flip with the draw's shares in the last bits is reported for run B: shares beyond 1e-12 up to 1e-9,
    # shares within 1e-12 after an earlier share differed, or a share within 1e-12 earlier in the same update
    for case, kind in ((dict(web=1e-10), 'continuous'), (dict(web=1e-13), 'discrete'), (dict(), 'discrete'),
                       (dict(web=1e-13, drift=False), 'discrete'), (dict(rejected=1e-13, drift=False), 'discrete'),
                       (dict(flip='mixture'), 'discrete')):
        difference, only_reported = judged(**case)
        assert difference['kind'] == kind and only_reported == (mode == 'learning'), case
    # with no share difference anywhere before it, a flipped choice fails in both modes, as before
    difference, only_reported = judged(drift=False)
    assert difference['kind'] == 'discrete' and not only_reported


def test_the_saved_policy_is_compared_with_the_replayed_one(replaying, tmp_path):
    check, module, logs = replaying
    saves = {}
    for step in (6, 12):
        folder = tmp_path / f'step-{step:06d}'
        folder.mkdir()
        (folder / 'policy.pt').write_text('')
        (folder / 'state.pt').write_text('')
    training = logs['learning']
    replayed = {}

    def record(step, policy):
        replayed[step] = (policy.weights_dict(), policy.baseline)

    check.replay(module, training, 'learning', 43, record)
    for step in (6, 12):
        saves[tmp_path / f'step-{step:06d}' / 'policy.pt'] = replayed[step][0]
        saves[tmp_path / f'step-{step:06d}' / 'state.pt'] = dict(bandit=dict(baseline=replayed[step][1]))
    differ = lambda left, right: max(abs(a - b) / max(1., abs(a), abs(b)) for a, b in zip(left, right))
    saved, checked = check.saved_policy_check(tmp_path, saves.__getitem__, differ)
    assert check.replay(module, training, 'learning', 43, saved)['first_difference'] is None
    assert checked == dict(saved_policies_compared=2)

    def judged():
        failures, reported = [], []
        summary = check.replay(module, training, 'learning', 43, saved)
        check.judge_replay(summary, 'learning', failures, reported)
        return summary, failures, reported

    for size, last_bits in ((1e-10, True), (1e-6, False)):
        saves[tmp_path / 'step-000012' / 'policy.pt'] = dict(preference=[replayed[12][0]['preference'][0] + size])
        summary, failures, reported = judged()
        assert summary['first_difference'] == dict(update=12, kind='continuous', what='step-000012: the saved policy '
                                                   'differs from the replayed one in preference',
                                                   size=summary['first_difference']['size'])
        assert summary['first_difference']['size'] == pytest.approx(size, rel=1e-2)
        assert (len(reported), len(failures)) == ((1, 0) if last_bits else (0, 1))
    saves[tmp_path / 'step-000012' / 'policy.pt'] = dict(other=[0.])
    summary, failures, reported = judged()
    assert summary['first_difference']['kind'] == 'structure' and len(failures) == 1 and reported == []
    saves[tmp_path / 'step-000012' / 'policy.pt'] = replayed[12][0]
    saves[tmp_path / 'step-000006' / 'state.pt'] = dict(bandit=dict(baseline=None))
    summary, failures, reported = judged()
    assert 'saved reward baseline None' in summary['first_difference']['what']
    assert summary['first_difference']['kind'] == 'reward' and len(failures) == 1 and reported == []


# ---------------------------------------------------------------------------------------------------------
# The run check: the saves (stand-in torch files)


class Saves:
    """Step folders whose torch files are dictionaries held here; load(path, mmap) returns them."""

    def __init__(self, run):
        self.run, self.files = run, {}

    def add(self, step, policy, bandit=None, counters=None, state_step=None):
        folder = self.run / f'step-{step:06d}'
        folder.mkdir(parents=True, exist_ok=True)
        self.files[folder / 'policy.pt'] = policy
        if bandit is not None:
            self.files[folder / 'state.pt'] = dict(step=step if state_step is None else state_step, bandit=bandit)
            self.files[folder / 'optimizer.pt'] = dict(state={index: dict(step=float(value))
                                                             for index, value in enumerate(counters or [step] * 3)})
        for path in self.files:
            path.write_text('')

    def load(self, path, mmap):
        return self.files[path]


def bandit(step, moved):
    stream = random.Random(45)
    for _ in range(step):
        stream.getrandbits(64)
    version, internal, gauss = stream.getstate()
    return dict(model=dict(preference=[.3 if moved else 0.]), baseline=.25 if moved else None,
                optimizer=dict(state={'0': 1} if moved else {}), seed_rng=(version, list(internal), gauss))


@pytest.mark.parametrize('mode', ['none', 'learning'])
def test_the_saved_states_and_optimizer_counters(monkeypatch, tmp_path, mode):
    check = checker(monkeypatch)
    nonzero = lambda values: any(value != 0 for value in values)
    moved = mode == 'learning'

    def judged(saves):
        failures = []
        return check.check_saved_states(saves.run, mode, 45, saves.load, nonzero, failures), failures

    saves = Saves(tmp_path / 'run')
    saves.add(60, dict(preference=[.3 if moved else 0.]), bandit(60, moved))
    saves.add(100, dict(preference=[.4 if moved else 0.]))                       # a weights-only save
    saves.add(120, dict(preference=[.5 if moved else 0.]), bandit(120, moved), counters=[120, 119, 120])
    checked, failures = judged(saves)
    assert failures == []
    assert checked == dict(policy_files=3, full_saves=2, optimizer_files=2, counters_below_the_update=1)
    for change, message in (
            (lambda: saves.add(120, dict(preference=[.5]), bandit(120, moved), counters=[20120] * 3),
             "step counters reach 20120, not the restart's update 120"),
            (lambda: saves.add(120, dict(preference=[.5]), bandit(120, moved), counters=[60] * 3), 'reach 60, not'),
            (lambda: saves.add(120, dict(preference=[.5]), bandit(119, moved)), 'seed stream is not 120 draws'),
            (lambda: saves.add(120, dict(preference=[.5]), bandit(120, moved), state_step=119), 'state.pt is the state after update 119'),
            (lambda: saves.add(120, dict(preference=[.5]), bandit(120, not moved)),
             'not at its start' if mode == 'none' else 'has not moved')):
        change()
        failures = judged(saves)[1]
        assert any(message in failure for failure in failures), failures
        saves.add(120, dict(preference=[.5 if moved else 0.]), bandit(120, moved))
    if mode == 'none':
        saves.add(100, dict(preference=[1e-30]))
        assert 'step-000100: the saved policy is not at its start' in judged(saves)[1]
    assert judged(Saves(tmp_path / 'empty'))[1] == ['no step folder to check']


# ---------------------------------------------------------------------------------------------------------
# The submit helper, against stand-in Slurm commands


CODE_FILES = ('run_online_from_scratch.py', 'check_scratch_start.py', 'online-run-config.json',
              'scratch-start-manifest.json', 'online_from_scratch.sbatch', 'submit_from_scratch.sh',
              'check_from_scratch_run.py')
START_FILES = ('manifest.json', 'lm.pt', 'hypernet/config.json', 'hypernet/model.safetensors', 'optimizer.pt')
SCRUBBED = 'mmfs1 FILESET {used} 1300000 1300000 36 {grace} | 1323981039 0 0 4336 none'
MINE = 'mmfs1 scrubbed USR {used} 102400 112640 0 {grace} | 10234 0 0 0 none'
COMMIT = '384350b4bb1f9dcd7b299ae81fec8d592236d34f'
KEPT = ('ANYTOK_PYTHON', 'ANYTOK_SCRATCH_WRAPPER', 'HF_HUB_OFFLINE', 'HF_HOME', 'PYTHONDONTWRITEBYTECODE', 'PYTHONNOUSERSITE',
        'ANYTOK_START_CHECK', 'ANYTOK_INPUTS', 'ANYTOK_START', 'ANYTOK_STAGED', 'ANYTOK_RUN', 'ANYTOK_START_REPORT',
        'ANYTOK_UNIFORM')


class Cluster:
    def __init__(self, tmp):
        self.tmp = tmp
        self.p, self.s, self.bin = tmp / 'projects' / 'stf' / 'me', tmp / 'scrubbed' / 'me', tmp / 'bin'
        self.home = self.p / 'anytok-online-from-scratch'
        self.work = self.s / 'anytok-online-20k'
        self.clone = self.p / 'anytok-online-regret'
        self.setup = self.p / 'anytok-online-setup'
        self.inputs = self.p / 'anytok-data' / 'input'
        self.start = self.p / 'anytok-data' / 'scratch-start' / 'step-000000'
        self.uniform = self.work / 'uniform-init' / 'checkpoints' / 'step-020000'
        self.queues = tmp / 'queues'
        interpreter = self.p / 'anytok-data' / 'env' / 'train' / 'bin' / 'python'
        for folder in (self.home, self.clone / 'scripts', self.inputs / 'warmup', interpreter.parent, self.setup,
                       self.uniform / 'hypernet', self.start / 'hypernet', self.bin, self.queues):
            folder.mkdir(parents=True)
        for name in CODE_FILES:
            shutil.copy(FOLDER / name, self.home / name)
        self.wrapper_sha = sha256(self.home / 'run_online_from_scratch.py')
        (self.clone / 'scripts' / 'run_online_tokenizer_training.py').write_text('the launcher\n')
        for name in ('recipe.json', 'warmup/config.json', 'warmup/model.safetensors'):
            (self.inputs / name).write_text('{}')
        for name in START_FILES:
            (self.start / name).write_text(name)
        (self.setup / 'pip-freeze-regret-run.txt').write_text('numpy==2.4.1\ntorch==2.15.0+cu132\n')
        (self.setup / 'online-regret.sha256').write_text('0  scripts/run_online_tokenizer_training.py\n')
        self.calls = tmp / 'sbatch-calls.jsonl'
        self.python_calls = tmp / 'python-calls.txt'
        script(interpreter, f'''
            echo "$*" >> "{self.python_calls}"
            case " $* " in
              *" -m pip freeze --all "*) cat "${{FAKE_FREEZE:-{self.setup}/pip-freeze-regret-run.txt}}";;
              *" --preflight "*)
                if [ -n "${{FAKE_PREFLIGHT_FAILS:-}}" ]; then echo '{{"preflight": "failed", "problems": ["x differs"]}}'; exit 1; fi
                present=true; [ -z "${{FAKE_STAGED_ABSENT:-}}" ] || present=false
                echo "a warning printed before the answer"
                printf '{{\\n  "expected_run_config": {{"policy_mode": "stand-in", "start": "from scratch"}},\\n  "preflight": "passed",\\n  "problems": [],\\n  "staged_trainer_present": %s\\n}}\\n' "$present";;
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
              *) echo "${{FAKE_SBATCH_ANSWER:-700001}}";;
            esac
        ''')
        script(self.bin / 'squeue', f'''
            [ -z "${{FAKE_SQUEUE_FAILS:-}}" ] || {{ echo "squeue: error: timeout" >&2; exit 1; }}
            for argument in "$@"; do case $argument in --name=*) name=${{argument#--name=}};; esac; done
            if [ -n "${{FAKE_QUEUE_LATER:-}}" ] && [ "$name" = "${{FAKE_QUEUE_LATER_NAME:-}}" ]; then
              calls=$(cat "$FAKE_QUEUE_CALLS" 2>/dev/null || echo 0)
              echo $((calls + 1)) > "$FAKE_QUEUE_CALLS"
              [ "$calls" -lt 1 ] || echo "$FAKE_QUEUE_LATER"
            else
              cat "{self.queues}/$name" 2>/dev/null || true
            fi
        ''')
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
              */scripts/run_online_tokenizer_training.py) echo "${{FAKE_SHA:-{wrapper.LAUNCHER_SHA256}}}  ${{1}}";;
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

    def submit(self, *arguments, **environment):
        return subprocess.run(['bash', str(self.home / 'submit_from_scratch.sh'), *map(str, arguments)], capture_output=True,
                              text=True, env=dict(self.environment, **environment), cwd=self.tmp)

    def queued(self, policy, *jobs):
        (self.queues / f'anytok-scratch-{policy}').write_text(''.join(f'{job}\n' for job in jobs))

    def sbatch_calls(self):
        return [json.loads(line) for line in self.calls.read_text().splitlines()] if self.calls.exists() else []

    def rows(self):
        path = self.home / 'submissions.jsonl'
        return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []

    def folder_at(self, policy, folder, step, stage='stopped', full_saves=None, started_with=None, mode=None):
        run = self.work / f'scratch-{policy}-{folder}'
        run.mkdir(parents=True, exist_ok=True)
        (run / 'status.json').write_text(json.dumps(dict(stage=stage, step=step)))
        (run / 'run-config.json').write_text(json.dumps(dict(
            from_scratch_wrapper=started_with or self.wrapper_sha,
            policy_mode=mode or ('none' if policy == 'no-policy' else 'learning'))))
        for save in ([step] if full_saves is None else full_saves):
            (run / f'step-{save:06d}').mkdir(exist_ok=True)
            (run / f'step-{save:06d}' / 'state.pt').write_text('')
        return run


@pytest.fixture
def cluster(tmp_path):
    return Cluster(tmp_path)


def test_check_runs_every_gate_asks_slurm_and_submits_nothing(cluster):
    done = cluster.submit('check', 'otherlab', 'policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00')
    assert done.returncode == 0, done.stderr
    assert 'RESULT: every gate passed; nothing was submitted' in done.stdout and 'Job 1 to start at' in done.stdout
    assert '"policy_mode": "stand-in"' in done.stdout                          # the run description is shown
    assert 'the start check first' in done.stdout and "with Uniform's step 20,000" in done.stdout
    (call,) = cluster.sbatch_calls()
    assert call['arguments'][0] == '--test-only'
    asked = cluster.python_calls.read_text().splitlines()
    assert asked == ['-m pip freeze --all',
                     f'{cluster.home}/run_online_from_scratch.py --preflight --launcher '
                     f'{cluster.clone}/scripts/run_online_tokenizer_training.py --policy learning --start {cluster.start} '
                     f'--inputs {cluster.inputs} --staged {cluster.work}']
    assert cluster.rows() == [] and not (cluster.home / '.submit.lock').exists()
    assert not (cluster.work / 'logs' / 'scratch-code').exists()


@pytest.mark.parametrize('policy, mode, stop', [('no-policy', 'none', 16000), ('policy', 'learning', 12000)])
def test_the_first_job_of_a_run_is_the_online_runs_line_with_the_wrapper_and_the_start_check(cluster, policy, mode, stop):
    done = cluster.submit('submit', 'otherlab', policy, 'run', 'fresh', stop, 'normal', '24:00:00')
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[-1] == '700001'
    (call,) = cluster.sbatch_calls()
    run, home, work = cluster.work / f'scratch-{policy}-run', cluster.home, cluster.work
    assert call['arguments'] == [
        '--parsable', '--account=otherlab', '--qos=normal', '--time=24:00:00', f'--job-name=anytok-scratch-{policy}',
        f'--output={work}/logs/scratch-{policy}-run-%j.log', f'{home}/online_from_scratch.sbatch', '--policy', mode,
        '--inputs', str(cluster.inputs), '--checkpoint', str(cluster.start), '--output', str(run), '--stop-after', str(stop)]
    assert Path(call['cwd']).resolve() == cluster.clone.resolve()
    assert call['environment'] == dict(
        ANYTOK_PYTHON=f'{cluster.p}/anytok-data/env/train/bin/python', ANYTOK_SCRATCH_WRAPPER=f'{home}/run_online_from_scratch.py',
        HF_HUB_OFFLINE='1', HF_HOME=f'{work}/.hf-home', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
        ANYTOK_START_CHECK='1', ANYTOK_INPUTS=str(cluster.inputs), ANYTOK_START=str(cluster.start), ANYTOK_STAGED=str(work),
        ANYTOK_RUN=str(run), ANYTOK_START_REPORT=f'{work}/logs/start-check-{policy}-run', ANYTOK_UNIFORM=str(cluster.uniform))
    (record,) = cluster.rows()
    assert {key: record[key] for key in record if key != 'at'} == dict(
        job='700001', account='otherlab', policy=policy, folder='run', kind='fresh', start=0, stop=stop, qos='normal',
        limit='24:00:00', after='', start_check=True, wrapper=cluster.wrapper_sha)
    kept = work / 'logs' / 'scratch-code' / '700001'
    assert {path.name: sha256(path) for path in kept.iterdir()} == {name: sha256(home / name) for name in CODE_FILES}
    everything = ' '.join(call['arguments'] + [value for value in call['environment'].values() if value] + [call['cwd']])
    assert 'otherlab' not in everything.replace('--account=otherlab', '') and '/gpfs/projects/' not in everything


def test_the_second_fresh_job_starts_15_minutes_after_the_other_runs(cluster):
    assert cluster.submit('submit', 'stf', 'no-policy', 'run', 'fresh', 16000, 'normal', '24:00:00').returncode == 0
    refused = cluster.submit('submit', 'stf', 'policy', 'run', 'fresh', 12000, 'normal', '24:00:00', 700001)
    assert refused.returncode == 1 and 'is not queued or running as a job of the no-policy run' in refused.stderr
    cluster.queued('policy', 700001)                          # the job id under this run's own name is not the other's
    refused = cluster.submit('submit', 'stf', 'policy', 'run', 'fresh', 12000, 'normal', '24:00:00', 700001)
    assert refused.returncode == 1 and 'already queued or running: 700001' in refused.stderr
    cluster.queued('policy')
    cluster.queued('no-policy', 700001)
    done = cluster.submit('submit', 'stf', 'policy', 'run', 'fresh', 12000, 'normal', '24:00:00', 700001,
                          FAKE_SBATCH_ANSWER='700002')
    assert done.returncode == 0, done.stderr
    arguments = cluster.sbatch_calls()[-1]['arguments']
    assert arguments[6] == '--dependency=after:700001+15' and '--kill-on-invalid-dep=yes' not in arguments
    assert '--resume' not in arguments and arguments[arguments.index('--policy') + 1] == 'learning'
    assert cluster.rows()[-1] | dict(at=None) == dict(
        at=None, job='700002', account='stf', policy='policy', folder='run', kind='fresh', start=0, stop=12000, qos='normal',
        limit='24:00:00', after='700001', start_check=True, wrapper=cluster.wrapper_sha)
    # the job to stagger behind must be the other run's last submission for the folder, from the start
    cluster.queued('policy')
    cluster.queued('no-policy', 700009)
    refused = cluster.submit('check', 'stf', 'policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', 700009)
    assert refused.returncode == 1 and "is not the no-policy run's last submission for the rehearsal folder" in refused.stderr


def test_a_follow_up_finds_its_own_runs_job_when_the_two_runs_interleave(cluster):
    assert cluster.submit('submit', 'stf', 'no-policy', 'run', 'fresh', 16000, 'normal', '24:00:00').returncode == 0
    cluster.queued('no-policy', 700001)
    assert cluster.submit('submit', 'stf', 'policy', 'run', 'fresh', 12000, 'normal', '24:00:00', 700001,
                          FAKE_SBATCH_ANSWER='700002').returncode == 0
    cluster.queued('policy', 700002)
    done = cluster.submit('submit', 'stf', 'no-policy', 'run', 'resume', 20000, 'normal', '06:00:00', 700001,
                          FAKE_SBATCH_ANSWER='700003')
    assert done.returncode == 0, done.stderr
    arguments = cluster.sbatch_calls()[-1]['arguments']
    assert arguments[6:8] == ['--dependency=afterok:700001', '--kill-on-invalid-dep=yes']
    assert arguments[-1] == '--resume' and '--stop-after' not in arguments
    assert cluster.sbatch_calls()[-1]['environment']['ANYTOK_START_CHECK'] == '0'
    assert cluster.sbatch_calls()[-1]['environment']['ANYTOK_START'] is None
    assert (cluster.rows()[-1]['start'], cluster.rows()[-1]['start_check']) == (16000, False)
    done = cluster.submit('submit', 'stf', 'policy', 'run', 'resume', 20000, 'normal', '16:00:00', 700002,
                          FAKE_SBATCH_ANSWER='700004')
    assert done.returncode == 0, done.stderr
    assert cluster.rows()[-1]['start'] == 12000 and cluster.rows()[-1]['after'] == '700002'
    # another run's job, or one that runs to the end, is refused
    cluster.queued('no-policy', 700002)
    refused = cluster.submit('submit', 'stf', 'no-policy', 'run', 'resume', 20000, 'normal', '06:00:00', 700002)
    assert refused.returncode == 1 and 'is not the last submission for the no-policy run folder' in refused.stderr
    cluster.queued('policy', 700004)
    refused = cluster.submit('submit', 'stf', 'policy', 'run', 'resume', 20000, 'normal', '16:00:00', 700004)
    assert refused.returncode == 1 and 'runs to the end' in refused.stderr
    assert len(cluster.sbatch_calls()) == 4


@pytest.mark.parametrize('arguments, fits', [
    (('policy', 'run', 'fresh', 12000, 'normal', '24:00:00'), True),
    (('policy', 'run', 'fresh', 13000, 'normal', '24:00:00'), False),
    (('no-policy', 'run', 'fresh', 16000, 'normal', '24:00:00'), True),
    (('no-policy', 'run', 'fresh', 18500, 'normal', '24:00:00'), False),
    (('policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), True),
])
def test_the_pace_gate_per_mode(cluster, arguments, fits):
    done = cluster.submit('check', 'stf', *arguments)
    assert (done.returncode == 0) == fits, done.stdout + done.stderr
    if not fits:
        assert 'more than the limit' in done.stderr


def test_the_follow_ups_fit_their_limits(cluster):
    cluster.folder_at('policy', 'run', 12000)
    assert cluster.submit('check', 'stf', 'policy', 'run', 'resume', 20000, 'normal', '16:00:00').returncode == 0
    refused = cluster.submit('check', 'stf', 'policy', 'run', 'resume', 20000, 'normal', '14:00:00')
    assert refused.returncode == 1 and '8000 updates need about 53700 s' in refused.stderr
    cluster.folder_at('no-policy', 'run', 16000)
    assert cluster.submit('check', 'stf', 'no-policy', 'run', 'resume', 20000, 'normal', '06:00:00').returncode == 0


def test_resume_and_recover_check_the_mode_and_the_wrapper_and_run_the_start_check_only_from_0(cluster):
    cluster.folder_at('no-policy', 'rehearsal', 60)
    done = cluster.submit('submit', 'stf', 'no-policy', 'rehearsal', 'resume', 120, 'debug', '00:30:00')
    assert done.returncode == 0, done.stderr
    assert 'no start check (the job continues a restart save)' in done.stdout
    assert cluster.sbatch_calls()[-1]['environment']['ANYTOK_START_CHECK'] == '0'
    cluster.folder_at('no-policy', 'rehearsal', 60, mode='learning')
    refused = cluster.submit('submit', 'stf', 'no-policy', 'rehearsal', 'resume', 120, 'debug', '00:30:00')
    assert refused.returncode == 1 and "started with --policy 'learning', not --policy none" in refused.stderr
    cluster.folder_at('no-policy', 'rehearsal', 60, started_with='0' * 64)
    refused = cluster.submit('submit', 'stf', 'no-policy', 'rehearsal', 'resume', 120, 'debug', '00:30:00')
    assert refused.returncode == 1 and 'another version of the wrapper' in refused.stderr
    for stage in ('complete', 'failed', 'train'):
        cluster.folder_at('policy', 'run', 12000, stage=stage)
        refused = cluster.submit('submit', 'stf', 'policy', 'run', 'resume', 20000, 'normal', '16:00:00')
        assert refused.returncode == 1 and f"status is '{stage}', not 'stopped'" in refused.stderr
    # recover from the newest full save: no start check; with none: the start check, like a fresh start
    cluster.folder_at('policy', 'run', 13437, stage='train', full_saves=[2000, 12000])
    done = cluster.submit('submit', 'stf', 'policy', 'run', 'recover', 20000, 'normal', '16:00:00')
    assert done.returncode == 0 and 'recovering from the full save at update 12000' in done.stdout
    assert cluster.sbatch_calls()[-1]['environment']['ANYTOK_START_CHECK'] == '0'
    shutil.move(str(cluster.work / 'scratch-policy-run'), str(cluster.tmp / 'set-aside'))
    cluster.folder_at('policy', 'run', 300, stage='failed', full_saves=[])
    done = cluster.submit('submit', 'stf', 'policy', 'run', 'recover', 12000, 'normal', '24:00:00')
    assert done.returncode == 0, done.stderr
    assert 'recovering from the start' in done.stdout
    environment = cluster.sbatch_calls()[-1]['environment']
    assert environment['ANYTOK_START_CHECK'] == '1' and environment['ANYTOK_START'] == str(cluster.start)
    assert '--resume' in cluster.sbatch_calls()[-1]['arguments'] and cluster.rows()[-1]['start_check'] is True
    refused = cluster.submit('submit', 'stf', 'policy', 'run', 'recover', 12000, 'normal', '24:00:00',
                             FAKE_STAGED_ABSENT='1')
    assert refused.returncode == 1 and 'staged trainer folder' in refused.stderr


def test_the_start_check_needs_the_staged_trainer_and_uses_uniform_only_when_present(cluster):
    refused = cluster.submit('submit', 'stf', 'policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', FAKE_STAGED_ABSENT='1')
    assert refused.returncode == 1 and 'so the start check could not run' in refused.stderr
    cluster.folder_at('policy', 'rehearsal', 60)
    assert cluster.submit('check', 'stf', 'policy', 'rehearsal', 'resume', 120, 'debug', '00:30:00',
                          FAKE_STAGED_ABSENT='1').returncode == 0
    shutil.move(str(cluster.work / 'scratch-policy-rehearsal'), str(cluster.tmp / 'set-aside'))
    shutil.move(str(cluster.uniform / 'hypernet'), str(cluster.tmp / 'uniform-hypernet'))
    done = cluster.submit('submit', 'stf', 'policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00',
                          ANYTOK_UNIFORM='/somewhere/else', ANYTOK_START_CHECK='1')
    assert done.returncode == 0, done.stderr
    assert "Uniform's step 20,000 not there" in done.stdout
    assert cluster.sbatch_calls()[-1]['environment']['ANYTOK_UNIFORM'] is None


@pytest.mark.parametrize('missing', [*(f'start/{name}' for name in START_FILES), 'inputs/warmup/config.json',
                                     'inputs/warmup/model.safetensors', 'home/check_scratch_start.py',
                                     'home/scratch-start-manifest.json', 'home/check_from_scratch_run.py'])
def test_each_file_the_job_needs_is_gated(cluster, missing):
    where, name = missing.split('/', 1)
    path = dict(start=cluster.start, inputs=cluster.inputs, home=cluster.home)[where] / name
    path.unlink()
    refused = cluster.submit('submit', 'stf', 'no-policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00')
    assert refused.returncode == 1 and f'missing {path}' in refused.stderr
    assert cluster.sbatch_calls() == []


@pytest.mark.parametrize('arguments, environment, message', [
    (('policy', 'run', 'fresh', 16001, 'normal', '24:00:00'), {}, 'multiple of 500'),
    (('policy', 'run', 'fresh', 20500, 'normal', '24:00:00'), {}, 'between 1 and 20000'),
    (('policy', 'rehearsal', 'fresh', 60, 'debug', '02:00:00'), {}, 'at most 01:00:00'),
    (('policy', 'run', 'fresh', 2000, 'normal', '30:00:00'), {}, 'at most 24:00:00'),
    (('policy', 'run', 'recover', 2000, 'normal', '10:00:00', 5), {}, 'AFTER_JOB goes with resume or fresh only'),
    (('policy', 'rehearsal', 'resume', 120, 'debug', '00:30:00'), {}, 'nothing to continue'),
    (('policy', 'rehearsal', 'resume', 120, 'debug', '00:30:00', 5), {}, 'is not the one job of this run'),
    (('policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_SHA='0' * 64), 'not the one Online-RL used'),
    (('policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(SOME_CACHE='/gpfs/projects/otherlab/cache'),
     "point into another group's project folder: SOME_CACHE"),
    (('policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(SCRATCH_P='/gpfs/projects/otherlab/me'),
     "is in another group's project folder"),
    (('policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_FREEZE='/dev/null'), 'packages differ'),
    (('policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_PREFLIGHT_FAILS='1'),
     'the code, the tokenizer generator, the start or the warm-up differs'),
    (('no-policy', 'run', 'fresh', 16000, 'normal', '24:00:00'),
     dict(FAKE_SCRUBBED=SCRUBBED.format(used=1299500, grace='none')), 'only 464 GiB are free'),
    (('no-policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_SQUEUE_FAILS='1'), 'squeue failed'),
    (('no-policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_HEAD='0' * 40), 'the clone is not at commit'),
    (('no-policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_PATCH_CHANGED='1'), 'reviewed patch'),
    (('no-policy', 'run', 'fresh', 16000, 'normal', '24:00:00'), dict(FAKE_MINE=MINE.format(used=102000, grace='none')),
     'only 400 GiB are left of my own scrubbed quota'),
])
def test_refusals_submit_nothing(cluster, arguments, environment, message):
    refused = cluster.submit('submit', 'stf', *arguments, **environment)
    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert message in refused.stderr
    assert cluster.sbatch_calls() == [] and cluster.rows() == []
    assert not (cluster.home / '.submit.lock').exists()


def test_a_job_that_appears_while_the_helper_runs_stops_the_submit_and_the_lock(cluster, tmp_path):
    refused = cluster.submit('submit', 'stf', 'policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', FAKE_QUEUE_LATER='700055',
                             FAKE_QUEUE_LATER_NAME='anytok-scratch-policy', FAKE_QUEUE_CALLS=str(tmp_path / 'queue-calls'))
    assert refused.returncode == 1 and 'already queued or running: 700055' in refused.stderr
    assert cluster.sbatch_calls() == [] and not (cluster.home / '.submit.lock').exists()
    failed = cluster.submit('submit', 'stf', 'policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', FAKE_SBATCH_FAILS='1')
    assert failed.returncode == 3 and 'sbatch called' in (cluster.home / '.submit.lock' / 'note').read_text()
    blocked = cluster.submit('submit', 'stf', 'no-policy', 'rehearsal', 'fresh', 60, 'debug', '00:30:00')
    assert blocked.returncode == 1 and 'one ended after calling sbatch' in blocked.stderr


@pytest.mark.parametrize('arguments', [
    ('submit', 'stf', 'learning', 'run', 'fresh', 16000, 'normal', '24:00:00'),
    ('submit', 'stf', 'none', 'run', 'fresh', 16000, 'normal', '24:00:00'),
    ('submit', 'Not-An-Account', 'policy', 'run', 'fresh', 16000, 'normal', '24:00:00'),
    ('submit', 'stf', 'policy', 'elsewhere', 'fresh', 60, 'debug', '00:30:00'),
    ('submit', 'stf', 'policy', 'run', 'restart', 16000, 'normal', '24:00:00'),
    ('submit', 'stf', 'policy', 'run', 'fresh', 'many', 'normal', '24:00:00'),
    ('submit', 'stf', 'policy', 'run', 'fresh', 16000, 'normal', '24h'),
    ('submit', 'stf', 'run', 'fresh', 16000, 'normal', '24:00:00'),
    ('submit', 'stf', 'policy', 'run', 'resume', 20000, 'normal', '06:00:00', 'job7'),
])
def test_wrong_usage_is_refused(cluster, arguments):
    refused = cluster.submit(*arguments)
    assert refused.returncode == 2 and 'usage: submit_from_scratch.sh' in refused.stderr
    assert 'AFTER_JOB  with resume' in refused.stderr and 'check runs every gate' not in refused.stderr
    assert cluster.sbatch_calls() == []


# ---------------------------------------------------------------------------------------------------------
# The batch file


def test_the_batch_file_is_the_no_policy_one_with_the_wrapper_and_the_start_check():
    ours = (FOLDER / 'online_from_scratch.sbatch').read_text().splitlines()
    theirs = (NO_POLICY_FOLDER / 'online_no_policy.sbatch').read_text().splitlines()
    directives = lambda lines: [line for line in lines if line.startswith('#SBATCH')]
    assert [line for line in directives(ours) if 'job-name' not in line] == [line for line in directives(theirs) if 'job-name' not in line]
    assert '#SBATCH --job-name=anytok-scratch' in ours
    assert not any('--mem' in line or '--cpus' in line or line.startswith('#SBATCH -c') for line in ours)
    commands = lambda lines: [line for line in lines if line and not line.startswith('#')]
    block = commands(ours)[commands(ours).index('if [ "${ANYTOK_START_CHECK:-0}" = 1 ]; then'):-1]
    rest = [line for line in commands(ours) if line not in block]
    assert [line.replace('ANYTOK_NO_POLICY_WRAPPER', 'X').replace('run_online_no_policy', 'Y') for line in commands(theirs)] == [
        line.replace('ANYTOK_SCRATCH_WRAPPER', 'X').replace('run_online_from_scratch', 'Y') for line in rest]
    assert block[-1] == 'fi' and 'exit "$status"' in block[-3]


def run_batch_file(tmp_path, start_check, check_exit=0, uniform=None):
    calls = tmp_path / 'runner-calls.txt'
    runner = script(tmp_path / 'bin' / 'python', f'''
        case "${{1}}" in
          -c) echo /stand-in/lib;;
          *) echo "$*" >> "{calls}"
             case "$*" in *check_scratch_start.py*) exit "${{FAKE_CHECK_EXIT:-0}}";; esac;;
        esac
    ''')
    environment = dict(os.environ, ANYTOK_PYTHON=str(runner), ANYTOK_SCRATCH_WRAPPER='/kit/run_online_from_scratch.py',
                       ANYTOK_START_CHECK=start_check, ANYTOK_INPUTS='/data/input', ANYTOK_START='/data/start',
                       ANYTOK_STAGED='/work', ANYTOK_RUN='/work/scratch-policy-run', SLURM_JOB_ID='700001',
                       ANYTOK_START_REPORT='/work/logs/start-check-policy-run', FAKE_CHECK_EXIT=str(check_exit))
    environment.pop('ANYTOK_UNIFORM', None)
    if uniform:
        environment['ANYTOK_UNIFORM'] = uniform
    done = subprocess.run(['bash', str(FOLDER / 'online_from_scratch.sbatch'), '--policy', 'learning', '--output', '/work/run'],
                          capture_output=True, text=True, env=environment)
    return done, calls.read_text().splitlines() if calls.exists() else []


def test_the_batch_file_runs_the_start_check_first_and_stops_unless_it_passed(tmp_path):
    wrapped = '-u /kit/run_online_from_scratch.py --launcher scripts/run_online_tokenizer_training.py --policy learning --output /work/run'
    check = ('-u /kit/check_scratch_start.py --inputs /data/input --checkpoint /data/start --staged /work --launcher '
             'scripts/run_online_tokenizer_training.py --report /work/logs/start-check-policy-run-700001.json --run '
             '/work/scratch-policy-run')
    done, calls = run_batch_file(tmp_path, '1', uniform='/work/uniform')
    assert done.returncode == 0, done.stderr
    assert calls == [check + ' --uniform /work/uniform', wrapped]
    for status in (1, 3):
        (tmp_path / 'runner-calls.txt').unlink()
        done, calls = run_batch_file(tmp_path, '1', check_exit=status)
        assert done.returncode == status and calls == [check]
        assert f'the start check did not pass (exit {status}); the run was not started' in done.stderr
    (tmp_path / 'runner-calls.txt').unlink()
    done, calls = run_batch_file(tmp_path, '0', check_exit=1)
    assert done.returncode == 0 and calls == [wrapped]


# ---------------------------------------------------------------------------------------------------------
# The fetch of the start


FETCH = FOLDER / 'fetch_scratch_start.sh'


def fetch_table(text):
    block = text.split("FILES='\n", 1)[1].split("\n'", 1)[0]
    return {name: (int(size), value) for name, size, value in (line.split() for line in block.splitlines())}


def test_the_fetch_asks_for_the_pinned_revision_and_exactly_the_five_start_files():
    text = FETCH.read_text()
    table = fetch_table(text)
    assert table == dict(wrapper.START_FILES, **{'manifest.json': (893, wrapper.START_MANIFEST_SHA256)})
    assert list(table)[0] == 'manifest.json' and len(table) == 5
    assert 'REVISION=16e7033665a76ee1822c8f4205cfe44fa81f8752' in text and 'REPO=Dekiofsa/RLtokenizers' in text
    assert 'FOLDER=raw-bpb-rl-20k/step-000000' in text and f'MANIFEST_SHA256={wrapper.START_MANIFEST_SHA256}' in text
    for setting in ('HF_HOME=$W/.hf-fetch-home', 'HF_XET_CACHE=$W/.hf-fetch-home/xet', 'HF_XET_CHUNK_CACHE_SIZE_BYTES=0',
                    'HF_HUB_DISABLE_TELEMETRY=1', 'TARGET=$P/anytok-data/scratch-start/step-000000',
                    'STAGING=$W/scratch-start-download', 'chmod -R a-w "$TARGET"'):
        assert setting in text
    assert (FOLDER / 'scratch-start-manifest.json').stat().st_size == 893


class Hub:
    """A stand-in for the five files on Hugging Face and a copy of the fetch script pinned to them."""

    def __init__(self, tmp):
        self.tmp, self.p, self.s = tmp, tmp / 'projects' / 'stf' / 'me', tmp / 'scrubbed' / 'me'
        self.home = self.p / 'anytok-online-from-scratch'
        self.target = self.p / 'anytok-data' / 'scratch-start' / 'step-000000'
        self.hub = tmp / 'hub'
        self.home.mkdir(parents=True)
        (self.p / 'anytok-data').mkdir()
        (self.s / 'anytok-online-20k').mkdir(parents=True)
        contents = {name: f'contents of {name}\n' for name in START_FILES if name != 'manifest.json'}
        manifest = json.dumps(dict(files={name: dict(bytes=len(text), sha256=sha256(text.encode()))
                                          for name, text in contents.items()}), sort_keys=True) + '\n'
        contents['manifest.json'] = manifest
        for name, text in contents.items():
            (self.hub / name).parent.mkdir(parents=True, exist_ok=True)
            (self.hub / name).write_text(text)
        (self.home / 'scratch-start-manifest.json').write_text(manifest)
        text = FETCH.read_text()
        table = fetch_table(text)
        block = '\n'.join(f'{name} {len(contents[name])} {sha256(contents[name].encode())}' for name in table)
        text = text.replace(text.split("FILES='\n", 1)[1].split("\n'", 1)[0], block)
        text = text.replace(f'MANIFEST_SHA256={wrapper.START_MANIFEST_SHA256}', f'MANIFEST_SHA256={sha256(manifest.encode())}')
        self.script = self.home / 'fetch_scratch_start.sh'
        self.script.write_text(text)
        self.calls = tmp / 'download-calls.txt'
        self.python = script(tmp / 'bin' / 'python', f'''
            [ -z "${{FAKE_DOWNLOAD_FAILS:-}}" ] || exit 1
            shift 2
            echo "${{1}} ${{2}} ${{3}} HF_HOME=$HF_HOME HF_XET_CACHE=$HF_XET_CACHE CHUNKS=$HF_XET_CHUNK_CACHE_SIZE_BYTES TELEMETRY=$HF_HUB_DISABLE_TELEMETRY" >> "{self.calls}"
            staging=${{4}}/${{3}}
            shift 4
            for name in "$@"; do mkdir -p "$(dirname "$staging/$name")"; cp "{self.hub}/$name" "$staging/$name"; done
        ''')

    def fetch(self, **environment):
        return subprocess.run(['bash', str(self.script)], capture_output=True, text=True, cwd=self.tmp,
                              env=dict(os.environ, USER='me', SCRATCH_P=str(self.p), SCRATCH_S=str(self.s),
                                       SCRATCH_FETCH_PYTHON=str(self.python), **environment))

    def writable_again(self):
        for path in [self.target, *self.target.rglob('*')]:
            path.chmod(0o700 if path.is_dir() else 0o600)


def test_the_fetch_downloads_to_scrubbed_checks_copies_and_write_protects(tmp_path):
    hub = Hub(tmp_path)
    done = hub.fetch()
    try:
        assert done.returncode == 0, done.stdout + done.stderr
        assert 'RESULT: the start is in' in done.stdout
        assert {str(path.relative_to(hub.target)) for path in hub.target.rglob('*') if path.is_file()} == set(START_FILES)
        for name in START_FILES:
            assert (hub.target / name).read_bytes() == (hub.hub / name).read_bytes()
            assert not os.access(hub.target / name, os.W_OK)
        staging = hub.s / 'anytok-online-20k' / 'scratch-start-download' / 'raw-bpb-rl-20k' / 'step-000000'
        assert (staging / 'lm.pt').is_file()                       # the download stays where it is
        (call,) = hub.calls.read_text().splitlines()
        work = hub.s / 'anytok-online-20k'
        assert call == (f'Dekiofsa/RLtokenizers 16e7033665a76ee1822c8f4205cfe44fa81f8752 raw-bpb-rl-20k/step-000000 '
                        f'HF_HOME={work}/.hf-fetch-home HF_XET_CACHE={work}/.hf-fetch-home/xet CHUNKS=0 TELEMETRY=1')
        again = hub.fetch()
        assert again.returncode == 1 and 'exists and is not empty' in again.stderr
    finally:
        hub.writable_again()


@pytest.mark.parametrize('damage, status, message', [
    (lambda hub: (hub.hub / 'lm.pt').write_text('another model\n'), 1, 'lm.pt has'),
    (lambda hub: (hub.hub / 'optimizer.pt').write_text('contents of optimizer.pX\n'), 1, 'optimizer.pt does not have the pinned SHA-256'),
    (lambda hub: (hub.home / 'scratch-start-manifest.json').write_text('{}'), 1, 'is not the published manifest'),
    (lambda hub: None, 2, 'the download failed'),
])
def test_the_fetch_copies_nothing_when_a_check_fails(tmp_path, damage, status, message):
    hub = Hub(tmp_path)
    damage(hub)
    done = hub.fetch(**(dict(FAKE_DOWNLOAD_FAILS='1') if status == 2 else {}))
    assert done.returncode == status and message in done.stdout + done.stderr
    assert not hub.target.exists()


def test_a_copy_that_fails_leaves_no_start_folder_and_a_rerun_finishes_it(tmp_path):
    hub = Hub(tmp_path)
    tools = tmp_path / 'tools'
    script(tools / 'cp', '''
        case "${@: -1}" in *.step-000000.copying/lm.pt) [ -z "${FAKE_CP_FAILS:-}" ] || exit 1;; esac
        exec /bin/cp "$@"
    ''')
    path = f'{tools}:{os.environ["PATH"]}'
    failed = hub.fetch(PATH=path, FAKE_CP_FAILS='1')
    assert failed.returncode == 1 and 'RESULT: REFUSED: copying lm.pt into' in failed.stderr
    assert not hub.target.exists()
    copy = hub.target.with_name('.step-000000.copying')
    assert (copy / 'manifest.json').is_file() and not (copy / 'lm.pt').exists()
    again = hub.fetch(PATH=path)
    try:
        assert again.returncode == 0, again.stdout + again.stderr
        assert 'RESULT: the start is in' in again.stdout and not copy.exists()
        for name in START_FILES:
            assert (hub.target / name).read_bytes() == (hub.hub / name).read_bytes()
            assert not os.access(hub.target / name, os.W_OK)
    finally:
        hub.writable_again()


def test_an_empty_start_folder_is_refused_and_left_as_it_is(tmp_path):
    hub = Hub(tmp_path)
    hub.target.mkdir(parents=True)
    done = hub.fetch()
    assert done.returncode == 1 and 'exists (empty)' in done.stderr
    assert hub.target.is_dir() and not any(hub.target.iterdir()) and not hub.calls.exists()


# ---------------------------------------------------------------------------------------------------------
# The upload starter


UPLOAD = FOLDER / 'start_upload_from_scratch.sh'


def test_the_upload_starter_pins_the_repositorys_uploader_and_its_options():
    text = UPLOAD.read_text()
    assert f'UPLOADER_SHA256={sha256(ROOT / "scripts" / "upload_online_run_checkpoints.py")}' in text
    assert 'UPLOADER_SHA256=e016e30ee3d8430655c7ab1cac8e2728f5b4d93fe1f1ff16553c37433f56d849' in text
    for piece in ('no-policy) PREFIX=online-no-policy-scratch-20k;;', 'policy) PREFIX=online-regret-scratch-20k;;',
                  '--step-offset 0 --no-records', '--interval 300 --total 20000', 'HF_XET_CHUNK_CACHE_SIZE_BYTES=0'):
        assert piece in text


@pytest.mark.parametrize('policy, prefix', [('no-policy', 'online-no-policy-scratch-20k'), ('policy', 'online-regret-scratch-20k')])
def test_the_upload_starter_runs_the_uploader_on_its_runs_folder(tmp_path, policy, prefix):
    p, s = tmp_path / 'projects' / 'stf' / 'me', tmp_path / 'scrubbed' / 'me'
    home, work = p / 'anytok-online-from-scratch', s / 'anytok-online-20k'
    home.mkdir(parents=True)
    calls = tmp_path / 'uploader-calls.txt'
    runner = script(tmp_path / 'bin' / 'python', f'echo "$*" >> "{calls}"')
    environment = dict(os.environ, USER='me', SCRATCH_P=str(p), SCRATCH_S=str(s), SCRATCH_UPLOAD_PYTHON=str(runner))
    environment['REPO'] = 'someone-else/another-repository'      # an inherited REPO changes nothing
    start = lambda *arguments: subprocess.run(['bash', str(UPLOAD), *arguments], capture_output=True, text=True,
                                              env=environment)
    refused = start(policy)
    assert refused.returncode == 1 and 'is not the pinned uploader' in refused.stderr and not calls.exists()
    shutil.copy(ROOT / 'scripts' / 'upload_online_run_checkpoints.py', home)
    done = start(policy)
    assert done.returncode == 0, done.stderr
    assert calls.read_text().splitlines() == [
        f'{home}/upload_online_run_checkpoints.py --run {work}/scratch-{policy}-run --repo Dekiofsa/RLtokenizers --prefix {prefix} '
        f'--receipts {work}/upload-receipts/scratch-{policy}-run --log {work}/logs/upload-scratch-{policy}-run.log '
        '--interval 300 --total 20000 --step-offset 0 --no-records']
    assert (work / 'logs' / f'upload-scratch-{policy}-run.state').read_text().startswith('exit=0 at ')
    usage = start('learning')
    assert usage.returncode == 2 and 'usage: start_upload_from_scratch.sh no-policy|policy' in usage.stderr


# ---------------------------------------------------------------------------------------------------------
# The whole kit


KIT = sorted(path for path in FOLDER.iterdir() if path.is_file() and path.suffix in ('.py', '.json', '.sh', '.sbatch'))


def test_the_kit_holds_part_2_and_deletes_nothing():
    assert {path.name for path in KIT} >= {'online_from_scratch.sbatch', 'submit_from_scratch.sh', 'check_from_scratch_run.py',
                                           'fetch_scratch_start.sh', 'start_upload_from_scratch.sh', *CODE_FILES}
    renames = 0
    for path in KIT:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split('#')[0] if path.suffix in ('.sh', '.sbatch') else line
            if path.name == 'fetch_scratch_start.sh' and code.strip() == ('mv -n -- "$COPY" "$TARGET" || refuse '
                                                                          '"renaming $COPY to $TARGET failed"'):
                renames += 1
                continue          # the checked copy renamed to a name the script has just seen does not exist
            assert not re.search(r'\brm\s+-\w*r|rmtree|\.unlink\(|git\s+clean|\bmv\s|\bshred\b|os\.remove', code), (path.name, number)
            if re.search(r'\brm\b|\brmdir\b', code):
                assert path.name == 'submit_from_scratch.sh' and '$LOCK' in code, (path.name, number, line)
    assert renames == 1


def test_the_shell_files_pass_bash_n_and_name_no_cpu_or_memory():
    for path in KIT:
        if path.suffix in ('.sh', '.sbatch'):
            assert subprocess.run(['bash', '-n', str(path)], capture_output=True).returncode == 0, path.name
            assert not re.search(r'--mem\b|--mem-per|--cpus-per|--ntasks|#SBATCH -c', path.read_text()), path.name


def test_this_file_holds_no_private_strings():
    text = Path(__file__).read_text()
    # The private names are checked, without being written here, by test_the_kit_holds_no_private_names in
    # test_online_from_scratch.py, which also reads this file.
    for word in ('/Us' + 'ers/', 'Clau' + 'de', 'Anthro' + 'pic', 'Co-Author' + 'ed'):
        assert word.lower() not in text.lower(), word
    assert not re.search(r'[\w.+-]+@[\w-]+\.[a-z]{2,}', text)
    assert not re.search(r'\$\d', text)
