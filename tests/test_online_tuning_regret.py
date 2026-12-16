"""Tests of the torch-free core of the tuning-regret run (hyak/online-tuning-regret/tuning_regret.py).

No GPU and no torch. The upstream classes the second text stream uses (BalancedTextStream, SharedBatch) are
taken from their real source files by AST and run on a small stand-in corpus; BucketView, FrozenShared and
build_text come from the pilot's tune_probe.py. Tests that read the project's run records (Online-RL's log,
replay.py, the pilot's unit files) are skipped, loudly, where those records are not present.
"""

import ast
from collections import defaultdict
import copy
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import pickle
import py_compile
import random
import re
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / 'hyak' / 'online-tuning-regret'
MODULE = KIT / 'tuning_regret.py'
EVENTS = ROOT / 'modal_results' / 'online_tokenizer_regret_20k' / 'events.jsonl'
NO_POLICY_EVENTS = ROOT / 'modal_results' / 'online_no_policy_20k' / 'events.jsonl'
REPLAY = (ROOT / 'modal_results' / 'archive' / '2026-11-scratch' / '1e9b1c6f-paired-lookback' / 'cheaper-regret'
          / 'mine' / 'replay.py')
PILOT_UNITS = ROOT / 'modal_results' / 'paired_pilot' / 'cluster' / 'run' / 'units' / 'uniform20k'
REFERENCE = ROOT / 'hyak' / 'online-from-scratch' / 'online-run-config.json'
JOINT_TRAINING = ROOT / 'runtime' / 'anytok_pool_20k' / 'hf_hypernet' / 'joint_training.py'
JOINT_TRAINING_SHA256 = '7ce18a9d9843faac1a9438f6ad595588569c0512574b7a602e5b11b432bdaf5e'
SCORING = ROOT / 'modal_results' / 'worktrees' / 'online-regret' / 'scripts' / 'online_reward_scoring.py'
SCORING_COMMIT = 'd60ee75'
SCORING_SHA256 = '21b2cd6ab365d0a82903a87af74e2e6bd736611147fc4d51954cc7b8851a91a8'
TUNE_PROBE = (ROOT / 'hyak' / 'paired-pilot' / 'tune_probe.py', KIT / 'tune_probe.py')
MEASURE = (ROOT / 'hyak' / 'cheap-regret' / 'measure.py', KIT / 'measure.py')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tr = load(MODULE, 'tuning_regret_under_test')


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else Path(data).read_bytes()).hexdigest()


def need(path, what):
    if not Path(path).is_file():
        pytest.skip(f'SKIPPED, NOT TESTED: {what} ({path.relative_to(ROOT)}) is not present here')
    return Path(path)


def first_present(paths, what):
    for path in paths:
        if path.is_file():
            return path
    pytest.skip(f'SKIPPED, NOT TESTED: {what} is not present here')


_CACHE = {}


def online_rows():
    if 'online' not in _CACHE:
        _CACHE['online'] = tr.training_rows(need(EVENTS, 'Online-RL\'s published log'))
    return _CACHE['online']


# ---------------------------------------------------------------------------------------------------------
# The real upstream classes, from their source files


def class_source(text, name):
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name:
            return ast.get_source_segment(text, node)
    raise AssertionError(f'{name} is not defined in the source')


def scoring_source():
    if SCORING.is_file():
        text = SCORING.read_text()
    else:
        try:
            text = subprocess.run(['git', '-C', str(ROOT), 'show', f'{SCORING_COMMIT}:scripts/online_reward_scoring.py'],
                                  capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            pytest.skip('SKIPPED, NOT TESTED: online_reward_scoring.py (Online-RL\'s code) is not available here')
    assert sha256(text.encode()) == SCORING_SHA256
    return text


def upstream(batch_size):
    """BalancedTextStream (joint_training.py) and SharedBatch (online_reward_scoring.py), executed from their
    sources; SharedBatch draws `batch_size` windows (128 upstream) so that the stand-in corpus stays small."""
    joint = need(JOINT_TRAINING, 'the trainer\'s joint_training.py')
    assert sha256(joint) == JOINT_TRAINING_SHA256
    namespace = dict(gzip=gzip, json=json, Path=Path)
    exec(class_source(joint.read_text(), 'BalancedTextStream'), namespace)
    scoring = scoring_source()
    shared = dict(defaultdict=defaultdict, hashlib=hashlib, json=json, BATCH_SIZE=batch_size)
    exec(class_source(scoring, 'digest'), shared)
    exec(class_source(scoring, 'SharedBatch'), shared)
    return namespace['BalancedTextStream'], shared['SharedBatch']


def tune_probe():
    path = first_present(TUNE_PROBE, 'the pilot\'s tune_probe.py')
    assert sha256(path) == tr.TUNE_PROBE_SHA256
    return load(path, 'tune_probe_for_tuning_regret_tests')


class StandInCorpus:
    """A small balanced-full-v3 corpus on disk: recipe.json and corpus/<bucket>/train.jsonl.gz."""

    BUCKETS = (('web-en', 30), ('web-hi', 10), ('wiki-zh', 5), ('wiki-ja', 5), ('code', 20))

    def __init__(self, folder, quotas=None, documents=2000):
        self.folder = Path(folder)
        recipe = dict(name='balanced-full-v3', buckets=[
            dict(name=name, train_target_bytes=(quotas or {}).get(name, weight * 10_000_000))
            for name, weight in self.BUCKETS])
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / 'recipe.json').write_text(json.dumps(recipe))
        self.documents = {}
        for name, _ in self.BUCKETS:
            path = self.folder / 'corpus' / name / 'train.jsonl.gz'
            path.parent.mkdir(parents=True, exist_ok=True)
            count = documents.get(name, 2000) if isinstance(documents, dict) else documents
            docs = [f'{name} document {index}: ' + ' '.join(f'w{(index * 7 + k) % 97}' for k in range(30 + index % 11))
                    for index in range(count)]
            self.documents[name] = docs
            with gzip.open(path, 'wt', encoding='utf-8') as stream:
                for doc in docs:
                    stream.write(json.dumps(dict(text=doc)) + '\n')
        self.names = [name for name, _ in self.BUCKETS]
        self.weights = [bucket['train_target_bytes'] for bucket in recipe['buckets']]

    def start_state(self, stream_class):
        """A text position past the file starts, with wiki-zh and wiki-ja already wrapped (as at Uniform's
        step 20,000)."""
        corpus = stream_class(self.folder / 'recipe.json', self.folder / 'corpus')
        for name in self.names:
            for _ in range(3):
                corpus.next_text(name, chars=2048)
        state = corpus.state_dict()
        corpus.close()
        state['epochs'].update({'wiki-zh': 1, 'wiki-ja': 1})
        return state

    def opener(self, stream_class):
        return lambda state: stream_class(self.folder / 'recipe.json', self.folder / 'corpus', copy.deepcopy(state))


# ---------------------------------------------------------------------------------------------------------
# Pins and the module's shape


def test_module_compiles_and_imports_no_torch_at_module_level(tmp_path):
    py_compile.compile(str(MODULE), cfile=str(tmp_path / 'compiled.pyc'), doraise=True)
    tree = ast.parse(MODULE.read_text())
    top = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    names = {alias.name.split('.')[0] for node in top for alias in node.names} | \
        {node.module.split('.')[0] for node in top if isinstance(node, ast.ImportFrom) and node.module}
    assert not names & {'torch', 'numpy', 'transformers'}
    assert names <= {'copy', 'hashlib', 'inspect', 'json', 'math', 'random'}


def test_pinned_files():
    assert sha256(REFERENCE) == tr.ONLINE_RUN_CONFIG_SHA256
    assert sha256(first_present(MEASURE, 'measure.py')) == tr.MEASURE_SHA256
    assert sha256(first_present(TUNE_PROBE, 'tune_probe.py')) == tr.TUNE_PROBE_SHA256
    assert sha256(need(REPLAY, 'the cost replay replay.py')) == tr.REPLAY_SHA256


def test_fine_kind_source_is_pinned():
    assert tr.fine_kind_sha256() == tr.FINE_KIND_SHA256
    assert tr.added_fields('a', 'b')['regret_kind']['function_sha256'] == tr.FINE_KIND_SHA256


def test_measure_stops_at_the_first_readout_whose_drop_reaches_the_cutoff():
    """D3's two sides rest on measure.py's own stop rule; this pins the line."""
    text = first_present(MEASURE, 'measure.py').read_text()
    assert "if stop_drop is not None and drops[str(target)] >= stop_drop:" in text
    assert "drops[str(target)] = readings['0'] - readings[str(target)]" in text


def test_online_rl_text_digests():
    table = tr.online_rl_text(online_rows())
    assert tr.content_digest(table) == tr.ONLINE_RL_TEXT_SHA256
    assert tr.content_digest([row[0] for row in table]) == tr.ONLINE_RL_RAW_SHA256
    replaced = [update for update, row in enumerate(table, 1) if row[1] > 0]
    assert len(replaced) == 20 and replaced[0] == 319


# ---------------------------------------------------------------------------------------------------------
# The kind (D1)


def replay_namespace():
    """replay.py's own lines: 5-30 (the kinds of the published log) and 42-49 (its refresh rule)."""
    path = need(REPLAY, 'the cost replay replay.py')
    need(EVENTS, 'Online-RL\'s published log')
    assert sha256(path) == tr.REPLAY_SHA256
    lines = path.read_text().splitlines()
    assert lines[5].startswith("for line in open('modal_results/online_tokenizer_regret_20k/events.jsonl')")
    assert lines[41].startswith('def replay(kinds, P, age, upto=20000):')
    assert "replay(F, 50, lambda t: 500 if t < 4000 else 2000, upto)" in lines[62]
    np = pytest.importorskip('numpy')
    namespace = dict(json=json, np=np, open=lambda name, *rest: open(ROOT / name, *rest))
    exec(compile('\n'.join(lines[4:30]) + '\n', str(path), 'exec'), namespace)
    exec(compile('\n'.join(lines[41:49]) + '\n', str(path), 'exec'), namespace)
    return namespace


def test_kinds_equal_replay_py_on_online_rl_log():
    namespace = replay_namespace()
    picks = namespace['picks']
    rows = online_rows()
    assert sorted(picks) == list(range(1, 20001)) == sorted(rows)
    kinds = [tr.row_kind(rows[update]) for update in range(1, 20001)]
    assert kinds == [picks[update]['fine'] for update in range(1, 20001)]
    assert len(set(kinds)) == tr.ONLINE_RL_KINDS == 79
    assert tr.content_digest(kinds) == tr.ONLINE_RL_KINDS_SHA256

    # The refresh rule: replay.py's own function against the module's, on the same kinds
    when = namespace['replay'](kinds, 50, lambda t: 500 if t < 4000 else 2000)
    measured = tr.measured_updates(kinds)
    updates = [update for update, _ in measured]
    assert updates == [int(t) + 1 for t in when]
    assert len(updates) == tr.ONLINE_RL_MEASURED == 852
    for limit, count in tr.ONLINE_RL_MEASURED_BY.items():
        assert sum(update <= limit for update in updates) == count
    assert tr.content_digest(updates) == tr.ONLINE_RL_MEASURED_SHA256
    assert {reason for _, reason in measured} == {'new', 'picks', 'age'}


def quotas_for(**shares):
    total = 1_000_000
    return {name: int(total * share) for name, share in shares.items()}, total


@pytest.mark.parametrize('quotas, splitting, expected', [
    (dict(**{'web-en': 0.95, 'web-fr': 0.05}), 'regex', 'web:en|regex'),
    (dict(**{'web-en': 0.5, 'web-ar': 0.1, 'web-hi': 0.1, 'web-ja': 0.15, 'web-zh': 0.15}), 'regex', 'web:mixed:0|regex'),
    (dict(**{'web-en': 0.6, 'web-ar': 0.2, 'web-hi': 0.2}), 'line256', 'web:mixed:1-2|line256'),
    (dict(**{'web-en': 0.6, 'web-fr': 0.2, 'web-hi': 0.2}), 'no-regex', 'web:mixed:3|no-regex'),
    (dict(**{'web-en': 0.6, 'web-fr': 0.4}), 'regex', 'web:mixed:4|regex'),
    (dict(**{'wiki-zh': 0.92, 'wiki-en': 0.08}), 'line256', 'wiki:zh|line256'),
    (dict(code=1.0), 'no-regex', 'code|no-regex'),
    (dict(**{'math-en': 1.0}), 'regex', 'math|regex'),
    (dict(**{'code': 0.5, 'web-ar': 0.125, 'web-hi': 0.125, 'wiki-ja': 0.125, 'wiki-zh': 0.125}), 'regex', 'multi:0|regex'),
    (dict(**{'code': 0.5, 'web-ar': 0.2, 'web-hi': 0.2, 'wiki-ja': 0.1}), 'regex', 'multi:1-2|regex'),
    (dict(**{'code': 0.5, 'web-en': 0.5}), 'line256', 'multi:4|line256'),
    (dict(**{'code': 0.5, 'web-en': 0.4995, 'web-ar': 0.0005}), 'regex', 'multi:4|regex'),
])
def test_fine_kind_hand_cases(quotas, splitting, expected):
    q, total = quotas_for(**quotas)
    assert tr.fine_kind(dict(pretokenizer=splitting, vocab_size=50000), q, sum(q.values())) == expected


def test_vocabulary_size_is_not_part_of_a_kind():
    q, _ = quotas_for(**{'code': 0.5, 'web-en': 0.5})
    assert tr.fine_kind(dict(pretokenizer='regex', vocab_size=32000), q, sum(q.values())) == \
        tr.fine_kind(dict(pretokenizer='regex', vocab_size=128000), q, sum(q.values()))


# ---------------------------------------------------------------------------------------------------------
# The refresh rule (D1)


def entry(measured_update, picks):
    return dict(measured_update=measured_update, picks=picks)


def test_refresh_rule_boundaries():
    assert tr.refresh_reason(None, 1) == 'new'
    assert tr.refresh_reason(entry(1, 49), 2) is None
    assert tr.refresh_reason(entry(1, 50), 2) == 'picks'
    # age 500 through update 4,000
    assert tr.refresh_reason(entry(3500, 1), 4000) is None          # 500 old
    assert tr.refresh_reason(entry(3499, 1), 4000) == 'age'         # 501 old
    assert tr.refresh_reason(entry(100, 1), 600) is None
    assert tr.refresh_reason(entry(100, 1), 601) == 'age'
    # age 2,000 from update 4,001
    assert tr.refresh_reason(entry(3499, 1), 4001) is None          # 502 old, under 2,000
    assert tr.refresh_reason(entry(2001, 1), 4001) is None          # 2,000 old
    assert tr.refresh_reason(entry(2000, 1), 4001) == 'age'         # 2,001 old
    assert tr.refresh_reason(entry(5000, 1), 7000) is None
    assert tr.refresh_reason(entry(5000, 1), 7001) == 'age'
    # a kind unseen for more than 2,000 updates is measured again
    assert tr.refresh_reason(entry(5, 3), 9000) == 'age'
    assert tr.age_limit(4000) == 500 and tr.age_limit(4001) == 2000


def test_refresh_rule_on_a_sequence():
    kinds = ['a'] * 120 + ['b'] + ['a'] * 10
    measured = tr.measured_updates(kinds)
    assert measured == [(1, 'new'), (51, 'picks'), (101, 'picks'), (121, 'new')]
    kinds = ['a'] + ['b'] * 600 + ['a']
    assert tr.measured_updates(kinds)[-1] == (602, 'age')
    kinds = ['a'] + ['b'] * 499 + ['a']
    assert (501, 'age') not in tr.measured_updates(kinds)


# ---------------------------------------------------------------------------------------------------------
# The pay (D3)


def test_pay_rule_both_sides_of_the_cutoff():
    assert tr.stored_value({'10': 0.0043}, 10) == (0.0043, False)
    assert tr.stored_value({'10': 0.001}, 10) == (0.001, False)                 # exactly the cutoff: stops at 10
    assert tr.stored_value({'10': 0.00048, '25': 0.00098}, 25) == (0.00098, False)
    assert tr.stored_value({'10': 0.00031, '25': 0.00143}, 25) == (0.001, True)  # capped at the cutoff
    assert tr.stored_value({'10': 0.0009999999, '25': 0.001}, 25) == (0.001, False)
    assert tr.stored_value({'10': -0.0002, '25': -0.0004}, 25) == (-0.0004, False)  # negative stays negative
    assert tr.stored_value({'10': 0.0005, '25': -0.0001}, 25) == (-0.0001, False)


def test_a_kind_that_stopped_is_never_paid_less_than_one_that_went_on():
    rng = random.Random(5)
    for _ in range(2000):
        early = rng.uniform(-0.002, 0.004)
        stopped = 10 if early >= tr.STOP_DROP_BPB else 25
        value, _ = tr.stored_value({'10': early, '25': early + rng.uniform(-0.002, 0.004)}, stopped)
        assert value >= tr.STOP_DROP_BPB if stopped == 10 else value <= tr.STOP_DROP_BPB


@pytest.mark.parametrize('drops, stopped_at', [
    ({'10': 0.0009}, 10),                       # stopped although under the cutoff
    ({'10': 0.001, '25': 0.002}, 25),           # went on although it reached the cutoff
    ({'10': 0.0005}, 25),                       # no drop at 25
    ({'10': 0.002}, 15),
    ({}, 10),
])
def test_pay_rule_refuses_a_stop_measure_py_would_not_make(drops, stopped_at):
    with pytest.raises(ValueError):
        tr.stored_value(drops, stopped_at)


# ---------------------------------------------------------------------------------------------------------
# A measurement's record


def fake_result(update, drops_wanted, batches=None, skip=()):
    """A measure.measure-like result whose drops are exactly reading 0 minus reading k."""
    first = drops_wanted['10']
    stopped = 10 if first >= tr.STOP_DROP_BPB else 25
    readings = {'0': 0.9}
    for key in ['10', '25'][:1 if stopped == 10 else 2]:
        readings[key] = 0.9 - drops_wanted[key]
    drops = {key: readings['0'] - readings[key] for key in readings if key != '0'}
    indices = [i for i in range(tr.TUNING_BATCHES_PER_MEASUREMENT) if i not in skip][:stopped]
    steps = [dict(step=i, batch=b, transferred_nats=1000.0 + i, gap_bpb=0.05, lexical_loss=1.0, gradient_norm=0.5,
                  hn_lr=tr.tuning_learning_rate(update, i), paired_batch_sha256='p')
             for i, b in enumerate(indices, 1)]
    return dict(readings=readings, drops=drops, stopped_at=stopped, steps=steps,
                seconds=dict(total=12.5, steps=[0.1] * stopped, tables=[0.2], scoring=[0.3], copy=0.1, restore=0.1),
                examples=2048, rejected_examples=1, scored_bytes=200000, skipped_tuning_batches=indices[-1] + 1 - stopped,
                unused_text_error=None, copied_gib=2.5, memory=dict(allocated_gib=10.0, reserved_gib=12.0),
                groups=None)


def fake_extra(stopped_at, vocab_size=40000):
    return dict(tokenizer_sha256='t' * 64, vocab_size=vocab_size, base_updates=stopped_at,
                held_back_paired_sha256='h' * 64, rebuild=dict(sha_equal=True, forms_equal=True, priors_equal=True),
                proof=dict(passed=True, weights=True), wrapper_seconds=dict(all=15.0, rebuild=1.3, proof=1.0))


def fake_tuning(first, result):
    used = result['steps'][-1]['batch'] + 1
    handed = tr.TUNING_BATCHES_PER_MEASUREMENT
    return dict(first=first, used=used, skipped=used - result['stopped_at'], handed=handed,
                drawn=first + handed, carry=handed - used, sha256='s' * 64, wrapped_buckets=[])


def make_record(update, kind, drops, first=0, skip=()):
    result = fake_result(update, drops, skip=skip)
    return tr.measurement_record(result, update=update, kind=kind, tuning=fake_tuning(first, result),
                                 extra=fake_extra(result['stopped_at']))


def test_record_of_a_stop_at_10_and_of_a_capped_25():
    record = make_record(7, 'code|regex', {'10': 0.004})
    assert record['stopped_at'] == 10 and record['value_bpb'] == record['drops_bpb']['10'] and not record['capped']
    assert record['drop_25_bpb'] is None and record['dropout_seed'] == 3_000_007
    record = make_record(7, 'code|regex', {'10': 0.0003, '25': 0.0031}, skip=(3,))
    assert record['stopped_at'] == 25 and record['value_bpb'] == 0.001 and record['capped']
    assert record['tuning']['used'] == 26 and record['tuning']['skipped'] == 1
    json.dumps(record, allow_nan=False)
    assert tr.record_problems(record, 7, 'code|regex') == []


@pytest.mark.parametrize('change, words', [
    (lambda r: r['steps'][1].update(hn_lr=tr.tuning_learning_rate(8, 2)), 'learning rate'),
    (lambda r: r['steps'][0].update(hn_lr=tr.tuning_learning_rate(7, 2)), 'learning rate'),
    (lambda r: r.update(examples=2047), 'held-back examples'),
    (lambda r: r.update(base_updates=11), 'base update'),
    (lambda r: r['proof'].update(passed=False), 'restore proof'),
    (lambda r: r['rebuild'].update(forms_equal=False), 'rebuilt tokenizer'),
    (lambda r: r.update(dropout_seed=100_007), 'dropout seed'),
    (lambda r: r['tuning'].update(used=11), 'batches were used'),
    (lambda r: r['tuning'].update(drawn=99), 'positions'),
    (lambda r: r['drops_bpb'].update({'10': 0.5}), 'drop at 10'),
    (lambda r: r.update(value_bpb=0.0042), 'stored value'),
    (lambda r: r.update(capped=True), 'cap'),
    (lambda r: r['steps'].pop(), 'tuning steps'),
    (lambda r: r['steps'][3].update(batch=2), 'used batch'),
    (lambda r: r['memory'].update(allocated_gib=math.nan), 'not finite'),
    (lambda r: r.pop('proof'), 'no proof'),
    (lambda r: r.update(update=8), 'of update'),
])
def test_record_problems_catch_each_rule(change, words):
    record = make_record(7, 'code|regex', {'10': 0.004})
    change(record)
    problems = tr.record_problems(record, 7, 'code|regex')
    assert any(words in problem for problem in problems), problems


def test_measurement_record_refuses_a_bad_result():
    result = fake_result(3, {'10': 0.004})
    with pytest.raises(ValueError):
        tr.measurement_record(result, update=3, kind='k', tuning=fake_tuning(0, result),
                              extra=dict(fake_extra(10), proof=dict(passed=False)))
    with pytest.raises(ValueError):                                 # the wrapper may not replace a measured field
        tr.measurement_record(result, update=3, kind='k', tuning=fake_tuning(0, result),
                              extra=dict(fake_extra(10), value_bpb=1.0))
    result['stopped_at'] = 25
    with pytest.raises(ValueError):
        tr.measurement_record(result, update=3, kind='k', tuning=fake_tuning(0, result), extra=fake_extra(25))


def test_tuning_learning_rate_positions():
    # tuning step 1 at update 1 uses position 20,000, the pilot's first step at Uniform's step 20,000
    assert tr.tuning_learning_rate(1, 1) == tr.zett_learning_rate(20000)
    assert tr.tuning_learning_rate(500, 25) == tr.zett_learning_rate(20000 + 500 + 25 - 2)
    assert tr.tuning_learning_rate(20000, 25) == tr.zett_learning_rate(40023)
    assert tr.zett_learning_rate(20000) == pytest.approx(5.9589809331329624e-05, rel=1e-15)


def test_time_guard_reserve_depends_on_the_limit():
    # read at the start of an update: after a just-missed reading, two 128k measurements and the save must fit
    assert tr.time_guard_seconds(3600) == 2700
    assert tr.time_guard_seconds(1800) == 900
    assert tr.time_guard_seconds(86400) == 84900
    for limit in (600, 900):
        with pytest.raises(ValueError):
            tr.time_guard_seconds(limit)


# ---------------------------------------------------------------------------------------------------------
# The book: pay, never nothing, in step


def run_update(book, update, kind, drops=None, smoke=False):
    book.begin(update)
    reason = book.due(kind, update)
    if reason:
        record = make_record(update, kind, drops or {'10': 0.002 + update * 1e-6}, first=book.tuning['cursor'])
        book.store(kind, update, record)
    pay = book.pay(kind, update)
    if not smoke:
        book.take_pay(pay)
    return reason, pay, book.finish(update, smoke=smoke)


def test_book_pays_the_stored_value_and_counts():
    book = tr.RegretBook()
    reason, pay, row = run_update(book, 1, 'a', {'10': 0.004})
    assert reason == 'new' and row['regret_measured'] and row['regret_pay_bpb'] == pay == row['regret_measurement']['value_bpb']
    assert row['regret_picks'] == 1 and row['regret_kinds_known'] == 1 and row['regret_measurements'] == 1
    assert row['regret_seconds'] == 15.0 and row['regret_value_age'] == 0
    for update in range(2, 51):
        reason, again, row = run_update(book, update, 'a')
        assert reason is None and again == pay and row['regret_measurement'] is None and row['regret_seconds'] == 0.0
    assert row['regret_picks'] == 50 and row['regret_value_age'] == 49
    reason, other, row = run_update(book, 51, 'a', {'10': 0.0002, '25': 0.0005})
    assert reason == 'picks' and other == row['regret_measurement']['value_bpb'] != pay and row['regret_picks'] == 1
    assert book.table['a']['measurements'] == 2 and book.measurements == 2
    assert book.tuning['cursor'] == 10 + 25 and book.tuning['drawn'] == 10 + 35
    assert set(row) == set(tr.ROW_KEYS) - {'regret_text'}


def test_never_paid_without_a_stored_value_of_its_own_kind():
    book = tr.RegretBook()
    book.begin(1)
    assert book.due('a', 1) == 'new'
    with pytest.raises(ValueError, match='never paid'):
        book.pay('a', 1)                                    # due and not stored
    with pytest.raises(ValueError):
        book.pay('b', 1)                                    # another kind
    with pytest.raises(ValueError):
        book.store('b', 1, make_record(1, 'b', {'10': 0.003}))   # not the kind that is due
    book.store('a', 1, make_record(1, 'a', {'10': 0.003}))
    pay = book.pay('a', 1)
    with pytest.raises(ValueError):
        book.pay('a', 1)                                    # paid once only
    with pytest.raises(ValueError):
        book.take_pay(json.loads(json.dumps(pay)))          # an equal number is not the one handed out
    with pytest.raises(ValueError):
        book.finish(1)                                      # the policy has not taken it
    book.take_pay(pay)
    book.finish(1)
    book.begin(2)
    assert book.due('a', 2) is None
    with pytest.raises(ValueError):
        book.store('a', 2, make_record(2, 'a', {'10': 0.003}, first=10))   # nothing is due
    with pytest.raises(ValueError):
        book.take_pay(None)
    book.pay('a', 2)
    with pytest.raises(ValueError):
        book.state_dict()                                   # in the middle of an update


def test_smoke_keeps_the_pay_until_finish():
    book = tr.RegretBook()
    _, pay, row = run_update(book, 1, 'a', {'10': 0.004}, smoke=True)
    assert book.pending_pay is None and row['regret_pay_bpb'] == pay


def test_store_refuses_tuning_text_that_does_not_continue():
    book = tr.RegretBook()
    run_update(book, 1, 'a', {'10': 0.004})
    book.begin(2)
    book.due('b', 2)
    with pytest.raises(ValueError, match='next tuning text'):
        book.store('b', 2, make_record(2, 'b', {'10': 0.004}, first=0))


def test_in_step_after_a_rollback():
    book = tr.RegretBook()
    kinds = ['a', 'b', 'c']
    saved = {}
    rows = {}
    for update in range(1, 121):
        rows[update] = run_update(book, update, kinds[update % 3])[2]
        if update in (60, 100):
            saved[update] = book.state_dict()
    resumed = tr.RegretBook()
    resumed.restore(copy.deepcopy(saved[60]))
    resumed.in_step(60)
    with pytest.raises(ValueError):
        resumed.in_step(100)
    with pytest.raises(ValueError):
        resumed.ready_for(121)
    with pytest.raises(ValueError):
        resumed.begin(101)
    assert resumed.ready_for(61)
    for update in range(61, 121):
        assert run_update(resumed, update, kinds[update % 3])[2] == rows[update]


# ---------------------------------------------------------------------------------------------------------
# The guard of the run's own streams


def guard_for(names=('a', 'b', 'c'), weights=(5, 3, 2), online=None):
    online = online or [[f'raw{u}', 0, f'tok{u}'] for u in range(1, 21)]
    return tr.TextGuard(list(names), list(weights), online, start_cursors={'a': 1000, 'b': 50},
                        view_names=['a', 'b'])


def launcher_streams(names=('a', 'b', 'c'), weights=(5, 3, 2), updates=20):
    data, seeds = random.Random(42), random.Random(45)
    return [(data.choices(list(names), weights=list(weights), k=128), seeds.getrandbits(64)) for _ in range(updates)]


def check(guard, update, streams, **changes):
    names, seed = streams[update - 1]
    fields = dict(bucket_names=names, seed=seed, raw_batch_sha256=f'raw{update}', tokenizer_sha256=f'tok{update}',
                  rejected_examples=0, run_corpus_state=dict(cursors={'a': 400, 'b': 70}, epochs={'a': 0, 'b': 0}))
    fields.update(changes)
    return guard.check(update, **fields)


def test_guard_passes_the_launchers_own_draws_and_records_the_lead():
    guard, streams = guard_for(), launcher_streams()
    for update in range(1, 21):
        text = check(guard, update, streams)
    assert text == dict(raw_equal_online=True, horizon=None, names_equal=True, seed_equal=True,
                        run_lead_bytes=-20, run_lead_bucket='b')


def test_guard_fails_on_a_moved_stream():
    streams = launcher_streams()
    with pytest.raises(ValueError, match='bucket names'):
        check(guard_for(), 1, streams, bucket_names=streams[1][0])
    with pytest.raises(ValueError, match='seed'):
        check(guard_for(), 1, streams, seed=streams[1][1])
    with pytest.raises(ValueError, match='Online-RL'):
        check(guard_for(), 1, streams, raw_batch_sha256='other')


def test_guard_in_smoke_wants_seed_71_and_leaves_the_seed_replica():
    guard, streams = guard_for(), launcher_streams()
    check(guard, 1, streams, seed=71, smoke=True)
    with pytest.raises(ValueError):
        check(guard_for(), 1, streams, smoke=True)          # the drawn seed is not the smoke seed
    assert guard.seeds.getstate() == random.Random(45).getstate()


def test_guard_horizon_rule():
    guard, streams = guard_for(), launcher_streams()
    check(guard, 1, streams)
    check(guard, 2, streams, tokenizer_sha256='mine')      # other tokenizer, nothing replaced: not yet
    assert guard.horizon is None
    check(guard, 3, streams, rejected_examples=2)          # same tokenizer: replacements are identical
    assert guard.horizon is None
    with pytest.raises(ValueError):                         # the horizon's own batch is still compared
        copy.deepcopy(guard).check(4, bucket_names=streams[3][0], seed=streams[3][1], raw_batch_sha256='other',
                                   tokenizer_sha256='mine', rejected_examples=1)
    text = check(guard, 4, streams, tokenizer_sha256='mine', rejected_examples=1)
    assert text['horizon'] == guard.horizon == 4
    text = check(guard, 5, streams, raw_batch_sha256='moved')
    assert text['raw_equal_online'] is False and text['horizon'] == 4
    online = [[f'raw{u}', 1 if u == 2 else 0, f'tok{u}'] for u in range(1, 21)]
    guard = guard_for(online=online)
    check(guard, 1, streams)
    check(guard, 2, streams, tokenizer_sha256='mine')      # Online-RL replaced a window there
    assert guard.horizon == 2


def test_guard_state_round_trip():
    guard, streams = guard_for(), launcher_streams()
    for update in range(1, 8):
        check(guard, update, streams)
    again = guard_for()
    again.restore(json.loads(json.dumps(guard.state_dict())))      # lists in place of tuples
    for update in range(8, 21):
        assert check(again, update, streams) == check(guard, update, streams)


def guard_over_log(rows, online):
    """The guard over a whole published log: one bucket name (the log does not hold them), the log's seeds,
    text and tokenizers."""
    guard = tr.TextGuard(['x'], [1], online)
    for update in range(1, 20001):
        row = rows[update]
        guard.check(update, bucket_names=['x'] * 128, seed=row['settings']['seed'],
                    raw_batch_sha256=row['raw_batch_sha256'], tokenizer_sha256=row['tokenizer_sha256'],
                    rejected_examples=row['rejected_examples'])
    return guard


def test_guard_on_the_published_logs():
    rows = online_rows()
    online = tr.online_rl_text(rows)
    assert guard_over_log(rows, online).horizon is None          # Online-RL against itself
    no_policy = tr.training_rows(need(NO_POLICY_EVENTS, 'the no-policy run\'s published log'))
    guard = guard_over_log(no_policy, online)                    # every text batch equals Online-RL's
    assert guard.horizon == tr.text_horizon([no_policy[u] for u in range(1, 20001)], online) is not None
    changed = dict(rows)
    changed[200] = dict(rows[200], raw_batch_sha256='0' * 64)
    with pytest.raises(ValueError, match='update 200'):
        guard_over_log(changed, online)


# ---------------------------------------------------------------------------------------------------------
# The second text stream (D4)


def second_stream(folder, batch_size=8, quotas=None, documents=2000, check_digests=False):
    stream_class, shared_batch = upstream(batch_size)
    probe = tune_probe()
    corpus_files = StandInCorpus(folder, quotas, documents)
    state = corpus_files.start_state(stream_class)
    opener = corpus_files.opener(stream_class)
    evaluation, stream, digests = tr.open_second_stream(opener(state), shared_batch=shared_batch,
                                                        frozen=probe.FrozenShared, view_class=probe.BucketView,
                                                        open_corpus=opener, check_digests=check_digests)
    return dict(evaluation=evaluation, stream=stream, digests=digests, state=state, opener=opener,
                shared_batch=shared_batch, probe=probe, files=corpus_files, stream_class=stream_class)


def test_second_stream_reproduces_the_pilots_build_text(tmp_path):
    made = second_stream(tmp_path / 'inputs')
    probe = made['probe']
    evaluation, tuning, text = probe.build_text(made['shared_batch'], made['opener'](made['state']), steps=200, seeds=(1,))
    assert text['excluded_buckets'] == ['wiki-ja', 'wiki-zh'] and text['wrapped_while_drawing'] == {}
    assert [b.digest() for b in made['evaluation']] == [b.digest() for b in evaluation]
    assert made['digests']['evaluation_sha256'] == tr.batches_sha256(evaluation)
    assert made['digests']['bank_sha256'] == [tr.bank_sha256(evaluation[0].bank), tr.bank_sha256(tuning[1][0].bank)]
    # the first 220 tuning batches are the pilot's seed-1 batches: through measurements, and as the digest
    stream = made['stream']
    position = 0
    for update, (used, stopped) in enumerate([(10, 10), (27, 25), (12, 10), (35, 25), (25, 25)], 1):
        handed = stream.hand_out(update)
        record = stream.consume(update, used, stopped)
        assert record['first'] == position
        assert [b.digest() for b in handed[:used]] == [b.digest() for b in tuning[1][position:position + used]]
        assert record['sha256'] == tr.batches_sha256(tuning[1][position:position + used])
        position += used
    scratch = second_stream(tmp_path / 'scratch')['stream']
    assert scratch.pilot_digest() == tr.batches_sha256(tuning[1])
    with pytest.raises(ValueError):
        scratch.hand_out(1)


def test_second_stream_checks_the_pilots_digests(tmp_path):
    with pytest.raises(ValueError, match='pilot'):
        second_stream(tmp_path / 'inputs', check_digests=True)


def test_second_stream_refuses_another_start(tmp_path):
    stream_class, shared_batch = upstream(8)
    probe = tune_probe()
    files = StandInCorpus(tmp_path / 'inputs')
    state = files.start_state(stream_class)
    state['epochs']['wiki-ja'] = 0
    with pytest.raises(ValueError, match='without unread text'):
        tr.open_second_stream(files.opener(stream_class)(state), shared_batch=shared_batch, frozen=probe.FrozenShared,
                              view_class=probe.BucketView)


def test_stream_carry_cursor_and_invariant(tmp_path):
    stream = second_stream(tmp_path / 'inputs')['stream']
    first = stream.hand_out(1)
    assert len(first) == 35 and stream.drawn == 35
    with pytest.raises(ValueError):
        stream.hand_out(1)                                  # handed out twice
    with pytest.raises(ValueError):
        stream.state_dict()                                 # in the middle of a measurement
    with pytest.raises(ValueError):
        stream.consume(1, 9, 10)                            # fewer used than steps
    record = stream.consume(1, 12, 10)                      # two skipped
    assert record == dict(first=0, used=12, skipped=2, handed=35, drawn=35, carry=23,
                          sha256=tr.batches_sha256(first[:12]), wrapped_buckets=[])
    second = stream.hand_out(2)
    assert [b.digest() for b in second[:23]] == [b.digest() for b in first[12:]]   # the carry first
    assert stream.drawn == 47 and [b.offset for b in second] == [7 * (17 + 12 + i) for i in range(35)]
    record = stream.consume(2, 25, 25)
    assert (record['first'], record['drawn'], record['carry']) == (12, 47, 10)
    assert stream.drawn == stream.cursor + len(stream.carry)
    stream.carry.pop()
    with pytest.raises(ValueError):
        stream.check()


def test_stream_is_deterministic_and_resumes_exactly(tmp_path):
    def run(stream, updates, used=(10, 26, 12, 30, 25, 11)):
        out = []
        for update in updates:
            stream.hand_out(update)
            take = used[update % len(used)]
            out.append(stream.consume(update, take, 25 if take >= 25 else 10))
        return out

    whole = run(second_stream(tmp_path / 'a')['stream'], range(1, 13))
    assert whole == run(second_stream(tmp_path / 'b')['stream'], range(1, 13))
    for stop in range(1, 12):
        made = second_stream(tmp_path / f's{stop}')
        before = run(made['stream'], range(1, stop + 1))
        saved = pickle.loads(pickle.dumps(made['stream'].state_dict()))
        again = second_stream(tmp_path / f'r{stop}')['stream']
        again.restore(saved)
        assert before + run(again, range(stop + 1, 13)) == whole


def test_a_bucket_that_runs_out_starts_over_and_nothing_is_dropped(tmp_path):
    """D4: web-hi's file runs out during the tuning text; it re-reads its file start, the bucket mix stays,
    no batch is discarded, and the measurements record the wrap from the batch drawn after it."""
    documents = {'web-hi': 200}
    made = second_stream(tmp_path / 'inputs', documents=documents)
    stream, files = made['stream'], made['files']
    view = list(stream.view.names)
    records, batches = [], []
    for update in range(1, 60):
        handed = stream.hand_out(update)
        records.append(stream.consume(update, 25, 25))
        batches.extend(handed[:25])
        if 'web-hi' in stream.wrapped and records[-1]['first'] > stream.wrapped['web-hi'][0] + 30:
            break
    assert view == list(stream.view.names) == ['web-en', 'web-hi', 'code']
    assert set(stream.wrapped) == {'web-hi'}
    position, update = stream.wrapped['web-hi']
    assert stream.corpus.epochs['web-hi'] >= 1 and 1 <= update < len(records)
    assert [b.offset for b in batches] == [7 * (17 + i) for i in range(len(batches))]       # nothing discarded
    for record in records:
        assert record['wrapped_buckets'] == (['web-hi'] if position < record['first'] + record['used'] else [])
    assert any(record['wrapped_buckets'] == [] for record in records)
    first_doc = files.documents['web-hi'][0][:512]
    assert first_doc in [text for name, text in batches[position].windows if name == 'web-hi']   # the file start again
    assert first_doc not in [text for b in batches[:position] for name, text in b.windows]
    # the state across the wrap resumes to the same batches
    saved = pickle.loads(pickle.dumps(stream.state_dict()))
    stream.hand_out(100)
    after = stream.consume(100, 25, 25)
    again = second_stream(tmp_path / 'again', documents=documents)['stream']
    again.restore(saved)
    again.hand_out(100)
    assert again.consume(100, 25, 25) == after


def test_a_bucket_that_wraps_while_the_held_back_text_is_drawn_is_refused(tmp_path):
    """The held-back text and the banks must come from unread text: a wrap there is refused, not recorded."""
    with pytest.raises(ValueError, match='a bucket wrapped while the held-back text was drawn'):
        second_stream(tmp_path / 'inputs', documents={'web-hi': 40})


class StubGuard:
    def check(self, update, **fields):
        return dict(update=update, **fields)

    def state_dict(self):
        return dict(replicas={}, horizon=None)

    def restore(self, state):
        pass


def test_the_book_keeps_the_order_of_one_update():
    book = tr.RegretBook(guard=StubGuard())
    book.begin(1)
    with pytest.raises(ValueError, match='the text check must come first'):
        book.due('code|regex', 1)
    assert book.check_text(1, seed=5) == dict(update=1, seed=5)
    with pytest.raises(ValueError, match='the text check runs once per update, before the kind is due'):
        book.check_text(1, seed=5)
    assert book.due('code|regex', 1) == 'new'
    with pytest.raises(ValueError, match='the kind of this update was already decided'):
        book.due('code|regex', 1)
    unguarded = tr.RegretBook()                       # a book without a guard has no text check to run
    unguarded.begin(1)
    with pytest.raises(ValueError, match='the text check runs once per update'):
        unguarded.check_text(1, seed=5)


def test_a_saved_book_restores_only_into_its_own_kind_of_book_in_step_with_its_stream(tmp_path):
    made = second_stream(tmp_path / 'inputs')
    book = tr.RegretBook(stream=made['stream'])
    state = book.state_dict()
    with pytest.raises(ValueError, match='kept with another text stream or guard'):
        tr.RegretBook().restore(copy.deepcopy(state))                  # a book without a stream
    with pytest.raises(ValueError, match='kept with another text stream or guard'):
        tr.RegretBook(guard=StubGuard(), stream=second_stream(tmp_path / 'b')['stream']).restore(copy.deepcopy(state))
    moved = copy.deepcopy(state)
    moved['tuning']['cursor'] += 1
    with pytest.raises(ValueError, match='the saved book and its tuning stream are not in step'):
        tr.RegretBook(stream=second_stream(tmp_path / 'c')['stream']).restore(moved)
    again = tr.RegretBook(stream=second_stream(tmp_path / 'd')['stream'])
    again.restore(copy.deepcopy(state))
    assert again.state_dict() == state


# ---------------------------------------------------------------------------------------------------------
# A whole stand-in run: interrupted at every update and resumed, it keeps the same books row for row


class StandInRun:
    UPDATES = 300
    HORIZON = 150

    def __init__(self, folder):
        rows = online_rows()
        self.results = [rows[u] for u in range(1, self.UPDATES + 1)]
        self.folder = Path(folder)
        self.stream_class, self.shared_batch = upstream(8)
        self.probe = tune_probe()
        self.files = StandInCorpus(self.folder, documents={'web-hi': 260})
        self.start = self.files.start_state(self.stream_class)
        streams = launcher_streams(self.files.names, self.files.weights, self.UPDATES)
        self.names = [names for names, _ in streams]
        self.seeds = [seed for _, seed in streams]
        self.online = [[tr.content_digest(self.names[u - 1]), 0, self.results[u - 1]['tokenizer_sha256']]
                       for u in range(1, self.UPDATES + 1)]

    def new_book(self):
        opener = self.files.opener(self.stream_class)
        _, stream, _ = tr.open_second_stream(opener(self.start), shared_batch=self.shared_batch,
                                             frozen=self.probe.FrozenShared, view_class=self.probe.BucketView,
                                             open_corpus=opener, check_digests=False)
        guard = tr.TextGuard(self.files.names, self.files.weights, self.online, start_cursors=self.start['cursors'],
                             view_names=stream.view.names)
        return tr.RegretBook(guard, stream)

    @staticmethod
    def measure(kind, update, handed):
        """A stand-in measurement: its numbers and skips depend on the kind, the update and the text handed."""
        key = int(hashlib.sha256(f'{kind} {update} {tr.batches_sha256(handed[:3])}'.encode()).hexdigest()[:8], 16)
        drops = [{'10': 0.002 + (key % 100) * 1e-5}, {'10': 0.0004, '25': 0.0031},
                 {'10': 0.0002, '25': 0.0006}, {'10': -0.0001, '25': -0.0003}][key % 4]
        skip = tuple(i for i, b in enumerate(handed) if b.digest()[0] == '0')
        return fake_result(update, drops, skip=skip)

    def update(self, book, update):
        result = self.results[update - 1]
        mine = 'mine' if update >= self.HORIZON else result['tokenizer_sha256']
        raw = self.online[update - 1][0] if update <= 200 else 'moved'
        book.begin(update)
        book.check_text(update, bucket_names=self.names[update - 1], seed=self.seeds[update - 1],
                        raw_batch_sha256=raw, tokenizer_sha256=mine,
                        rejected_examples=1 if update == self.HORIZON else 0,
                        run_corpus_state=dict(cursors=self.start['cursors'], epochs=self.start['epochs']))
        kind = tr.row_kind(result)
        if book.due(kind, update):
            handed = book.stream.hand_out(update)
            measured = self.measure(kind, update, handed)
            tuning = book.stream.consume(update, measured['steps'][-1]['batch'] + 1, measured['stopped_at'])
            book.store(kind, update, tr.measurement_record(measured, update=update, kind=kind, tuning=tuning,
                                                           extra=fake_extra(measured['stopped_at'])))
        pay = book.pay(kind, update)
        book.take_pay(pay)
        return book.finish(update)


class NoClasses(pickle.Unpickler):
    """What torch.load(weights_only=True) allows of plain Python: no class may be loaded."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'the state needs the class {module}.{name}')


def weights_only_round_trip(state):
    data = pickle.dumps(state, protocol=2)
    return NoClasses(io.BytesIO(data)).load(), data


def test_resume_at_every_update_keeps_the_books(tmp_path):
    run = StandInRun(tmp_path / 'inputs-RECOGNISABLE-4471')
    book = run.new_book()
    states = {0: weights_only_round_trip(book.state_dict())[0]}
    rows = {}
    for update in range(1, run.UPDATES + 1):
        rows[update] = run.update(book, update)
        state, data = weights_only_round_trip(book.state_dict())
        assert tr.weights_only_problems(state) == []
        assert b'RECOGNISABLE' not in data and str(tmp_path).encode() not in data
        states[update] = state
    measured = [u for u, row in rows.items() if row['regret_measured']]
    assert len(measured) >= 8 and any(rows[u]['regret_reason'] == 'picks' for u in measured)
    assert {rows[u]['regret_measurement']['stopped_at'] for u in measured} == {10, 25}
    assert any(rows[u]['regret_measurement']['capped'] for u in measured)
    assert any(rows[u]['regret_measurement']['tuning']['wrapped_buckets'] for u in measured)
    assert rows[run.HORIZON]['regret_text']['horizon'] == run.HORIZON
    assert rows[run.UPDATES]['regret_text']['raw_equal_online'] is False
    for stop in range(0, run.UPDATES):
        resumed = run.new_book()
        resumed.restore(states[stop])
        resumed.in_step(stop)
        for update in range(stop + 1, run.UPDATES + 1):
            assert run.update(resumed, update) == rows[update], (stop, update)
        assert resumed.state_dict() == states[run.UPDATES]
    # the checker's replay gives the same books from the rows alone
    logged = [dict(run.results[u - 1], **rows[u]) for u in range(1, run.UPDATES + 1)]
    replayed = tr.replay_rows(logged)
    assert replayed['problems'] == []
    assert replayed['state']['table'] == states[run.UPDATES]['table']
    assert replayed['state']['tuning'] == states[run.UPDATES]['tuning']


# ---------------------------------------------------------------------------------------------------------
# The checker's replay


def logged_run(kinds_rows, updates):
    book = tr.RegretBook()
    logged = []
    for update in range(1, updates + 1):
        result = kinds_rows[update - 1]
        kind = tr.row_kind(result)
        reason = (book.begin(update), book.due(kind, update))[1]
        if reason:
            book.store(kind, update, make_record(update, kind, {'10': 0.0004, '25': 0.0002 + update * 1e-7},
                                                 first=book.tuning['cursor']))
        book.take_pay(book.pay(kind, update))
        fields = book.finish(update)
        fields['regret_text'] = dict(names_equal=True, seed_equal=True)
        logged.append(json.loads(json.dumps(dict(result, **fields), allow_nan=False)))
    return logged


def test_replay_of_logged_rows_and_its_refusals():
    rows = online_rows()
    logged = logged_run([rows[u] for u in range(1, 401)], 400)
    replayed = tr.replay_rows(logged)
    assert replayed['problems'] == [] and replayed['through_update'] == 400
    assert [u for u, _ in replayed['measured']] == [u for u, _ in tr.measured_updates(replayed['kinds'])]

    def broken(update, change):
        rows_ = copy.deepcopy(logged)
        change(rows_[update - 1])
        return tr.replay_rows(rows_)['problems']

    first_measured, reason = replayed['measured'][0]
    later = next(u for u, row in enumerate(logged, 1) if not row['regret_measured'])
    assert broken(later, lambda r: r.update(regret_pay_bpb=r['regret_pay_bpb'] + 1e-12))
    assert broken(later, lambda r: r.update(regret_picks=r['regret_picks'] + 1))
    assert broken(later, lambda r: r.update(regret_kind='code|regex'))
    assert broken(later, lambda r: r.update(regret_measured=True, regret_reason='age'))
    assert broken(first_measured, lambda r: r['regret_measurement'].update(value_bpb=0.0001))
    assert broken(first_measured, lambda r: r['regret_measurement']['readings_bpb'].update({'25': 0.0}))
    assert broken(first_measured, lambda r: r['regret_text'].update(seed_equal=False))
    second = replayed['measured'][1][0]
    assert broken(second, lambda r: r['regret_measurement']['tuning'].update(first=0))   # tuning text read twice
    assert broken(3, lambda r: r.update(step=4))
    # a measured row's pay is its value, a later pick's pay the stored value: equal floats, exactly
    assert logged[later - 1]['regret_pay_bpb'] == logged[logged[later - 1]['regret_value_update'] - 1][
        'regret_measurement']['value_bpb']


def test_replay_checks_the_horizon_against_online_rl():
    rows = online_rows()
    logged = logged_run([rows[u] for u in range(1, 31)], 30)
    online = tr.online_rl_text(rows)
    for row in logged:
        row['regret_text'].update(raw_equal_online=True, horizon=None)
    assert tr.replay_rows(logged, online_text=online)['problems'] == []
    logged[9]['raw_batch_sha256'] = 'f' * 64
    problems = tr.replay_rows(logged, online_text=online)['problems']
    assert any('before the horizon' in p for p in problems)


# ---------------------------------------------------------------------------------------------------------
# The run's description (run-config.json)


def test_run_config_adds_fields_and_changes_only_the_reward():
    reference = json.loads(REFERENCE.read_text())
    identity = dict(reference, smoke=False)
    written = tr.to_tuning_regret(identity, reference, 'w' * 64, 'm' * 64)
    changed = sorted(key for key in written if written[key] != reference.get(key))
    assert changed == sorted(('reward',) + tr.ADDED_FIELDS)
    assert written['regret_reward_replaces'] == reference['reward']
    assert tr.from_tuning_regret(json.loads(json.dumps(written)), 'w' * 64, 'm' * 64) == identity
    assert written['regret_pay']['cap_bpb'] == 0.001 and written['online_rl_text'] == tr.ONLINE_RL_TEXT_SHA256
    assert 'start over' in written['regret_text']['on_wrap'] or 'starts over' in written['regret_text']['on_wrap']
    text = json.dumps(written)
    assert '/' + 'gpfs' not in text and '/' + 'Users' not in text


def test_run_config_refusals():
    reference = json.loads(REFERENCE.read_text())
    identity = dict(reference, smoke=True)
    with pytest.raises(ValueError, match='more than the pay'):
        tr.to_tuning_regret(dict(identity, seed=7), reference, 'w', 'm')
    with pytest.raises(ValueError):
        tr.to_tuning_regret(dict(identity, smoke='no'), reference, 'w', 'm')
    with pytest.raises(ValueError):
        tr.to_tuning_regret(dict(identity, reward='x'), dict(reference, reward='x'), 'w', 'm')
    written = tr.to_tuning_regret(identity, reference, 'w', 'm')
    with pytest.raises(ValueError, match='tuning_regret_wrapper'):
        tr.from_tuning_regret(written, 'other', 'm')
    with pytest.raises(ValueError, match='tuning_regret_module'):
        tr.from_tuning_regret(written, 'w', 'other')
    for key in tr.ADDED_FIELDS:
        if key == 'regret_reward_replaces':
            continue
        wrong = copy.deepcopy(written)
        wrong[key] = 'changed'
        with pytest.raises(ValueError, match=key):
            tr.from_tuning_regret(wrong, 'w', 'm')
        missing = copy.deepcopy(written)
        del missing[key]
        with pytest.raises(ValueError):
            tr.from_tuning_regret(missing, 'w', 'm')
    with pytest.raises(ValueError, match='not started'):
        tr.from_tuning_regret(dict(reference), 'w', 'm')


# ---------------------------------------------------------------------------------------------------------
# Row keys


def test_row_keys_never_repeat_a_launcher_key():
    rows = online_rows()
    launcher_keys = set()
    for update in (1, 2, 319, 500, 20000):
        launcher_keys |= set(rows[update])
    launcher_keys |= {'step', 'student_step', 'raw_batch_sha256', 'rejected_settings', 'policy_advantage_bpb'}
    assert not set(tr.ROW_KEYS) & launcher_keys
    assert all(key.startswith('regret_') for key in tr.ROW_KEYS)


# ---------------------------------------------------------------------------------------------------------
# The rehearsal's value check against the pilot (D7)


def pilot_unit(name):
    return json.loads(need(PILOT_UNITS / name / 'seed-1.json', f'the pilot\'s unit {name}').read_text())


def as_measured(pilot, stopped_at):
    readouts = ['0'] + [str(r) for r in tr.READOUTS if r <= stopped_at]
    readings = {key: pilot['readings'][key] for key in readouts}
    return dict(stopped_at=stopped_at, examples=pilot['examples'], readings=readings,
                drops={key: readings['0'] - readings[key] for key in readouts[1:]},
                steps=[dict(step) for step in pilot['steps'][:stopped_at]])


@pytest.mark.parametrize('name, stopped_at, paid', [('u00813-O', 10, 0.004297007618358939),
                                                     ('u00166-R', 25, 0.0009797352)])
def test_pilot_value_check(name, stopped_at, paid):
    pilot = tr.pilot_reference(pilot_unit(name))
    assert pilot['dropout_seed'] == 100_000 + pilot['update']
    for step in pilot['steps']:                         # the pilot's positions are those of update 1
        assert step['hn_lr'] == pytest.approx(tr.tuning_learning_rate(1, step['step']), rel=1e-12)
    good = as_measured(pilot, stopped_at)
    assert tr.pilot_value_problems(good, pilot) == []
    value, capped = tr.stored_value(good['drops'], stopped_at)
    assert value == pytest.approx(paid, abs=1e-9) and not capped

    def fails(change):
        result = copy.deepcopy(good)
        change(result)
        return tr.pilot_value_problems(result, pilot)

    # the before-reading taken after tuning
    assert fails(lambda r: r['readings'].update({'0': pilot['readings']['10']}))
    # a learning-rate position off by one
    assert fails(lambda r: [s.update(hn_lr=tr.tuning_learning_rate(2, s['step'])) for s in r['steps']])
    # an ignored dropout seed: other masks moved the first step's loss by 1.3e-3 of itself in the first test
    assert fails(lambda r: r['steps'][0].update(transferred_nats=r['steps'][0]['transferred_nats'] * (1 + 1.3e-3)))
    # a wrong optimizer: the first step is right, the second differs
    assert fails(lambda r: r['steps'][1].update(transferred_nats=r['steps'][1]['transferred_nats'] * (1 + 1e-4)))
    # a stop the pilot's readings would not make
    assert fails(lambda r: r.update(stopped_at=35 - stopped_at))
    assert fails(lambda r: r['steps'][4].update(batch=7))
    # first_test reproduced the pilot to the last bit: reading 0 and step 1 must be exact, the later ones within
    # 1e-9, so slips far smaller than other dropout masks (weight decay off, another eps) still fail
    last_bit = lambda value: math.nextafter(value, math.inf)
    assert fails(lambda r: r['readings'].update({'0': last_bit(r['readings']['0'])}))
    assert fails(lambda r: r['steps'][0].update(transferred_nats=last_bit(r['steps'][0]['transferred_nats'])))
    assert not fails(lambda r: r['steps'][2].update(transferred_nats=last_bit(r['steps'][2]['transferred_nats'])))
    assert not fails(lambda r: r['readings'].update({'10': last_bit(r['readings']['10'])}))
    assert fails(lambda r: r['steps'][1].update(transferred_nats=r['steps'][1]['transferred_nats'] * (1 + 1e-7)))
    assert fails(lambda r: r['readings'].update({'10': r['readings']['10'] + 1e-8}))
    # how far off, reported beside the verdict, against the design's looser bounds
    assert tr.pilot_differences(good, pilot) == dict(largest_reading_bpb=0.0, largest_step_relative=0.0,
                                                     within_loose_bounds=True)
    off = copy.deepcopy(good)
    off['readings']['10'] += 2e-5
    assert fails(lambda r: r.update(readings=off['readings']))
    assert tr.pilot_differences(off, pilot) == dict(largest_reading_bpb=pytest.approx(2e-5), largest_step_relative=0.0,
                                                    within_loose_bounds=True)
    off['steps'][1]['transferred_nats'] *= 1 + 1e-4
    assert tr.pilot_differences(off, pilot)['within_loose_bounds'] is False


# ---------------------------------------------------------------------------------------------------------
# Nothing private in the files that will be public


def own_files():
    return [MODULE, Path(__file__).resolve()]


def test_no_paths_addresses_amounts_or_attribution():
    patterns = [re.escape('/' + 'Users' + '/'), r'[\w.+-]+@[\w-]+\.[a-z]{2,}', r'\$\d', '(?i)dol' + 'lar', r'\bU' + r'SD\b',
                '(?i)co-author' + 'ed-by', '(?i)generated' + ' with', '(?i)cla' + 'ude', '(?i)an' + 'thropic',
                r'\bhf_[A-Za-z0-9]{20,}', r'\bgh[pousr]_[A-Za-z0-9]{20,}']
    for path in own_files():
        text = path.read_text()
        for pattern in patterns:
            assert not re.search(pattern, text), (path.name, pattern)


# The private names are searched for, at run time and never written in a test file, by
# test_no_private_name_in_the_kit_or_its_tests in test_online_tuning_regret_jobs.py: it covers every file of the
# kit folder and the four test files of the kit.


# =========================================================================================================
# Part 2: the wrapper (run_online_tuning_regret.py)
#
# A stand-in world without torch: the REAL launcher file (hash-checked by the wrapper) runs in a subprocess
# with stand-ins for its sibling modules, torch, the trainer, the generator and measure.py; the second text
# stream uses the real BalancedTextStream and SharedBatch and the pilot's tune_probe.py. "Online-RL" of this
# world is the plain launcher run on the same stand-ins, so the text guard and its horizon run for real.
# In-process tests drive the wrapper's Run with the same stand-ins for the fault cases.

import shutil
import sys
import textwrap
import types

WRAPPER = KIT / 'run_online_tuning_regret.py'
LAUNCHER = ROOT / 'modal_results' / 'worktrees' / 'online-regret' / 'scripts' / 'run_online_tokenizer_training.py'
ONLINE_TRAINING = LAUNCHER.with_name('online_tokenizer_training.py')
TRAINER_SOURCE = ROOT / 'runtime' / 'anytok_pool_raw_bpb_rl_20k' / 'scripts' / 'train_joint_smollm_input.py'
WRITER_SOURCE = textwrap.dedent('''
    def sha256(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''):
                digest.update(block)
        return digest.hexdigest()


    def atomic_json(path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\\n')
        temporary.replace(path)
''')

FAKE_OPS = textwrap.dedent('''
    """Stand-ins for torch in the tuning-regret wrapper's tests: tensors are lists of floats."""
    import math
    import pickle
    import random
    import struct

    import numpy

    TORCH_RNG = random.Random(0)
    AFTER = []


    def rng_state():
        version, internal, gauss = TORCH_RNG.getstate()
        return [version, list(internal), gauss]


    def set_rng_state(state):
        TORCH_RNG.setstate((state[0], tuple(state[1]), state[2]))


    class NoClasses(pickle.Unpickler):
        """What torch.load(weights_only=True) allows of plain Python: no class may be loaded."""

        def find_class(self, module, name):
            raise pickle.UnpicklingError(f'the state needs the class {module}.{name}')


    def weights_only_load(stream):
        return NoClasses(stream).load()


    class FT:
        def __init__(self, data, requires_grad=True):
            self.data = [float(v) for v in data]
            self.grad = None
            self.requires_grad = requires_grad

        @property
        def shape(self):
            return (len(self.data),)


    class Net:
        def __init__(self, params, buffers=None, persistent=None, frozen=()):
            self._params = {n: FT(v, n not in frozen) for n, v in params.items()}
            self._buffers = {n: FT(v, False) for n, v in (buffers or {}).items()}
            self._persistent = set(self._buffers if persistent is None else persistent)
            self.training = True

        def named_parameters(self):
            return list(self._params.items())

        def named_buffers(self):
            return list(self._buffers.items())

        def parameters(self):
            return list(self._params.values())

        def __getitem__(self, name):
            return self._params[name] if name in self._params else self._buffers[name]

        def state_dict(self):
            state = {n: list(t.data) for n, t in self._params.items()}
            state.update({n: list(t.data) for n, t in self._buffers.items() if n in self._persistent})
            return state

        def load_state_dict(self, state):
            for name, values in state.items():
                self[name].data[:] = [float(v) for v in values]

        def save_pretrained(self, folder, safe_serialization=True):
            import json
            from pathlib import Path
            Path(folder).mkdir(parents=True, exist_ok=True)
            (Path(folder) / 'model.json').write_text(json.dumps(self.state_dict()))

        def train(self, mode=True):
            self.training = mode
            return self

        def eval(self):
            return self.train(False)


    class AdamW:
        def __init__(self, groups, betas=(0.9, 0.95), eps=1e-8, fused=False, **_):
            self.param_groups = [dict(group, betas=tuple(betas), eps=eps, fused=fused) for group in groups]
            self.state = {}

        def _params(self):
            return [p for group in self.param_groups for p in group['params']]

        def zero_grad(self, set_to_none=True):
            for p in self._params():
                p.grad = None

        def step(self):
            for group in self.param_groups:
                beta1, beta2 = group['betas']
                for p in group['params']:
                    if p.grad is None:
                        continue
                    n = len(p.data)
                    state = self.state.setdefault(p, dict(step=FT([0.0], False), exp_avg=FT([0.0] * n, False),
                                                          exp_avg_sq=FT([0.0] * n, False)))
                    state['step'].data[0] += 1.0
                    for i, g in enumerate(p.grad.data):
                        m = beta1 * state['exp_avg'].data[i] + (1 - beta1) * g
                        v = beta2 * state['exp_avg_sq'].data[i] + (1 - beta2) * g * g
                        state['exp_avg'].data[i], state['exp_avg_sq'].data[i] = m, v
                        p.data[i] -= group['lr'] * (m / (math.sqrt(v) + group['eps']) + group['weight_decay'] * p.data[i])

        def state_dict(self):
            index = {id(p): i for i, p in enumerate(self._params())}
            return dict(state={index[id(p)]: {k: list(v.data) for k, v in s.items()} for p, s in self.state.items()},
                        param_groups=[dict({k: v for k, v in g.items() if k != 'params'},
                                           params=[index[id(p)] for p in g['params']]) for g in self.param_groups])

        def load_state_dict(self, saved):
            params = self._params()
            if [len(g['params']) for g in saved['param_groups']] != [len(g['params']) for g in self.param_groups]:
                raise ValueError('the saved optimizer has other parameter groups')
            for group, stored in zip(self.param_groups, saved['param_groups']):
                group.update({k: tuple(v) if k == 'betas' else v for k, v in stored.items() if k != 'params'})
            self.state = {params[int(i)]: {k: FT(v, False) for k, v in entry.items()} for i, entry in saved['state'].items()}


    class Truth:
        def __init__(self, value):
            self.value = bool(value)

        def __bool__(self):
            return self.value

        def all(self):
            return self.value


    class Grad(FT):
        def isfinite(self):
            return Truth(all(math.isfinite(v) for v in self.data))


    class LogProb:
        def __init__(self, value, grads):
            self.value, self.grads = float(value), grads

        def __rmul__(self, scale):
            return LogProb(scale * self.value, [(p, [scale * g for g in gs]) for p, gs in self.grads])

        __mul__ = __rmul__

        def __add__(self, other):
            return LogProb(self.value + other.value, self.grads + other.grads)

        def sum(self):
            return self

        def backward(self):
            for p, gs in self.grads:
                if p.grad is None:
                    p.grad = Grad([0.0] * len(p.data), False)
                for i, g in enumerate(gs):
                    p.grad.data[i] += g

        def isfinite(self):
            return Truth(math.isfinite(self.value))


    def stack(values):
        total = values[0]
        for value in values[1:]:
            total = total + value
        return total


    class PolicyAdam:
        def __init__(self, params, lr):
            self.params, self.lr, self.steps = list(params), lr, 0

        def zero_grad(self, set_to_none=True):
            for p in self.params:
                p.grad = None

        def step(self):
            self.steps += 1
            for p in self.params:
                if p.grad is not None:
                    for i, g in enumerate(p.grad.data):
                        p.data[i] -= 300.0 * g

        def state_dict(self):
            return dict(state=dict(steps=self.steps), param_groups=[dict(lr=self.lr)])

        def load_state_dict(self, state):
            self.steps = state['state']['steps']


    class FakeOps:
        """The wrapper's TorchOps for these tensors."""

        def load_state(self, path):
            with open(path, 'rb') as stream:
                return weights_only_load(stream)

        def is_tensor(self, value):
            return isinstance(value, FT)

        def cpu_copy(self, tensor):
            return list(tensor.data)

        def equal_copy(self, saved, tensor):
            return saved == tensor.data

        def pointer(self, tensor):
            return id(tensor.data)

        def same_values(self, tensor, array):
            return list(tensor.data if isinstance(tensor, FT) else tensor) == list(array)

        def to_device(self, forms, priors, like):
            return list(forms), list(priors)

        def checksums(self, tensors):
            sums = []
            for tensor in tensors:
                n = len(tensor.data)
                bits = struct.unpack(f'<{n}q', struct.pack(f'<{n}d', *tensor.data))
                sums.append((sum(bits) % 2**64, sum(b * (1 + i % 31) for i, b in enumerate(bits)) % 2**64))
            return sums

        def random_streams(self):
            return (TORCH_RNG.getstate(),)

        def same_streams(self, first, second):
            return first == second

        def numpy_state(self):
            return numpy.random.get_state()

        def same_numpy(self, first, second):
            return first[0] == second[0] and bool(numpy.array_equal(first[1], second[1])) and first[2:] == second[2:]

        def after_measurement(self):
            AFTER.append(True)
''').lstrip()

FAKE_TORCH = textwrap.dedent('''
    """A stand-in for torch: what the launcher's train() and the trainer's save_checkpoint touch."""
    import pickle
    import types

    import tuning_regret_fake_ops as fake

    __version__ = '2.15.0+cu132'


    def set_num_threads(count):
        pass


    def manual_seed(seed):
        fake.TORCH_RNG.seed(seed)


    def get_rng_state():
        return fake.rng_state()


    def set_rng_state(state):
        fake.set_rng_state(state)


    def load(path, map_location=None, weights_only=False, mmap=False):
        with open(path, 'rb') as stream:
            return fake.weights_only_load(stream) if weights_only else pickle.load(stream)


    def save(value, path):
        with open(path, 'wb') as stream:
            pickle.dump(value, stream, protocol=4)


    stack = fake.stack
    cuda = types.SimpleNamespace(get_device_name=lambda *a: 'NVIDIA H200 stand-in', manual_seed_all=lambda seed: None,
                                 get_rng_state_all=lambda: [], set_rng_state_all=lambda states: None,
                                 reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0,
                                 max_memory_reserved=lambda: 0, empty_cache=lambda: None, is_available=lambda: False)
    optim = types.SimpleNamespace(AdamW=fake.AdamW, Adam=fake.PolicyAdam)
''').lstrip()

FAKE_SCORING_TAIL = textwrap.dedent('''


    def needs_replacement(raw, key):
        return int(hashlib.sha256((raw + key).encode()).hexdigest()[:8], 16) % 3000 == 0


    def paired_batch(trainer, canonical, native, shared):
        """Toy pairing: a window is replaced when its text and the tokenizer say so; a no-regex tokenizer
        rejects a quarter of the tuning batches outright."""
        if getattr(shared, 'offset', 0) >= 7 * 17 and native.strict and \\
                int(hashlib.sha256((shared.windows[0][1] + native.key).encode()).hexdigest()[:6], 16) % 4 == 0:
            raise ValueError('Paired training-example rejection limit exceeded')
        examples, controls, proofs, prefix_bytes = [], [], [], []
        replaced, next_replacement = 0, defaultdict(int)
        for name, raw in shared.windows:
            while needs_replacement(raw, native.key):
                replaced += 1
                raw = shared.replacement(name, next_replacement[name])
                next_replacement[name] += 1
            code = int(hashlib.sha256((raw + native.key).encode()).hexdigest()[:8], 16)
            prefix = [2 + code % 97, 2 + code % 89]
            continuation = [2 + len(raw) % 50, 3 + code % 7]
            examples.append((prefix, continuation, max(1, len(raw.encode()))))
            controls.append(([5, 6], continuation, max(1, len(raw.encode()))))
            proofs.append(dict(maximum_positions=5, raw_sha256=hashlib.sha256(raw.encode()).hexdigest()))
            prefix_bytes.append(3)
        return examples, controls, proofs, replaced, prefix_bytes


    def heldout_panel(inputs, canonical, replay_path):
        return []


    def domain_bpb(panel, rows):
        return {'all': 1.0}


    def confirm(scorer, panel, settings):
        native = scorer.generator.sample(**settings).training_inputs(None, None, None)[0]
        return dict(tokenizer_sha256=hashlib.sha256(native.to_str().encode()).hexdigest(), losses_nats=[1.0] * 156,
                    domain_bpb={'all': 1.25})
''')

FAKE_TRAINING = textwrap.dedent('''
    """Stand-in for online_tokenizer_training.py: the update's order with toy models (no torch)."""
    from contextlib import contextmanager
    import hashlib
    import json
    import math
    from pathlib import Path
    import pickle
    import tempfile
    from types import SimpleNamespace

    import tuning_regret_fake_ops as fake
    from online_reward_scoring import digest, paired_batch

    HN = {'word.weight': [0.0, 0.0, 0.0], 'lang.weight': [0.0, 0.0], 'layer.weight': [0.3, -0.2, 0.1, 0.05, -0.4, 0.25],
          'layer.bias': [0.1, -0.1, 0.0], 'norm.weight': [1.0, 0.9, 1.1]}
    HN_BUFFERS = {'position': [0.0, 1.0], 'cache': [0.0]}
    LM = {'embed.weight': [0.5, -0.5, 0.25, 0.75], 'block.weight': [0.1, 0.2, 0.3, 0.4], 'head.weight': [1.0, 1.0, 1.0, 1.0]}
    BUCKETS = {'web': ('web', ('en', 'hi')), 'wikipedia': ('wiki', ('zh', 'ja')), 'code': ('code', ())}


    def target(forms):
        return [((sum(forms) * (i + 3)) % 17) / 17 - 0.5 for i in range(6)]


    class Native:
        def __init__(self, settings):
            self.key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
            self.strict = settings['pretokenizer'] == 'no-regex'

        def to_str(self):
            return 'stand-in tokenizer ' + self.key


    class Sample:
        def __init__(self, settings):
            self.settings = settings
            total = sum(settings['mixture'].values())
            quotas = {'web-en': 0, 'web-hi': 0, 'wiki-zh': 0, 'wiki-ja': 0, 'code': 0}
            for domain, share in settings['mixture'].items():
                prefix, languages = BUCKETS[domain]
                if not languages:
                    quotas[prefix] += int(200_000_000 * share / total)
                    continue
                mix = (settings.get('language_mix') or {}).get(domain) or {name: 1 / len(languages) for name in languages}
                for language, part in mix.items():
                    quotas[f'{prefix}-{language}'] += int(200_000_000 * share / total * part)
            self.bucket_quotas, self.bytes_used = quotas, sum(quotas.values())

        def training_inputs(self, canonical, fallback, build_surface_forms):
            native = Native(self.settings)
            code = int(native.key[:8], 16)
            forms = [1 + (code >> shift) % 50 for shift in range(0, 24, 3)]
            priors = [((code >> shift) % 100) / 100 for shift in range(0, 24, 3)]
            return native, forms, priors, 0


    class Generator:
        def __init__(self, corpus, recipe):
            self.corpus = corpus

        def sample(self, mixture=None, *, vocab_size, language_mix=None, pretokenizer='regex', seed=0):
            settings = dict(mixture=mixture, language_mix=language_mix or {}, vocab_size=vocab_size,
                            pretokenizer=pretokenizer, seed=seed)
            if pretokenizer == 'line256' and vocab_size > 120000:
                raise ValueError(f'The request needs 300000000 bytes; this corpus provides 200000000')
            return Sample(settings)


    class JointScorer:
        def __init__(self, trainer, inputs, checkpoint, recipe):
            self.trainer = trainer
            self.canonical = 'canonical tokenizer'
            self.hn = fake.Net(HN, HN_BUFFERS, persistent=('position',))
            self.hn.load_state_dict(json.loads((Path(checkpoint) / 'hypernet' / 'model.json').read_text()))
            self.hn.model = SimpleNamespace(word_embeddings=SimpleNamespace(weight=self.hn['word.weight']),
                                            lang_embedding=SimpleNamespace(weight=self.hn['lang.weight']))
            self.lm = fake.Net(LM, frozen=('head.weight',))
            with open(Path(checkpoint) / 'lm.pt', 'rb') as stream:
                self.lm.load_state_dict(pickle.load(stream))
            self.source = self.lm['embed.weight']
            self.fallback = {}
            self.params = [p for model in (self.hn, self.lm) for p in model.parameters() if p.requires_grad]
            self.generator = Generator(Path(inputs) / 'corpus', recipe)
            self.hn.eval()                  # from_pretrained leaves both models in eval mode; nothing before
            self.lm.eval()                  # update 1 changes that (the launcher's update sets training first)

        @contextmanager
        def inference(self):
            self.lm.eval()
            self.hn.eval()
            try:
                yield
            finally:
                self.hn.train()
                self.lm.train()

        def prepare(self, settings, shared):
            sample = self.generator.sample(**settings)
            native, forms, priors, truncated = sample.training_inputs(self.canonical, self.fallback, None)
            examples, controls, proofs, rejected, prefix_bytes = paired_batch(self.trainer, self.canonical, native, shared)
            metrics = dict(settings=settings, tokenizer_sha256=hashlib.sha256(native.to_str().encode()).hexdigest(),
                           actual_quotas=sample.bucket_quotas, used_bytes=sample.bytes_used, valid_examples=len(examples),
                           rejected_examples=rejected, scored_bytes=sum(r[2] for r in examples),
                           scored_tokens=sum(len(r[1]) for r in examples), total_prefix_bytes=sum(prefix_bytes),
                           maximum_positions=max(r['maximum_positions'] for r in proofs), paired_batch_sha256=digest(proofs),
                           truncated_forms=truncated)
            return examples, controls, forms, priors, metrics

        @staticmethod
        def to_device(batch):
            return batch

        def update(self, batch, optimizer, step, reward_callback=None):
            examples, controls, forms, priors, metrics = batch
            trainer = self.trainer
            self.lm.train()
            self.hn.train()
            hn_lr, lm_lr = trainer.set_learning_rates(optimizer, 20000 + step - 1)
            optimizer.zero_grad(set_to_none=True)
            goal = target(forms)
            weights = self.hn['layer.weight']
            noise = fake.TORCH_RNG.random() * 1e-3          # the dropout masks come from torch's stream
            loss = sum((w - t) ** 2 for w, t in zip(weights.data, goal)) + noise
            gap_bpb = loss / 50.0
            if reward_callback is not None:
                reward_callback(gap_bpb)
            weights.grad = fake.FT([2 * (w - t) + noise for w, t in zip(weights.data, goal)], False)
            self.hn['layer.bias'].grad = fake.FT([0.01 * b + noise for b in self.hn['layer.bias'].data], False)
            self.hn['norm.weight'].grad = fake.FT([0.02 * (n - 1) for n in self.hn['norm.weight'].data], False)
            for name in ('embed.weight', 'block.weight'):
                self.lm[name].grad = fake.FT([0.1 * v for v in self.lm[name].data], False)
            norm = math.sqrt(sum(g * g for p in self.params if p.grad is not None for g in p.grad.data))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            return dict(raw_bpb=1.0 + gap_bpb, canonical_bpb=1.0, gap_bpb=gap_bpb, transferred_nats=1000.0 * (1 + loss),
                        canonical_nats=1000.0, training_loss_nats=1000.0 * (1 + loss), lexical_loss=0.01 + loss / 100,
                        gradient_norm=norm, hn_lr=hn_lr, lm_lr=lm_lr)
''').lstrip()

FAKE_POLICY = textwrap.dedent('''
    """Stand-in for direct_tokenizer_policy.py: six kinds of proposal, chosen by a softmax over preferences."""
    import math

    import tuning_regret_fake_ops as fake

    OPTIONS = [dict(mixture={'code': 1.0}, language_mix={}, pretokenizer='regex'),
               dict(mixture={'web': 1.0}, language_mix={'web': {'en': 1.0}}, pretokenizer='line256'),
               dict(mixture={'web': 1.0}, language_mix={'web': {'en': 0.5, 'hi': 0.5}}, pretokenizer='regex'),
               dict(mixture={'wikipedia': 1.0}, language_mix={'wikipedia': {'zh': 0.5, 'ja': 0.5}}, pretokenizer='no-regex'),
               dict(mixture={'code': 0.5, 'web': 0.5}, language_mix={'web': {'en': 1.0}}, pretokenizer='regex'),
               dict(mixture={'code': 1.0}, language_mix={}, pretokenizer='no-regex')]


    class TokenizerPolicy:
        def __init__(self):
            self.prefs = fake.FT([0.0] * len(OPTIONS))

        def parameters(self):
            return [self.prefs]

        def state_dict(self):
            return {'prefs': list(self.prefs.data)}

        def load_state_dict(self, state):
            self.prefs.data[:] = list(state['prefs'])

        def draw(self, rng):
            top = max(self.prefs.data)
            weights = [math.exp(p - top) for p in self.prefs.data]
            probs = [w / sum(weights) for w in weights]
            index = int(rng.choice(len(probs), p=probs))
            vocab = 32000 + int(rng.integers(0, 96001))
            option = OPTIONS[index]
            settings = dict(mixture=dict(option['mixture']), language_mix={k: dict(v) for k, v in option['language_mix'].items()},
                            vocab_size=vocab, pretokenizer=option['pretokenizer'])
            grads = [(1.0 if i == index else 0.0) - p for i, p in enumerate(probs)]
            return settings, fake.LogProb(math.log(probs[index]), [(self.prefs, grads)])
''').lstrip()

FAKE_MEASURE = textwrap.dedent('''
    """Stand-in for hyak/cheap-regret/measure.py with its interface: toy readings, the same stop rule and skips.
    LEAK (or the environment's STAND_IN_MEASURE_LEAK) makes it leave something changed, for the proof's tests."""
    import copy
    import hashlib
    import os
    import random
    import time

    import tuning_regret_fake_ops as fake

    LEAK = None
    CALLS = []


    def build_tokenizer(scorer, trainer, canonical, settings):
        sample = scorer.generator.sample(**settings)
        native, forms, priors, truncated = sample.training_inputs(canonical, scorer.fallback, None)
        return dict(native=native, forms=forms, priors=priors, truncated=int(truncated),
                    sha256=hashlib.sha256(native.to_str().encode()).hexdigest(), quotas=dict(sample.bucket_quotas),
                    used_bytes=int(sample.bytes_used))


    def reading(scorer, forms):
        """Read under scorer.inference(), as measure.py does: it leaves both models in training mode."""
        goal = [((sum(forms) * (i + 3)) % 17) / 17 - 0.5 for i in range(6)]
        scale = 0.1 + (sum(forms) % 7) * 0.1
        with scorer.inference():
            return 0.9 + scale * sum((w - t) ** 2 for w, t in zip(scorer.hn['layer.weight'].data, goal))


    def measure(scorer, trainer, tokenizer, forms, priors, *, make_batch, pair_evaluation, tuning, student_optimizer,
                student_step, seed, lm_parameters, readouts=(10, 25), stop_drop=None, skip=None, keep_losses=False,
                fused=True):
        began = time.monotonic()
        leak = os.environ.get('STAND_IN_MEASURE_LEAK') or LEAK
        CALLS.append(dict(student_step=student_step, seed=seed, readouts=tuple(readouts), stop_drop=stop_drop,
                          skip=skip, fused=fused, handed=len(tuning)))
        if leak == 'raise':
            raise ValueError('a stand-in measurement failure')
        if leak == 'position':
            student_step += 1
        native, hn = tokenizer['native'], scorer.hn
        readings = {}
        if leak != 'late_before':
            readings['0'] = reading(scorer, forms)            # measure.py: the before-table, then the copy
        weights, was_training = copy.deepcopy(hn.state_dict()), hn.training
        streams = fake.TORCH_RNG.getstate()
        if leak != 'seed':
            fake.TORCH_RNG.seed(seed)
        groups = trainer.make_optimizer_groups(hn, 0.)
        optimizer = fake.AdamW(groups, betas=(.9, .95), eps=1e-8, fused=fused)
        saved = student_optimizer.state_dict()
        ids = [i for group in saved['param_groups'][:len(groups)] for i in group['params']]
        state = {} if leak == 'fresh_moments' else {i: copy.deepcopy(saved['state'][i]) for i in ids if i in saved['state']}
        optimizer.load_state_dict(dict(state=state, param_groups=copy.deepcopy(saved['param_groups'][:len(groups)])))
        if leak == 'optimizer':
            optimizer = student_optimizer
        examples, sizes, replaced = pair_evaluation(native)
        drops, steps, done, cursor, skipped = {}, [], 0, 0, 0
        try:
            for target in readouts:
                while done < target:
                    if cursor >= len(tuning):
                        raise ValueError('Ran out of spare tuning batches')
                    index, cursor = cursor, cursor + 1
                    try:
                        batch = make_batch(native, tuning[index], forms, priors)
                    except ValueError as exc:
                        if 'rejection limit' not in str(exc):
                            raise
                        skipped += 1
                        continue
                    trained = scorer.update(batch, optimizer, student_step + done + 1)
                    if leak != 'gradient':
                        for parameter in lm_parameters:
                            parameter.grad = None
                    if leak == 'buffer':
                        hn['cache'].data[0] += 1.0
                    if callable(leak):
                        leak()
                    steps.append(dict(step=done + 1, batch=index, transferred_nats=trained['transferred_nats'],
                                      gap_bpb=trained['gap_bpb'], lexical_loss=trained['lexical_loss'],
                                      gradient_norm=trained['gradient_norm'], hn_lr=trained['hn_lr'],
                                      paired_batch_sha256=batch[-1]['paired_batch_sha256']))
                    done += 1
                if '0' not in readings:
                    readings['0'] = reading(scorer, forms)
                readings[str(target)] = reading(scorer, forms)
                drops[str(target)] = readings['0'] - readings[str(target)]
                if stop_drop is not None and drops[str(target)] >= stop_drop:
                    break
        finally:
            if leak != 'optimizer':
                optimizer.zero_grad(set_to_none=True)
            hn.load_state_dict(weights)
            if leak == 'weight':
                hn['layer.weight'].data[0] += 1e-9
            if leak != 'rng':
                fake.TORCH_RNG.setstate(streams)
            hn.train(False if leak == 'mode' else was_training)
            if leak == 'python_random':
                random.random()
        return dict(readings=readings, drops=drops, stopped_at=done, steps=steps,
                    seconds=dict(total=time.monotonic() - began, steps=[0.0] * done), examples=len(examples),
                    rejected_examples=replaced, scored_bytes=sum(sizes), skipped_tuning_batches=skipped,
                    unused_text_error=None, copied_gib=0.0, groups=None, memory=dict(allocated_gib=0.0, reserved_gib=0.0))
''').lstrip()

DRIVER = textwrap.dedent('''
    """Runs the plain launcher or the wrapper with the stand-ins (the launcher's verify_inputs, which checks the
    original input bundle's digests, is the only name set aside)."""
    import importlib.util
    from pathlib import Path
    import sys

    import tuning_regret_fake_ops as fake

    mode, kit, argv = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]


    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


    if mode == 'plain':
        launcher = Path(argv[0]).resolve()
        sys.path.insert(0, str(launcher.parent))
        module = load(launcher, 'run_online_tokenizer_training')
        module.verify_inputs = lambda inputs, checkpoint: None
        sys.argv = [str(launcher), *argv[1:]]
        module.main()
    else:
        wrapper = load(kit / 'run_online_tuning_regret.py', 'tuning_regret_wrapper_bench')
        original = wrapper.load_launcher

        def load_launcher(path):
            module = original(path)
            module.verify_inputs = lambda inputs, checkpoint: None
            return module

        wrapper.load_launcher = load_launcher
        wrapper.make_ops = fake.FakeOps
        wrapper.main(argv)
''').lstrip()


def source_of(path, name):
    return class_source(Path(path).read_text(), name)


HN_START = {'word.weight': [0.0, 0.0, 0.0], 'lang.weight': [0.0, 0.0], 'layer.weight': [0.3, -0.2, 0.1, 0.05, -0.4, 0.25],
            'layer.bias': [0.1, -0.1, 0.0], 'norm.weight': [1.0, 0.9, 1.1], 'position': [0.0, 1.0]}
LM_START = {'embed.weight': [0.5, -0.5, 0.25, 0.75], 'block.weight': [0.1, 0.2, 0.3, 0.4], 'head.weight': [1.0] * 4}
ONLINE_UPDATES = 130
_BENCH = {}


def uniform_optimizer():
    """Uniform's AdamW at the start: moments for every trained tensor but the two unused embeddings."""
    sizes = {2: 6, 3: 3, 4: 3, 5: 4, 6: 4}
    state = {index: dict(step=[3.0], exp_avg=[0.01 * (index + k) for k in range(n)],
                         exp_avg_sq=[1e-4 * (1 + k) for k in range(n)]) for index, n in sizes.items()}
    groups = [dict(lr=0.0, weight_decay=decay, betas=(0.9, 0.95), eps=1e-8, fused=True, params=params)
              for decay, params in ((0.01, [0, 1, 2, 3]), (0.0, [4]), (0.01, [5, 6]), (0.0, []))]
    return dict(state=state, param_groups=groups)


class Bench:
    """A stand-in clone, site, trainer, Uniform checkpoint, text state, inputs, "Online-RL" log and kit copy."""

    def __init__(self, tmp):
        need(LAUNCHER, 'Online-RL\'s launcher')
        need(TRAINER_SOURCE, 'the trainer\'s source')
        self.tmp = Path(tmp)
        self.stream_class, self.shared_batch = upstream(128)
        self.probe = tune_probe()
        files = StandInCorpus(self.tmp / 'inputs')
        self.inputs, self.names, self.weights = self.tmp / 'inputs', files.names, files.weights
        state = files.start_state(self.stream_class)
        self.text_state = self.tmp / 'text-state.pt'
        self.text_state.write_bytes(pickle.dumps(dict(step=20000, corpus=state), protocol=4))
        self.opener = files.opener(self.stream_class)
        self.start_corpus = state
        # site: torch, transformers, the generator package and the tensor stand-ins
        site = self.tmp / 'site'
        (site / 'anytok_online').mkdir(parents=True)
        (site / 'tuning_regret_fake_ops.py').write_text(FAKE_OPS)
        (site / 'torch.py').write_text(FAKE_TORCH)
        (site / 'transformers.py').write_text('class AutoTokenizer:\n    @staticmethod\n    def from_pretrained(*a, **k):\n'
                                              '        return "canonical tokenizer"\n')
        (site / 'anytok_online' / '__init__.py').write_text(
            "DOMAINS = {'web': ['web-en', 'web-hi'], 'wikipedia': ['wiki-zh', 'wiki-ja'], 'code': ['code']}\n"
            'from . import anytok_online_native\n')
        (site / 'anytok_online' / 'anytok_online_native.py').write_text('NATIVE = True\n')
        self.site = site
        # the trainer prepare_code() returns
        code = self.tmp / 'code'
        (code / 'scripts').mkdir(parents=True)
        joint = need(JOINT_TRAINING, 'the trainer\'s joint_training.py')
        trainer = ('import gzip\nimport hashlib\nimport json\nimport math\nimport os\nimport tempfile\n'
                   'from pathlib import Path\n\nimport torch\n\n\n'
                   + '\n\n\n'.join([source_of(joint, 'zett_main_learning_rate'), source_of(joint, 'BalancedTextStream'),
                                    source_of(TRAINER_SOURCE, 'set_learning_rates'),
                                    source_of(TRAINER_SOURCE, 'save_checkpoint')])
                   + '\n\n\ndef make_optimizer_groups(module, learning_rate):\n    decay, other = [], []\n'
                   '    for name, parameter in module.named_parameters():\n        if parameter.requires_grad:\n'
                   '            (decay if name.endswith("weight") else other).append(parameter)\n'
                   '    return [dict(params=decay, lr=learning_rate, weight_decay=0.01),\n'
                   '            dict(params=other, lr=learning_rate, weight_decay=0.0)]\n')
        (code / 'scripts' / 'train_joint_smollm_input.py').write_text(trainer)
        hashes = {'scripts/train_joint_smollm_input.py': sha256(code / 'scripts' / 'train_joint_smollm_input.py')}
        (code / 'source-manifest.json').write_text(json.dumps(hashes, indent=2, sort_keys=True) + '\n')
        # the clone: the real launcher and stand-ins for its siblings
        scripts = self.tmp / 'clone' / 'scripts'
        scripts.mkdir(parents=True)
        self.launcher = scripts / LAUNCHER.name
        shutil.copy(LAUNCHER, self.launcher)
        scoring_text = scoring_source()
        (scripts / 'online_reward_scoring.py').write_text(
            '"""Stand-in for online_reward_scoring.py: the real digest and SharedBatch, toy pairing."""\n'
            'from collections import defaultdict\nimport hashlib\nimport json\n\nBATCH_SIZE = 128\n'
            "MICROBATCH_SIZE = 32\nTRIMMED_PANEL_SHA = 'stand-in panel'\n\n\n"
            + class_source(scoring_text, 'digest') + '\n\n\n' + class_source(scoring_text, 'SharedBatch') + FAKE_SCORING_TAIL)
        rollback = class_source(ONLINE_TRAINING.read_text(), 'rollback_uncommitted_steps')
        (scripts / 'online_tokenizer_training.py').write_text(FAKE_TRAINING + '\n\n' + rollback + '\n')
        (scripts / 'direct_tokenizer_policy.py').write_text(FAKE_POLICY)
        (scripts / 'natural_transfer.py').write_text('def score_rows(lm, table, source, panel, native=None):\n'
                                                     '    return [[1.0] for _ in panel]\n')
        (scripts / 'pool_generalization.py').write_text('import hashlib\nimport json\n\n\ndef digest(value):\n'
                                                        '    return hashlib.sha256(json.dumps(value, sort_keys=True)'
                                                        '.encode()).hexdigest()\n')
        (scripts / 'rift_eval_memory.py').write_text('"""Stand-in."""\n')
        (scripts / 'package_training_inputs.py').write_text('import hashlib\nimport json\nfrom pathlib import Path\n'
                                                            + WRITER_SOURCE)
        (scripts / 'run_raw_bpb_training.py').write_text(
            f'from pathlib import Path\nCODE = Path({str(code)!r})\n\n\ndef prepare_code(parent):\n    return CODE\n\n\n'
            "def source_files():\n    return {'scripts/train_joint_smollm_input.py': CODE / 'scripts' / "
            "'train_joint_smollm_input.py'}\n")
        self.scripts = scripts
        # Uniform's step 20,000 in the stand-in format
        self.uniform = self.tmp / 'uniform'
        (self.uniform / 'hypernet').mkdir(parents=True)
        (self.uniform / 'hypernet' / 'model.json').write_text(json.dumps(HN_START))
        (self.uniform / 'lm.pt').write_bytes(pickle.dumps(LM_START, protocol=4))
        (self.uniform / 'optimizer.pt').write_bytes(pickle.dumps(uniform_optimizer(), protocol=4))
        (self.uniform / 'manifest.json').write_text('{}\n')
        self.driver = self.tmp / 'driver.py'
        self.driver.write_text(DRIVER)
        reference = json.loads(REFERENCE.read_text())
        self.reference = dict(reference, sources={name: sha256(scripts / name) for name in reference['sources']},
                              generator=[sha256(site / 'anytok_online' / '__init__.py'),
                                         sha256(site / 'anytok_online' / 'anytok_online_native.py')],
                              trainer=sha256(code / 'source-manifest.json'), panel='stand-in panel')
        # "Online-RL" of this world: the plain launcher on the same stand-ins
        if 'online' not in _BENCH:
            done = self.run(['plain', self.tmp, self.launcher, *self.arguments(self.tmp / 'online', '--stop-after',
                                                                               ONLINE_UPDATES)])
            assert done.returncode == 0, done.stderr[-3000:]
            rows = tr.training_rows(self.tmp / 'online' / 'events.jsonl')
            table = [[rows[u]['raw_batch_sha256'], rows[u]['rejected_examples'], rows[u]['tokenizer_sha256']]
                     for u in range(1, ONLINE_UPDATES + 1)]
            _BENCH['online'] = (table + [['0' * 64, 0, '0' * 64]] * (20000 - ONLINE_UPDATES),
                                [rows[u] for u in range(1, ONLINE_UPDATES + 1)])
        self.table, self.online_rows = _BENCH['online']
        self.kit = self.make_kit(self.tmp / 'kit')
        self.tr = load(self.kit / 'tuning_regret.py', 'tuning_regret_of_the_bench')

    def second_stream_digests(self):
        parts = dict(shared_batch=self.shared_batch, frozen=self.probe.FrozenShared, view_class=self.probe.BucketView)
        _, _, digests = tr.open_second_stream(self.opener(self.start_corpus), check_digests=False, **parts)
        _, scratch, _ = tr.open_second_stream(self.opener(self.start_corpus), check_digests=False, **parts)
        return digests, scratch.pilot_digest()

    def make_kit(self, kit, wrapper_text=None):
        """The kit folder with tuning_regret.py's pins replaced by this world's; the wrapper unchanged."""
        kit.mkdir(parents=True)
        (kit / 'run_online_tuning_regret.py').write_text(wrapper_text or WRAPPER.read_text())
        (kit / 'measure.py').write_text(FAKE_MEASURE)
        shutil.copy(tune_probe_path(), kit / 'tune_probe.py')
        reference_text = json.dumps(self.reference, indent=2, sort_keys=True) + '\n'
        (kit / 'online-run-config.json').write_text(reference_text)
        (kit / 'online-rl-text.json').write_text(json.dumps(self.table) + '\n')
        if 'digests' not in _BENCH:
            _BENCH['digests'] = self.second_stream_digests()
        digests, first = _BENCH['digests']
        text = MODULE.read_text()
        replacements = [(tr.ONLINE_RUN_CONFIG_SHA256, sha256(reference_text.encode())),
                        (tr.MEASURE_SHA256, sha256(FAKE_MEASURE.encode())),
                        (f'START_STATE_BYTES = {tr.START_STATE_BYTES}', f'START_STATE_BYTES = {self.text_state.stat().st_size}'),
                        (tr.START_STATE_SHA256, sha256(self.text_state)),
                        (tr.EVALUATION_SHA256, digests['evaluation_sha256']),
                        (tr.BANK_SHA256[0], digests['bank_sha256'][0]), (tr.BANK_SHA256[1], digests['bank_sha256'][1]),
                        (tr.FIRST_220_TUNING_SHA256, first),
                        (tr.ONLINE_RL_TEXT_SHA256, tr.content_digest(self.table)),
                        (tr.ONLINE_RL_RAW_SHA256, tr.content_digest([row[0] for row in self.table]))]
        for old, new in replacements:
            assert text.count(old) == 1, old
            text = text.replace(old, new)
        (kit / 'tuning_regret.py').write_text(text)
        return kit

    def arguments(self, output, *extra):
        return ['--inputs', str(self.inputs), '--checkpoint', str(self.uniform), '--output', str(output), *map(str, extra)]

    def run(self, command, environment=None):
        return subprocess.run([sys.executable, '-B', str(self.driver), *map(str, command)], capture_output=True,
                              text=True, cwd=self.tmp, env=dict(os.environ, PYTHONPATH=str(self.site), **(environment or {})))

    def wrapped(self, output, *extra, guard=('--job-limit-seconds', 86400), kit=None, environment=None, own=()):
        return self.run(['wrapper', kit or self.kit, '--launcher', self.launcher, '--text-state', self.text_state,
                         *guard, *own, *self.arguments(output, *extra)], environment)

    def preflight(self, *extra, kit=None, launcher=None):
        return self.run(['wrapper', kit or self.kit, '--preflight', '--launcher', launcher or self.launcher,
                         '--text-state', self.text_state, '--inputs', self.inputs, *map(str, extra)])


def tune_probe_path():
    return first_present(TUNE_PROBE, 'the pilot\'s tune_probe.py')


def said(done):
    return [json.loads(line) for line in done.stdout.splitlines() if line.startswith('{')]


def said_key(done, key):
    return [line[key] for line in said(done) if key in line]


def trained(output):
    return [json.loads(line)['result'] for line in (Path(output) / 'events.jsonl').read_text().splitlines()
            if json.loads(line)['stage'] == 'train']


def stable(value):
    """A row without its timings (they differ between runs)."""
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if 'seconds' not in k}
    if isinstance(value, list):
        return [stable(v) for v in value]
    return value


def weights_only(path):
    with open(path, 'rb') as stream:
        return NoClasses(stream).load()


# ---------------------------------------------------------------------------------------------------------
# The wrapper's pins and shape


wrapper_module = load(WRAPPER, 'tuning_regret_wrapper_under_test')


def test_wrapper_compiles_and_imports_no_torch_at_module_level(tmp_path):
    py_compile.compile(str(WRAPPER), cfile=str(tmp_path / 'wrapper.pyc'), doraise=True)
    tree = ast.parse(WRAPPER.read_text())
    top = {alias.name.split('.')[0] for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
    assert not top & {'torch', 'numpy', 'transformers'}
    imports = [node for node in ast.walk(tree) if isinstance(node, ast.Import) and any(a.name == 'torch' for a in node.names)]
    owners = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
              for inner in ast.walk(node) if inner in imports}
    assert owners == {'__init__'}                     # TorchOps.__init__ only


def test_kit_copies_are_the_pinned_files():
    assert sha256(KIT / 'measure.py') == tr.MEASURE_SHA256
    assert sha256(KIT / 'tune_probe.py') == tr.TUNE_PROBE_SHA256
    assert sha256(KIT / 'online-run-config.json') == tr.ONLINE_RUN_CONFIG_SHA256 == sha256(REFERENCE)
    assert wrapper_module.kit_pin_problems() == []
    assert wrapper_module.load_reference()['launcher'] == wrapper_module.LAUNCHER_SHA256
    table = wrapper_module.load_online_text()
    assert len(table) == 20000 and tr.content_digest([row[0] for row in table]) == tr.ONLINE_RL_RAW_SHA256
    assert sha256(need(LAUNCHER, 'Online-RL\'s launcher')) == wrapper_module.LAUNCHER_SHA256


def test_online_rl_text_file_is_the_logs_columns_and_the_kind_test_passes():
    rows = online_rows()
    assert json.loads((KIT / 'online-rl-text.json').read_text()) == tr.online_rl_text(rows)
    problems, summary = wrapper_module.online_events_problems(EVENTS, wrapper_module.load_online_text())
    assert problems == [] and summary == dict(kinds=79, measured=852)


def test_pilot_unit_pins():
    folder = need(PILOT_UNITS / 'u00813-O' / 'seed-1.json', 'the pilot\'s units').parents[1]
    assert wrapper_module.pilot_unit_problems(folder) == []
    assert len(wrapper_module.pilot_unit_problems(folder, {'u00813-O': '0' * 64})) == 1


def test_the_subclasses_define_only_their_own_methods():
    class Policy:
        def __init__(self):
            self.seed_rng = random.Random(45)

        def observe(self, log_prob, reward_bpb):
            return reward_bpb

    run = types.SimpleNamespace()
    policy_class = wrapper_module.make_policy_state(Policy, run)
    methods = {name for name, value in vars(policy_class).items() if callable(value)}
    assert methods == {'__init__', 'observe', 'state_dict', 'restore'}
    init = ast.parse(textwrap.dedent(__import__('inspect').getsource(policy_class.__init__))).body[0].body
    assert [ast.unparse(node) for node in init] == ['super().__init__()', 'run.register_policy(self)']
    observe = ast.parse(textwrap.dedent(__import__('inspect').getsource(policy_class.observe))).body[0].body
    assert ast.unparse(observe[-1]) == 'return super().observe(log_prob, reward_bpb)'
    scorer_class = wrapper_module.make_scorer(object, run)
    assert {name for name, value in vars(scorer_class).items() if callable(value)} == {'__init__', 'prepare', 'update'}


def stand_in_launcher(**change):
    reference = json.loads(REFERENCE.read_text())
    class Scorer:
        def update(self, batch, optimizer, step, reward_callback=None):
            return {}

    module = types.SimpleNamespace(PolicyState=object, JointScorer=Scorer, SharedBatch=object, atomic_json=None,
                                   read=None, main=None, TOTAL_UPDATES=20000, INITIAL_STEP=20000,
                                   CHECKPOINT_SHA=reference['initial_checkpoint'], MILESTONES=tuple(reference['milestones']),
                                   WEIGHT_SAVE_EVERY=500)
    for name, value in change.items():
        if value is None:
            delattr(module, name)
        else:
            setattr(module, name, value)
    return module, wrapper_module.Run(reference=reference, online_text=[], wrapper_sha='w', module_sha='m')


@pytest.mark.parametrize('change', [dict(TOTAL_UPDATES=10000), dict(INITIAL_STEP=0), dict(CHECKPOINT_SHA='0' * 64),
                                    dict(MILESTONES=(100,)), dict(WEIGHT_SAVE_EVERY=1000), dict(SharedBatch=None),
                                    dict(PolicyState=None)])
def test_patch_refuses_a_launcher_that_is_not_online_rls(change):
    module, run = stand_in_launcher(**change)
    with pytest.raises(ValueError):
        wrapper_module.patch(module, run)


def test_time_guard_moment_by_job_limit():
    assert wrapper_module.guard_seconds(3600, None) == 2700            # debug jobs keep 900 s
    assert wrapper_module.guard_seconds(1800, None) == 900
    assert wrapper_module.guard_seconds(86400, None) == 84900          # 24-hour jobs keep 1,500 s
    assert wrapper_module.guard_seconds(None, 900) == 900 and wrapper_module.guard_seconds(None, None) is None
    for limit, before in ((3600, 900), (None, -1), (500, None)):
        with pytest.raises(ValueError):
            wrapper_module.guard_seconds(limit, before)


def test_time_guard_fires_once_after_its_moment(capsys):
    module, run = stand_in_launcher()
    now, stops = [10.0], []
    run.guard_seconds, run.started, run.clock, run.send_stop = 100, 0.0, lambda: now[0], lambda: stops.append(1)
    run.time_guard(5)
    now[0] = 100.5
    run.time_guard(6)
    run.time_guard(7)
    assert stops == [1]
    assert said_lines(capsys) == [dict(tuning_regret_time_guard=dict(update=6, elapsed=100.5, stop_before=100))]


def said_lines(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{')]


# ---------------------------------------------------------------------------------------------------------
# status.json in place; every other file through the launcher's writer


def launcher_writer():
    namespace = dict(json=json, Path=Path, hashlib=hashlib)
    exec(WRITER_SOURCE, namespace)
    return namespace['atomic_json']


def patched_writer(tmp_path):
    given, original = [], launcher_writer()

    def recorded(path, value):
        given.append((Path(path).name, value))
        return original(path, value)

    reference = json.loads(REFERENCE.read_text())
    module, run = stand_in_launcher(atomic_json=recorded, read=lambda path: json.loads(Path(path).read_text()))
    wrapper_module.patch(module, run)
    return module, given, run


def test_status_is_written_in_place_and_other_files_by_the_launchers_writer(tmp_path, capsys):
    module, given, run = patched_writer(tmp_path)
    status = tmp_path / 'run' / 'status.json'
    rows = [dict(stage='train', step=step, note='x' * (300 if step == 2 else 0)) for step in (1, 2, 3)]
    module.atomic_json(status, rows[0])
    inode = status.stat().st_ino
    for row in rows[1:]:
        module.atomic_json(status, row)
        assert status.stat().st_ino == inode
        assert status.read_bytes() == (json.dumps(row, indent=2, sort_keys=True) + '\n').encode()
    assert given == [('status.json', rows[0])]
    assert sorted(p.name for p in status.parent.iterdir()) == ['status.json']
    assert said_lines(capsys) == [dict(tuning_regret_status='created'), dict(tuning_regret_status='in place')]
    reference = json.loads(REFERENCE.read_text())
    module.atomic_json(tmp_path / 'run' / 'run-config.json', dict(reference, smoke=False))
    module.atomic_json(tmp_path / 'run' / 'milestones.json', [dict(prefix=100)])
    inode = (tmp_path / 'run' / 'milestones.json').stat().st_ino
    module.atomic_json(tmp_path / 'run' / 'milestones.json', [dict(prefix=100)])
    assert (tmp_path / 'run' / 'milestones.json').stat().st_ino != inode
    written = tr.to_tuning_regret(dict(reference, smoke=False), reference, 'w', 'm')
    assert given[1:] == [('run-config.json', written), ('milestones.json', [dict(prefix=100)]),
                         ('milestones.json', [dict(prefix=100)])]
    assert module.read(tmp_path / 'run' / 'run-config.json') == dict(reference, smoke=False)
    assert module.read(tmp_path / 'run' / 'status.json') == rows[-1]
    run.wrapper_sha = 'another'
    with pytest.raises(ValueError, match='tuning_regret_wrapper'):
        module.read(tmp_path / 'run' / 'run-config.json')


def test_a_status_overwrite_that_fails_goes_to_the_launchers_writer(tmp_path, monkeypatch, capsys):
    module, given, run = patched_writer(tmp_path)
    status = tmp_path / 'run' / 'status.json'
    module.atomic_json(status, dict(step=1))
    module.atomic_json(status, dict(step=2))

    def failing_open(self, mode='r', *args, **kwargs):
        if mode == 'r+b':
            raise OSError(5, 'Input/output error')
        return open(self, mode, *args, **kwargs)

    monkeypatch.setattr(wrapper_module.Path, 'open', failing_open)
    module.atomic_json(status, dict(step=3))
    monkeypatch.undo()
    assert given == [('status.json', dict(step=1)), ('status.json', dict(step=3))]
    assert said_lines(capsys)[-1] == dict(tuning_regret_status='fallback', error='OSError: [Errno 5] Input/output error')


# ---------------------------------------------------------------------------------------------------------
# In-process: the wrapper's Run with the stand-ins


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


class Harness:
    """The bench's kit wrapper patched onto the stand-in launcher names, driven update by update as the
    launcher's train() does (SharedBatch from Random(42), seeds from the policy's Random(45))."""

    def __init__(self, bench, monkeypatch, smoke=False, checkpoint=None, output=None, **options):
        self.bench = bench
        self.fake = self.module_from(bench.site / 'tuning_regret_fake_ops.py', 'tuning_regret_fake_ops', monkeypatch)
        self.scoring = self.module_from(bench.scripts / 'online_reward_scoring.py', 'online_reward_scoring', monkeypatch)
        self.training = self.module_from(bench.scripts / 'online_tokenizer_training.py', 'stand_in_training', monkeypatch)
        self.policies = self.module_from(bench.scripts / 'direct_tokenizer_policy.py', 'stand_in_policy', monkeypatch)
        monkeypatch.setitem(sys.modules, 'torch', types.ModuleType('torch'))    # the trainer's import only
        self.trainer = self.module_from(bench.tmp / 'code' / 'scripts' / 'train_joint_smollm_input.py',
                                        'stand_in_trainer', monkeypatch)
        self.measure = self.module_from(bench.kit / 'measure.py', 'stand_in_measure', monkeypatch)
        self.wrapper = load(bench.kit / 'run_online_tuning_regret.py', 'tuning_regret_wrapper_in_process')
        self.log = []
        base = self.training.JointScorer
        log = self.log

        class Logged(base):
            def update(self, batch, optimizer, step, reward_callback=None):
                log.append(('update', step, reward_callback is not None))
                return base.update(self, batch, optimizer, step, reward_callback)

        class Policy:
            def __init__(self):
                self.model = self_policies.TokenizerPolicy()
                self.baseline, self.seed_rng, self.observed = None, random.Random(45), []

            def observe(self, log_prob, reward_bpb):
                self.observed.append(reward_bpb)
                advantage = 0. if self.baseline is None else reward_bpb - self.baseline
                self.baseline = reward_bpb if self.baseline is None else .99 * self.baseline + .01 * reward_bpb
                return advantage

            def state_dict(self):
                return dict(baseline=self.baseline, seed_rng=self.seed_rng.getstate())

            def restore(self, state):
                self.baseline = state['baseline']

        self_policies = self.policies
        launcher = types.SimpleNamespace(PolicyState=Policy, JointScorer=Logged, SharedBatch=self.scoring.SharedBatch,
                                         atomic_json=None, read=None, main=None, TOTAL_UPDATES=20000, INITIAL_STEP=20000,
                                         CHECKPOINT_SHA=bench.reference['initial_checkpoint'],
                                         MILESTONES=tuple(bench.reference['milestones']), WEIGHT_SAVE_EVERY=500)
        self.run = self.wrapper.Run(
            reference=bench.reference, online_text=bench.table, wrapper_sha='w' * 64, module_sha='m' * 64,
            text_state=bench.text_state, checkpoint=bench.uniform, output=output or bench.tmp / 'run', smoke=smoke,
            measure=self.measure, probe=bench.probe, scoring=self.scoring, ops=self.fake.FakeOps(),
            resume=checkpoint is not None, **options)
        self.wrapper.patch(launcher, self.run)
        recipe = json.loads((bench.inputs / 'recipe.json').read_text())
        self.scorer = launcher.JointScorer(self.trainer, bench.inputs, checkpoint or bench.uniform, recipe)
        self.optimizer = self.fake.AdamW(self.trainer.make_optimizer_groups(self.scorer.hn, 0.)
                                         + self.trainer.make_optimizer_groups(self.scorer.lm, 0.))
        self.optimizer.load_state_dict(pickle.loads((bench.uniform / 'optimizer.pt').read_bytes()))
        self.policy = launcher.PolicyState()
        self.corpus = self.trainer.BalancedTextStream(bench.inputs / 'recipe.json', bench.inputs / 'corpus')
        self.data_rng, self.action_rng = random.Random(42), __import__('numpy').random.default_rng(43)
        self.smoke = smoke

    @staticmethod
    def module_from(path, name, monkeypatch):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    def batch(self, settings=None):
        shared = self.scoring.SharedBatch(self.corpus, self.data_rng)
        while True:
            if settings is None:
                drawn, _ = self.policy.model.draw(self.action_rng)
                drawn['seed'] = self.policy.seed_rng.getrandbits(64)
            else:
                drawn = settings
            try:
                prepared = self.scorer.prepare(drawn, shared)
                self.last_raw = shared.sha256
                return prepared
            except ValueError as exc:
                if 'bytes; this corpus provides' not in str(exc) or settings is not None:
                    raise

    def update(self, step, settings=None, callback=None):
        batch = self.batch(settings)
        callback = callback or (lambda pay: self.policy.observe(None, pay))
        result = self.scorer.update(batch, self.optimizer, step, reward_callback=callback)
        return dict(batch[-1], step=step, raw_batch_sha256=self.last_raw, **result)


def test_measured_exactly_when_the_rule_says_before_the_run_update_and_paid_the_stored_value(bench, monkeypatch):
    h = Harness(bench, monkeypatch)
    rows = [h.update(step) for step in range(1, 41)]
    kinds = [tr.row_kind(row) for row in rows]
    measured = [u for u, _ in tr.measured_updates(kinds)]
    assert [row['step'] for row in rows if row['regret_measured']] == measured
    assert len(measured) >= 3 and len(h.measure.CALLS) == len(measured)
    for call, u in zip(h.measure.CALLS, measured):
        assert (call['student_step'], call['seed']) == (u - 1, 3_000_000 + u)
        assert (call['readouts'], call['stop_drop'], call['skip'], call['fused'], call['handed']) == ((10, 25), 0.001,
                                                                                                    None, True, 35)
    # in each update: the measurement's tuning steps (no reward) come before the run's own update (with it)
    runs = [i for i, entry in enumerate(h.log) if entry[2]]
    assert [h.log[i][1] for i in runs] == list(range(1, 41))
    for u, row in enumerate(rows, 1):
        start = runs[u - 2] + 1 if u > 1 else 0
        tuning = [entry for entry in h.log[start:runs[u - 1]]]
        steps = row['regret_measurement']['stopped_at'] if row['regret_measured'] else 0
        assert len(tuning) == steps and all(not entry[2] for entry in tuning)
        assert row['regret_measured'] is False or row['regret_measurement']['base_updates'] == steps
    # the pay is the stored value, handed to observe as that very float; the gap stays the update's own
    assert h.policy.observed == [row['regret_pay_bpb'] for row in rows]
    for row in rows:
        entry_update = row['regret_value_update']
        assert row['regret_pay_bpb'] == rows[entry_update - 1]['regret_measurement']['value_bpb']
        assert row['gap_bpb'] != row['regret_pay_bpb'] and row['raw_bpb'] == 1.0 + row['gap_bpb']
    replayed = tr.replay_rows([json.loads(json.dumps(row)) for row in rows], online_text=bench.table)
    assert replayed['problems'] == []


def test_observe_refuses_a_number_the_book_did_not_pay(bench, monkeypatch):
    h = Harness(bench, monkeypatch)
    with pytest.raises(ValueError, match='did not pay'):
        h.update(1, callback=lambda pay: h.policy.observe(None, float(str(pay))))
    h = Harness(bench, monkeypatch, output=bench.tmp / 'other')
    with pytest.raises(ValueError, match='never took the pay'):
        h.update(1, callback=lambda pay: None)                 # paid, but the policy was never handed it


def test_the_measurement_cannot_recurse_into_the_subclassed_update(bench, monkeypatch):
    h = Harness(bench, monkeypatch)
    h.scorer.in_measurement = True
    with pytest.raises(ValueError, match='recursion'):
        h.update(1)
    h = Harness(bench, monkeypatch, output=bench.tmp / 'again')
    seen = []
    original = h.measure.measure

    def through_the_facade(scorer, *args, **kwargs):
        seen.append(scorer)
        with pytest.raises(ValueError, match='outside a measurement, or with a reward'):
            scorer.update(None, None, 1, reward_callback=print)
        return original(scorer, *args, **kwargs)

    h.measure.measure = through_the_facade
    row = h.update(1)
    assert row['regret_measured'] and seen[0] is not h.scorer and seen[0].hn is h.scorer.hn
    assert not hasattr(seen[0], 'prepare') and seen[0].update.__name__ == 'tuning_update'


@pytest.mark.parametrize('leak, words', [
    ('weight', 'hypernetwork\'s parameters or buffers'), ('buffer', 'hypernetwork\'s parameters or buffers'),
    ('gradient', 'gradients'), ('rng', 'torch random streams'), ('optimizer', 'run optimizer\'s moments'),
    ('mode', 'train/eval modes'), ('python_random', 'Python\'s random stream'), ('raise', 'failed: ValueError'),
    ('seed_stream', 'policy\'s seed stream'), ('run_text', 'run\'s own text stream')])
def test_a_failed_restore_proof_stops_before_the_run_update_and_pays_nothing(bench, monkeypatch, leak, words):
    h = Harness(bench, monkeypatch)
    h.measure.LEAK = {'seed_stream': lambda: h.policy.seed_rng.random(),
                      'run_text': lambda: h.corpus.next_text('code')}.get(leak, leak)
    with pytest.raises(ValueError, match=re.escape(words)):
        h.update(1)
    assert [entry for entry in h.log if entry[2]] == []        # the run's own update never ran
    assert h.policy.observed == [] and h.run.book.pending_pay is None and h.run.book.through_update == 0


def run_leak(h):
    return {'identity': lambda: setattr(h.scorer.hn['layer.bias'], 'data', list(h.scorer.hn['layer.bias'].data)),
            'language_model': lambda: h.scorer.lm['block.weight'].data.__setitem__(0, h.scorer.lm['block.weight'].data[0] + 1e-9),
            'optimizer_lr': lambda: h.optimizer.param_groups[2].update(lr=h.optimizer.param_groups[2]['lr'] + 1e-9),
            'moment': lambda: next(iter(h.optimizer.state.values()))['exp_avg'].data.__setitem__(0, 1.0),
            'numpy': lambda: __import__('numpy').random.random()}


@pytest.mark.parametrize('leak, words', [
    ('identity', 'the identity of the trained tensors'), ('language_model', 'the language model'),
    ('optimizer_lr', 'the run optimizer\'s settings or learning rates'), ('moment', 'the run optimizer\'s moments'),
    ('numpy', 'NumPy\'s random stream')])
def test_each_proof_check_alone_catches_its_leak(bench, monkeypatch, leak, words):
    """One leak per check, each leaving every other check true: the message names that check only."""
    h = Harness(bench, monkeypatch)
    h.measure.LEAK = run_leak(h)[leak]
    with pytest.raises(ValueError) as caught:
        h.update(1)
    assert str(caught.value).startswith(f'tuning regret: {words} not restored after the measurement at update 1')
    assert [entry for entry in h.log if entry[2]] == [] and h.policy.observed == []


def test_models_start_in_eval_mode_as_from_pretrained_leaves_them(bench, monkeypatch):
    """The launcher's freshly loaded models are in eval mode and every measurement ends in training mode
    (inference() restores training): the proof opens with both in training mode, or update 1 could never run."""
    h = Harness(bench, monkeypatch)
    assert (h.scorer.hn.training, h.scorer.lm.training) == (False, False)
    row = h.update(1)
    assert row['regret_measured'] and row['regret_measurement']['proof']['modes_equal']
    assert (h.scorer.hn.training, h.scorer.lm.training) == (True, True)
    h = Harness(bench, monkeypatch, output=bench.tmp / 'without')
    monkeypatch.setattr(h.run, 'open_proof', lambda scorer, optimizer, corpus: h.run.proof_before(scorer, optimizer, corpus))
    with pytest.raises(ValueError, match=re.escape('the train/eval modes not restored after the measurement at update 1')):
        h.update(1)


def test_the_proof_window_holds_the_tokenizer_rebuild(bench, monkeypatch):
    """A rebuild that touches a stream the run reads (here Python's random) fails the proof."""
    h = Harness(bench, monkeypatch)
    original = h.measure.build_tokenizer

    def drawing(*args, **kwargs):
        random.random()
        return original(*args, **kwargs)

    h.measure.build_tokenizer = drawing
    with pytest.raises(ValueError, match='Python\'s random stream not restored'):
        h.update(1)
    assert [entry for entry in h.log if entry[2]] == []


def test_a_rebuilt_tokenizer_that_is_not_the_trained_one_is_refused(bench, monkeypatch):
    h = Harness(bench, monkeypatch)
    original = h.measure.build_tokenizer
    h.measure.build_tokenizer = lambda scorer, trainer, canonical, settings: original(
        scorer, trainer, canonical, dict(settings, vocab_size=settings['vocab_size'] + 1))
    with pytest.raises(ValueError, match='rebuilt from the settings of update 1 is not the trained one: sha_equal'):
        h.update(1)
    assert [entry for entry in h.log if entry[2]] == [] and h.measure.CALLS == []


def test_the_update_refuses_no_callback_and_a_prepared_text_that_is_not_the_batch(bench, monkeypatch):
    h = Harness(bench, monkeypatch)
    pay = lambda value: h.policy.observe(None, value)
    batch = h.batch()
    with pytest.raises(ValueError, match='no reward callback'):
        h.scorer.update(batch, h.optimizer, 1, reward_callback=None)
    h.scorer.prepared['settings'] = dict(h.scorer.prepared['settings'])          # equal, but not the batch's own
    with pytest.raises(ValueError, match='not the batch being trained'):
        h.scorer.update(batch, h.optimizer, 1, reward_callback=pay)
    batch = h.batch()
    h.scorer.prepared['tokenizer_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='not the batch being trained'):
        h.scorer.update(batch, h.optimizer, 1, reward_callback=pay)
    assert [entry for entry in h.log if entry[2]] == [] and h.run.book.through_update == 0


def test_the_pay_reaches_the_policy_once_in_place_of_the_gap_and_adds_no_launcher_key(bench, monkeypatch):
    def never_calls(original):
        return lambda scorer, batch, optimizer, step, reward_callback=None: original(scorer, batch, optimizer, step)

    def other_number(original):
        def update(scorer, batch, optimizer, step, reward_callback=None):
            called = None if reward_callback is None else (lambda gap: reward_callback(gap + 1.0))
            return original(scorer, batch, optimizer, step, called)
        return update

    def clashing(original):
        def update(scorer, batch, optimizer, step, reward_callback=None):
            return dict(original(scorer, batch, optimizer, step, reward_callback), regret_kind='a launcher key')
        return update

    for name, change, words in (('never', never_calls, 'called the reward callback 0 times'),
                                ('other', other_number, 'called the reward callback 1 times, or with another number'),
                                ('clash', clashing, 'the row fields would repeat a launcher key: regret_kind')):
        h = Harness(bench, monkeypatch, output=bench.tmp / name)
        h.run.base_update = change(h.run.base_update)
        with pytest.raises(ValueError, match=re.escape(words)):
            h.update(1)
        assert h.run.book.through_update == (1 if name == 'clash' else 0)     # the job fails either way


def test_a_measurement_that_ran_other_steps_or_paired_no_held_back_text_is_refused(bench, monkeypatch):
    h = Harness(bench, monkeypatch)
    original = h.measure.measure

    def more_steps(*args, **kwargs):
        result = original(*args, **kwargs)
        return dict(result, stopped_at=result['stopped_at'] + 1)

    h.measure.measure = more_steps
    with pytest.raises(ValueError, match='ran the launcher\'s update 10 times for 11 tuning steps|'
                                         'ran the launcher\'s update 25 times for 26 tuning steps'):
        h.update(1)
    h = Harness(bench, monkeypatch, output=bench.tmp / 'unpaired')
    pairing = h.run.pairing
    monkeypatch.setattr(h.run, 'pairing', lambda scorer: pairing(scorer)[:2] + ({},))
    with pytest.raises(ValueError, match='the held-back text was not paired in the measurement at update 1'):
        h.update(1)
    assert [entry for entry in h.log if entry[2]] == []


def test_one_policy_per_run_made_after_the_book_is_open(bench, monkeypatch):
    h = Harness(bench, monkeypatch)
    with pytest.raises(ValueError, match='a second policy was made in one run'):
        h.run.register_policy(object())
    run = h.wrapper.Run(reference=bench.reference, online_text=bench.table, wrapper_sha='w', module_sha='m')
    with pytest.raises(ValueError, match='before the scorer opened the book'):
        run.register_policy(object())


def test_a_start_inside_the_output_folder_is_refused(tmp_path):
    for start in (tmp_path / 'run', tmp_path / 'run' / 'step-000500'):
        seen = types.SimpleNamespace(checkpoint=start, output=tmp_path / 'run', resume=False)
        with pytest.raises(ValueError, match='is inside the output folder'):
            wrapper_module.refuse_before_launch(seen, 'w', 'm')
    wrapper_module.refuse_before_launch(types.SimpleNamespace(checkpoint=tmp_path / 'uniform', output=tmp_path / 'run',
                                                              resume=False), 'w', 'm')


def test_smoke_mode_passes_the_seed_guard(bench, monkeypatch):
    smoke = dict(mixture=dict.fromkeys(('web', 'wikipedia', 'code'), 1.), vocab_size=128000, pretokenizer='no-regex',
                 seed=71)
    h = Harness(bench, monkeypatch, smoke=True)
    row = h.update(1, settings=smoke, callback=lambda pay: None)      # the launcher's smoke never observes
    assert row['regret_measured'] and row['regret_text']['seed_equal'] and row['regret_kind'] == 'multi:1-2|no-regex'
    assert h.run.book.pending_pay is None and h.policy.seed_rng.getstate() == random.Random(45).getstate()
    h = Harness(bench, monkeypatch, output=bench.tmp / 'not-smoke')
    with pytest.raises(ValueError, match='generator seed'):
        h.update(1, settings=smoke, callback=lambda pay: None)


def test_the_text_guard_refuses_a_run_text_that_left_online_rl_before_the_horizon(bench, monkeypatch):
    h = Harness(bench, monkeypatch)
    h.update(1)
    batch = h.batch()
    h.scorer.prepared['raw_batch_sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='differs from Online-RL'):
        h.scorer.update(batch, h.optimizer, 2, reward_callback=lambda pay: h.policy.observe(None, pay))
    h = Harness(bench, monkeypatch, output=bench.tmp / 'names')
    batch = h.batch()
    h.scorer.prepared['bucket_names'] = list(reversed(h.scorer.prepared['bucket_names']))
    with pytest.raises(ValueError, match='bucket names'):
        h.scorer.update(batch, h.optimizer, 1, reward_callback=lambda pay: h.policy.observe(None, pay))


def test_the_update_refuses_a_book_out_of_step_or_a_busy_worker(bench, monkeypatch):
    h = Harness(bench, monkeypatch)
    batch = h.batch()
    with pytest.raises(ValueError, match='book is through update 0'):
        h.scorer.update(batch, h.optimizer, 2, reward_callback=print)
    h.scorer.preparing = True
    with pytest.raises(ValueError, match='still preparing'):
        h.scorer.update(batch, h.optimizer, 1, reward_callback=print)
    h.scorer.preparing = False
    h.scorer.prepared = None
    with pytest.raises(ValueError, match='not the batch being trained'):
        h.scorer.update(batch, h.optimizer, 1, reward_callback=print)


def test_policy_state_carries_the_book_and_refuses_one_missing_or_out_of_step(bench, monkeypatch):
    h = Harness(bench, monkeypatch)
    for step in range(1, 13):
        h.update(step)
    state = pickle.loads(pickle.dumps(h.policy.state_dict(), protocol=4))
    assert state['regret']['through_update'] == 12 and state['regret']['table'] == h.run.book.table
    with pytest.raises(ValueError, match='restored although the run starts fresh'):
        h.policy.restore(state)
    for step in (12, 13):
        shutil.copytree(bench.uniform, bench.tmp / 'run' / f'step-{step:06d}')
    resumed = Harness(bench, monkeypatch, checkpoint=bench.tmp / 'run' / 'step-000012')
    with pytest.raises(ValueError, match='has no tuning-regret book'):
        resumed.policy.restore({k: v for k, v in state.items() if k != 'regret'})
    resumed = Harness(bench, monkeypatch, checkpoint=bench.tmp / 'run' / 'step-000013')
    with pytest.raises(ValueError, match='the run restarts after update 13'):
        resumed.policy.restore(copy.deepcopy(state))
    with pytest.raises(ValueError, match='neither the start'):
        Harness(bench, monkeypatch, checkpoint=bench.tmp / 'elsewhere' / 'step-000012')


def pilot_units_for(h, folder, names=('u00813-O', 'u00166-R')):
    """Pilot unit files of this world: the stand-in measurement at the start, the pilot's way (all read-outs)."""
    scratch = tr.open_second_stream(h.bench.opener(h.bench.start_corpus), shared_batch=h.bench.shared_batch,
                                    frozen=h.bench.probe.FrozenShared, view_class=h.bench.probe.BucketView,
                                    check_digests=False)[1]
    batches = scratch.hand_out(0)
    pins = {}
    for index, name in enumerate(names):
        update = 813 if index == 0 else 166
        settings = dict(h.policies.OPTIONS[index * 3], vocab_size=40000 + index, seed=update)
        settings['mixture'], settings['language_mix'] = dict(settings['mixture']), dict(settings['language_mix'])
        rebuilt = h.measure.build_tokenizer(h.scorer, h.trainer, h.scorer.canonical, settings)
        make_batch, pair_evaluation, _ = h.run.pairing(h.scorer)
        facade = types.SimpleNamespace(hn=h.scorer.hn, lm=h.scorer.lm, source=h.scorer.source, inference=h.scorer.inference,
                                       update=lambda b, o, s: h.training.JointScorer.update(h.scorer, b, o, s))
        result = h.measure.measure(facade, h.trainer, rebuilt, rebuilt['forms'], rebuilt['priors'], make_batch=make_batch,
                                   pair_evaluation=pair_evaluation, tuning=batches, student_optimizer=h.optimizer,
                                   student_step=0, seed=100_000 + update, lm_parameters=[], readouts=(10, 25),
                                   stop_drop=None)
        unit = dict(unit=dict(tokenizer=name, checkpoint='uniform20k', base_step=0, seed=1, update=update),
                    settings=settings, tokenizer_sha256=rebuilt['sha256'], vocab_size=settings['vocab_size'],
                    evaluation=dict(examples=result['examples']),
                    readings={key: dict(eval_bpb=value) for key, value in result['readings'].items()},
                    steps=result['steps'])
        path = folder / name / 'seed-1.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(unit))
        pins[name] = sha256(path)
    h.measure.CALLS.clear()
    return pins


@pytest.mark.parametrize('leak', [None, 'seed', 'position', 'late_before', 'fresh_moments'])
def test_the_pilot_check_passes_on_the_pilots_values_and_fails_on_each_slip(bench, monkeypatch, capsys, leak):
    maker = Harness(bench, monkeypatch, output=bench.tmp / 'maker')
    pins = pilot_units_for(maker, bench.tmp / 'units')
    h = Harness(bench, monkeypatch, pilot_units=bench.tmp / 'units', pilot_pins=pins)
    h.measure.LEAK = leak
    if leak is None:
        row = h.update(1)
        found = said_lines(capsys)
        check = [line['tuning_regret_pilot_check'] for line in found if 'tuning_regret_pilot_check' in line][0]
        assert check['passed'] and {check[name]['stopped_at'] for name in pins} <= {10, 25}
        assert [call['student_step'] for call in h.measure.CALLS[:2]] == [0, 0]
        assert row['regret_measured'] and h.run.pilot_done
    else:
        with pytest.raises(ValueError, match='not the pilot\'s'):
            h.update(1)
        assert [entry for entry in h.log if entry[2]] == []


# ---------------------------------------------------------------------------------------------------------
# The real launcher, run through the wrapper in a subprocess


def test_a_run_stopped_by_its_time_guard_and_resumed_keeps_its_books_and_equals_one_go(bench):
    run, whole = bench.tmp / 'run', bench.tmp / 'whole'
    first = bench.wrapped(run, '--stop-after', 60)
    assert first.returncode == 0, first.stderr[-3000:]
    lines = said(first)
    assert lines[0]['tuning_regret_wrapper'] == sha256(bench.kit / 'run_online_tuning_regret.py')
    assert lines[0]['time_guard_seconds'] == 84900
    assert said_key(first, 'tuning_regret_start') == [dict(kind='fresh', resume_step=None)]
    assert said_key(first, 'tuning_regret_text')[0]['checked'] is True
    assert said_key(first, 'tuning_regret_status') == ['created', 'in place']
    lines = said_key(first, 'tuning_regret_measurement')          # watched in the run for the first wrap
    assert [(line['update'], line['wrapped_buckets']) for line in lines] == [
        (row['step'], row['regret_measurement']['tuning']['wrapped_buckets']) for row in trained(run) if row['regret_measured']]
    inode = (run / 'status.json').stat().st_ino
    guard = bench.wrapped(run, '--resume', '--stop-after', 120, guard=('--stop-before-seconds', 0))
    assert guard.returncode == 0, guard.stderr[-3000:]
    assert said_key(guard, 'tuning_regret_time_guard')[0]['update'] == 61
    assert said_key(guard, 'tuning_regret_book') == [dict(restored_through=60, measurements=trained_count(run, 60),
                                                          kinds=len(set(r['regret_kind'] for r in trained(run)[:60])),
                                                          tuning_cursor=cursor_at(run, 60))]
    assert said_key(guard, 'tuning_regret_status') == ['in place'] and (run / 'status.json').stat().st_ino == inode
    status = json.loads((run / 'status.json').read_text())
    assert (status['stage'], status['step']) == ('stopped', 61)
    assert json.loads((run / 'step-000061' / 'manifest.json').read_text())['kind'] == 'full_restart_checkpoint'
    last = bench.wrapped(run, '--resume', '--stop-after', 120)
    assert last.returncode == 0, last.stderr[-3000:]
    one_go = bench.wrapped(whole, '--stop-after', 120)
    assert one_go.returncode == 0, one_go.stderr[-3000:]
    rows = trained(run)
    assert [row['step'] for row in rows] == list(range(1, 121))
    assert stable(rows) == stable(trained(whole))
    # the books, replayed from the rows alone, and the text guard against this world's Online-RL
    replayed = tr.replay_rows(rows, online_text=bench.table)
    assert replayed['problems'] == [] and replayed['measured'] == tr.measured_updates(replayed['kinds'])
    measured = [row for row in rows if row['regret_measured']]
    assert len(measured) >= 5 and {row['regret_measurement']['stopped_at'] for row in measured} == {10, 25}
    assert all(row['regret_measurement']['proof']['passed'] for row in measured)
    horizon = rows[-1]['regret_text']['horizon']
    assert horizon is not None and horizon == tr.text_horizon(rows, bench.table)
    assert all(row['raw_batch_sha256'] == bench.table[row['step'] - 1][0] for row in rows[:horizon])
    # the policy was paid the stored values: its advantages are the pays' (launcher's baseline formula)
    baseline = None
    for row in rows:
        pay = row['regret_pay_bpb']
        assert row['policy_advantage_bpb'] == (0. if baseline is None else pay - baseline)
        baseline = pay if baseline is None else .99 * baseline + .01 * pay
    # the gap, best and the milestone check stay the gap's
    online = bench.online_rows
    assert rows[0]['gap_bpb'] == online[0]['gap_bpb'] and rows[1]['settings'] == online[1]['settings']
    milestone = json.loads((run / 'milestones.json').read_text())[0]
    best = max(rows[:100], key=lambda row: row['gap_bpb'])
    assert milestone['prefix'] == 100 and milestone['winner']['step'] == best['step']
    assert stable(milestone['winner']) == stable(best)
    # the book in state.pt: weights-only types, no path, equal to the replay
    for step in (60, 61, 120):
        data = (run / f'step-{step:06d}' / 'state.pt').read_bytes()
        assert str(bench.tmp).encode() not in data
        book = weights_only(run / f'step-{step:06d}' / 'state.pt')['bandit']['regret']
        again = tr.replay_rows(rows[:step])['state']
        assert (book['through_update'], book['table'], book['tuning'], book['measurements']) == \
            (step, again['table'], again['tuning'], again['measurements'])
        assert book['stream']['cursor'] == book['tuning']['cursor']
    config = json.loads((run / 'run-config.json').read_text())
    assert config == bench.tr.to_tuning_regret(dict(bench.reference, smoke=False), bench.reference,
                                         sha256(bench.kit / 'run_online_tuning_regret.py'), sha256(bench.kit / 'tuning_regret.py'))


def trained_count(run, step):
    return trained(run)[step - 1]['regret_measurements']


def cursor_at(run, step):
    return tr.replay_rows(trained(run)[:step])['state']['tuning']['cursor']


def test_smoke_through_the_real_launcher(bench):
    done = bench.wrapped(bench.tmp / 'smoke', '--smoke', guard=('--job-limit-seconds', 1800))
    assert done.returncode == 0, done.stderr[-3000:]
    rows = trained(bench.tmp / 'smoke')
    assert len(rows) == 1 and rows[0]['regret_measured'] and rows[0]['settings']['seed'] == 71
    assert rows[0]['policy_advantage_bpb'] is None and rows[0]['regret_text']['seed_equal']
    assert json.loads((bench.tmp / 'smoke' / 'status.json').read_text())['stage'] == 'complete'
    assert json.loads((bench.tmp / 'smoke' / 'run-config.json').read_text())['smoke'] is True
    assert not list((bench.tmp / 'smoke').glob('step-*'))
    assert said(done)[0]['time_guard_seconds'] == 900


def test_a_failed_restore_proof_fails_the_job_before_update_1_is_trained(bench):
    done = bench.wrapped(bench.tmp / 'leak', '--stop-after', 5, environment=dict(STAND_IN_MEASURE_LEAK='weight'))
    assert done.returncode == 1 and 'not restored after the measurement at update 1' in done.stderr
    assert trained(bench.tmp / 'leak') == []
    assert json.loads((bench.tmp / 'leak' / 'status.json').read_text())['stage'] == 'failed'


def rewrite_state(folder, change):
    path = folder / 'state.pt'
    state = pickle.loads(path.read_bytes())
    change(state)
    path.write_bytes(pickle.dumps(state, protocol=4))
    manifest = json.loads((folder / 'manifest.json').read_text())
    manifest['files']['state.pt'] = dict(bytes=path.stat().st_size, sha256=sha256(path))
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')


def test_resumes_that_are_refused(bench):
    run = bench.tmp / 'run'
    assert bench.wrapped(run, '--stop-after', 30).returncode == 0
    cases = [('through', lambda s: s['bandit']['regret'].update(through_update=29), 'the run restarts after update 30'),
             ('missing', lambda s: s['bandit'].pop('regret'), 'has no tuning-regret book')]
    for name, change, message in cases:
        copy_ = bench.tmp / name
        shutil.copytree(run, copy_)
        rewrite_state(copy_ / 'step-000030', change)
        done = bench.wrapped(copy_, '--resume', '--stop-after', 40)
        assert done.returncode == 1 and message in done.stderr, done.stderr[-2000:]
        assert len(trained(copy_)) == 30
    # another wrapper version, and the plain launcher, leave the folder as it is
    other = bench.make_kit(bench.tmp / 'other-kit', WRAPPER.read_text() + '\n# another version\n')
    before = {p: p.read_bytes() for p in run.rglob('*') if p.is_file()}
    done = bench.wrapped(run, '--resume', '--stop-after', 40, kit=other)
    assert done.returncode == 1 and 'tuning-regret wrapper:' in done.stderr and 'tuning_regret_wrapper' in done.stderr
    assert {p: p.read_bytes() for p in run.rglob('*') if p.is_file()} == before
    done = bench.run(['plain', bench.tmp, bench.launcher, *bench.arguments(run, '--resume', '--stop-after', 40)])
    assert done.returncode != 0 and 'Run configuration differs from the original' in done.stderr
    # refusals of the command line
    for extra, guard in ((('--stop-after', 5), ()), (('--stop-after', 5), ('--job-limit-seconds', 3600,
                                                                          '--stop-before-seconds', 5))):
        done = bench.wrapped(bench.tmp / 'never', *extra, guard=guard)
        assert done.returncode == 2 and not (bench.tmp / 'never').exists()
    done = bench.wrapped(run, '--resume', '--stop-after', 40, own=('--pilot-check', bench.tmp))
    assert done.returncode == 2 and 'fresh start only' in done.stderr


def test_preflight_passes_prints_the_run_description_and_names_each_problem(bench):
    before = {p: p.stat().st_mtime_ns for p in bench.tmp.rglob('*') if p.is_file()}
    done = bench.preflight('--staged', bench.tmp / 'work')
    assert done.returncode == 0, done.stdout + done.stderr
    answer = json.loads(done.stdout)
    assert answer['preflight'] == 'passed' and answer['problems'] == []
    assert answer['expected_run_config'] == bench.tr.to_tuning_regret(
        dict(bench.reference, smoke=False), bench.reference, sha256(bench.kit / 'run_online_tuning_regret.py'),
        sha256(bench.kit / 'tuning_regret.py'))
    assert {p: p.stat().st_mtime_ns for p in bench.tmp.rglob('*') if p.is_file()} == before

    def problems(*extra, **kwargs):
        done = bench.preflight(*extra, **kwargs)
        assert done.returncode == 1, done.stdout + done.stderr
        return ' | '.join(json.loads(done.stdout)['problems'])

    def changed(path, text, message):
        original = path.read_bytes()
        path.write_text(text)
        assert message in problems()
        path.write_bytes(original)

    changed(bench.kit / 'measure.py', FAKE_MEASURE + '\n', 'measure.py in the kit folder is not the pinned copy')
    changed(bench.kit / 'tune_probe.py', '# another\n', 'tune_probe.py in the kit folder is not the pinned copy')
    changed(bench.kit / 'online-rl-text.json', '[]\n', 'online-rl-text.json is not Online-RL\'s text table')
    changed(bench.text_state, 'x', 'text state')
    changed(bench.scripts / 'natural_transfer.py', '# edited\n', 'natural_transfer.py next to the launcher')
    changed(bench.kit / 'online-run-config.json', '{}\n', 'is not Online-RL\'s run-config.json')
    other = bench.launcher.with_name('other_launcher.py')
    other.write_text(bench.launcher.read_text() + '\n')
    assert 'is not the launcher Online-RL used' in problems(launcher=other)
    assert 'is not the pilot\'s unit file' in problems('--pilot-check', bench.tmp)
    done = bench.run(['wrapper', bench.kit, '--preflight', '--launcher', bench.launcher, '--inputs', bench.inputs])
    assert done.returncode == 2 and '--text-state is required' in done.stderr


def test_the_kit_holds_no_paths_addresses_amounts_or_attribution():
    patterns = [re.escape('/' + 'Users' + '/'), r'[\w.+-]+@[\w-]+\.[a-z]{2,}', r'\$\d', '(?i)dol' + 'lar', r'\bU' + r'SD\b',
                '(?i)co-author' + 'ed-by', '(?i)generated' + ' with', '(?i)cla' + 'ude', '(?i)an' + 'thropic',
                r'\bhf_[A-Za-z0-9]{20,}', r'\bgh[pousr]_[A-Za-z0-9]{20,}']
    files = [path for path in KIT.iterdir() if path.is_file()] + [Path(__file__).resolve()]
    for path in files:
        text = path.read_text()
        for pattern in patterns:
            assert not re.search(pattern, text), (path.name, pattern)
