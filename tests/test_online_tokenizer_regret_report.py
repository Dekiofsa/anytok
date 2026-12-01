"""The online tokenizer regret report: kinds, the policy port, regret per example and per byte, the decomposition,
stable hashes, the privacy refusal, the extract of the completed run, the jobs that finished it, the comparison of the
two passes over the updates trained twice, the receipts text, the guards behind the README's sentences and the committed
report. The analysis of the committed data/ is built once per session (the committed fixture)."""
import copy
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import extract_online_tokenizer_regret as extract
import report_online_tokenizer_regret as report

REPORT = ROOT / 'reports/online-tokenizer-regret-20k'
LN2 = math.log(2)
# Synthetic private strings, built from parts so that no path or address literal sits in the repository.
LOCAL, CLUSTER, ADDRESS = '/'.join(['', 'Users', 'someone']), '/'.join(['', 'gpfs', 'scrubbed']), '@'.join(['person', 'example.org'])


def row(step=1, domains=None, web=None, wiki=None, gap=.05, transferred=1000., canonical=900., scored=12800, split='no-regex',
        vocab=50000, advantage=0.):
    domains = domains or {'web': 1.}
    web = web if web is not None or 'web' not in domains else {'ar': 1.}
    shares = lambda names, given: [None if given is None or name not in given else given[name] for name in names]
    item = dict(step=step, domains=shares(report.DOMAINS, domains), web=shares(report.LANGUAGES, web),
                wiki=shares(report.LANGUAGES, wiki), gap_bpb=gap, transferred_nats=transferred, canonical_nats=canonical,
                scored_bytes=scored, pretokenizer=split, vocab_size=vocab, policy_advantage_bpb=advantage)
    return report.enrich(item)


def test_the_kind_rule():
    cases = [(dict(web={'ar': .95, 'en': .05}), 'web-ar'), (dict(web={'hi': 1.}), 'web-hi'),
             (dict(web={'en': .9, 'fr': .1}), 'web-en'), (dict(web={'ru': .6, 'ar': .4}), 'web-mixed'),
             (dict(domains={'math': 1.}), 'one-other'), (dict(domains={'wikipedia': 1.}, wiki={'en': 1.}), 'one-other'),
             (dict(domains={'web': .99, 'code': .01}, web={'ar': 1.}), 'multi'), (dict(domains={'code': .5, 'qa': .5}), 'multi')]
    for arguments, expected in cases:
        assert row(**arguments)['kind'] == expected


def test_subset_probabilities_match_a_hand_computed_case():
    sets = report.Subsets(2)
    assert sets.probabilities([0., 0.], [0., 0.]).tolist() == pytest.approx([.0625, .0625, .875], abs=1e-15)
    e = math.e   # source preference 1 for the first name: subsets {a}, {b}, {a, b}
    total = .0625 * e + .0625 + .875 * e
    assert sets.probabilities([1., 0.], [0., 0.]).tolist() == pytest.approx([.0625 * e / total, .0625 / total,
                                                                             .875 * e / total], abs=1e-15)
    total = .0625 * e + .0625 * e + .875   # size preference 1 for size 1
    assert sets.probabilities([0., 0.], [1., 0.]).tolist() == pytest.approx([.0625 * e / total, .0625 * e / total,
                                                                             .875 / total], abs=1e-15)
    assert sets.index([0]) == 0 and sets.index([1]) == 1 and sets.index([0, 1]) == 2


def test_the_starting_policy_gives_the_probabilities_in_the_brief():
    start = report.describe(report.zero_parameters())
    assert start['p_web_only_ar'] == pytest.approx((.25 / 81) * (.25 / 64), rel=1e-12)
    assert f'{start["p_web_only_ar"]:.3g}' == '1.21e-05'
    assert start['p_one_domain'] == pytest.approx(.25 / 9, rel=1e-12)
    assert start['p_web_only'] == pytest.approx(.25 / 81, rel=1e-12)
    assert start['p_regex'] == pytest.approx(1 / 3, rel=1e-12)
    assert start['mean_vocab'] == pytest.approx(80000, abs=1e-6)
    assert start['domain_concentrations'] == pytest.approx([1.] * 9, abs=1e-12)


def test_the_narrow_probability_is_the_product_of_four_choices():
    described = report.describe(report.zero_parameters())
    start = report.choice_factors(dict(update=0, **described))
    assert [start[name] for name in report.CHOICES] == pytest.approx([1 / 36, 1 / 9, 1 / 32, 1 / 8], rel=1e-12)
    assert math.prod(start[name] for name in report.CHOICES) == pytest.approx(described['p_web_only_ar'], rel=1e-12)


def test_the_four_choices_are_dated_from_the_timeline():
    def row(update, one, web, language, arabic):
        narrow = one * web * language * arabic
        return dict(update=update, p_one_domain=one, p_web_only=one * web, p_web_one_language=language,
                    p_web_only_ar=narrow, p_web_only_hi=narrow, p_web_only_ru=narrow)
    timeline = [row(0, .02, .1, .03, .125), row(500, .03, .09, .04, .125), row(1000, .05, .1, .05, .12),
                row(1500, .2, .13, .07, .13), row(2000, .5, .25, .5, .2), row(2500, .8, .6, .8, .3)]
    found = report.choice_analysis(timeline)
    assert found['doubled'] == dict(one_domain=1000, web_given_one_domain=2000, one_language=1500,
                                    arabic_given_one_language=2500)
    assert found['start'] == pytest.approx(dict(one_domain=.02, web_given_one_domain=.1, one_language=.03,
                                                arabic_given_one_language=.125))
    assert found['web_share_not_above_start_until'] == 1000   # 0.09 at 500, back at 0.1 at 1,000, above it from 1,500
    assert [r['update'] for r in found['rows']] == [0, 500, 1000, 1500, 2000, 2500]
    assert found['rows'][3]['hindi_given_one_language'] == pytest.approx(.13, rel=1e-12)
    # Arabic's share doubling before web's share contradicts the order the README gives.
    early = [row(0, .02, .1, .03, .125), row(500, .05, .09, .04, .3), row(1000, .05, .3, .07, .3)]
    with pytest.raises(ValueError, match='four choices'):
        report.choice_analysis(early)
    # So does a choice that never doubles, and web's share rising at the first save.
    with pytest.raises(ValueError, match='four choices'):
        report.choice_analysis(timeline[:4])
    with pytest.raises(ValueError, match='four choices'):
        report.choice_analysis([timeline[0], row(500, .03, .11, .04, .125)] + timeline[2:])


def test_the_advantage_difference_is_a_difference_of_means_with_its_standard_error():
    rows = lambda values: [dict(policy_advantage_bpb=value) for value in values]
    found = report.advantage_difference(rows([.01, .03, .05]), rows([.0, .02]))
    assert found['difference'] == pytest.approx(.02, abs=1e-15) and found['proposals'] == [3, 2]
    assert found['standard_error'] == pytest.approx(math.sqrt(.0004 / 3 + .0002 / 2), rel=1e-12)
    with pytest.raises(ValueError, match='fewer than two'):
        report.advantage_difference(rows([.01]), rows([.0, .02]))


def signal_updates():
    """A small log in which web pays more only alone, the language choices only in web-alone proposals, Arabic and
    Hindi pay the same, and all eight web languages pay less than fewer in mixed proposals."""
    def update(step, domains, web, advantage):
        return dict(step=step, policy_advantage_bpb=advantage, domains=[domains.get(name) for name in report.DOMAINS],
                    web=[web.get(name) for name in report.LANGUAGES])
    several, arabic, hindi, french = dict(en=.5, es=.5), dict(ar=1.), dict(hi=1.), dict(fr=1.)
    eight = dict.fromkeys(report.LANGUAGES, .125)
    alone, pair = dict(web=1.), dict(web=.5, code=.5)
    plan = [(alone, several, [.02, .03]), (alone, arabic, [.06, .07]), (alone, hindi, [.06, .07]),
            (alone, french, [.03, .04]), (dict(code=1.), {}, [.0, .01, .0, .01]),
            (pair, several, [.02, .03]), (pair, eight, [.010, .012]), (pair, arabic, [.017, .019]),
            (pair, french, [.017, .019]), (dict(code=.5, math=.5), {}, [.016, .018, .020]),
            (dict(web=.2, code=.2, math=.2, qa=.2, books=.2), eight, [.0, .002]),
            (dict(code=.2, math=.2, qa=.2, books=.2, legal=.2), {}, [.02, .022])]
    updates = []
    for domains, web, advantages in plan:
        updates += [update(len(updates) + 1 + i, domains, web, advantage) for i, advantage in enumerate(advantages)]
    return updates


def test_the_signal_table_compares_the_right_groups_of_draws():
    updates = signal_updates()
    found = report.signal_analysis(updates)
    by_size = found['domain']['rows']
    assert [row['draws'] for row in by_size] == ['one domain', 'two to four domains', 'five to eight domains']
    assert [row['proposals'] for row in by_size] == [[8, 4], [8, 3], [2, 2]]
    assert [row['difference'] for row in by_size] == pytest.approx([.0425, 0., -.02], abs=1e-12)
    alone, mixed = found['language']['rows']
    assert (alone['proposals_from'], mixed['proposals_from']) == ('web alone', 'web and other domains')
    assert alone['one_language']['proposals'] == [6, 2] and alone['one_language']['difference'] == pytest.approx(.03, abs=1e-12)
    assert alone['narrow_three']['proposals'] == [4, 2] and alone['narrow_three']['difference'] == pytest.approx(.03, abs=1e-12)
    assert mixed['one_language']['proposals'] == [4, 6]
    assert mixed['one_language']['difference'] == pytest.approx(.018 - .074 / 6, abs=1e-12)
    assert mixed['narrow_three']['proposals'] == [2, 2] and mixed['narrow_three']['difference'] == pytest.approx(0., abs=1e-12)
    against_two = found['language']['arabic_against_two']
    assert against_two['proposals'] == [2, 2] and against_two['difference'] == pytest.approx(0., abs=1e-12)
    assert found['full_set']['proposals'] == [4, 6]
    assert found['full_set']['difference'] == pytest.approx(.024 / 4 - .122 / 6, abs=1e-12)
    assert [span['proposals'] for span in found['single_domain_proposals']] == [12, 0]
    assert [span['proposals'] for span in found['web_alone_one_language_proposals']] == [6, 0, 0]


def test_the_signal_guard_refuses_a_log_that_does_not_fit_the_readme():
    updates = signal_updates()
    # No difference between any groups.
    with pytest.raises(ValueError, match='reward signal'):
        report.signal_analysis([dict(row, policy_advantage_bpb=.01) for row in updates])
    # A single web language also paying clearly more in proposals with other domains.
    web, code = report.DOMAINS.index('web'), report.DOMAINS.index('code')
    mixed_single = lambda row: (row['domains'][web] == .5 and row['domains'][code] == .5
                                and sum(share is not None for share in row['web']) == 1)
    with pytest.raises(ValueError, match='reward signal'):
        report.signal_analysis([dict(row, policy_advantage_bpb=row['policy_advantage_bpb'] + .1) if mixed_single(row) else row
                                for row in updates])
    # Arabic paying clearly more than Hindi in proposals from web alone.
    arabic = report.LANGUAGES.index('ar')
    alone_arabic = lambda row: (row['domains'][web] == 1. and row['web'][arabic] == 1.)
    with pytest.raises(ValueError, match='reward signal'):
        report.signal_analysis([dict(row, policy_advantage_bpb=row['policy_advantage_bpb'] + .1) if alone_arabic(row) else row
                                for row in updates])


def test_digamma_and_vocab_moments():
    gamma = 0.5772156649015329
    assert report.digamma(1.) == pytest.approx(-gamma, abs=1e-14)
    assert report.digamma(.5) == pytest.approx(-gamma - 2 * LN2, abs=1e-14)
    for x in (.05, .7, 3.2, 15.):   # psi(x + 1) = psi(x) + 1 / x
        assert report.digamma(x + 1) == pytest.approx(report.digamma(x) + 1 / x, abs=1e-12)
    assert report.vocab_moments([0., 0.])[0] == pytest.approx(0., abs=1e-15)
    a, b = .7, -1.3   # E[s] by direct summation over the 96,001 sizes
    p = np.exp(a * report.VOCAB_GRID + b * report.VOCAB_GRID ** 2)
    assert report.vocab_moments([a, b])[0] == pytest.approx(float((p * report.VOCAB_GRID).sum() / p.sum()), abs=1e-14)


def test_the_policy_port_reproduces_the_saved_parameters_and_the_sampled_proposals():
    """Replaying the first 2,000 updates from zero, with the committed data, gives the saved parameters at 500-2,000,
    and the proposals the policy drew match the counts its probabilities predict."""
    data = REPORT / 'data'
    updates = report.read_updates(data / 'updates.csv.gz')[:2000]
    rejected = [item for item in report.read_draws(data / 'rejected.json') if item['step'] <= 2000]
    snapshots = json.loads((data / 'policy.json').read_text())['snapshots']
    replayed = report.replay(updates, rejected, {key: value for key, value in snapshots.items() if int(key) <= 2000},
                             block=500)
    assert sorted(replayed['differences']) == [500, 1000, 1500, 2000]
    assert max(replayed['differences'].values()) < 1e-12
    check = report.proposal_check(replayed['checks'])
    assert check['cells'] >= 8 and check['largest_z'] < 4


def test_regret_per_example_and_per_byte():
    item = row(transferred=1000., canonical=900., scored=12800, gap=100 / (12800 * LN2))
    assert item['regret_per_example'] == pytest.approx(100 / 128)
    assert item['bytes_per_example'] == pytest.approx(100)
    assert item['gap_bpb'] == pytest.approx(item['regret_per_example'] / (item['bytes_per_example'] * LN2), rel=1e-12)
    assert item['own_bpb'] == pytest.approx(900 / (12800 * LN2)) and item['raw_bpb'] == pytest.approx(1000 / (12800 * LN2))


def test_the_decomposition_splits_the_change_into_mix_and_within_kind_parts():
    early = [row(step=1, domains={'math': 1.}, gap=.04), row(step=2, domains={'math': 1.}, gap=.04),
             row(step=3, domains={'math': 1.}, gap=.04), row(step=4, web={'ar': 1.}, gap=.08)]
    late = [row(step=5, domains={'math': 1.}, gap=.04), row(step=6, web={'ar': 1.}, gap=.07),
            row(step=7, web={'ar': 1.}, gap=.07), row(step=8, web={'ar': 1.}, gap=.07)]
    result = report.decomposition(early + late, (1, 4), (5, 8))
    assert result['mean_before'] == pytest.approx(.05) and result['mean_after'] == pytest.approx(.0625)
    assert result['mix'] == pytest.approx((.25 - .75) * .04 + (.75 - .25) * .08)   # share changes at the early means
    assert result['within'] == pytest.approx(.75 * (.07 - .08))                   # mean changes at the late shares
    assert result['mix'] + result['within'] == pytest.approx(result['change'])
    assert result['reverse_mix'] == pytest.approx(-.5 * .04 + .5 * .07)           # share changes at the late means
    assert result['reverse_within'] == pytest.approx(.25 * (.07 - .08))           # mean changes at the early shares
    assert result['symmetric_mix'] == pytest.approx(-.5 * .04 + .5 * .075)        # at the average means and shares
    assert result['symmetric_within'] == pytest.approx(.5 * (.07 - .08))
    for part in ('reverse', 'symmetric'):
        assert result[f'{part}_mix'] + result[f'{part}_within'] == pytest.approx(result['change'])


def test_the_advantage_check_rebuilds_the_ema_baseline():
    gaps = [.05, .07, .03, .06]
    rows, baseline = [], None
    for step, gap in enumerate(gaps, 1):
        rows.append(row(step=step, gap=gap, advantage=0. if baseline is None else gap - baseline))
        baseline = gap if baseline is None else .99 * baseline + .01 * gap
    assert report.baseline_check(rows) == 0.
    rows[2]['policy_advantage_bpb'] += 1e-6
    assert report.baseline_check(rows) == pytest.approx(1e-6, rel=1e-6)


def test_the_narrow_against_one_other_ratio_is_per_example_times_fewer_bytes():
    rows = [row(step=1, web={'ar': 1.}, gap=.08, transferred=1100., canonical=1000., scored=10000),
            row(step=2, domains={'math': 1.}, gap=.04, transferred=1080., canonical=1000., scored=20000)]
    ratio = report.span_ratio(rows, (1, 2))
    assert ratio['per_byte'] == pytest.approx(2.) and ratio['fewer_bytes'] == pytest.approx(2.)
    assert ratio['per_example'] == pytest.approx(100 / 80)


def test_manifest_hashes_every_report_file_but_itself_and_dot_files(tmp_path):
    (tmp_path / 'data').mkdir()
    (tmp_path / 'README.md').write_text('# Report\n')
    (tmp_path / 'data' / 'jobs.json').write_bytes(b'{}\n')
    (tmp_path / 'manifest.json').write_text('{}\n')
    (tmp_path / '.DS_Store').write_bytes(b'\0')
    first = report.manifest(tmp_path)
    assert list(first['files']) == ['README.md', 'data/jobs.json']
    assert first['files']['data/jobs.json'] == dict(bytes=3, sha256=hashlib.sha256(b'{}\n').hexdigest())
    (tmp_path / 'manifest.json').write_text(report.json_text(first))
    assert report.manifest(tmp_path) == first


RUN_JOBS = ('536061', '600001', '600002')
TRES = 'billing=8,cpu=4,gres/gpu:h200=1,gres/gpu=1,mem=120G,node=1'
START = 'Loading Uniform student and optimizer'


def snapshot(value):
    """A policy.pt read as policy-snapshots.json holds it: the 80 parameters of TokenizerPolicy, all set to value."""
    names = {'vocab_preferences': 2, 'split_logits': 3}
    for prefix, size in (('domains', 9), ('web', 8), ('wikipedia', 8)):
        names.update({f'{prefix}.{part}': size for part in ('source_preferences', 'size_preferences', 'relative_share_shapes')})
    return {name: dict(shape=[size], values=[value] * size) for name, size in names.items()}


def manifest_bytes(step, full, tag=''):
    files = sorted(extract.WEIGHT_FILES | (extract.RESTART_FILES if full else frozenset()))
    return json.dumps(dict(step=step, kind='full_restart_checkpoint' if full else 'weights_only_checkpoint',
                           files={name: dict(bytes=10 * step + len(name),
                                             sha256=hashlib.sha256(f'{step}/{name}/{full}/{tag}'.encode()).hexdigest())
                                  for name in files}), indent=2).encode()


def step_receipt(step, data, place, verified):
    manifest = json.loads(data)
    return dict(item=f'step-{step:06d}', step=step, kind=manifest['kind'], repo=extract.REPO, path_in_repo=place,
                commit=hashlib.sha1(f'{place}{verified}'.encode()).hexdigest(), verified_at_utc=verified,
                manifest_sha256=hashlib.sha256(data).hexdigest(),
                files={f'{place}/{name}': entry for name, entry in manifest['files'].items()})


def train_event(step, at, job, transferred, canonical, scored, vocab=40000, rejected=()):
    raw, own = transferred / (scored * LN2), canonical / (scored * LN2)
    settings = dict(mixture={'web': 1.}, language_mix={'web': {'ar': 1.}}, vocab_size=vocab, pretokenizer='no-regex',
                    seed=7 + step)
    return dict(at_utc=at, stage='train', step=step, total=8, workers=[dict(id=job, profile='stf', state='train')],
                result=dict(step=step, student_step=20000 + step, settings=settings, rejected_settings=list(rejected),
                            valid_examples=128, maximum_positions=128, transferred_nats=transferred,
                            training_loss_nats=transferred, canonical_nats=canonical, scored_bytes=scored, raw_bpb=raw,
                            canonical_bpb=own, gap_bpb=raw - own, policy_advantage_bpb=0., scored_tokens=scored // 3,
                            total_prefix_bytes=scored, rejected_examples=0, truncated_forms=0, lexical_loss=.25,
                            gradient_norm=transferred / 300, step_seconds=4.0004 if job == RUN_JOBS[0] else 3.7,
                            raw_batch_sha256=hashlib.sha256(f'batch {step}'.encode()).hexdigest(),
                            paired_batch_sha256=hashlib.sha256(f'paired {step} {vocab}'.encode()).hexdigest(),
                            tokenizer_sha256=hashlib.sha256(f'tokenizer {step} {vocab}'.encode()).hexdigest()))


def with_advantages(events):
    """Each train row's advantage: its gap minus the EMA (0.99) baseline of the earlier gaps, 0 at the first update."""
    baseline = None
    for row in events:
        if row['stage'] == 'train':
            gap = row['result']['gap_bpb']
            row['result']['policy_advantage_bpb'] = 0. if baseline is None else gap - baseline
            baseline = gap if baseline is None else .99 * baseline + .01 * gap
    return events


def heldout_check(prefix, events):
    best = max((row['result'] for row in events if row['stage'] == 'train' and row['step'] <= prefix),
               key=lambda result: result['gap_bpb'])
    winner = {key: best[key] for key in ('step', 'gap_bpb', 'raw_bpb', 'canonical_bpb', 'scored_bytes', 'tokenizer_sha256')}
    return dict(prefix=prefix, student_step=20000 + prefix, winner=dict(winner, settings=best['settings']),
                heldout=dict(losses_nats=[1.] * 156, domain_bpb={'web-ar': .9}, tokens_per_prefix_byte=.3,
                             tokenizer_sha256=best['tokenizer_sha256']),
                heldout_canonical_bpb=.9, heldout_raw_bpb=1., heldout_gap_bpb=.1 + prefix / 1000,
                heldout_domain_gaps={'web-ar': .1})


def run_listing(owner, records, steps, extra_sections=()):
    """An ls -la --time-style=full-iso listing of a run folder: its records, step folders (with their times), the
    unfinished save, and further sections."""
    base = f'{CLUSTER}/{owner}/runs/regret-run'
    entry = lambda kind, size, when, name: f'{kind} 1 {owner} all {size} {when}.1 -0800 {name}\n'
    text = f'total 1\n{entry("drwxr-xr-x", 4096, "2026-11-30 22:00:00", ".")}'
    text += ''.join(entry('-rw-r--r--', len(data), '2026-11-30 22:00:00', name) for name, data in sorted(records.items()))
    text += entry('drwx------', 4096, '2026-11-28 22:01:32', '.writing-abc')
    text += ''.join(entry('drwx------', 4096, when, f'step-{step:06d}') for step, when in sorted(steps.items()))
    text += ''.join(entry('drwxr-xr-x', 4096, '2026-11-30 19:38:52', name) for name, _ in extra_sections[:1])
    text += f'{base}/.writing-abc:\ntotal 1\n' + entry('-rw-r--r--', 4593, '2026-11-28 22:01:26', 'policy.pt')
    for name, body in extra_sections:
        text += f'{base}/{name}:\ntotal 1\n' + body
    return text


def completed_records(folder, owner='someone', reason='wiki-hi needs 131,286,328 bytes; this corpus provides 125,000,000'):
    """A completed eight-update run with the layout of the real copies: three jobs (the first killed at its time limit
    after update 7, the second resumed from the full restart at 4 and stopped after 6, the third completed 8), the
    first pass's records as copied before the resume, and what the cluster kept of them in superseded/."""
    paths = dict(run=folder / 'complete/run', receipts=folder / 'complete/receipts', manifests=folder / 'complete/manifests',
                 setup=folder / 'complete/setup', archived=folder / 'complete/first-pass',
                 tail_receipts=folder / 'complete/tail-receipts', first_pass=folder / 'first',
                 sacct=folder / 'complete/sacct.txt')
    rejected = [dict(settings=dict(mixture={'wikipedia': 1.}, language_mix={'wikipedia': {'hi': 1.}}, vocab_size=33000,
                                   pretokenizer='line256', seed=7), reason=reason)]
    worker = lambda job: str([dict(id=job, profile='stf', state=START)])
    first_job = [train_event(1, '2026-11-28T06:03:00+00:00', RUN_JOBS[0], 1100., 1000., 12000),
                 train_event(2, '2026-11-28T06:04:00+00:00', RUN_JOBS[0], 1050., 1000., 11000, rejected=rejected),
                 train_event(3, '2026-11-28T06:05:00+00:00', RUN_JOBS[0], 1200., 1000., 13000),
                 train_event(4, '2026-11-28T06:06:00+00:00', RUN_JOBS[0], 1150., 1000., 12500)]
    head = [dict(at_utc='2026-11-28T06:01:20+00:00', stage=START, step=0, total=8, workers=worker(RUN_JOBS[0]))] + first_job
    # The first pass: update 5 as in the completed run, 6 differs in the training pass only, 7 in everything.
    first = with_advantages(json.loads(json.dumps(head)) + [
        train_event(5, '2026-11-28T06:07:00+00:00', RUN_JOBS[0], 1120., 1000., 12100),
        train_event(6, '2026-11-28T06:08:00+00:00', RUN_JOBS[0], 1131., 1000., 12200),
        train_event(7, '2026-11-28T06:09:00+00:00', RUN_JOBS[0], 1115., 1001., 12300, vocab=41000)])
    final = with_advantages(json.loads(json.dumps(head)) + [
        dict(at_utc='2026-12-01T03:38:52+00:00', stage=START, step=4, total=8, workers=worker(RUN_JOBS[1])),
        train_event(5, '2026-12-01T03:41:00+00:00', RUN_JOBS[1], 1120., 1000., 12100),
        train_event(6, '2026-12-01T03:42:00+00:00', RUN_JOBS[1], 1130., 1000., 12200),
        dict(at_utc='2026-12-01T04:12:33+00:00', stage='stopped', step=6, total=8, best_step=3, workers=[]),
        dict(at_utc='2026-12-01T04:15:38+00:00', stage=START, step=6, total=8, workers=worker(RUN_JOBS[2])),
        train_event(7, '2026-12-01T04:17:00+00:00', RUN_JOBS[2], 1110., 1000., 12300),
        train_event(8, '2026-12-01T04:18:00+00:00', RUN_JOBS[2], 1140., 1000., 12400),
        dict(at_utc='2026-12-01T04:49:22+00:00', stage='complete', step=8, total=8, best_step=3, workers=[])])
    config = json.dumps(dict(entropy=0, policy='direct REINFORCE', weights_every=2, full_restart_every=4,
                             reward='paired gap: training pass minus own', milestones=[2, 6, 8], seed=42))
    manifests = {2: manifest_bytes(2, False), 4: manifest_bytes(4, True), 6: manifest_bytes(6, True, 'second pass'),
                 8: manifest_bytes(8, True)}
    first_manifests = {2: manifests[2], 4: manifests[4], 6: manifest_bytes(6, False, 'first pass')}
    unfinished = {'.writing-abc': snapshot(.7)}
    for name, (events, steps, status, milestones, snapshots) in dict(
            first=(first, first_manifests, first[-1], [heldout_check(2, first), heldout_check(6, first)],
                   dict(snapshots={'2': snapshot(.2), '4': snapshot(.4), '6': snapshot(.66)}, unfinished_save=unfinished,
                        errors={})),
            final=(final, manifests, final[-1], [heldout_check(2, final), heldout_check(8, final)],
                   dict(snapshots={str(step): snapshot(step / 10) for step in manifests}, unfinished_save=unfinished,
                        superseded={'superseded/after-000004-xyz/step-000006': snapshot(.66)}, errors={}))).items():
        run = paths['run'] if name == 'final' else paths['first_pass'] / 'run'
        records = {'events.jsonl': ''.join(json.dumps(row) + '\n' for row in events).encode(),
                   'milestones.json': json.dumps(milestones).encode(), 'status.json': json.dumps(status).encode(),
                   'run-config.json': config.encode()}
        run.mkdir(parents=True)
        for file, data in records.items():
            (run / file).write_bytes(data)
        (run / 'policy-snapshots.json').write_text(json.dumps(snapshots))
        manifest_folder = paths['manifests'] if name == 'final' else paths['first_pass'] / 'manifests'
        for step, data in steps.items():
            (manifest_folder / f'step-{step:06d}').mkdir(parents=True)
            (manifest_folder / f'step-{step:06d}/manifest.json').write_bytes(data)
        times = {2: '2026-11-27 22:40:09', 4: '2026-11-28 00:33:37', 6: '2026-11-28 01:00:00'}
        if name == 'final':
            times.update({6: '2026-11-30 20:12:33', 8: '2026-11-30 20:49:22'})
            archive = (f'drwx------ 4 {owner} all 4096 2026-11-30 19:38:52.9 -0800 after-000004-xyz\n',
                       f'-rw-r--r-- 1 {owner} all {len(paths["first_pass"].joinpath("run/events.jsonl").read_bytes())} '
                       f'2026-11-30 19:38:52.8 -0800 events.jsonl\n'
                       f'drwx------ 3 {owner} all 4096 2026-11-30 19:38:52.9 -0800 step-000006\n')
            (run / 'listing.txt').write_text(run_listing(owner, records, times, [('superseded', archive[0]),
                                                                                 ('superseded/after-000004-xyz', archive[1])]))
        else:
            (run / 'listing.txt').write_text(run_listing(owner, records, times))
            first_log = records['events.jsonl']
    archived = paths['archived']
    (archived / 'manifests/step-000006').mkdir(parents=True)
    (archived / 'manifests/step-000006/manifest.json').write_bytes(first_manifests[6])
    (archived / 'archive-name.txt').write_text('after-000004-xyz\n')
    (archived / 'events.sha256').write_text(hashlib.sha256(first_log).hexdigest() + '\n')
    (archived / 'events.bytes').write_text(f'{len(first_log)}\n')
    final_records = {name: (paths['run'] / name).read_bytes() for name in extract.RECORD_FILES}
    receipts = {paths['receipts']: [step_receipt(2, manifests[2], f'{extract.FOLDER}/step-000002', '2026-11-28T08:40:41+00:00'),
                                    dict(item='records-ended-000008', repo=extract.REPO, path_in_repo=extract.FOLDER,
                                         commit='e' * 40, verified_at_utc='2026-12-01T06:13:11+00:00', stage='complete', step=8,
                                         files={f'{extract.FOLDER}/{name}': dict(bytes=len(data),
                                                                                 sha256=hashlib.sha256(data).hexdigest())
                                                for name, data in final_records.items()}),
                                    dict(item='root-readme-0123456789ab', repo=extract.REPO, path_in_repo='README.md',
                                         commit='f' * 40, verified_at_utc='2026-12-01T06:14:39+00:00',
                                         files={'README.md': dict(bytes=10, sha256='0' * 64)})],
                paths['tail_receipts']: [step_receipt(6, first_manifests[6], f'{extract.FOLDER}/first-pass-tail/step-000006',
                                                      '2026-12-01T06:02:57+00:00')],
                paths['first_pass'] / 'receipts': [
                    step_receipt(2, manifests[2], f'{extract.FOLDER}/step-000002', '2026-11-28T08:40:41+00:00'),
                    step_receipt(6, first_manifests[6], f'{extract.FOLDER}/step-000006', '2026-11-29T06:38:54+00:00')]}
    for folder_, items in receipts.items():
        folder_.mkdir(parents=True)
        for item in items:
            (folder_ / f'{item["item"]}-{item["commit"][:6]}.json').write_text(json.dumps(item))
    setup = paths['setup']
    setup.mkdir(parents=True)
    patch = ('diff --git a/scripts/run.py b/scripts/run.py\n+The reason is a 410-update rehearsal of 384350b on Tillicum.\n'
             '+It had a correlation of 0.90: 81% of its variance was the difficulty of the text batch.\n')
    (setup / 'online-regret.patch').write_text(patch)
    (setup / 'online-regret.sha256').write_text('ab' * 32 + '  scripts/run.py\n')
    # the resume helper as run: it passes --stop-after only before update 8, the end of the eight-update run
    helper = setup / extract.HELPER
    helper.parent.mkdir(parents=True)
    helper.write_text('[ "$STOP" = "8" ] || SBATCH_ARGS+=(--stop-after "$STOP")\n')
    output = f'{CLUSTER}/{owner}/runs/regret-run'
    submissions = [dict(submitted_utc='2026-11-28T05:47:25Z', job=RUN_JOBS[0], qos='normal', time_limit='24:00:00',
                        resume=False, clone=f'clone of {owner}', output=output),
                   dict(submitted_utc='2026-12-01T03:38:02Z', job=RUN_JOBS[1], segment=2, qos='debug', time_limit='01:00:00',
                        clone=f'clone of {owner}', output=output, resume=True, state='timeout', resumed_from_update=4,
                        last_logged_update=7, stop_after=6, previous_job=RUN_JOBS[0]),
                   dict(submitted_utc='2026-12-01T04:14:41Z', job=RUN_JOBS[2], segment=3, qos='debug', time_limit='01:00:00',
                        clone=f'clone of {owner}', output=output, resume=True, state='clean', resumed_from_update=6,
                        last_logged_update=6, stop_after=8, previous_job=RUN_JOBS[1])]
    resumes = [dict(at_utc='2026-11-28T22:50:44Z', mode='check', limit='04:00:00', previous_job=RUN_JOBS[0], refused=5,
                    stopped_step=3, estimate_hours=9.3, job=''),
               dict(at_utc='2026-12-01T03:38:02Z', mode='submit', state='timeout', limit='01:00:00', qos='debug', stop_after=6,
                    previous_job=RUN_JOBS[0], refused=0, stopped_step=7, resume_from_update=4, estimate_hours=.6,
                    job=RUN_JOBS[1]),
               dict(at_utc='2026-12-01T04:13:52Z', mode='release', released_job=RUN_JOBS[1], refused=0,
                    moved_to=f'{CLUSTER}/{owner}/locks-used/job-{RUN_JOBS[1]}')]
    (setup / 'submissions-regret-run.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in submissions))
    (setup / 'resume-regret-run.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in resumes))
    paths['sacct'].write_text(
        'JobID|JobName|Account|QOS|Partition|State|ExitCode|Submit|Start|End|Elapsed|Timelimit|NodeList|AllocTRES\n'
        f'536061|run|stf|normal|gpu-h200|TIMEOUT|0:0|2026-11-27T21:47:25|2026-11-27T22:00:48|2026-11-28T22:01:17|'
        f'1-00:00:29|1-00:00:00|g001|{TRES}\n'
        f'536061.batch|batch|stf|||CANCELLED|0:9|2026-11-27T22:00:48|2026-11-27T22:00:48|2026-11-28T22:01:48|1-00:01:00||g001|{TRES}\n'
        f'600001|run|stf|debug|gpu-h200|COMPLETED|0:0|2026-11-30T19:38:02|2026-11-30T19:38:03|2026-11-30T20:12:34|'
        f'00:34:31|01:00:00|g015|{TRES}\n'
        f'600001.batch|batch|stf|||COMPLETED|0:0|2026-11-30T19:38:03|2026-11-30T19:38:03|2026-11-30T20:12:34|00:34:31||g015|{TRES}\n'
        f'600002|run|stf|debug|gpu-h200|COMPLETED|0:0|2026-11-30T20:14:41|2026-11-30T20:14:51|2026-11-30T20:49:23|'
        f'00:34:32|01:00:00|g015|{TRES}\n'
        f'600002.batch|batch|stf|||COMPLETED|0:0|2026-11-30T20:14:51|2026-11-30T20:14:51|2026-11-30T20:49:23|00:34:32||g015|{TRES}\n')
    return paths, hashlib.sha256(patch.encode()).hexdigest()


def extract_outputs(folder, monkeypatch, change=None, **kwargs):
    """The extract of the eight-update run, after change(paths) has altered its copies."""
    paths, digest = completed_records(folder, **kwargs)
    for name, value in dict(PATCH_SHA256=digest, TOTAL=8, EVERY=2, FULL_EVERY=4, RUN_JOBS=RUN_JOBS, JOBS={}).items():
        monkeypatch.setattr(extract, name, value)
    if change:
        change(paths)
    return extract.build(paths['run'], paths['receipts'], paths['manifests'], paths['setup'], [paths['sacct']],
                         first_pass=paths['first_pass'], archived=paths['archived'], tail_receipts=paths['tail_receipts'])


def test_the_extract_is_deterministic_and_masks_the_account_name(tmp_path, monkeypatch):
    first, summary = extract_outputs(tmp_path / 'a', monkeypatch)
    second, _ = extract_outputs(tmp_path / 'b', monkeypatch)
    assert first == second and summary['updates'] == 8 and summary['rejected_draws'] == 1
    assert summary['first_pass_tail'] == 3 and summary['segments'] == 3
    for name in ('updates.csv.gz', 'first_pass_updates.csv.gz'):
        assert first[name][4:8] == b'\0\0\0\0'                              # gzip mtime field
        header, *rows = gzip.decompress(first[name]).decode().splitlines()
        assert header.split(',') == extract.columns()
        assert [int(row.split(',')[0]) for row in rows] == (list(range(1, 9)) if name == 'updates.csv.gz' else [5, 6, 7])
    source = first['source.json'].decode()
    texts = ''.join(data.decode() for name, data in first.items() if not name.endswith('.gz'))
    assert 'clone of <user>' in source and 'someone' not in texts and 'locks-used' not in texts
    assert json.loads(first['jobs.json'])['utc_offset_hours'] == -8
    # every input is named by its own path below the folder that holds them all, so no two share a name
    names = [item['name'] for item in json.loads(source)['inputs']]
    assert len(names) == len(set(names)) and {'complete/sacct.txt', 'complete/run/events.jsonl', 'first/run/events.jsonl',
                                              'complete/first-pass/events.sha256'} <= set(names)
    # the first job's ending comes from the first pass's records: the limit and the time the stop signal was due
    # follow from sacct, and the unfinished save is compared with the restart before the kill, not a later one
    ending = json.loads(source)['ending']
    assert (ending['limit'], ending['signal_due'], ending['seconds_past_limit']) == ('2026-11-28T22:00:48',
                                                                                    '2026-11-28T21:55:48', 29)
    assert (ending['last_update'], ending['status_stage'], ending['updates_logged_after_job_end']) == (7, 'train', 0)
    assert ending['unfinished_save']['compared_with'] == 4 and ending['unfinished_save']['still_in_run_folder']
    assert (ending['resume']['check_runs'], ending['resume']['rows_after_job_end']) == (1, 2)
    assert '"account"' not in first['jobs.json'].decode()


def test_the_extract_splits_the_completed_run_into_its_jobs_and_compares_the_two_passes(tmp_path, monkeypatch):
    outputs, _ = extract_outputs(tmp_path, monkeypatch)
    source, first_pass = json.loads(outputs['source.json']), json.loads(outputs['first_pass.json'])
    segments = source['segments']
    assert [(s['job'], s['first_update'], s['last_update'], s['how_it_ended'], s['restart_saved']) for s in segments] == [
        ('536061', 1, 7, 'killed at its time limit', None), ('600001', 5, 6, 'stopped', 6), ('600002', 7, 8, 'complete', 8)]
    assert [s['resumed_from_update'] for s in segments] == [None, 4, 6]
    assert [s['updates_in_completed_log'] for s in segments] == [4, 2, 2]
    assert source['completion']['start_rows'] == [0, 4, 6] and source['completion']['stopped_rows'] == [6]
    assert source['completion']['updates_trained_twice'] == dict(first=5, last=7, count=3)
    assert [record['mode'] for record in source['resume_records']] == ['check', 'submit', 'release']
    # A full restart at the update a job stopped after is expected; the kind comes from the manifest.
    with io.StringIO(outputs['checkpoints.csv'].decode()) as stream:
        rows = list(csv.DictReader(stream))
    assert [(row['step'], row['kind'][:4], row['job'], row['published']) for row in rows] == [
        ('2', 'weig', '536061', 'yes'), ('4', 'full', '536061', 'no'), ('6', 'full', '600001', 'no'),
        ('8', 'full', '600002', 'no')]
    comparison = first_pass['comparison']
    assert (comparison['identical_through'], comparison['first_difference']) == (5, 6)
    assert comparison['first_difference_by_group']['training_pass'] == 6
    assert comparison['first_difference_by_group']['own_tokenizer_pass'] == 7
    assert comparison['first_difference_by_group']['settings'] == 7 and comparison['first_difference_by_group']['text_batch'] is None
    assert comparison['equal_on']['text_batch'] == comparison['common_updates']['count'] == 3
    assert comparison['at_first_difference']['canonical_nats']['equal'] and not comparison['at_first_difference']['gap_bpb']['equal']
    assert first_pass['prefix']['identical_leading_rows'] == 5 and first_pass['log']['archive'] == 'superseded/after-000004-xyz'
    assert [entry['prefix'] for entry in first_pass['milestones']] == [6]
    assert [entry['prefix'] for entry in json.loads(outputs['milestones.json'])] == [2, 8]
    assert sorted(first_pass['policy']['snapshots']) == ['6'] and first_pass['policy']['unfinished_save']
    assert sorted(json.loads(outputs['policy.json'])['snapshots'], key=int) == ['2', '4', '6', '8']
    receipts = json.loads(outputs['receipts.json'])
    assert [r['path_in_repo'] for r in receipts['first_pass_checkpoints']] == [
        f'{extract.FOLDER}/step-000006', f'{extract.FOLDER}/first-pass-tail/step-000006']
    assert [(item['kind'], item['pass']) for item in receipts['other_items']] == [('records', 'completed run'),
                                                                                  ('root README', None)]
    assert [len(c['receipts']) for c in first_pass['checkpoints']] == [2]


def test_the_extract_refuses_completed_records_that_disagree(tmp_path, monkeypatch):
    def rewrite(path, old, new):
        path.write_text(path.read_text().replace(old, new))

    def json_edit(path, edit):
        value = json.loads(path.read_text())
        edit(value)
        path.write_text(json.dumps(value))

    def second_receipt(paths):
        receipt = json.loads(next(paths['receipts'].glob('step-000002-*.json')).read_text())
        (paths['receipts'] / 'stray.json').write_text(json.dumps(dict(receipt, manifest_sha256='1' * 64, commit='2' * 40)))

    def changed_prefix(paths):
        # One digit of an early row's time in the completed log, keeping its length (and the listing's size) the same.
        rewrite(paths['run'] / 'events.jsonl', '2026-11-28T06:04:00', '2026-11-28T06:04:01')

    cases = {
        'status.json': lambda paths: json_edit(paths['run'] / 'status.json', lambda value: value.update(best_step=2)),
        'byte for byte': changed_prefix,
        'unexpected manifest': lambda paths: (paths['manifests'] / 'step-000006/manifest.json').write_bytes(
            manifest_bytes(6, False, 'second pass')),
        'matches no step folder': second_receipt,
        'superseded': lambda paths: rewrite(paths['archived'] / 'events.bytes', '\n', '0\n'),
        'policies differ': lambda paths: json_edit(paths['run'] / 'policy-snapshots.json', lambda value: value[
            'superseded'].update({'superseded/after-000004-xyz/step-000006': snapshot(.5)})),
        'submit record': lambda paths: rewrite(paths['setup'] / 'submissions-regret-run.jsonl', '"stop_after": 8',
                                               '"stop_after": 9'),
    }
    for index, (message, change) in enumerate(cases.items()):
        with pytest.raises(ValueError, match=message):
            extract_outputs(tmp_path / str(index), monkeypatch, change=change)


def test_the_extract_reads_each_finishing_jobs_stop_from_its_submit_line_or_the_helpers_rule(tmp_path, monkeypatch):
    """The submit record logs the helper's argument (8 for the last job, the end of the eight-update run); the job itself
    was given --stop-after only when that is not the end. A saved SubmitLine is read and must agree with that rule."""
    def segments(outputs):
        return [(s['job'], s['stop_after'], s['stop_flag'], s['stop_flag_from'])
                for s in json.loads(outputs['source.json'])['segments']]
    outputs, _ = extract_outputs(tmp_path / 'rule', monkeypatch)
    rule = 'the resume helper\'s rule'
    assert segments(outputs) == [('536061', None, None, 'the submit record'), ('600001', 6, 6, rule), ('600002', 8, None, rule)]
    texts = tmp_path / 'scontrol'
    texts.mkdir()
    line = f'SubmitLine=sbatch --qos=debug --output={CLUSTER}/someone/x.log run.sbatch --checkpoint {CLUSTER}/someone/c --resume'
    (texts / 'last.txt').write_text(f'JobId={RUN_JOBS[2]} JobName=run\n   {line}\n')
    (texts / 'second.txt').write_text(f'JobId={RUN_JOBS[1]} JobName=run\n   {line} --stop-after 6\n')
    paths, digest = completed_records(tmp_path / 'line')
    for name, value in dict(PATCH_SHA256=digest, TOTAL=8, EVERY=2, FULL_EVERY=4, RUN_JOBS=RUN_JOBS, JOBS={}).items():
        monkeypatch.setattr(extract, name, value)
    build = lambda files: extract.build(paths['run'], paths['receipts'], paths['manifests'], paths['setup'], [paths['sacct']],
                                        first_pass=paths['first_pass'], archived=paths['archived'],
                                        tail_receipts=paths['tail_receipts'], scontrol=files)
    outputs, _ = build([texts / 'second.txt', texts / 'last.txt'])
    assert segments(outputs)[1:] == [('600001', 6, 6, 'SubmitLine'), ('600002', 8, None, 'SubmitLine')]
    assert 'someone' not in outputs['source.json'].decode()
    # a last job given --stop-after, or a stopped job given none, disagrees with the rule
    (texts / 'last.txt').write_text(f'JobId={RUN_JOBS[2]} JobName=run\n   {line} --stop-after 8\n')
    (texts / 'second.txt').write_text(f'JobId={RUN_JOBS[1]} JobName=run\n   {line}\n')
    for files in ([texts / 'last.txt'], [texts / 'second.txt']):
        with pytest.raises(ValueError, match='SubmitLine and the stop rule .* as the resume helper as run has it'):
            build(files)
    # the first job did not resume, so a text of it is refused
    (texts / 'first.txt').write_text(f'JobId={RUN_JOBS[0]} JobName=run\n   {line}\n')
    with pytest.raises(ValueError, match='did not resume the run'):
        build([texts / 'first.txt'])
    # the helper as run must still pass the flag only before the last planned update
    helper = paths['setup'] / extract.HELPER
    helper.write_text('SBATCH_ARGS+=(--stop-after "$STOP")\n')
    with pytest.raises(ValueError, match='no longer passes --stop-after only before'):
        build([])
    helper.write_text('[ "$STOP" = "8" ] || SBATCH_ARGS+=(--stop-after "$STOP")\n')
    assert segments(build([])[0])[2] == ('600002', 8, None, rule)
    # without the helper as run, a job with no SubmitLine has nothing to read its stop from; with every SubmitLine
    # given, the helper is not needed
    helper.unlink()
    (texts / 'second.txt').write_text(f'JobId={RUN_JOBS[1]} JobName=run\n   {line} --stop-after 6\n')
    (texts / 'last.txt').write_text(f'JobId={RUN_JOBS[2]} JobName=run\n   {line}\n')
    for files in ([], [texts / 'second.txt']):
        with pytest.raises(ValueError, match='no resume helper as run'):
            build(files)
    assert segments(build([texts / 'second.txt', texts / 'last.txt'])[0])[1:] == [
        ('600001', 6, 6, 'SubmitLine'), ('600002', 8, None, 'SubmitLine')]


def test_submit_lines_take_one_resume_line_per_finishing_job():
    line = 'SubmitLine=sbatch --qos=debug run.sbatch --resume --stop-after 6'
    assert extract.submit_lines([f'JobId=600001 JobName=run\n   {line}\n']) == {
        '600001': 'sbatch --qos=debug run.sbatch --resume --stop-after 6'}
    with pytest.raises(ValueError, match='without JobId or SubmitLine'):
        extract.submit_lines(['JobId=600001 JobName=run\n   WorkDir=x\n'])
    with pytest.raises(ValueError, match='has no --resume'):                   # a job that did not resume
        extract.submit_lines(['JobId=600001 JobName=run\n   SubmitLine=sbatch run.sbatch --stop-after 6\n'])
    with pytest.raises(ValueError, match='Two scontrol texts name job 600001'):
        extract.submit_lines([f'JobId=600001\n{line}\n', f'JobId=600001\n{line} \n'])
    with pytest.raises(ValueError, match='names more than one job'):            # two jobs in one text
        extract.submit_lines([f'JobId=600001\n{line}\nJobId=600002\n{line} --stop-after 8\n'])
    with pytest.raises(ValueError, match='has no --resume'):
        extract.stop_flag('600001', dict(stop_after=6), {'600001': 'sbatch run.sbatch --resumed --stop-after 6'}, None)
    # a SubmitLine that disagrees names the stop rule, and says the helper has it only when the helper was read
    told = {'600001': f'sbatch run.sbatch --resume --stop-after {extract.TOTAL}'}
    helper = f'[ "$STOP" = "{extract.TOTAL}" ] || SBATCH_ARGS+=(--stop-after "$STOP")\n'
    rule = ("its SubmitLine and the stop rule (no --stop-after at the last planned update, else the submit record's "
            'stop{}) disagree on --stop-after')
    with pytest.raises(ValueError, match=re.escape(rule.format(''))):
        extract.stop_flag('600001', dict(stop_after=extract.TOTAL), told, None)
    with pytest.raises(ValueError, match=re.escape(rule.format(', as the resume helper as run has it'))):
        extract.stop_flag('600001', dict(stop_after=extract.TOTAL), told, helper)


def test_the_extract_refuses_to_write_a_private_string(tmp_path, monkeypatch):
    for index, reason in enumerate((f'needs {LOCAL}/corpus', f'mail {ADDRESS}', f'see {CLUSTER}/x/y')):
        with pytest.raises(ValueError, match='Private strings'):
            extract_outputs(tmp_path / str(index), monkeypatch, reason=reason)
        assert not (tmp_path / str(index) / 'out').exists()
    assert extract.mask(f'{CLUSTER}/someone/run', ['someone']) == f'{CLUSTER}/<user>/run'
    assert extract.private_hits(f'{CLUSTER}/<user>/run', ['someone']) == []
    names = extract.account_names(['drwxr-xr-x 3 someone all 4096 x', '/'.join(['', 'gpfs', 'projects', 'stf', 'other', 'x'])],
                                  ['extra'])
    assert {'extra', 'other', 'someone'} <= set(names) and not {'stf', 'all'} & set(names)


def test_the_extractor_refuses_missing_or_inconsistent_updates():
    good = [dict(stage='train', step=step, result=dict(step=step, student_step=20000 + step, valid_examples=128,
                                                         maximum_positions=128, training_loss_nats=2., transferred_nats=2.,
                                                         canonical_nats=1., scored_bytes=10, raw_bpb=2 / (10 * LN2),
                                                         canonical_bpb=1 / (10 * LN2), gap_bpb=1 / (10 * LN2)))
            for step in (1, 2, 3)]
    assert [item['step'] for item in extract.train_rows(good)] == [1, 2, 3]
    for bad in (good[:1] + good[2:], good + good[2:], [good[1], good[0], good[2]]):
        with pytest.raises(ValueError):
            extract.train_rows(bad)
    changed = [dict(good[0], result=dict(good[0]['result'], gap_bpb=.5))] + good[1:]
    with pytest.raises(ValueError):
        extract.train_rows(changed)


def test_a_receipt_must_match_its_manifest():
    manifest = dict(step=500, kind='weights_only_checkpoint',
                    files={name: dict(bytes=1, sha256='a' * 64) for name in ('hypernet/config.json',
                                                                              'hypernet/model.safetensors', 'lm.pt', 'policy.pt')})
    data = json.dumps(manifest).encode()
    receipt = dict(step=500, kind='weights_only_checkpoint', item='step-000500', repo=extract.REPO, commit='c' * 40,
                   path_in_repo=f'{extract.FOLDER}/step-000500', manifest_sha256=hashlib.sha256(data).hexdigest(),
                   verified_at_utc='2026-11-28T08:40:41+00:00',
                   files={f'{extract.FOLDER}/step-000500/{name}': entry for name, entry in manifest['files'].items()})
    rows = extract.checkpoint_rows({500: data}, {500: receipt}, 600)
    assert rows[0]['published'] == 'yes' and rows[0]['bytes'] == 4
    assert extract.checkpoint_rows({500: data}, {}, 600)[0]['published'] == 'no'
    wrong = dict(receipt, files={**receipt['files'], f'{extract.FOLDER}/step-000500/lm.pt': dict(bytes=2, sha256='a' * 64)})
    with pytest.raises(ValueError):
        extract.checkpoint_rows({500: data}, {500: wrong}, 600)
    elsewhere = dict(receipt, path_in_repo=f'{extract.FOLDER}/first-pass-tail/step-000500',
                     files={f'{extract.FOLDER}/first-pass-tail/step-000500/{name}': entry
                            for name, entry in manifest['files'].items()})
    with pytest.raises(ValueError):
        extract.checkpoint_rows({500: data}, {500: elsewhere}, 600)
    # A job told to stop after update 500 writes a full restart there; without the stop, the schedule says weights only.
    full = json.dumps(dict(manifest, kind='full_restart_checkpoint', files={
        **manifest['files'], 'optimizer.pt': dict(bytes=1, sha256='b' * 64), 'state.pt': dict(bytes=1, sha256='c' * 64)})).encode()
    assert extract.checkpoint_rows({500: full}, {}, 600, stops={500})[0]['kind'] == 'full_restart_checkpoint'
    for manifests, stops in (({500: full}, ()), ({500: data}, {500})):
        with pytest.raises(ValueError, match='unexpected manifest'):
            extract.checkpoint_rows(manifests, {}, 600, stops=stops)


def report_inputs(folder, monkeypatch, change=None):
    """The eight-update run's data/, as the report script loads it (with an empty pilot.json, which it does not use)."""
    outputs, _ = extract_outputs(folder, monkeypatch, change=change)
    data = folder / 'data'
    data.mkdir()
    for name, content in outputs.items():
        (data / name).write_bytes(content)
    (data / 'pilot.json').write_text('{}\n')
    monkeypatch.setattr(report, 'PLANNED', 8)
    return report.load(data)


def test_the_report_reads_the_first_pass_from_its_first_update():
    data = REPORT / 'data'
    first = json.loads((data / 'first_pass.json').read_text())['tail']
    tail = report.read_updates(data / 'first_pass_updates.csv.gz', first['first_update'])
    assert (tail[0]['step'], tail[-1]['step'], len(tail)) == (first['first_update'], first['last_update'], first['updates'])
    with pytest.raises(ValueError, match='once each'):
        report.read_updates(data / 'first_pass_updates.csv.gz')


def test_a_replay_goes_on_from_a_kept_state_as_if_it_had_not_stopped():
    """Replaying 600 updates in one go, or 300 and then 300 more from the state kept after the first 300, gives the
    same parameters and Adam steps, exactly; and going on from a kept state leaves that state unchanged."""
    data = REPORT / 'data'
    updates = report.read_updates(data / 'updates.csv.gz')[:600]
    rejected = [item for item in report.read_draws(data / 'rejected.json') if item['step'] <= 600]
    whole = report.replay(updates, rejected, {}, keep=300)
    head = report.replay(updates[:300], [item for item in rejected if item['step'] <= 300], {}, keep=300)
    later = [item for item in rejected if item['step'] > 300]
    tail = report.replay(updates[300:], later, {}, start=head['kept'])
    assert tail['params'] == whole['params'] and tail['adam_steps'] == whole['adam_steps']
    assert all(np.array_equal(head['kept']['params'][name], whole['kept']['params'][name]) for name in report.PARAMETERS)
    assert report.replay(updates[300:], later, {}, start=head['kept'])['params'] == tail['params']


def test_the_jobs_must_join_up_into_one_run_of_every_update_once(tmp_path, monkeypatch):
    d = report_inputs(tmp_path / 'ok', monkeypatch)
    found = report.finish_analysis(d['source'], d['jobs'], d['updates'], d['checkpoints'], d['first_pass'])
    assert [(row['job'], row['first'], row['last'], row['kept'], row['resumed_from']) for row in found['rows']] == [
        ('536061', 1, 7, 4, None), ('600001', 5, 6, 2, 4), ('600002', 7, 8, 2, 6)]
    assert found['retrained'] == dict(first=5, last=7, count=3) and found['updates_trained'] == 11
    assert found['later']['jobs'] == 2 and (found['later']['first'], found['later']['last']) == (5, 8)

    def broken(edit):
        source = json.loads(json.dumps(d['source']))
        edit(source)
        with pytest.raises(ValueError, match='join up'):
            report.finish_analysis(source, d['jobs'], d['updates'], d['checkpoints'], d['first_pass'])
    broken(lambda source: source['segments'][2].update(resumed_from_update=5))          # not where the job before stopped
    broken(lambda source: source['segments'][1].update(previous_job='536062'))          # a different job before it
    broken(lambda source: source['completion'].update(stopped_rows=[]))                 # a stop without its row
    broken(lambda source: source['completion']['updates_trained_twice'].update(count=2))
    broken(lambda source: source['segments'][2].update(stop_flag=8))                     # the last job given a stop
    broken(lambda source: source['segments'][1].update(stop_flag=None))                  # a stopped job given none
    no_restart = [dict(row, kind='weights_only_checkpoint') if row['step'] == 6 else row for row in d['checkpoints']]
    with pytest.raises(ValueError, match='join up'):
        report.finish_analysis(d['source'], d['jobs'], d['updates'], no_restart, d['first_pass'])


def test_the_two_passes_must_part_in_the_order_the_readme_gives(tmp_path, monkeypatch):
    """In the eight-update run the first pass's update 7 differs in its own-tokenizer pass and its settings at once;
    the README's order (the own-tokenizer pass first, then the settings) does not hold, so the comparison refuses."""
    d = report_inputs(tmp_path, monkeypatch)
    assert d['first_pass']['comparison']['first_difference_by_group']['own_tokenizer_pass'] == 7
    with pytest.raises(ValueError, match='part where the README says'):
        report.two_passes(d, d['updates'], {})


def test_pass_blocks_and_paired_differences():
    assert report.pass_blocks(18001, 19187) == [(18001, 18500), (18501, 19000), (19001, 19187)]
    assert report.pass_blocks(18307, 18500) == [(18307, 18500)]
    assert report.pass_blocks(7, 12, size=5) == [(7, 10), (11, 12)]
    first, second = [dict(x=1.), dict(x=2.), dict(x=4.)], [dict(x=1.5), dict(x=2.), dict(x=5.)]
    found = report.paired_difference(first, second, lambda r: r['x'])
    assert found['difference'] == pytest.approx(.5) and found['first'] == pytest.approx(7 / 3)
    assert found['standard_error'] == pytest.approx(.5 / math.sqrt(3))   # differences .5, 0, 1: standard deviation .5


def test_coupling_counts_stretches_at_one_offset_against_far_offsets():
    """First-pass vocabularies 4,000 apart; the second pass repeats the first pass's at the same update for updates 1-2
    (too short a stretch), one update ahead for updates 9-14 (a stretch), and is 2,000 away from every first-pass draw
    elsewhere. Offsets of 5 to 10 updates pair nothing, so the chance level is zero."""
    draw = lambda step, vocab: dict(step=step, vocab_size=vocab, kind='web-ar', pretokenizer='no-regex')
    v1 = {step: 32000 + 4000 * step for step in range(1, 25)}
    v2 = {step: v1[step] if step <= 2 else v1[step + 1] if 9 <= step <= 14 else v1[step] + 2000 for step in v1}
    found = report.coupling([draw(s, v) for s, v in v1.items()], [draw(s, v) for s, v in v2.items()], 1, far=(5, 10))
    assert (found['updates'], found['in_stretches_count']) == (24, 6)
    # the stretch is at offset +1 (second pass at u against first pass at u + 1); offsets run both ways
    assert found['in_stretches_by_offset'] == {'-3': 0, '-2': 0, '-1': 0, '0': 0, '1': 6, '2': 0, '3': 0}
    # the same-update chance level pairs each second-pass update with first-pass updates 5 to 10 away, either way:
    # 2 x (19 + 18 + 17 + 16 + 15 + 14) pairs, none within 1,500
    assert found['same_update'] == pytest.approx(2 / 24) and found['same_update_chance'] == 0 and found['far_pairs'] == 198
    assert found['in_stretches_chance'] == found['in_stretches_chance_high'] == 0 and found['far_longest_run'] == 0
    # a stretch one update behind (first pass at u - 1) is found too, and so is a same-update pair at a far offset,
    # which is a run of one at the far offsets
    v3 = {step: v1[step - 1] if 9 <= step <= 14 else v1[step] + 2000 for step in v1}
    v3[20] = v1[13]
    behind = report.coupling([draw(s, v) for s, v in v1.items()], [draw(s, v) for s, v in v3.items()], 1, far=(5, 10))
    assert behind['in_stretches_by_offset']['-1'] == 6 and behind['in_stretches_count'] == 6
    assert behind['same_update_chance'] == pytest.approx(1 / 198) and behind['far_longest_run'] == 1
    # with far offsets from 2, the stretch itself is reached from one of them (second pass at u against the first pass at
    # u - 2 + 1 = u - 1), and there it is a run of 6
    near_far = report.coupling([draw(s, v) for s, v in v1.items()], [draw(s, v) for s, v in v3.items()], 1, far=(2, 10))
    assert near_far['far_longest_run'] == 6 and near_far['in_stretches_chance_high'] > 0
    assert found['kind'] == dict(observed=1., independent=1.)
    assert [(block['first'], block['last'], block['in_stretches']) for block in found['blocks']] == [(1, 24, .25)]


def test_step_folders_are_listed_by_their_spacing():
    full = list(range(2000, 18001, 2000))
    weights = [step for step in range(500, 17501, 500) if step not in full]
    assert report.step_listing([18500, 19000, 19500, 20000], 500, full) == '18,500, 19,000, 19,500, 20,000'
    assert report.step_listing(full, 500, full) == '2,000–18,000, every 2,000 (9)'
    assert report.step_listing(weights, 500, full) == '500–17,500, every 500 between the full restarts (27)'
    with pytest.raises(ValueError, match='between the full restarts'):
        report.step_listing([step for step in weights if step != 17000], 500, full)
    assert (report.words(4), report.words(12), report.hours_text(3600), report.hours_text(86400)) == (
        'four', '12', 'one-hour', '24.0-hour')
    assert report.and_list(['a']) == 'a' and report.and_list(['a', 'b', 'c']) == 'a, b and c'


def test_the_receipts_text_names_what_was_replaced_and_published_again():
    folder = 'online-regret-20k'
    when = '2026-12-01T06:00:00+00:00'

    def step(place, commit, manifest, replaced=()):
        return dict(step=6, item='step-000006', path_in_repo=place, commit=commit, manifest_sha256=manifest, verified_at_utc=when,
                    replaced_by=[dict(commit=c, item='step-000006', path_in_repo=place) for c in replaced])

    def records(item, place, run, replaced=()):
        return dict(item=item, kind='records', path_in_repo=place, commit='c', verified_at_utc=when,
                    files=[f'{place}/{name}' for name in report.RECORD_FILES], replaced_files=[],
                    same_as_copy={name: True for name in report.RECORD_FILES},
                    replaced_by=[dict(item=r, commit='d', path_in_repo=place) for r in replaced], **{'pass': run})
    receipts = dict(repo='example/repo', folder=folder,
                    checkpoints=[step(f'{folder}/step-000006', 'new', 'm-second')],
                    first_pass_checkpoints=[step(f'{folder}/step-000006', 'old', 'm-first', replaced=['new']),
                                            step(f'{folder}/first-pass-tail/step-000006', 'tail', 'm-first')],
                    other_items=[records('records-ended-000008', folder, 'completed run'),
                                 records('records-ended-000007', folder, 'first pass', replaced=['records-ended-000008']),
                                 records('records-ended-000007', f'{folder}/first-pass-tail', 'first pass'),
                                 dict(item='extra-1', kind='extra', path_in_repo=folder, verified_at_utc=when, commit='e',
                                      files=[f'{folder}/README.md', f'{folder}/records/jobs/a.log', f'{folder}/records/jobs/b.log'],
                                      replaced_files=[f'{folder}/README.md'], replaced_by=[dict(item='extra-2')]),
                                 dict(item='extra-2', kind='extra', path_in_repo=folder, verified_at_utc=when, commit='f',
                                      files=[f'{folder}/README.md'], replaced_files=[], replaced_by=[])])
    first_pass = [dict(step=6, manifest_sha256='m-first')]
    text = report.receipts_text(receipts, first_pass)
    assert text.startswith(f"The first pass's saves at 6 were first published as `{folder}/step-NNNNNN/`, the paths the "
                           "completed run's folders now have")
    assert f'published again, with the same manifests, under `{folder}/first-pass-tail/`' in text
    assert 'They replaced the first pass\'s record files at the same paths (receipt `records-ended-000007`' in text
    assert '`README.md`, `records/jobs/` (2 files); 1 of them (`README.md`) was later replaced by receipt `extra-2`' in text
    assert text.endswith('Not published: the unfinished save; no receipt names it.')
    changed = json.loads(json.dumps(receipts))
    changed['first_pass_checkpoints'][1]['manifest_sha256'] = 'm-other'
    with pytest.raises(ValueError, match='replaced and published again'):
        report.receipts_text(changed, first_pass)
    changed = json.loads(json.dumps(receipts))
    changed['first_pass_checkpoints'][0]['replaced_by'][0]['commit'] = 'elsewhere'
    with pytest.raises(ValueError, match='replaced and published again'):
        report.receipts_text(changed, first_pass)


def test_the_report_privacy_guard_flags_unmasked_paths_but_not_masked_ones(tmp_path):
    (tmp_path / 'masked.json').write_text(f'{{"run": "{CLUSTER}/<user>/anytok-online-20k"}}\n')
    (tmp_path / 'unmasked.md').write_text(f'Run folder: {CLUSTER}/someone/anytok-runs\n')
    (tmp_path / 'email.csv').write_text(f'owner\n{ADDRESS}\n')
    (tmp_path / 'packed.csv.gz').write_bytes(gzip.compress(f'path\n{LOCAL}/x\n'.encode(), mtime=0))
    assert report.private_files(tmp_path) == ['email.csv', 'packed.csv.gz', 'unmasked.md']


@pytest.fixture(scope='session')
def committed():
    """The committed data/ and the analysis built from it, once per session."""
    d = report.load(REPORT / 'data')
    return d, report.analyze(d)


def readme_of(a):
    records = a['records']
    return report.readme(a, records['source'], records['jobs'], records['receipts'], records['checkpoints'])


def outside_block(a, first):
    return next(row for row in a['outside']['by2000'] if row['first'] == first)


def outside_before(a):
    values = [row['regret_per_byte'] for row in a['outside']['by2000'] if 6000 < row['first'] <= 16000]
    return min(values), max(values)


def one_other_block(a, first):
    return next(row for row in a['kinds']['rows'] if row['kind'] == 'one-other' and row['first'] == first)


def set_pace(a, **values):
    a['two_passes']['pace'].update({key: a['two_passes']['pace']['first'] + value for key, value in values.items()})


def two_passes_with(edit):
    """two_passes on the committed data after edit(d), which may change first_pass and the first pass's rows."""
    def run(d):
        changed = dict(d, first_pass=copy.deepcopy(d['first_pass']), first_tail=[dict(row) for row in d['first_tail']])
        edit(changed)
        report.two_passes(changed, changed['updates'], {})
    return run


def tail_row(d, step):
    row = d['first_tail'][step - d['first_tail'][0]['step']]
    assert row['step'] == step
    return row


def totals_first_differ_later(d):
    """Make the first pass's scored totals equal the second pass's from their first difference up to the next one,
    in the rows and in the extract's comparison alike, so that they first differ after the kinds do."""
    second = {row['step']: row for row in d['updates'] if row['step'] >= d['first_tail'][0]['step']}
    differs = lambda row: any(row[key] != second[row['step']][key] for key in report.SCORED_TOTALS)
    first = next(row['step'] for row in d['first_tail'] if differs(row))
    following = next(row['step'] for row in d['first_tail'] if row['step'] > first and differs(row))
    for row in d['first_tail']:
        if first <= row['step'] < following:
            row.update({key: second[row['step']][key] for key in report.SCORED_TOTALS})
    d['first_pass']['comparison']['first_difference_by_field'].update(dict.fromkeys(report.SCORED_TOTALS, following))


# Each case makes one README sentence false, in a copy of the committed analysis (or data), and expects the guard that
# backs that sentence to refuse.
GUARDS = [
    pytest.param(lambda a: a['two_passes']['exactness']['by_field'].update({'settings.chosen_domains': 18300}),
                 'part in the order', id='order: the chosen domains before the splitting rule'),
    pytest.param(lambda a: a['two_passes']['exactness']['groups'].update(paired_batch=None),
                 'part in the order', id='order: the pairing records never differ'),
    pytest.param(lambda a: a['two_passes']['rare'].update(z_if_independent=2.1),
                 'rare kinds', id='rare kinds: two standard errors apart'),
    pytest.param(lambda a: a['two_passes']['rare'].update(largest_block_difference=.005),
                 'rare kinds', id='rare kinds: not more than a block difference'),
    pytest.param(lambda a: set_pace(a, second=.3), 'pace of the first job', id='pace: the passes far apart'),
    pytest.param(lambda a: set_pace(a, first_job_all=.3), 'Which updates each job ran',
                 id='pace: which updates explain less than half'),
    pytest.param(lambda a: one_other_block(a, 16001).update(regret_per_byte=.041), 'One-other and multi',
                 id='one-other: not higher after update 16,000'),
    pytest.param(lambda a: a['kinds']['trends']['one-other'].update(
        slope_per_1000=3 * a['kinds']['trends']['one-other']['se']), 'One-other and multi', id='one-other: a clear trend'),
    pytest.param(lambda a: a['policy']['previous'].update(p_web_only=.999), 'no longer narrowed',
                 id='the policy no longer narrowing'),
    pytest.param(lambda a: a['records']['source']['ending'].update(signal_sent_by_hand='2026-11-28T22:05:00'),
                 'time order', id='the first job: the signal by hand after the job ended'),
    pytest.param(lambda a: a['finish']['rows'][-1].update(stop_flag=20000), 'The finishing jobs no longer read as',
                 id='stop flags: the last job told to stop'),
    pytest.param(lambda a: a['finish']['rows'][1].update(stop_flag=None), 'The finishing jobs no longer read as',
                 id='stop flags: a stopped job told nothing'),
    pytest.param(lambda a: a['finish']['rows'][1].update(stop_flag_from='the submit record'),
                 'neither its Slurm submit line', id='stop flags: an unknown source'),
    pytest.param(lambda a: outside_block(a, 16001).update(regret_per_byte=outside_before(a)[1] - 5e-5),
                 'highest since 6,001', id='pooled blocks: 16,001-18,000 not the highest'),
    pytest.param(lambda a: outside_block(a, 18001).update(regret_per_byte=outside_before(a)[1] + 5e-5),
                 'inside the range', id='pooled blocks: 18,001-20,000 above the earlier range'),
    pytest.param(lambda a: outside_block(a, 18001).update(regret_per_byte=outside_before(a)[0] - 5e-5),
                 'inside the range', id='pooled blocks: 18,001-20,000 below the earlier range'),
    pytest.param(lambda a: a['outside']['by2000'][3].update(last=8500), 'no longer ends at update 8,000',
                 id='pooled blocks: the value by update 8,000 from another block'),
    pytest.param(lambda a: a['records']['first_pass']['checkpoints'][0].update(kind='full_restart_checkpoint'),
                 'The finishing jobs no longer read as', id='the first job: an archived save not weights-only'),
    pytest.param(lambda a: outside_block(a, 10001).update(regret_per_byte=.0403), 'outside the niche no longer reads',
                 id='pooled blocks: a band 0.002 wide or wider'),
    pytest.param(lambda a: a['outside']['by2000'][0].update(regret_per_byte=.04), 'outside the niche no longer reads',
                 id='pooled blocks: the first block below the later band, so nothing improved'),
    pytest.param(lambda a: a['run']['logged_seconds_by2000'][2].update(mean=4.0), 'The pace of the first job against',
                 id='pace: the logged times no longer rise block by block to their highest'),
    pytest.param(lambda a: a['run']['logged_seconds_by2000'][-1].update(mean=4.0), 'The pace of the first job against',
                 id='pace: the last block no longer the fastest'),
    pytest.param(lambda a: a['records']['first_pass']['log']['other_stages'].update(stopped=1),
                 'no longer trained its updates in one go', id='the first job: a second row that is not an update'),
    pytest.param(lambda a: a['two_passes']['coupling'].update(far_longest_run=report.STRETCH), 'longest run at the far',
                 id='far offsets: a run as long as a stretch'),
    pytest.param(lambda a: a['two_passes']['exactness']['scored_totals']['first_difference_by_field'].update(
        scored_tokens=18310), 'no longer first differ at one update', id='scored totals: the tokens first differ later'),
    pytest.param(lambda a: a['outside']['by2000'].append(dict(outside_block(a, 18001), first=20001, last=22000)),
                 'no longer number two after update 16,000', id='pooled blocks: three blocks after update 16,000'),
]
DATA_GUARDS = [
    pytest.param(lambda d: tail_row(d, 18200).update(scored_bytes=tail_row(d, 18200)['scored_bytes'] + 1),
                 'no longer stay equal until the kinds differ', id='scored totals: a difference before their first difference'),
    pytest.param(totals_first_differ_later, 'no longer stay equal until the kinds differ',
                 id='scored totals: first differ after the kinds'),
    pytest.param(lambda d: d['first_pass']['comparison']['first_difference_by_field'].update(scored_tokens=18310),
                 'no longer first differ at one update', id='scored totals: the extract dates the tokens later'),
    pytest.param(lambda d: tail_row(d, 18307).update(scored_tokens=next(
        row for row in d['updates'] if row['step'] == 18307)['scored_tokens']), 'no longer first differ at one update',
                 id='scored totals: the tokens equal where the bytes first differ'),
    pytest.param(lambda d: d['first_pass']['comparison']['equal_on'].update(paired_batch=1187), 'pairing records',
                 id='pairing records: equal at every update'),
    pytest.param(lambda d: d['first_pass']['comparison']['first_difference_by_group'].update(paired_batch=18307),
                 'pairing records', id='pairing records: first differ with the totals'),
    pytest.param(lambda d: d['first_pass']['comparison']['first_difference_by_group'].update(paired_batch=None),
                 'pairing records', id='pairing records: never differ'),
    pytest.param(lambda d: d['first_pass']['comparison']['first_difference_by_group'].update(chosen=None),
                 'no longer part where the README says', id='where the passes part: the chosen sets never differ'),
    pytest.param(lambda d: d['first_pass']['comparison']['first_difference_by_group'].update(settings=None),
                 'no longer part where the README says', id='where the passes part: the settings never differ'),
    pytest.param(lambda d: d['first_pass']['comparison']['first_difference_by_group'].update(training_pass=None),
                 'no longer part where the README says', id='where the passes part: the training pass never differs'),
    pytest.param(lambda d: d['first_pass']['comparison']['first_difference_by_group'].update(reward=None),
                 'no longer part where the README says', id='where the passes part: the reward never differs'),
    pytest.param(lambda d: d['first_pass']['comparison']['first_difference_by_group'].update(own_tokenizer_pass=None),
                 'no longer part where the README says', id='where the passes part: the own-tokenizer pass never differs'),
    pytest.param(lambda d: d['first_pass']['comparison']['first_difference_by_group'].update(tokenizer=None),
                 'no longer part where the README says', id='where the passes part: the tokenizer never differs'),
]


def test_the_unchanged_copies_pass_every_guard(committed):
    d, analysis = committed
    two_passes_with(lambda changed: None)(d)
    text = readme_of(copy.deepcopy(analysis))
    assert 'lower by 0.0045 (from the unrounded means)' in text and 'the 10 fields left out of the comparison' in text
    assert 'is equal on 363 of the 1,187 updates and first differs at 18,165' in text
    assert 'equal in both passes at every update through 18,306, on 85 of the 881 updates from 18,307' in text
    assert 'Wikipedia languages from' not in text
    assert 'That hash covers more than the scored text.' in text
    assert ('The position count is 1, plus the larger of the prefix\'s token counts under the proposed tokenizer and under '
            'the model\'s own, plus the continuation\'s tokens') in text
    assert ('So the hash can change while the same continuation is scored: it does when the proposed tokenizer\'s token '
            'count for a prefix differs between the passes and, in at least one pass, exceeds the model\'s own.') in text
    assert '545539\'s is not among this report\'s inputs, and its stop follows the resume helper\'s rule' in text
    assert ('Pairing the second pass at update u with the first pass 50–200 updates away, either way, stands in for '
            'unrelated draws. Searching each of those shifts the same way, at offsets of up to 3 updates either way around '
            'it (47–203 updates away in all), finds no such stretch: the longest run within 1,500 there is 4 updates in a '
            'row. By range, the share of updates in the stretches found is 82% in 18,307–18,500, 13% in 18,501–19,000 and '
            '40% in 19,001–19,187.') in text
    assert ('Over all its updates (1–19,187) the first job\'s logged update times average 4.46 s: the run\'s last updates '
            'are its fastest. In the completed run the logged update times rose from 4.48 s on average in 1–2,000 to '
            '4.77 s in 8,001–10,000, then fell to 3.63 s in 18,001–20,000; over all its updates they average 4.43 s.') in text
    assert ('were trained twice from the same state: first by job 536061, which wrote the full restart at update 18,000 '
            'and went on from memory') in text
    assert 'stayed between 0.0408 and 0.0424 in every block of 2,000 updates through 20,000' in text
    assert ('A draw whose tokenizer cannot be built is rejected and drawn again: 86 draws in the run, 82 because a text '
            'source holds fewer bytes than the draw asks of it and 4 because the text has too few distinct pieces for the '
            'requested vocabulary. The policy\'s step for an update includes its rejected draws, with the same advantage as '
            'the accepted one.') in text


def test_a_draw_rejected_for_a_reason_the_readme_does_not_name_is_refused():
    bytes_, pieces = (dict(reason='wiki-hi needs 131,286,328 bytes; this corpus provides 125,000,000'),
                      dict(reason='Only 31,000 distinct eligible pieces for this request'))
    assert report.rejection_counts([bytes_, pieces, bytes_]) == (2, 1) and report.rejection_counts([]) == (0, 0)
    with pytest.raises(ValueError, match='a reason the README does not name'):
        report.rejection_counts([bytes_, dict(reason='128 consecutive policy draws were infeasible')])


def test_the_far_offsets_sentence_names_its_measure_when_they_hold_a_stretch(committed):
    _, analysis = committed
    changed = copy.deepcopy(analysis)
    changed['two_passes']['coupling'].update(in_stretches_chance=.001, in_stretches_chance_high=.006,
                                             far_longest_run=report.STRETCH)
    assert ('(47–203 updates away in all), puts 0.1% of the updates in such stretches on average over those shifts '
            '(at most 0.6%)') in readme_of(changed)


def test_the_stops_sentence_gives_each_job_read_from_the_rule_its_own_possessive():
    line, rule = report.STOP_SOURCES
    rows = lambda *sources: [dict(job=600001 + index, stop_flag_from=source) for index, source in enumerate(sources)]
    assert report.stops_source(rows(line, line)) == 'The stops are read from the jobs\' Slurm submit lines.'
    assert report.stops_source(rows(rule, line, line)).startswith(
        'The stops are read from the Slurm submit lines of 600002 and 600003; 600001\'s is not among this report\'s '
        'inputs, and its stop follows')
    assert report.stops_source(rows(rule, rule, line)).startswith(
        'The stops are read from the Slurm submit lines of 600003; 600001\'s and 600002\'s are not among this report\'s '
        'inputs, and their stops follow')


@pytest.mark.parametrize('edit, message', GUARDS)
def test_a_readme_sentence_the_analysis_no_longer_supports_is_refused(committed, edit, message):
    _, analysis = committed
    changed = copy.deepcopy(analysis)
    edit(changed)
    with pytest.raises(ValueError, match=message):
        readme_of(changed)


@pytest.mark.parametrize('edit, message', DATA_GUARDS)
def test_a_two_passes_sentence_the_data_no_longer_supports_is_refused(committed, edit, message):
    d, _ = committed
    with pytest.raises(ValueError, match=message):
        two_passes_with(edit)(d)


def test_the_committed_report_matches_a_rebuild(tmp_path, monkeypatch, committed):
    """A rebuild of the report from a copy of data/ gives every committed file byte for byte. The rebuild uses the
    session's analysis of the committed data/, once the copy is seen to load to the same data."""
    monkeypatch.setenv('MPLCONFIGDIR', str(tmp_path / 'matplotlib'))
    d, analysis = committed

    def analyze(loaded):
        assert loaded.keys() == d.keys() and all(loaded[key] == d[key] for key in d)
        return copy.deepcopy(analysis)
    monkeypatch.setattr(report, 'analyze', analyze)
    assert report.differences(REPORT) == []
    manifest = json.loads((REPORT / 'manifest.json').read_text())['files']
    assert set(manifest) == {path.relative_to(REPORT).as_posix() for path in REPORT.rglob('*')
                             if path.is_file() and path.name != 'manifest.json' and not path.name.startswith('.')}
    assert all(hashlib.sha256((REPORT / name).read_bytes()).hexdigest() == entry['sha256'] for name, entry in manifest.items())
