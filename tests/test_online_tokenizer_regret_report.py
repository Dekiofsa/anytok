"""The online tokenizer regret report: kinds, the policy port, regret per example and per byte, the decomposition,
stable hashes, the privacy refusal and the committed report."""
import gzip
import hashlib
import json
import math
from pathlib import Path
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


def raw_records(folder, owner='someone', reason='wiki-hi needs 131,286,328 bytes; this corpus provides 125,000,000'):
    """A three-update run folder, receipts, manifests, setup and sacct file with the layout of the real copies."""
    run, setup = folder / 'run', folder / 'setup'
    for path in (run, setup, folder / 'receipts', folder / 'manifests'):
        path.mkdir(parents=True)
    settings = dict(mixture={'web': 1.}, language_mix={'web': {'ar': 1.}}, vocab_size=40000, pretokenizer='no-regex', seed=7)
    events = [dict(at_utc='2026-11-28T06:01:20+00:00', stage='Loading Uniform student and optimizer', step=0)]
    baseline = None
    for step, (transferred, canonical, scored) in enumerate([(1100., 1000., 12000), (1050., 1000., 11000),
                                                            (1200., 1000., 13000)], 1):
        raw, own = transferred / (scored * LN2), canonical / (scored * LN2)
        gap = raw - own
        advantage = 0. if baseline is None else gap - baseline
        baseline = gap if baseline is None else .99 * baseline + .01 * gap
        rejected = [dict(settings=dict(mixture={'wikipedia': 1.}, language_mix={'wikipedia': {'hi': 1.}}, vocab_size=33000,
                                       pretokenizer='line256', seed=7), reason=reason)] if step == 2 else []
        events.append(dict(at_utc=f'2026-11-28T06:0{step + 2}:00+00:00', stage='train', step=step, result=dict(
            step=step, student_step=20000 + step, settings=settings, rejected_settings=rejected, valid_examples=128,
            maximum_positions=128, transferred_nats=transferred, training_loss_nats=transferred, canonical_nats=canonical,
            scored_bytes=scored, raw_bpb=raw, canonical_bpb=own, gap_bpb=gap, policy_advantage_bpb=advantage,
            scored_tokens=scored // 3, total_prefix_bytes=scored, rejected_examples=0, truncated_forms=0, lexical_loss=.25,
            step_seconds=4.0004, tokenizer_sha256='0' * 64)))
    files = {'events.jsonl': ''.join(json.dumps(event) + '\n' for event in events),
             'milestones.json': '[]\n', 'status.json': json.dumps(dict(stage='train', step=3, result=dict(step=3))),
             'run-config.json': json.dumps(dict(entropy=0, policy='direct REINFORCE', weights_every=500,
                                                full_restart_every=2000, reward='paired gap: training pass minus own',
                                                milestones=[100], seed=42)),
             'policy-snapshots.json': json.dumps(dict(snapshots={}, unfinished_save={}, errors={}))}
    for name, text in files.items():
        (run / name).write_text(text)
    entries = ''.join(f'-rw-r--r-- 1 {owner} all {len(files[name])} 2026-11-28 22:01:22.6 -0800 {name}\n'
                      for name in ('events.jsonl', 'milestones.json', 'status.json', 'run-config.json'))
    (run / 'listing.txt').write_text(
        f'total 1\ndrwxr-xr-x 3 {owner} all 4096 2026-11-28 22:01:22.6 -0800 .\n' + entries
        + f'drwx------ 3 {owner} all 4096 2026-11-28 22:01:32.1 -0800 .writing-abc\n'
        f'{CLUSTER}/{owner}/runs/regret-run/.writing-abc:\ntotal 1\n'
        f'-rw-r--r-- 1 {owner} all 4593 2026-11-28 22:01:26.1 -0800 policy.pt\n')
    patch = ('diff --git a/scripts/run.py b/scripts/run.py\n+The reason is a 410-update rehearsal of 384350b on Tillicum.\n'
             '+It had a correlation of 0.90: 81% of its variance was the difficulty of the text batch.\n')
    (setup / 'online-regret.patch').write_text(patch)
    (setup / 'online-regret.sha256').write_text('ab' * 32 + '  scripts/run.py\n')
    (setup / 'submissions-regret-run.jsonl').write_text(json.dumps(dict(
        submitted_utc='2026-11-28T05:47:25Z', job='536061', qos='normal', time_limit='24:00:00', resume=False,
        clone=f'clone of {owner}', output=f'{CLUSTER}/{owner}/runs/regret-run')) + '\n')
    (folder / 'sacct.txt').write_text(
        'JobID|JobName|Account|QOS|Partition|State|ExitCode|Submit|Start|End|Elapsed|Timelimit|NodeList|AllocTRES\n'
        '536061|run|stf|normal|gpu-h200|TIMEOUT|0:0|2026-11-27T21:47:25|2026-11-27T22:00:48|2026-11-28T22:01:17|'
        '1-00:00:29|1-00:00:00|g001|billing=8,cpu=4,gres/gpu:h200=1,gres/gpu=1,mem=120G,node=1\n')
    return hashlib.sha256(patch.encode()).hexdigest()


def extract_outputs(folder, monkeypatch, **kwargs):
    monkeypatch.setattr(extract, 'PATCH_SHA256', raw_records(folder, **kwargs))
    monkeypatch.setattr(extract, 'JOBS', {'536061': 'The run (updates 1-3)'})
    return extract.build(folder / 'run', folder / 'receipts', folder / 'manifests', folder / 'setup', [folder / 'sacct.txt'])


def test_the_extract_is_deterministic_and_masks_the_account_name(tmp_path, monkeypatch):
    first, summary = extract_outputs(tmp_path / 'a', monkeypatch)
    second, _ = extract_outputs(tmp_path / 'b', monkeypatch)
    assert first == second and summary['updates'] == 3 and summary['rejected_draws'] == 1
    assert first['updates.csv.gz'][4:8] == b'\0\0\0\0'                     # gzip mtime field
    header = gzip.decompress(first['updates.csv.gz']).decode().splitlines()[0]
    assert header.split(',') == extract.columns()
    source = first['source.json'].decode()
    assert 'clone of <user>' in source and 'someone' not in ''.join(data.decode() for name, data in first.items()
                                                                     if not name.endswith('.gz'))
    assert json.loads(source)['ending']['updates_logged_after_job_end'] == 0
    assert json.loads(first['jobs.json'])['utc_offset_hours'] == -8
    # every input is named by its own path below the folder that holds them all, so no two share a name
    names = [item['name'] for item in json.loads(source)['inputs']]
    assert len(names) == len(set(names)) and 'sacct.txt' in names and 'run/events.jsonl' in names
    # the limit and the time the stop signal was due follow from sacct; the account name is not kept
    ending = json.loads(source)['ending']
    assert (ending['limit'], ending['signal_due'], ending['seconds_past_limit']) == ('2026-11-28T22:00:48',
                                                                                    '2026-11-28T21:55:48', 29)
    assert '"account"' not in first['jobs.json'].decode()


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


def test_the_report_privacy_guard_flags_unmasked_paths_but_not_masked_ones(tmp_path):
    (tmp_path / 'masked.json').write_text(f'{{"run": "{CLUSTER}/<user>/anytok-online-20k"}}\n')
    (tmp_path / 'unmasked.md').write_text(f'Run folder: {CLUSTER}/someone/anytok-runs\n')
    (tmp_path / 'email.csv').write_text(f'owner\n{ADDRESS}\n')
    (tmp_path / 'packed.csv.gz').write_bytes(gzip.compress(f'path\n{LOCAL}/x\n'.encode(), mtime=0))
    assert report.private_files(tmp_path) == ['email.csv', 'packed.csv.gz', 'unmasked.md']


def test_the_committed_report_matches_a_rebuild(tmp_path, monkeypatch):
    monkeypatch.setenv('MPLCONFIGDIR', str(tmp_path / 'matplotlib'))
    assert report.differences(REPORT) == []
    manifest = json.loads((REPORT / 'manifest.json').read_text())['files']
    assert set(manifest) == {path.relative_to(REPORT).as_posix() for path in REPORT.rglob('*')
                             if path.is_file() and path.name != 'manifest.json' and not path.name.startswith('.')}
    assert all(hashlib.sha256((REPORT / name).read_bytes()).hexdigest() == entry['sha256'] for name, entry in manifest.items())
