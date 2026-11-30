"""Build the report on the online tokenizer run with the gap reward from its data/ folder alone.

  .venv/bin/python -B -E -s scripts/report_online_tokenizer_regret.py [--report FOLDER] [--check]

Reads reports/online-tokenizer-regret-20k/data/ (written by scripts/extract_online_tokenizer_regret.py) and writes,
next to it, README.md, analysis.json (every number the README quotes), blocks.csv, kinds.csv, policy.csv,
milestones.csv, five figures as PNG and PDF, and manifest.json (bytes and SHA-256 of every file). It uses no network
and no clock, so two runs give the same bytes. --check builds into a temporary folder and compares every file with
the report folder instead of writing.

Definitions. The kind of a proposal: if web is the only domain with a share above zero and its largest language share
is at least 0.9, the kind is web-<language>; web only otherwise is web-mixed; exactly one other domain is one-other;
two or more domains is multi. Narrow = web-ar, web-hi or web-ru. Regret per byte is the logged gap_bpb (the policy's
reward); regret per example = (transferred_nats - canonical_nats) / 128; bytes per example = scored_bytes / 128.
"""
import argparse
import csv
import filecmp
import getpass
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/online-tokenizer-regret-20k'
DOMAINS = ('web', 'wikipedia', 'code', 'papers', 'math', 'qa', 'books', 'medical', 'legal')
LANGUAGES = ('en', 'es', 'fr', 'ru', 'zh', 'ja', 'ar', 'hi')
SPLITS = ('regex', 'line256', 'no-regex')
NAMES = dict(en='English', es='Spanish', fr='French', ru='Russian', zh='Chinese', ja='Japanese', ar='Arabic', hi='Hindi')
KINDS = ('web-ar', 'web-hi', 'web-ru', 'web-en', 'web-es', 'web-fr', 'web-zh', 'web-ja', 'web-mixed', 'one-other', 'multi')
NARROW = ('web-ar', 'web-hi', 'web-ru')
EXAMPLES = 128
LN2 = math.log(2)
PLANNED = 20000
WINDOW = 200                              # moving average of the every-update figure
LATE = (18001, 19000)                     # the last full 1,000 updates
LATE2 = (17001, 19000)                    # the last full 2,000 updates
EARLY = (8001, 10000)                     # the decomposition's starting window
BRIEF_LATE = (16001, 17000)               # the last 1,000 updates when the run was first analysed
RECORD_FILES = ('events.jsonl', 'milestones.json', 'run-config.json', 'status.json')
EVENT_NAMES = dict(one_domain='one-domain', web_only='web-only', web_only_ar='web-only, Arabic-only', regex='regex')
FIGURES = dict(updates='regret_every_update', per_byte='regret_per_byte_and_per_example', proposals='proposals_by_kind',
               policy='policy_probabilities', heldout='heldout_checks')
# Fixed thresholds of the analysis, quoted in the README.
CONSTANTS = dict(moving_average=WINDOW, kind_share=.9, vocab_band=10000, large_vocab=90000, one_domain_share=.8,
                 normal_least_expected=5, signal_domain_updates=(1, 4000), signal_language_updates=(1, 9000),
                 signal_full_set_updates=(1, 2000))
# How one update works, from the code as run (384350b: scripts/online_reward_scoring.py,
# runtime/anytok_pool_regret_rl_20k/hf_hypernet/paired_reward.py, scripts/run_online_tokenizer_training.py).
DESIGN = dict(examples=EXAMPLES, window_characters=512, positions=128, shorten_to=0.85, shortest_window=32,
              sample_mb=200, vocab_min=32000, vocab_max=128000, domains=len(DOMAINS), languages=len(LANGUAGES),
              policy_parameters=80, learning_rate=0.001, baseline_decay=0.99, panel_passages=156, panel_domains=9)

# Palette and conventions of reports/regret-rl-20k-continuation and the run's chart scripts.
SURFACE, INK, INK2, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df', '#c3c2b7'
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'   # categorical slots 1-4
GREY_DARK, GREY_LIGHT, DOT = '#8d8c87', '#c9c8c1', '#8d8c87'


# ---------------------------------------------------------------------------------------------------------- policy
# A port of scripts/direct_tokenizer_policy.py at qingy1337/anytok commit 384350b (TokenizerPolicy and
# MixturePolicy) and of PolicyState.observe in scripts/run_online_tokenizer_training.py at the same commit.
# Subset index i stands for the bit mask i + 1, bit b for names[b], as torch.arange(1, 2**n) & 2**arange(n) there.
MIN_CONCENTRATION = .05
INITIAL_SHAPE = math.log(math.expm1(1. - MIN_CONCENTRATION))
VOCAB_GRID = np.linspace(-1., 1., DESIGN['vocab_max'] - DESIGN['vocab_min'] + 1)   # torch.linspace(-1, 1, 96001)
PARAMETERS = {'vocab_preferences': 2, 'split_logits': 3}
PARAMETERS.update({f'{prefix}.{part}': size for prefix, size in (('domains', 9), ('web', 8), ('wikipedia', 8))
                   for part in ('source_preferences', 'size_preferences', 'relative_share_shapes')})


class Subsets:
    """The 2**n - 1 non-empty subsets of n names, with MixturePolicy's fixed base: 75% on the full set and 25%
    spread evenly over the subset sizes and, within a size, over its subsets."""

    def __init__(self, n):
        index = np.arange(1, 2 ** n)
        self.n = n
        self.masks = ((index[:, None] >> np.arange(n)) & 1).astype(float)
        self.sizes = self.masks.sum(1).astype(int)
        base = [.25 / (n * math.comb(n, size)) for size in range(1, n + 1)]
        base[-1] += .75
        self.base = np.log(np.array(base))[self.sizes - 1]

    def probabilities(self, source, size):
        """Subset logits = log base[size] + size preference + sum of the members' source preferences."""
        with np.errstate(all='ignore'):    # numpy 2.0 on macOS flags spurious floating-point errors in matmul
            logits = self.base + np.asarray(size, float)[self.sizes - 1] + self.masks @ np.asarray(source, float)
        p = np.exp(logits - logits.max())
        return p / p.sum()

    def index(self, members):
        return sum(1 << b for b in members) - 1


DOMAIN_SETS, LANGUAGE_SETS = Subsets(len(DOMAINS)), Subsets(len(LANGUAGES))


def softplus(x):
    return x if x > 20 else math.log1p(math.exp(x))       # torch.nn.functional.softplus, threshold 20


def sigmoid(x):
    return 1. / (1. + math.exp(-x)) if x >= 0 else math.exp(x) / (1. + math.exp(x))


def digamma(x):
    """psi(x) by recurrence to x >= 12 and the asymptotic series (error below 1e-14)."""
    result = 0.
    while x < 12.:
        result -= 1. / x
        x += 1.
    f = 1. / (x * x)
    return result + math.log(x) - .5 / x - f * (1. / 12 - f * (1. / 120 - f * (1. / 252 - f * (1. / 240 - f / 132))))


def zero_parameters():
    return {name: np.zeros(size) for name, size in PARAMETERS.items()}


def softmax(values):
    values = np.asarray(values, float)
    p = np.exp(values - values.max())
    return p / p.sum()


def vocab_moments(preferences):
    """E[s] and E[s^2] of the vocabulary draw: logits p0 s + p1 s^2 over the 96,001 sizes, s from -1 to 1."""
    a, b = preferences
    p = softmax(a * VOCAB_GRID + b * VOCAB_GRID * VOCAB_GRID)
    with np.errstate(all='ignore'):
        return float(p @ VOCAB_GRID), float(p @ (VOCAB_GRID * VOCAB_GRID))


def describe(params):
    """The probabilities the policy's parameters imply, exactly (every subset enumerated)."""
    domains = DOMAIN_SETS.probabilities(params['domains.source_preferences'], params['domains.size_preferences'])
    web = LANGUAGE_SETS.probabilities(params['web.source_preferences'], params['web.size_preferences'])
    split = softmax(params['split_logits'])
    mean_s, _ = vocab_moments(params['vocab_preferences'])
    web_only = float(domains[DOMAIN_SETS.index([0])])
    single = {name: float(web[LANGUAGE_SETS.index([i])]) for i, name in enumerate(LANGUAGES)}
    concentration = lambda name: [MIN_CONCENTRATION + softplus(x + INITIAL_SHAPE) for x in params[name]]
    return dict(p_one_domain=float(domains[DOMAIN_SETS.sizes == 1].sum()),
                p_web_in=float(domains[DOMAIN_SETS.masks[:, 0] == 1].sum()), p_web_only=web_only,
                p_web_one_language=float(web[LANGUAGE_SETS.sizes == 1].sum()),
                **{f'p_web_only_{name}': web_only * single[name] for name in LANGUAGES},
                **{f'p_{name}': float(value) for name, value in zip(('regex', 'line256', 'no_regex'), split)},
                mean_vocab=DESIGN['vocab_min'] + (DESIGN['vocab_max'] - DESIGN['vocab_min']) * (mean_s + 1) / 2,
                domain_concentrations=concentration('domains.relative_share_shapes'),
                web_concentrations=concentration('web.relative_share_shapes'))


def members(shares):
    return [i for i, share in enumerate(shares) if share is not None]


def mixture_score(sets, prefix, params, shares, score, cache):
    """d log p(draw) / d parameters of one MixturePolicy draw: subset logits, then Dirichlet shares if 2+ members."""
    if prefix not in cache:
        p = sets.probabilities(params[f'{prefix}.source_preferences'], params[f'{prefix}.size_preferences'])
        with np.errstate(all='ignore'):
            cache[prefix] = (sets.masks.T @ p, np.bincount(sets.sizes - 1, weights=p, minlength=sets.n))
    p_in, p_size = cache[prefix]
    chosen = members(shares)
    indicator, size = np.zeros(sets.n), np.zeros(sets.n)
    indicator[chosen], size[len(chosen) - 1] = 1., 1.
    for name, value in ((f'{prefix}.source_preferences', indicator - p_in), (f'{prefix}.size_preferences', size - p_size)):
        score[name] = score.get(name, 0.) + value
    if len(chosen) > 1:
        shapes = params[f'{prefix}.relative_share_shapes']
        alphas = [MIN_CONCENTRATION + softplus(shapes[i] + INITIAL_SHAPE) for i in chosen]
        total, gradient = digamma(sum(alphas)), np.zeros(sets.n)
        for i, alpha in zip(chosen, alphas):
            gradient[i] = (total - digamma(alpha) + math.log(shares[i])) * sigmoid(shapes[i] + INITIAL_SHAPE)
        name = f'{prefix}.relative_share_shapes'
        score[name] = score.get(name, 0.) + gradient


def draw_score(params, draw, score, cache, moments, split):
    mixture_score(DOMAIN_SETS, 'domains', params, draw['domains'], score, cache)
    for position, prefix, key in ((0, 'web', 'web'), (1, 'wikipedia', 'wiki')):
        if draw['domains'][position] is not None:
            mixture_score(LANGUAGE_SETS, prefix, params, draw[key], score, cache)
    s = VOCAB_GRID[draw['vocab_size'] - DESIGN['vocab_min']]
    score['vocab_preferences'] = score.get('vocab_preferences', 0.) + np.array([s - moments[0], s * s - moments[1]])
    indicator = np.zeros(len(SPLITS))
    indicator[SPLITS.index(draw['pretokenizer'])] = 1.
    score['split_logits'] = score.get('split_logits', 0.) + indicator - split


class Adam:
    """torch.optim.Adam(lr=1e-3), per parameter; a parameter with no gradient this update is skipped."""

    def __init__(self, params, lr=DESIGN['learning_rate'], betas=(.9, .999), eps=1e-8):
        self.params, self.lr, self.betas, self.eps = params, lr, betas, eps
        self.state = {name: dict(step=0, m=np.zeros(size), v=np.zeros(size)) for name, size in PARAMETERS.items()}

    def step(self, gradients):
        b1, b2 = self.betas
        for name, gradient in gradients.items():
            state = self.state[name]
            state['step'] += 1
            t = state['step']
            state['m'] = state['m'] + (gradient - state['m']) * (1 - b1)
            state['v'] = state['v'] * b2 + (1 - b2) * gradient * gradient
            denominator = np.sqrt(state['v']) / math.sqrt(1 - b2 ** t) + self.eps
            self.params[name] = self.params[name] - (self.lr / (1 - b1 ** t)) * state['m'] / denominator


def draw_of(row):
    return dict(domains=row['domains'], web=row['web'], wiki=row['wiki'], vocab_size=row['vocab_size'],
                pretokenizer=row['pretokenizer'])


def events_of(draw):
    """The draw's outcomes that the check against the policy's probabilities counts."""
    chosen = members(draw['domains'])
    return dict(one_domain=len(chosen) == 1, web_only=chosen == [0],
                web_only_ar=chosen == [0] and members(draw['web']) == [LANGUAGES.index('ar')],
                regex=draw['pretokenizer'] == 'regex')


def replay(updates, rejected, snapshots, block=1000):
    """Replay PolicyState.observe from zero parameters: loss = -advantage x the summed log-probability of every draw
    of the update (rejected ones included), one Adam step. Returns the largest difference from each saved snapshot,
    the final parameters and, per block of updates, the drawn outcomes against the probabilities that predict them."""
    params = zero_parameters()
    optimizer = Adam(params)
    extra = {}
    for item in rejected:
        extra.setdefault(item['step'], []).append(item['draw'])
    differences, checks = {}, []
    for row in updates:
        draws = extra.get(row['step'], []) + [draw_of(row)]
        cache, score = {}, {}
        moments = vocab_moments(params['vocab_preferences'])
        split = softmax(params['split_logits'])
        if (row['step'] - 1) % block == 0:
            checks.append(dict(first=row['step'], last=row['step'], draws=0,
                               **{f'{key}_{part}': 0. for key in ('one_domain', 'web_only', 'web_only_ar', 'regex')
                                  for part in ('expected', 'observed', 'variance')}))
        summary = describe_events(params, split)
        tally = checks[-1]
        tally['last'] = row['step']
        for draw in draws:
            draw_score(params, draw, score, cache, moments, split)
            tally['draws'] += 1
            for key, happened in events_of(draw).items():
                tally[f'{key}_expected'] += summary[key]
                tally[f'{key}_variance'] += summary[key] * (1 - summary[key])
                tally[f'{key}_observed'] += happened
        advantage = row['policy_advantage_bpb']
        optimizer.step({name: -advantage * value for name, value in score.items()})
        params = optimizer.params
        key = str(row['step'])
        if key in snapshots:
            differences[row['step']] = max(float(np.max(np.abs(params[name] - np.array(snapshots[key][name]))))
                                           for name in PARAMETERS)
    for tally in checks:
        for key in ('one_domain', 'web_only', 'web_only_ar', 'regex'):
            spread = math.sqrt(tally.pop(f'{key}_variance'))
            tally[f'{key}_z'] = (tally[f'{key}_observed'] - tally[f'{key}_expected']) / spread if spread else 0.
    return dict(differences=differences, params={name: value.tolist() for name, value in params.items()},
                adam_steps={name: state['step'] for name, state in optimizer.state.items()}, checks=checks)


def proposal_check(checks, least=CONSTANTS['normal_least_expected']):
    """Observed against predicted draw counts, over the block and event cells where the normal approximation holds
    (at least `least` expected draws with and without the event); cells where an event expected less than 0.1 times
    happened are listed."""
    events = ('one_domain', 'web_only', 'web_only_ar', 'regex')
    usable = [(row, key) for row in checks for key in events
              if row[f'{key}_expected'] >= least and row['draws'] - row[f'{key}_expected'] >= least]
    rare = [dict(first=row['first'], last=row['last'], event=key, expected=row[f'{key}_expected'],
                 observed=row[f'{key}_observed']) for row in checks for key in events
            if row[f'{key}_observed'] >= 1 and row[f'{key}_expected'] < .1]
    return dict(cells=len(usable), largest_z=max(abs(row[f'{key}_z']) for row, key in usable), least_expected=least,
                rare_drawn=rare)


def describe_events(params, split):
    domains = DOMAIN_SETS.probabilities(params['domains.source_preferences'], params['domains.size_preferences'])
    web = LANGUAGE_SETS.probabilities(params['web.source_preferences'], params['web.size_preferences'])
    web_only = float(domains[DOMAIN_SETS.index([0])])
    return dict(one_domain=float(domains[DOMAIN_SETS.sizes == 1].sum()), web_only=web_only,
                web_only_ar=web_only * float(web[LANGUAGE_SETS.index([LANGUAGES.index('ar')])]), regex=float(split[0]))


# ---------------------------------------------------------------------------------------------------------- data
INTEGERS = {'step', 'vocab_size', 'scored_bytes', 'scored_tokens', 'total_prefix_bytes', 'maximum_positions',
            'rejected_examples', 'truncated_forms', 'rejected_draws'}


def read_updates(path):
    with gzip.open(path, 'rt', newline='') as stream:
        rows = []
        for raw in csv.DictReader(stream):
            row = {key: (value if key == 'pretokenizer' else None if value == '' else int(value) if key in INTEGERS
                         else float(value)) for key, value in raw.items()}
            row['domains'] = [row.pop(f'd_{name}') for name in DOMAINS]
            row['web'] = [row.pop(f'web_{name}') for name in LANGUAGES]
            row['wiki'] = [row.pop(f'wiki_{name}') for name in LANGUAGES]
            rows.append(enrich(row))
    if [row['step'] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError('The updates are not 1..N once each and in order')
    return rows


def kind(row):
    """web-<language> if web is the only domain drawn and one language has at least 0.9 of it; web-mixed for other
    web-only draws; one-other for exactly one other domain; multi for two or more domains."""
    chosen = [DOMAINS[i] for i in members(row['domains']) if row['domains'][i] > 0]
    if chosen == ['web']:
        shares = {LANGUAGES[i]: row['web'][i] for i in members(row['web'])}
        lead = max(shares, key=shares.get)
        return f'web-{lead}' if shares[lead] >= CONSTANTS['kind_share'] else 'web-mixed'
    return 'one-other' if len(chosen) == 1 else 'multi'


def enrich(row):
    row['kind'] = kind(row)
    row['regret_per_example'] = (row['transferred_nats'] - row['canonical_nats']) / EXAMPLES
    row['bytes_per_example'] = row['scored_bytes'] / EXAMPLES
    row['own_bpb'] = row['canonical_nats'] / (row['scored_bytes'] * LN2)
    row['raw_bpb'] = row['transferred_nats'] / (row['scored_bytes'] * LN2)
    return row


def read_draws(path):
    out = []
    for item in json.loads(path.read_text()):
        settings, languages = item['settings'], item['settings']['language_mix']
        out.append(dict(step=item['step'], reason=item['reason'], draw=dict(
            domains=[settings['mixture'].get(name) for name in DOMAINS],
            web=[languages.get('web', {}).get(name) for name in LANGUAGES],
            wiki=[languages.get('wikipedia', {}).get(name) for name in LANGUAGES],
            vocab_size=settings['vocab_size'], pretokenizer=settings['pretokenizer'])))
    return out


def load(data):
    read = lambda name: json.loads((data / name).read_text())
    with (data / 'checkpoints.csv').open(newline='') as stream:
        checkpoints = [dict(row, step=int(row['step']), files=int(row['files']), bytes=int(row['bytes']))
                       for row in csv.DictReader(stream)]
    return dict(updates=read_updates(data / 'updates.csv.gz'), rejected=read_draws(data / 'rejected.json'),
                milestones=read('milestones.json'), policy=read('policy.json'), checkpoints=checkpoints,
                receipts=read('receipts.json'), jobs=read('jobs.json'), pilot=read('pilot.json'), source=read('source.json'))


# ---------------------------------------------------------------------------------------------------------- statistics
def mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def sd(values):
    values = list(values)
    m = mean(values)
    return math.sqrt(math.fsum((x - m) ** 2 for x in values) / (len(values) - 1))


def ols(columns, y):
    """Least squares with an intercept: coefficients, standard errors and R^2."""
    X = np.column_stack([np.ones(len(y))] + [np.asarray(column, float) for column in columns])
    y = np.asarray(y, float)
    with np.errstate(all='ignore'):
        beta = np.linalg.solve(X.T @ X, X.T @ y)
        residual = y - X @ beta
        covariance = residual @ residual / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)
        r2 = 1 - residual @ residual / ((y - y.mean()) @ (y - y.mean()))
    if not np.all(np.isfinite(beta)) or not np.isfinite(r2):
        raise ValueError('Nonfinite regression')
    return [float(b) for b in beta], [float(s) for s in np.sqrt(np.diag(covariance))], float(r2)


def window(updates, span):
    first, last = span
    return updates[first - 1:last]


def blocks(updates, size):
    return [(first, min(first + size - 1, len(updates)), updates[first - 1:first - 1 + size])
            for first in range(1, len(updates) + 1, size)]


def share(rows, test):
    return sum(1 for row in rows if test(row)) / len(rows)


def is_narrow(row):
    return row['kind'] in NARROW


def other_web(row):
    return row['kind'].startswith('web-') and not is_narrow(row)


def block_row(first, last, rows):
    return dict(first=first, last=last, updates=len(rows), regret_per_byte=mean(r['gap_bpb'] for r in rows),
                regret_per_example=mean(r['regret_per_example'] for r in rows),
                bytes_per_example=mean(r['bytes_per_example'] for r in rows), own_bpb=mean(r['own_bpb'] for r in rows),
                **{f'share_{name}': share(rows, lambda r, name=name: r['kind'] == name) for name in NARROW},
                share_other_web=share(rows, other_web), share_one_other=share(rows, lambda r: r['kind'] == 'one-other'),
                share_multi=share(rows, lambda r: r['kind'] == 'multi'),
                share_one_domain=share(rows, lambda r: r['kind'] != 'multi'),
                share_web_only=share(rows, lambda r: r['kind'].startswith('web-')), share_narrow=share(rows, is_narrow),
                share_regex=share(rows, lambda r: r['pretokenizer'] == 'regex'),
                share_no_regex=share(rows, lambda r: r['pretokenizer'] == 'no-regex'),
                mean_vocab=mean(r['vocab_size'] for r in rows),
                narrow_advantage=mean(r['policy_advantage_bpb'] for r in rows if is_narrow(r)))


def kind_rows(updates, size=2000):
    out = []
    for first, last, rows in blocks(updates, size):
        for name in KINDS:
            group = [r for r in rows if r['kind'] == name]
            if group:
                out.append(dict(first=first, last=last, kind=name, proposals=len(group),
                                regret_per_byte=mean(r['gap_bpb'] for r in group),
                                regret_per_example=mean(r['regret_per_example'] for r in group),
                                bytes_per_example=mean(r['bytes_per_example'] for r in group),
                                own_bpb=mean(r['own_bpb'] for r in group), lexical_loss=mean(r['lexical_loss'] for r in group),
                                mean_vocab=mean(r['vocab_size'] for r in group),
                                arhiru_share=mean(sum(r['web'][LANGUAGES.index(l)] or 0. for l in ('ar', 'hi', 'ru'))
                                                  for r in group) if name == 'web-mixed' else None))
    return out


def decomposition(updates, before, after):
    """Change in mean regret per byte, split into a mix part (the change in kind shares) and a within-kind part (the
    changes in the kind means), in three weightings that each add up to the change: 'mix'/'within' weight the share
    changes by the earlier kind means and the mean changes by the later shares; 'reverse_*' the other way round;
    'symmetric_*' by the averages of the two (the midpoint split)."""
    early, late = window(updates, before), window(updates, after)
    groups = lambda rows: {name: [r['gap_bpb'] for r in rows if r['kind'] == name] for name in KINDS}
    a, b = groups(early), groups(late)
    parts = dict(mix=0., within=0., reverse_mix=0., reverse_within=0., symmetric_mix=0., symmetric_within=0.)
    for name in KINDS:
        wa, wb = len(a[name]) / len(early), len(b[name]) / len(late)
        ma = mean(a[name]) if a[name] else mean(b[name]) if b[name] else 0.
        mb = mean(b[name]) if b[name] else ma
        parts['mix'] += (wb - wa) * ma
        parts['within'] += wb * (mb - ma)
        parts['reverse_mix'] += (wb - wa) * mb
        parts['reverse_within'] += wa * (mb - ma)
        parts['symmetric_mix'] += (wb - wa) * (ma + mb) / 2
        parts['symmetric_within'] += (wa + wb) / 2 * (mb - ma)
    first, second = mean(r['gap_bpb'] for r in early), mean(r['gap_bpb'] for r in late)
    return dict(before=list(before), after=list(after), mean_before=first, mean_after=second, change=second - first,
                **parts, mix_only=first + parts['mix'], kinds_missing_before=[n for n in KINDS if b[n] and not a[n]])


def baseline_check(updates):
    """The largest difference between each logged advantage and the reward minus the EMA baseline (decay 0.99) of the
    earlier rewards, as PolicyState.observe computes it: the baseline starts at the first reward, whose advantage is 0,
    then becomes .99 x baseline + .01 x reward."""
    baseline, worst = None, 0.
    for row in updates:
        expected = 0. if baseline is None else row['gap_bpb'] - baseline
        worst = max(worst, abs(expected - row['policy_advantage_bpb']))
        baseline = row['gap_bpb'] if baseline is None else .99 * baseline + .01 * row['gap_bpb']
    return worst


def span_ratio(updates, span):
    rows = window(updates, span)
    narrow, other = [r for r in rows if is_narrow(r)], [r for r in rows if r['kind'] == 'one-other']
    per_byte = mean(r['gap_bpb'] for r in narrow) / mean(r['gap_bpb'] for r in other)
    per_example = mean(r['regret_per_example'] for r in narrow) / mean(r['regret_per_example'] for r in other)
    fewer = mean(r['bytes_per_example'] for r in other) / mean(r['bytes_per_example'] for r in narrow)
    return dict(first=span[0], last=span[1], narrow=len(narrow), one_other=len(other), per_byte=per_byte,
                per_example=per_example, fewer_bytes=fewer, bytes_share_of_log_ratio=math.log(fewer) / math.log(per_byte))


def outside_blocks(updates, size=2000):
    out = []
    for first, last, rows in blocks(updates, size):
        group = [r['gap_bpb'] for r in rows if r['kind'] in ('one-other', 'multi')]
        out.append(dict(first=first, last=last, proposals=len(group), regret_per_byte=mean(group)))
    return out


def kind_trends(updates, after=8000):
    """Per kind, the slope of regret per byte on the update number after update `after`, per 1,000 updates."""
    out = {}
    for name in KINDS:
        group = [r for r in updates[after:] if r['kind'] == name]
        beta, se, _ = ols([[r['step'] / 1000 for r in group]], [r['gap_bpb'] for r in group])
        out[name] = dict(proposals=len(group), slope_per_1000=beta[1], se=se[1])
    return out


def moving_average(values, size=WINDOW):
    """Centred mean over full windows only."""
    half, total = size // 2, math.fsum(values[:size])
    xs, ys = [half + .5], [total / size]
    for end in range(size, len(values)):
        total += values[end] - values[end - size]
        xs.append(end - half + 1.5)
        ys.append(total / size)
    return xs, ys


# ---------------------------------------------------------------------------------------------------------- analysis
def describe_settings(settings):
    mixture = settings['mixture']
    chosen = [name for name in DOMAINS if mixture.get(name, 0) > 0]
    if len(chosen) == 1:
        languages = settings.get('language_mix', {}).get(chosen[0], {})
        lead = max(languages, key=languages.get) if languages else None
        if lead and languages[lead] >= CONSTANTS['kind_share']:
            return f'{NAMES[lead]} {chosen[0]} text only'
        return f'{chosen[0]} text only'
    return f'a mix of {len(chosen)} domains'


def milestone_analysis(milestones):
    rows = []
    for entry in milestones:
        own = {name: entry['heldout']['domain_bpb'][name] - entry['heldout_domain_gaps'][name]
               for name in sorted(entry['heldout_domain_gaps'])}
        winner = entry['winner']
        rows.append(dict(update=entry['prefix'], winner_update=winner['step'], winner=describe_settings(winner['settings']),
                         vocab=winner['settings']['vocab_size'], split=winner['settings']['pretokenizer'],
                         training_gap=winner['gap_bpb'], heldout_gap=entry['heldout_gap_bpb'],
                         own_bpb=entry['heldout_canonical_bpb'], winner_bpb=entry['heldout_raw_bpb'], own_by_domain=own,
                         tokenizer=winner['tokenizer_sha256'],
                         tokens_per_prefix_byte=entry['heldout']['tokens_per_prefix_byte']))
    by = {row['update']: row for row in rows}
    groups = {}
    for row in rows:
        groups.setdefault(row['winner_update'], []).append(row)
    long_lived = {update: group for update, group in groups.items() if len(group) >= 3}
    trends = {}
    for update, group in long_lived.items():
        (_, slope), (_, slope_se), _ = ols([[row['update'] / 1000 for row in group]], [row['heldout_gap'] for row in group]) \
            if len(group) > 2 else ((0, 0), (0, 0), 0)
        trends[str(update)] = dict(first=group[0]['update'], last=group[-1]['update'], gap_first=group[0]['heldout_gap'],
                                   gap_last=group[-1]['heldout_gap'], slope_per_1000=slope, slope_se=slope_se,
                                   winner=group[0]['winner'], vocab=group[0]['vocab'], split=group[0]['split'])
    first, last = rows[0], rows[-1]
    since = [row for row in rows if row['update'] >= 4000]
    domains = list(first['own_by_domain'])
    legal = 'legal-en'
    low = min(rows, key=lambda row: row['own_by_domain'][legal])
    others = {name: last['own_by_domain'][name] - first['own_by_domain'][name] for name in domains if name != legal}
    english = ('code', 'legal-en', 'math-en', 'medical-en', 'web-en')
    narrow_winners = {}
    for update in long_lived:
        row = groups[update][0]
        own_language = 'web-ar' if 'Arabic' in row['winner'] else 'web-hi' if 'Hindi' in row['winner'] else None
        if own_language:
            narrow_winners[str(update)] = dict(english=[min(row['tokens_per_prefix_byte'][n] for n in english),
                                                        max(row['tokens_per_prefix_byte'][n] for n in english)],
                                               own_language=own_language,
                                               own=row['tokens_per_prefix_byte'][own_language])
    broad = [row for row in rows if row['winner'].startswith('a mix')]
    last_broad = max(row['update'] for row in broad) if broad else None
    return dict(rows=rows, tokenizers=len({row['tokenizer'] for row in rows}), last_broad=last_broad, trends=trends,
                own_first=first['own_bpb'], own_at_4000=by[4000]['own_bpb'], own_since_4000=[min(r['own_bpb'] for r in since),
                                                                                         max(r['own_bpb'] for r in since)],
                legal=dict(first=first['own_by_domain'][legal], low=low['own_by_domain'][legal], low_update=low['update'],
                           at_5000=by[5000]['own_by_domain'][legal], last=last['own_by_domain'][legal],
                           rise_since_5000=last['own_by_domain'][legal] - by[5000]['own_by_domain'][legal]),
                others_largest_change=max(abs(value) for value in others.values()),
                others_change=others, narrow_winners=narrow_winners, last=last['update'])


CHOICES = ('one_domain', 'web_given_one_domain', 'one_language', 'arabic_given_one_language')


NARROW_SHARES = ('arabic_given_one_language', 'hindi_given_one_language', 'russian_given_one_language')


def choice_factors(row):
    """P(web only, Arabic only) as the product of four choices, from one row of the policy timeline. Hindi's and
    Russian's shares of the single-language draws are kept beside Arabic's."""
    single = row['p_web_only'] * row['p_web_one_language']
    return dict(update=row['update'], one_domain=row['p_one_domain'],
                web_given_one_domain=row['p_web_only'] / row['p_one_domain'], one_language=row['p_web_one_language'],
                arabic_given_one_language=row['p_web_only_ar'] / single,
                hindi_given_one_language=row['p_web_only_hi'] / single,
                russian_given_one_language=row['p_web_only_ru'] / single)


def choice_analysis(timeline):
    """The four choices at every save, the save by which each had doubled, and the last save through which web's share
    of the single-domain draws had not risen above its start."""
    rows = [choice_factors(row) for row in timeline]
    start = rows[0]
    doubled = {name: next((row['update'] for row in rows if row[name] >= 2 * start[name]), None) for name in CHOICES}
    above = next((i for i, row in enumerate(rows)
                  if row['web_given_one_domain'] > start['web_given_one_domain'] * (1 + 1e-9)), None)
    not_above_until = rows[above - 1]['update'] if above else None
    order = [doubled[name] for name in ('one_domain', 'one_language', 'web_given_one_domain', 'arabic_given_one_language')]
    # The README says: they doubled in this order, and web's share first stayed at or below its start.
    if None in order or any(earlier >= later for earlier, later in zip(order, order[1:])) or not not_above_until:
        raise ValueError('The four choices no longer rise in the order the README says')
    at = {row['update']: row for row in rows}
    # The README says: at the 9,000 save the three narrow languages' shares were level, and Arabic's led at 12,000.
    if 9000 in at and 12000 in at and not (
            max(at[9000][name] for name in NARROW_SHARES) - min(at[9000][name] for name in NARROW_SHARES) < .01
            and at[12000][NARROW_SHARES[0]] > max(at[12000][name] for name in NARROW_SHARES[1:])):
        raise ValueError('Arabic, Hindi and Russian no longer part ways as the README says')
    return dict(rows=rows, start={name: start[name] for name in CHOICES}, doubled=doubled,
                web_share_not_above_start_until=not_above_until)


def advantage_difference(first, second):
    """Mean advantage of the first group of updates minus the second's, its standard error, and the group sizes."""
    if min(len(first), len(second)) < 2:
        raise ValueError('A group of the signal table has fewer than two draws')
    a, b = (np.array([r['policy_advantage_bpb'] for r in group], float) for group in (first, second))
    return dict(difference=float(a.mean() - b.mean()),
                standard_error=float(math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))), proposals=[len(a), len(b)])


def signal_analysis(updates):
    """Which draws paid more for each choice, in the windows the README names: draws with web against draws without
    it, by number of domains; one web language against several, and a single Arabic, Hindi or Russian against another
    single language, in proposals from web alone and in proposals with other domains too; Arabic alone against Hindi
    or Russian alone; and all eight web languages against fewer in proposals with other domains."""
    drawn = lambda shares: [i for i in members(shares) if shares[i] > 0]
    web = DOMAINS.index('web')
    arabic, hindi, russian = (LANGUAGES.index(name) for name in ('ar', 'hi', 'ru'))
    first, last = CONSTANTS['signal_domain_updates']
    early = [dict(r, chosen=drawn(r['domains'])) for r in updates if first <= r['step'] <= last]
    domain_rows = []
    for label, low, high in (('one domain', 1, 1), ('two to four domains', 2, 4), ('five to eight domains', 5, 8)):
        group = [r for r in early if low <= len(r['chosen']) <= high]
        domain_rows.append(dict(draws=label, **advantage_difference([r for r in group if web in r['chosen']],
                                                                    [r for r in group if web not in r['chosen']])))
    has_web = lambda r: r['domains'][web] is not None and r['domains'][web] > 0
    first_l, last_l = CONSTANTS['signal_language_updates']
    with_web = [dict(r, chosen=drawn(r['domains']), languages=drawn(r['web'])) for r in updates
                if first_l <= r['step'] <= last_l and has_web(r)]
    language_rows = []
    for label, alone in (('web alone', True), ('web and other domains', False)):
        group = [r for r in with_web if (r['chosen'] == [web]) == alone]
        single = [r for r in group if len(r['languages']) == 1]
        language_rows.append(dict(
            proposals_from=label,
            one_language=advantage_difference(single, [r for r in group if len(r['languages']) > 1]),
            narrow_three=advantage_difference([r for r in single if r['languages'][0] in (arabic, hindi, russian)],
                                              [r for r in single if r['languages'][0] not in (arabic, hindi, russian)])))
    alone_single = [r for r in with_web if r['chosen'] == [web] and len(r['languages']) == 1]
    arabic_against_two = advantage_difference([r for r in alone_single if r['languages'] == [arabic]],
                                              [r for r in alone_single if r['languages'][0] in (hindi, russian)])
    first_f, last_f = CONSTANTS['signal_full_set_updates']
    mixed = [dict(r, languages=drawn(r['web'])) for r in updates
             if first_f <= r['step'] <= last_f and has_web(r) and len(drawn(r['domains'])) > 1]
    full_set = advantage_difference([r for r in mixed if len(r['languages']) == len(LANGUAGES)],
                                    [r for r in mixed if len(r['languages']) < len(LANGUAGES)])
    more = lambda d: d['difference'] > 2 * d['standard_error']
    less = lambda d: d['difference'] < -2 * d['standard_error']
    # The README says: web paid more only in single-domain draws and slightly less in draws of five to eight domains;
    # the language choices paid more only in web-alone proposals; Arabic did not pay clearly more or less than Hindi
    # or Russian; and all eight web languages paid less than fewer in proposals with other domains.
    if not (more(domain_rows[0]) and not more(domain_rows[1]) and less(domain_rows[2])
            and more(language_rows[0]['one_language']) and more(language_rows[0]['narrow_three'])
            and not more(language_rows[1]['one_language']) and not more(language_rows[1]['narrow_three'])
            and not more(arabic_against_two) and not less(arabic_against_two) and less(full_set)):
        raise ValueError('The reward signal no longer comes from where the README says')
    single_domain = lambda r: len(drawn(r['domains'])) == 1
    narrow_draw = lambda r: drawn(r['domains']) == [web] and len(drawn(r['web'])) == 1
    spans = lambda test, bounds: [dict(first=low, last=high,
                                       proposals=sum(1 for r in updates if low <= r['step'] <= high and test(r)))
                                  for low, high in bounds]
    return dict(domain=dict(first=first, last=last, rows=domain_rows),
                language=dict(first=first_l, last=last_l, rows=language_rows, arabic_against_two=arabic_against_two),
                full_set=dict(first=first_f, last=last_f, **full_set),
                single_domain_proposals=spans(single_domain, [(1, 1000), (last - 999, last)]),
                web_alone_one_language_proposals=spans(narrow_draw, [(1, 5000), (5001, last_l), (last_l + 1, last_l + 1000)]))


def policy_analysis(policy, updates, rejected):
    steps = sorted(int(step) for step in policy['snapshots'])
    timeline = [dict(update=0, **describe(zero_parameters()))]
    timeline += [dict(update=step, **describe({k: np.array(v) for k, v in policy['snapshots'][str(step)].items()}))
                 for step in steps]
    for row in timeline:
        row['ln_p_web_only_ar'] = math.log(row['p_web_only_ar'])
    if any(later['p_web_only_ar'] <= earlier['p_web_only_ar'] for earlier, later in zip(timeline, timeline[1:])):
        raise ValueError('P(web only, Arabic only) no longer rises at every save, as the README says')
    unfinished = describe({k: np.array(v) for k, v in policy['unfinished_save'].items()}) if policy['unfinished_save'] else None
    first_at = lambda key, level: next((row['update'] for row in timeline if row[key] >= level), None)
    low = min(timeline[1:], key=lambda row: row['p_web_in'])
    web_steps = {r['step'] for r in updates if r['domains'][0] is not None}
    web_steps |= {item['step'] for item in rejected if item['draw']['domains'][0] is not None}
    web_updates = {f'{first}-{last}': sum(1 for r in rows if r['step'] in web_steps)
                   for first, last, rows in blocks(updates, 1000)}
    final = timeline[-1]
    peak = lambda key: max(timeline, key=lambda row: row[key])
    singles = ('p_web_only_ar', 'p_web_only_hi', 'p_web_only_ru')
    # The last save up to which the three single-language web probabilities stay within 10% of each other.
    together_until = 0
    for row in timeline:
        if max(row[key] for key in singles) >= 1.1 * min(row[key] for key in singles):
            break
        together_until = row['update']
    return dict(timeline=timeline, unfinished=unfinished, start=timeline[0], choices=choice_analysis(timeline),
                signal=signal_analysis(updates),
                singles=dict(together_until=together_until,
                             peaks={key[-2:]: dict(update=peak(key)['update'], value=peak(key)[key]) for key in singles}),
                crossings=dict(ar_1=first_at('p_web_only_ar', .01), ar_10=first_at('p_web_only_ar', .1),
                               one_domain_50=first_at('p_one_domain', .5)),
                web_in_low=dict(update=low['update'], value=low['p_web_in']), updates_drawing_web=web_updates,
                concentrations=dict(update=final['update'],
                                    domains=[min(final['domain_concentrations']), max(final['domain_concentrations'])],
                                    web=[min(final['web_concentrations']), max(final['web_concentrations'])]))


def noise_analysis(updates):
    early = updates[:2000]
    gaps = [r['gap_bpb'] for r in early]

    def features(r):
        web = r['domains'][0] or 0.
        arhiru = sum(r['web'][LANGUAGES.index(l)] or 0. for l in ('ar', 'hi', 'ru'))
        return [len(members(r['domains'])), web, web * arhiru, r['vocab_size'] / 1e4,
                float(r['pretokenizer'] == 'regex'), float(r['pretokenizer'] == 'no-regex')]
    table = [features(r) for r in early]
    columns = [[row[i] for row in table] for i in range(6)]
    batch = [[r['own_bpb'] for r in early], [r['bytes_per_example'] for r in early]]
    settings_r2 = ols(columns, gaps)[2]
    regex_r2 = ols([columns[4]], gaps)[2]
    batch_r2 = ols(batch, gaps)[2]
    raw_batch_r2 = ols(batch, [r['raw_bpb'] for r in early])[2]
    by_split = {name: mean(r['gap_bpb'] for r in early if r['pretokenizer'] == name) for name in SPLITS}
    late = window(updates, LATE2)
    groups = []
    for name, split in (('web-ar', 'no-regex'), ('web-ar', 'line256'), ('web-hi', 'no-regex'), ('web-ru', 'no-regex')):
        group = [r for r in late if r['kind'] == name and r['pretokenizer'] == split]
        middle = sorted(r['vocab_size'] for r in group)[len(group) // 2]
        group = [r for r in group if abs(r['vocab_size'] - middle) <= CONSTANTS['vocab_band']]
        groups.append(dict(kind=name, split=split, proposals=len(group), sd=sd(r['gap_bpb'] for r in group)))
    ar = [r['gap_bpb'] for r in late if r['kind'] == 'web-ar']
    hi = [r['gap_bpb'] for r in late if r['kind'] == 'web-hi']
    difference = mean(ar) - mean(hi)
    narrow_early = [r for r in updates[:8000] if is_narrow(r)]
    # Proposals of each kind for the raw (unmatched) difference of the two means to reach 2 standard errors:
    # 4 (s_ar^2 + s_hi^2) / d^2, with web-ar's standard deviation for both kinds or with each kind's own.
    return dict(early=dict(updates=len(early), sd=sd(gaps), features=len(columns), settings_r2=settings_r2, regex_r2=regex_r2, batch_r2=batch_r2,
                           feature_names=['number of domains', 'web share', 'web share x the Arabic, Hindi and Russian '
                                          'share of web', 'vocabulary size', 'regex rule', 'no-regex rule'],
                           raw_bpb_batch_r2=raw_batch_r2, by_split=by_split,
                           regex_effect=by_split['regex'] - mean(r['gap_bpb'] for r in early if r['pretokenizer'] != 'regex')),
                late=dict(first=LATE2[0], last=LATE2[1], groups=groups, sd_range=[min(g['sd'] for g in groups),
                                                                                    max(g['sd'] for g in groups)],
                          ar_minus_hi=difference, ar=len(ar), hi=len(hi), ar_sd=sd(ar), hi_sd=sd(hi),
                          samples_for_two_se=8 * sd(ar) ** 2 / difference ** 2,
                          samples_for_two_se_each_sd=4 * (sd(ar) ** 2 + sd(hi) ** 2) / difference ** 2),
                narrow_effect=mean(r['gap_bpb'] for r in narrow_early) - mean(r['gap_bpb'] for r in updates[:8000]))


def analyze(d):
    updates, source, jobs = d['updates'], d['source'], d['jobs']
    last = len(updates)
    checks = source['train_checks']
    if (checks['updates'], checks['last']) != (last, last) or source['ending']['last_update'] != last:
        raise ValueError('data/ disagrees with itself on the last update')
    replayed = replay(updates, d['rejected'], d['policy']['snapshots'])
    advantage_difference = baseline_check(updates)
    if advantage_difference > 1e-12:
        raise ValueError('The logged advantages are not the reward minus the EMA baseline; the README says they are')
    snapshot_steps = sorted(int(step) for step in d['policy']['snapshots'])
    if sorted(replayed['differences']) != snapshot_steps:
        raise ValueError('Not every snapshot was compared')
    unfinished = d['policy']['unfinished_save']
    unfinished_difference = (max(abs(a - b) for name in PARAMETERS for a, b in zip(replayed['params'][name], unfinished[name]))
                             if unfinished else None)
    if max(replayed['differences'].values()) >= 1e-14 or (unfinished_difference or 0.) >= 1e-14:
        raise ValueError('The replay no longer reproduces the saved parameters to within 1e-14; the README says it does')
    by500, by1000 = [block_row(*b) for b in blocks(updates, 500)], [block_row(*b) for b in blocks(updates, 1000)]
    by2000 = [block_row(*b) for b in blocks(updates, 2000)]
    at = {(row['first'], row['last']): row for row in by500 + by1000 + by2000}
    rows_at = lambda span: block_row(span[0], span[1], window(updates, span))
    late, late2 = rows_at(LATE), rows_at(LATE2)
    gaps = [r['gap_bpb'] for r in updates]
    highest = max(updates, key=lambda r: r['gap_bpb'])
    _, average = moving_average(gaps)
    kinds = kind_rows(updates)
    trends = kind_trends(updates)
    single_web = [name for name in KINDS if name.startswith('web-') and name not in NARROW and name != 'web-mixed']
    if (any(trends[name]['slope_per_1000'] > 2 * trends[name]['se'] for name in single_web)
            or any(trends[name]['slope_per_1000'] >= 0 for name in NARROW)
            or trends['web-mixed']['slope_per_1000'] <= 0):
        raise ValueError('The by-kind paragraph no longer describes the trends')
    narrow_slopes = []
    for name in NARROW:
        group = [r for r in updates[9000:] if r['kind'] == name]
        purity = [max(x for x in r['web'] if x is not None) for r in group]
        beta, se, _ = ols([[r['step'] / 1000 for r in group], [r['vocab_size'] / 1e4 for r in group],
                           [float(r['pretokenizer'] == 'no-regex') for r in group],
                           [float(r['pretokenizer'] == 'line256') for r in group], purity], [r['gap_bpb'] for r in group])
        narrow_slopes.append(dict(kind=name, proposals=len(group), slope_per_1000=beta[1], se=se[1]))
    if not all(row['slope_per_1000'] + 2 * row['se'] < 0 for row in narrow_slopes):
        raise ValueError('The narrow kinds no longer improve at matched settings; the README says they do')
    fixed = lambda span: [r for r in window(updates, span)
                          if r['kind'] == 'web-ar' and r['vocab_size'] >= CONSTANTS['large_vocab']]
    web_ar_fixed = [dict(first=span[0], last=span[1], proposals=len(fixed(span)),
                         regret_per_example=mean(r['regret_per_example'] for r in fixed(span)))
                    for span in ((10001, 11000), BRIEF_LATE, LATE)]
    within_kind = []
    for name in NARROW + ('one-other',):
        group = [r for r in updates[13000:] if r['kind'] == name]
        beta, se, _ = ols([[r['bytes_per_example'] / 10 for r in group]], [r['regret_per_example'] for r in group])
        within_kind.append(dict(kind=name, proposals=len(group), nats_per_10_bytes=beta[1], se=se[1]))
    if any(row['nats_per_10_bytes'] > 2 * row['se'] for row in within_kind):
        raise ValueError('Within a kind regret per example now rises with bytes; the README says it does not')
    outside = [r for r in updates[8000:] if r['kind'] in ('one-other', 'multi')]
    group_of = lambda r: 'multi' if r['kind'] == 'multi' else DOMAINS[members(r['domains'])[0]]
    labels = sorted({group_of(r) for r in outside})
    columns = [[r['step'] / 1000 for r in outside], [r['vocab_size'] / 1e4 for r in outside],
               [float(r['pretokenizer'] == 'no-regex') for r in outside], [float(r['pretokenizer'] == 'line256') for r in outside]]
    columns += [[float(group_of(r) == label) for r in outside] for label in labels[1:]]
    beta, se, _ = ols(columns, [r['gap_bpb'] for r in outside])
    raw_beta, raw_se, _ = ols(columns[:1], [r['gap_bpb'] for r in outside])
    if not beta[1] > 2 * se[1]:
        raise ValueError('Regret per byte outside the niche no longer rises at matched settings; the README says it does')
    lexical = []
    for first, end, rows in blocks(updates, 1000):
        entry = dict(first=first, last=end)
        for name in ('one-other', 'web-ar'):
            group = [r['lexical_loss'] for r in rows if r['kind'] == name]
            entry[name] = dict(proposals=len(group), lexical_loss=mean(group))
        lexical.append(entry)
    trough = min((row for row in lexical if row['one-other']['proposals'] >= 30), key=lambda row: row['one-other']['lexical_loss'])
    milestones = milestone_analysis(d['milestones'])
    policy = policy_analysis(d['policy'], updates, d['rejected'])
    noise = noise_analysis(updates)
    pilot = d['pilot']['frozen_direct_policy']
    canonical = [r['own_bpb'] for r in updates]
    by_milestone = {row['update']: row for row in milestones['rows']}
    pilot_rows = []
    for item in pilot['milestones']:
        prefix, update = item['prefix'], item['winner_step']
        first = canonical[:prefix]
        pilot_rows.append(dict(prefix=prefix, pilot_update=update, pilot_gap=item['heldout_gap_bpb'],
                               rank=sorted(first, reverse=True).index(canonical[update - 1]) + 1,
                               own_bpb=canonical[update - 1], kind=updates[update - 1]['kind'],
                               run_gap=by_milestone[prefix]['heldout_gap'] if prefix in by_milestone else None))
    top_share = lambda r: max(x for x in r['domains'] if x is not None)
    math_only = [r for r in updates if members(r['domains']) == [DOMAINS.index('math')]]
    narrow_early = [r for r in updates[:8000] if is_narrow(r)]
    late_one_other = [r for r in window(updates, LATE2) if r['kind'] == 'one-other']
    late_narrow = [r for r in window(updates, LATE2) if is_narrow(r)]
    snapshots = {row['update']: row for row in policy['timeline']}
    previous = snapshot_steps[-2] if len(snapshot_steps) > 1 else 0
    broad = [r for r in updates if r['kind'] in ('one-other', 'multi')]
    tokens_per_byte = math.fsum(r['scored_tokens'] for r in broad) / math.fsum(r['scored_bytes'] for r in broad)
    run = next(job for job in jobs['jobs'] if job['part'].startswith('The run'))
    checkpoints = d['checkpoints']
    published = [row for row in checkpoints if row['published'] == 'yes']
    full = [row['step'] for row in checkpoints if row['kind'] == 'full_restart_checkpoint']
    verified = [(row['verified_at_utc'], row['commit']) for row in published]
    verified += [(item['verified_at_utc'], item['commit']) for item in d['receipts']['other_items']
                 if item.get('verified_at_utc') and item.get('commit')]
    latest_commit = max(verified)[1] if verified else None
    decomposed = [decomposition(updates, EARLY, BRIEF_LATE), decomposition(updates, EARLY, LATE)]
    if not all(row['symmetric_mix'] > row['change'] > 0 > row['symmetric_within'] and row['within'] < 0 < row['reverse_within']
               for row in decomposed):
        raise ValueError('The decomposition no longer reads as the README says')
    return dict(
        design=DESIGN, constants=CONSTANTS, planned=PLANNED, windows=dict(late=list(LATE), late2=list(LATE2), early=list(EARLY),
                                                     brief_late=list(BRIEF_LATE)),
        run=dict(updates=last, missing=PLANNED - last, rejected_draws=len(d['rejected']),
                 seconds_per_update=run['elapsed_seconds'] / last, mean_logged_seconds=mean(r['step_seconds'] for r in updates),
                 rejected_examples=sum(r['rejected_examples'] for r in updates),
                 updates_with_rejected_examples=sum(1 for r in updates if r['rejected_examples']),
                 first_rejected_example=next((r['step'] for r in updates if r['rejected_examples']), None),
                 rejected_example_updates=[r['step'] for r in updates if r['rejected_examples']],
                 at_128_positions=sum(1 for r in updates if r['maximum_positions'] == 128)),
        checkpoints=dict(folders=len(checkpoints), full_restarts=full, latest_full=max(full), published=len(published),
                         published_steps=[row['step'] for row in published],
                         unpublished_steps=[row['step'] for row in checkpoints if row['published'] != 'yes'],
                         bytes=sum(row['bytes'] for row in checkpoints), published_bytes=sum(row['bytes'] for row in published),
                         files=sum(row['files'] for row in checkpoints),
                         latest_commit=latest_commit,
                         first_verified=min((row['verified_at_utc'] for row in published), default=None),
                         last_verified=max((row['verified_at_utc'] for row in published), default=None),
                         other_receipts=d['receipts']['other_items'],
                         records_unpublished=[name for name in RECORD_FILES if not any(
                             name in item['files'] for item in d['receipts']['other_items'])]),
        reward=dict(by500=by500, by1000=by1000, by2000=by2000, first500=at[(1, 500)], late=late, late2=late2,
                    brief_late=rows_at(BRIEF_LATE), last500=rows_at((LATE[1] - 499, LATE[1])),
                    flat=dict(first=1, last=9000, low=min(row['regret_per_byte'] for row in by1000[:9]),
                              high=max(row['regret_per_byte'] for row in by1000[:9])),
                    per_example_since_6000=dict(first=6001, last=LATE[1],
                                                low=min(row['regret_per_example'] for row in by1000[6:LATE[1] // 1000]),
                                                high=max(row['regret_per_example'] for row in by1000[6:LATE[1] // 1000])),
                    highest=dict(update=highest['step'], gap=highest['gap_bpb'], kind=highest['kind'],
                                 vocab=highest['vocab_size'], split=highest['pretokenizer']),
                    moving_average=[min(average), max(average)], mean=mean(gaps), sd=sd(gaps),
                    negative=sum(1 for g in gaps if g < 0)),
        proposals=dict(regex_since_5000=[min(row['share_regex'] for row in by1000[5:19]), max(row['share_regex'] for row in by1000[5:19])],
                       vocab_until_10000=[min(row['mean_vocab'] for row in by1000[:10]), max(row['mean_vocab'] for row in by1000[:10])],
                       blocks={f'{first}-{end}': rows_at((first, end)) for first, end in
                               ((5001, 6000), (10001, 11000), (11001, 12000), BRIEF_LATE, LATE, (LATE[1] - 499, LATE[1]))},
                       math_only=dict(proposals=len(math_only), mean=mean(r['gap_bpb'] for r in math_only),
                                      highest=max(r['gap_bpb'] for r in math_only)),
                       one_domain_above_80=dict(first=share(updates[:500], lambda r: top_share(r) > CONSTANTS['one_domain_share']),
                                                later=share(updates[1500:2000],
                                                            lambda r: top_share(r) > CONSTANTS['one_domain_share']))),
        kinds=dict(rows=kinds, narrow_slopes=narrow_slopes, web_ar_fixed_vocab=web_ar_fixed, within_kind=within_kind,
                   trends=trends, trend_after=8000, slopes_after=9000, within_after=13000),
        decomposition=decomposed,
        span=dict(ratios=[span_ratio(updates, span) for span in ((10001, 13000), (13001, 17000), (17001, last))],
                  canonical_tokens_per_byte=tokens_per_byte, narrow_winners=milestones['narrow_winners']),
        policy=dict(policy, replay=dict(snapshots=len(replayed['differences']),
                                        largest_difference=max(replayed['differences'].values()),
                                        advantage_minus_baseline_difference=advantage_difference,
                                        unfinished_difference=unfinished_difference, adam_steps=replayed['adam_steps'],
                                        checks=replayed['checks'], **proposal_check(replayed['checks'])),
                    previous=dict(update=previous, **{key: snapshots[previous][key] for key in
                                                      ('p_web_only', 'p_web_only_ar', 'mean_vocab')}),
                    narrow_early=dict(proposals=len(narrow_early), advantage=mean(r['policy_advantage_bpb'] for r in narrow_early),
                                      gap=mean(r['gap_bpb'] for r in narrow_early)),
                    update_934=dict(kind=updates[933]['kind'], advantage=updates[933]['policy_advantage_bpb'],
                                    gap=updates[933]['gap_bpb'])),
        outlook=dict(narrow_advantage=[dict(first=row['first'], last=row['last'], advantage=row['narrow_advantage'])
                                       for row in by1000 if row['first'] > 8000],
                     parity=dict(first=LATE2[0], last=LATE2[1], one_other=len(late_one_other),
                                 one_other_per_byte=mean(r['gap_bpb'] for r in late_one_other),
                                 narrow_at_parity=mean(r['regret_per_example'] for r in late_one_other)
                                 / (mean(r['bytes_per_example'] for r in late_narrow) * LN2))),
        milestones=milestones, noise=dict(noise, dropout_sd=d['pilot']['dropout_check']['median_within_tokenizer_std_bpb']),
        pilot=dict(rows=pilot_rows, unique_tokenizers=pilot['unique_tokenizers'],
                   above_80=pilot['domain_share_above_0_8'], write_up=d['source']['provenance']['code']),
        outside=dict(by2000=outside_blocks(updates),
                     trend=dict(proposals=len(outside), slope_per_1000=beta[1], se=se[1], raw_slope_per_1000=raw_beta[1],
                                raw_se=raw_se[1], groups=labels),
                     lexical=lexical, lexical_trough=dict(first=trough['first'], last=trough['last'],
                                                          value=trough['one-other']['lexical_loss'])),
        jobs=dict(total_gpu_hours=jobs['total']['gpu_hours'], total_cost=jobs['total']['cost_usd'],
                  run_gpu_hours=run['gpu_hours'], run_cost=run['cost_usd'], hyakusage=jobs['hyakusage']),
        # The records the README quotes directly, so that analysis.json holds every number in it.
        records=dict(source={key: source[key] for key in ('provenance', 'run_config', 'patch', 'packages', 'events',
                                                          'train_checks', 'ending')},
                     jobs=jobs, checkpoints=checkpoints, receipts=d['receipts']))


# ---------------------------------------------------------------------------------------------------------- figures
_FONTS = []   # the font instances stay on disk while this process runs, so later builds find them


def register_fonts():
    from matplotlib import font_manager
    if not _FONTS:
        folder = tempfile.TemporaryDirectory()
        for weight, name in ((400, 'Regular'), (700, 'Bold')):
            font_manager.fontManager.addfont(str(manrope(folder.name, weight, name)))
        _FONTS.append(folder)


def manrope(folder, weight, name):
    """A static instance of the variable monitoring/web/Manrope.ttf; its timestamp is kept, so PDFs are byte-stable."""
    from fontTools.ttLib import TTFont
    from fontTools.varLib import instancer
    path = Path(folder) / f'Manrope-{name}.ttf'
    instancer.instantiateVariableFont(TTFont(ROOT / 'monitoring/web/Manrope.ttf', recalcTimestamp=False), {'wght': weight},
                                      updateFontNames=True).save(path)
    return path


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0, which='both')
    ax.grid(True, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def save(fig, folder, stem):
    for suffix, metadata in (('png', {'Software': None}), ('pdf', {'CreationDate': None})):
        fig.savefig(folder / f'{stem}.{suffix}', dpi=150, facecolor=SURFACE, bbox_inches='tight', pad_inches=.25,
                    metadata=metadata)


def plot_all(a, updates, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter
    register_fonts()
    plt.rcParams.update({'font.family': 'Manrope', 'pdf.fonttype': 42})
    thousands = FuncFormatter(lambda v, _: format(int(v), ','))
    last = len(updates)

    # 1. regret at every update, with a moving average
    gaps = [r['gap_bpb'] for r in updates]
    xs, ys = moving_average(gaps)
    top = a['reward']['highest']
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11.6, 7.6), sharex=True, gridspec_kw=dict(height_ratios=[1.75, 1], hspace=.16))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.axhline(0, color=INK2, linewidth=.8, zorder=1)
    ax.scatter(range(1, last + 1), gaps, s=3.2, color=DOT, alpha=.38, linewidths=0, zorder=2, rasterized=True)
    ax.plot(xs, ys, color=BLUE, linewidth=2, zorder=4, solid_capstyle='round')
    ax.scatter([top['update']], [top['gap']], s=58, color=ORANGE, edgecolors=SURFACE, linewidths=1.2, zorder=5)
    best = updates[top['update'] - 1]
    label = describe_settings(dict(mixture={DOMAINS[i]: x for i, x in enumerate(best['domains']) if x is not None},
                                   language_mix={'web': {LANGUAGES[i]: x for i, x in enumerate(best['web']) if x is not None}}))
    ax.annotate(f'Highest: update {top["update"]:,}, {top["gap"]:+.3f}\nbuilt from {label}\n'
                f'vocabulary {top["vocab"]:,}, split rule {top["split"]}', xy=(top['update'], top['gap']),
                xytext=(top['update'] + 600, top['gap'] - .004), fontsize=9.5, color=INK, va='center', ha='left',
                linespacing=1.25, arrowprops=dict(arrowstyle='-', color=INK2, linewidth=.8, shrinkA=4, shrinkB=6))
    low, high = min(gaps), max(gaps)
    ax.set_ylim(low - .017, high + .012)
    ax.set_xlim(0, PLANNED)
    ax.axvline(last, ymax=.85, color=INK2, linewidth=.8, linestyle=(0, (3, 3)), zorder=1)
    ax.text(last - 150, low - .0145, f'last logged update: {last:,} of {PLANNED:,} (the job reached its time limit)',
            fontsize=9, color=INK2, va='bottom', ha='right')
    ax.set_ylabel('Regret per byte of the proposed tokenizer (BPB)', fontsize=9.5, color=INK2)
    ax.set_title('Regret of the tokenizer the policy proposed, at every update', fontsize=12.5, color=INK, loc='left',
                 pad=36, fontweight='bold')
    ax.text(0, 1.085, "Regret = training-pass BPB with the new tokenizer's prefixes minus BPB with the model's own "
            'prefixes, on the same continuations.', transform=ax.transAxes, fontsize=9.5, color=INK2)
    ax.text(0, 1.03, 'It is the policy\'s reward: the policy is pushed toward tokenizers with a high regret.',
            transform=ax.transAxes, fontsize=9.5, color=INK2)
    ax.legend(handles=[Line2D([], [], linestyle='', marker='o', markersize=4.5, color=DOT, alpha=.8, label='one update'),
                       Line2D([], [], color=BLUE, linewidth=2, label=f'{WINDOW}-update moving average')],
              loc='upper right', frameon=False, fontsize=9, labelcolor=INK2, handletextpad=.5, borderaxespad=.3)
    style(bx)
    bx.plot(xs, ys, color=BLUE, linewidth=2, zorder=3, solid_capstyle='round')
    span = max(ys) - min(ys)
    bx.set_ylim(min(ys) - .35 * span, max(ys) + .5 * span)
    bx.axvline(last, color=INK2, linewidth=.8, linestyle=(0, (3, 3)), zorder=1)
    first1000, late = a['reward']['by1000'][0], a['reward']['late']
    bx.text(.008, .9, f'The same average on a narrow scale. Updates 1-1,000: {first1000["regret_per_byte"]:+.4f}. '
            f'Updates {LATE[0]:,}-{LATE[1]:,}: {late["regret_per_byte"]:+.4f}.', transform=bx.transAxes, fontsize=9.5,
            color=INK, va='top')
    bx.set_ylabel('Moving average,\nzoomed in', fontsize=9.5, color=INK2)
    bx.set_xlabel('Update since Uniform 20k (student step = 20,000 + update)', fontsize=9.5, color=INK2)
    bx.xaxis.set_major_formatter(thousands)
    bx.set_xticks(range(0, PLANNED + 1, 2000))
    for axis in (ax, bx):
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:+.3f}' if abs(v) > 1e-12 else '0'))
    save(fig, folder, FIGURES['updates'])
    plt.close(fig)

    # 2. regret per byte, regret per example and bytes scored, per 500 updates
    rows = [row for row in a['reward']['by500'] if row['updates'] == 500]
    centres = [row['first'] + 249.5 for row in rows]
    fig, axes = plt.subplots(3, 1, figsize=(11.6, 8.4), sharex=True, gridspec_kw=dict(hspace=.22))
    fig.patch.set_facecolor(SURFACE)
    panels = [('regret_per_byte', BLUE, 'Regret per byte\n(BPB)', '{:+.3f}', "the policy's reward"),
              ('regret_per_example', ORANGE, 'Regret per example\n(nats)', '{:.2f}', 'the same loss difference, not divided by bytes'),
              ('bytes_per_example', INK2, 'Bytes scored\nper example', '{:.0f}', 'the text each example is scored on')]
    for ax, (key, colour, label, pattern, note) in zip(axes, panels):
        style(ax)
        values = [row[key] for row in rows]
        ax.plot(centres, values, color=colour, linewidth=2, marker='o', markersize=4.5, markeredgecolor=SURFACE,
                markeredgewidth=.9, zorder=3, solid_capstyle='round')
        span = max(values) - min(values)
        ax.set_ylim(min(values) - .25 * span, max(values) + .38 * span)
        ax.set_ylabel(label, fontsize=9.5, color=INK2)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, pattern=pattern: pattern.format(v)))
        ax.annotate(pattern.format(values[0]), xy=(centres[0], values[0]), xytext=(0, 9), textcoords='offset points',
                    fontsize=9.5, color=INK, ha='left', va='bottom')
        ax.annotate(pattern.format(values[-1]), xy=(centres[-1], values[-1]), xytext=(9, 0), textcoords='offset points',
                    fontsize=9.5, color=INK, ha='left', va='center')
        ax.text(.995, .93, note, transform=ax.transAxes, fontsize=9, color=INK2, ha='right', va='top')
        ax.set_xlim(0, PLANNED)
    axes[-1].xaxis.set_major_formatter(thousands)
    axes[-1].set_xticks(range(0, PLANNED + 1, 2000))
    axes[-1].set_xlabel(f'Update since Uniform 20k (each point is the mean of 500 updates; the last '
                        f'{last - rows[-1]["last"]} updates are not shown)', fontsize=9.5, color=INK2)
    axes[0].set_title('Regret per byte, regret per example, and how much text is scored', fontsize=12.5, color=INK,
                      loc='left', pad=52, fontweight='bold')
    axes[0].text(0, 1.2, 'For each update, regret per byte = regret per example / (bytes scored per example x ln 2); for '
                 'these means of 500 updates it holds only approximately.', transform=axes[0].transAxes,
                 fontsize=9.5, color=INK2)
    axes[0].text(0, 1.06, 'The new-tokenizer prefix and the scored continuation must fit in 128 positions, so a tokenizer '
                 'that needs more tokens for the prefix leaves less text to score.', transform=axes[0].transAxes,
                 fontsize=9.5, color=INK2)
    save(fig, folder, FIGURES['per_byte'])
    plt.close(fig)

    # 3. what the policy proposed, per 500 updates
    bands = [('share_web-ar', 'web only: Arabic', BLUE, 'Arabic'), ('share_web-hi', 'web only: Hindi', ORANGE, 'Hindi'),
             ('share_web-ru', 'web only: Russian', AQUA, 'Russian'),
             ('share_other_web', 'web only: another language, or mixed', YELLOW, 'another language, or mixed'),
             ('share_one_other', 'one other domain only', GREY_DARK, 'one other domain'),
             ('share_multi', 'two or more domains', GREY_LIGHT, 'two or more domains')]
    fig, ax = plt.subplots(figsize=(11.6, 6.2))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.grid(False)
    ax.stackplot(centres, [[row[key] for row in rows] for key, *_ in bands], colors=[colour for _, _, colour, _ in bands],
                 edgecolor=SURFACE, linewidth=1.4, zorder=2)
    below = [0.] * len(rows)
    for key, _, colour, short in bands:
        values = [row[key] for row in rows]
        if key.startswith('share_web') or key == 'share_other_web':
            ax.text(centres[-1] + .012 * centres[-1], below[-1] + values[-1] / 2, short, fontsize=9.5, ha='left',
                    va='center', color=INK, clip_on=False)
        else:
            i = max(range(3, len(rows) - 3), key=lambda j: values[j])
            ax.text(centres[i], below[i] + values[i] / 2, short, fontsize=9.5, ha='center', va='center', zorder=4,
                    color=INK if colour == GREY_LIGHT else '#ffffff')
        below = [b + v for b, v in zip(below, values)]
    ax.set_xticks(range(2000, rows[-1]['last'] + 1, 2000))
    ax.set_xlim(centres[0], centres[-1])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{round(100 * v)}%'))
    ax.xaxis.set_major_formatter(thousands)
    ax.set_ylabel('Share of the 500 proposals', fontsize=9.5, color=INK2)
    ax.set_xlabel(f'Update since Uniform 20k (each point is 500 updates, to {rows[-1]["last"]:,})', fontsize=9.5, color=INK2)
    ax.legend(handles=[Patch(facecolor=colour, edgecolor=SURFACE, label=label) for _, label, colour, _ in reversed(bands)],
              loc='upper center', bbox_to_anchor=(.5, -.11), ncol=3, frameon=False, fontsize=9, labelcolor=INK2,
              handlelength=1.2, columnspacing=1.8)
    ax.set_title('What the policy proposed: the text each new tokenizer was built from', fontsize=12.5, color=INK,
                 loc='left', pad=44, fontweight='bold')
    ax.text(0, 1.062, '"Web only: Arabic" means web text is the only source and at least 90% of it is Arabic. The policy '
            'also picks a vocabulary size and a splitting rule.', transform=ax.transAxes, fontsize=9.5, color=INK2)
    end = rows[-1]
    ax.text(0, 1.02, f'Updates {end["first"]:,}-{end["last"]:,}: Arabic {end["share_web-ar"]:.0%}, Hindi '
            f'{end["share_web-hi"]:.0%}, Russian {end["share_web-ru"]:.0%}, web only in another language or mixed '
            f'{end["share_other_web"]:.0%}, everything else {end["share_one_other"] + end["share_multi"]:.0%}.',
            transform=ax.transAxes, fontsize=9.5,
            color=INK2)
    save(fig, folder, FIGURES['proposals'])
    plt.close(fig)

    # 4. the policy's own probabilities, log scale
    timeline = a['policy']['timeline']
    series = [('p_one_domain', 'one domain only', GREY_DARK), ('p_web_only', 'web only', INK2),
              ('p_web_only_ar', 'web only, Arabic only', BLUE), ('p_web_only_hi', 'web only, Hindi only', ORANGE),
              ('p_web_only_ru', 'web only, Russian only', AQUA)]
    xs = [row['update'] for row in timeline]
    fig, ax = plt.subplots(figsize=(11.6, 6.4))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.set_yscale('log')
    for value, text in ((.01, '1 in 100 proposals'), (.1, '1 in 10 proposals')):
        ax.axhline(value, color=INK2, linewidth=.8, linestyle=(0, (3, 3)), zorder=1)
        ax.text(.13 * xs[-1], value * 1.12, text, fontsize=9, color=INK2, va='bottom', ha='left')
    ends = []
    for key, label, colour in series:
        values = [row[key] for row in timeline]
        ax.plot(xs, values, color=colour, linewidth=2, marker='o', markersize=4.5, markeredgecolor=SURFACE,
                markeredgewidth=.9, zorder=3, solid_capstyle='round')
        ends.append([values[-1], f'{label}: {percent(values[-1])}', colour])
    ends.sort(key=lambda item: item[0])
    positions = []
    for value, *_ in ends:
        positions.append(value if not positions else max(value, positions[-1] * 1.62))
    for (value, text, colour), y in zip(ends, positions):
        # a connector from the curve's last point and a swatch in the curve's colour identify each end label
        x0, x1, x2 = xs[-1], xs[-1] * 1.012, xs[-1] * 1.034
        ax.plot([x0, x1], [value, y], color=colour, linewidth=1, clip_on=False, zorder=2)
        ax.plot([x1, x2], [y, y], color=colour, linewidth=2.6, clip_on=False, zorder=2, solid_capstyle='butt')
        ax.text(x2 + .006 * xs[-1], y, text, fontsize=9.5, color=INK, va='center', ha='left', clip_on=False)
    start = a['policy']['start']['p_web_only_ar']
    ax.annotate(f'starts at {percent(start)}\n(about 1 in {round(1 / start, -3):,.0f})', xy=(0, start),
                xytext=(.045 * xs[-1], start * 1.1), fontsize=9.5, color=INK, va='center', ha='left', linespacing=1.25)
    ax.set_xlim(0, xs[-1])
    ax.set_ylim(7e-6, 1.6)
    ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: percent(v)))
    ax.minorticks_off()
    ax.xaxis.set_major_formatter(thousands)
    ax.set_xticks(range(0, xs[-1] + 1, 2000))
    ax.set_ylabel('Probability that a proposal is of this kind (log scale)', fontsize=9.5, color=INK2)
    ax.set_xlabel(f'Update since Uniform 20k (saved parameters every 500 updates, to {xs[-1]:,})', fontsize=9.5, color=INK2)
    ax.set_title("The policy's own probabilities, from its saved parameters", fontsize=12.5, color=INK, loc='left',
                 pad=62, fontweight='bold')
    peaks = a['policy']['singles']['peaks']
    if not (peaks['ar']['update'] == xs[-1] and max(peaks['hi']['update'], peaks['ru']['update']) < xs[-1]
            and a['policy']['singles']['together_until'] < min(peaks['hi']['update'], peaks['ru']['update'])):
        raise ValueError('The policy figure subtitle no longer describes the curves')
    crossing, singles = a['policy']['crossings'], a['policy']['singles']
    ax.text(0, 1.104, 'Each step up the axis is ten times more likely. The three single-language web tokenizers rose '
            f'together, roughly steadily on this scale, to about the {singles["together_until"]:,} save;',
            transform=ax.transAxes, fontsize=9.5, color=INK2)
    ax.text(0, 1.062, f'then Arabic-only kept rising, while Hindi-only and Russian-only peaked (at the '
            f'{singles["peaks"]["hi"]["update"]:,} and {singles["peaks"]["ru"]["update"]:,} saves) and then fell.',
            transform=ax.transAxes, fontsize=9.5, color=INK2)
    ax.text(0, 1.02, f'"Web only, Arabic only" (exactly that subset) passed 1 in 100 at the {crossing["ar_1"]:,} save and '
            f'1 in 10 at the {crossing["ar_10"]:,} save.', transform=ax.transAxes, fontsize=9.5, color=INK2)
    save(fig, folder, FIGURES['policy'])
    plt.close(fig)

    # 5. held-out checks
    checks = a['milestones']['rows']
    trends = a['milestones']['trends']
    colours = dict(zip(sorted(trends, key=int, reverse=True), (BLUE, ORANGE)))
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11.6, 7.0), sharex=True, gridspec_kw=dict(height_ratios=[1.7, 1], hspace=.2))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    handles = []
    groups = {}
    for row in checks:
        groups.setdefault(row['winner_update'], []).append(row)
    for update, group in groups.items():
        xs_, ys_ = [row['update'] for row in group], [row['heldout_gap'] for row in group]
        colour = colours.get(str(update))
        if colour is None:
            ax.scatter(xs_, ys_, s=34, color=DOT, edgecolors=SURFACE, linewidths=1., zorder=3)
            continue
        ax.plot(xs_, ys_, color=colour, linewidth=2, marker='o', markersize=6.5, markeredgecolor=SURFACE,
                markeredgewidth=1.2, zorder=4, solid_capstyle='round')
        handles.append((group[0]['update'], Line2D([], [], color=colour, linewidth=2, marker='o', markersize=6,
                                                   markeredgecolor=SURFACE,
                                                   label=f'tokenizer found at update {update:,}: {group[0]["winner"]}, '
                                                         f'vocabulary {group[0]["vocab"]:,}')))
        first, final = group[0], group[-1]
        ax.annotate(f'{first["heldout_gap"]:+.3f}', xy=(first['update'], first['heldout_gap']), xytext=(0, 9),
                    textcoords='offset points', fontsize=9.5, color=INK, va='bottom', ha='center')
        at_end = final['update'] == checks[-1]['update']
        ax.annotate(f'{final["heldout_gap"]:+.3f}', xy=(final['update'], final['heldout_gap']),
                    xytext=(11, 0) if at_end else (0, -9), textcoords='offset points', fontsize=9.5, color=INK,
                    va='center' if at_end else 'top', ha='left' if at_end else 'center')
    handles = [handle for _, handle in sorted(handles, key=lambda pair: pair[0])]
    handles.append(Line2D([], [], linestyle='', marker='o', markersize=6, color=DOT, markeredgecolor=SURFACE,
                          label='a tokenizer that held the record for one or two checks'))
    values = [row['heldout_gap'] for row in checks]
    ax.set_ylim(min(values) - .012, max(values) + .03)
    ax.set_xlim(0, PLANNED)
    ax.set_ylabel('Held-out regret with the highest-regret\ntokenizer found so far (BPB)', fontsize=9.5, color=INK2)
    ax.legend(handles=handles, loc='upper right', frameon=False, fontsize=9, labelcolor=INK2, handletextpad=.6,
              borderaxespad=.3)
    ax.set_title('Held-out checks during the run', fontsize=12.5, color=INK, loc='left', pad=36, fontweight='bold')
    ax.text(0, 1.085, f'The same {DESIGN["panel_passages"]} held-out passages are scored at each check, dropout off. '
            "Regret = BPB with that tokenizer minus BPB with the model's own tokenizer.", transform=ax.transAxes,
            fontsize=9.5, color=INK2)
    ax.text(0, 1.03, 'Lower is better in both panels. A falling line means the model is learning that one tokenizer.',
            transform=ax.transAxes, fontsize=9.5, color=INK2)
    style(bx)
    xs_, own = [row['update'] for row in checks], [row['own_bpb'] for row in checks]
    bx.plot(xs_, own, color=INK2, linewidth=2, marker='o', markersize=5.5, markeredgecolor=SURFACE, markeredgewidth=1.,
            zorder=3, solid_capstyle='round')
    bx.set_ylim(min(own) - .008, max(own) + .006)
    bx.annotate(f'{own[-1]:.3f}', xy=(xs_[-1], own[-1]), xytext=(xs_[-1] + .012 * PLANNED, own[-1]), fontsize=9.5,
                color=INK, va='center', ha='left')
    bx.annotate(f'{own[0]:.3f}', xy=(xs_[0], own[0]), xytext=(xs_[0] + .04 * PLANNED, own[0]), fontsize=9.5, color=INK,
                va='center', ha='left')
    bx.set_ylabel("Held-out BPB with the\nmodel's own tokenizer", fontsize=9.5, color=INK2)
    bx.set_xlabel('Update since Uniform 20k', fontsize=9.5, color=INK2)
    bx.xaxis.set_major_formatter(thousands)
    bx.set_xticks(range(0, PLANNED + 1, 2000))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:+.3f}'))
    bx.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.3f}'))
    save(fig, folder, FIGURES['heldout'])
    plt.close(fig)


def percent(value):
    if value >= .1:
        return f'{round(100 * value)}%'
    if value >= .01:
        return f'{100 * value:.0f}%'
    return f'{100 * value:.3f}'.rstrip('0').rstrip('.') + '%'


# ---------------------------------------------------------------------------------------------------------- README
def receipts_text(cp):
    """What the receipts other than the step folders' cover, and what no receipt names."""
    out = []
    for item in cp['other_receipts']:
        when = f'receipt `{item["item"]}`, verified {clock(item["verified_at_utc"] or "")} UTC'
        records = [name for name in item['files'] if name in RECORD_FILES]
        if records:
            same = [name for name in records if item['same_as_copy'].get(name)]
            out.append('The run\'s record files ' + ', '.join(f'`{name}`' for name in records) + f' are published ({when})'
                       + ('; each is byte-identical to the copy this report reads.' if same == records else
                          '; ' + ', '.join(f'`{name}`' for name in records if name not in same)
                          + ' differ from the copies this report reads.'))
        rest = [name for name in item['files'] if name not in RECORD_FILES]
        if rest:
            top = [name for name in rest if '/' not in name]
            folders = {}
            for name in rest:
                if '/' in name:
                    folders.setdefault(name.rsplit('/', 1)[0], []).append(name)
            parts = [f'`{name}`' for name in top] + [f'`{folder}/` ({len(names)} files)' for folder, names in sorted(folders.items())]
            out.append(f'{len(rest)} {"more " if records else ""}files are published under the same folder ({when}): '
                       + ', '.join(parts) + '.')
    missing = [f'{step:,}' for step in cp['unpublished_steps']] + ['the unfinished save']
    if cp['records_unpublished']:
        missing.append('the run\'s record files ' + ', '.join(f'`{name}`' for name in cp['records_unpublished']))
    out.append(('Not published: ' + ', '.join(missing[:-1]) + ' and ' + missing[-1] if len(missing) > 1
                else 'Not published: ' + missing[0]) + '; no receipt names '
               + ('it.' if len(missing) == 1 else 'them.'))
    return ' '.join(out)


def elapsed_seconds(text):
    """Slurm time, [D-]HH:MM:SS."""
    days, _, rest = text.rpartition('-')
    hours, minutes, seconds = (int(part) for part in rest.split(':'))
    return (int(days) if days else 0) * 86400 + hours * 3600 + minutes * 60 + seconds


def short(value, size=12):
    return f'`{value[:size]}…`'


def span_text(first, last):
    return f'{first:,}–{last:,}'


def clock(value):
    return value.replace('T', ' ')[:19]


def readme(a, source, jobs, receipts, checkpoints):
    r, p, k, m, n, o = a['reward'], a['proposals'], a['kinds'], a['milestones'], a['noise'], a['outside']
    pol, run, cp, design = a['policy'], a['run'], a['checkpoints'], a['design']
    end, prov, patch, config = source['ending'], source['provenance'], source['patch'], source['run_config']
    resume = end['resume']
    if not (resume['modes'] == ['check'] and resume['refused'] == resume['check_runs'] and not resume['submitted']
            and resume['all_before_job_end']):
        raise ValueError('The resume records no longer read as the README says')
    late, late2, brief, last500 = r['late'], r['late2'], r['brief_late'], r['last500']
    lw = lambda span: span_text(*span)
    L = lw(a['windows']['late'])
    blocks_ = p['blocks']
    b = lambda first, last: blocks_[f'{first}-{last}']
    timeline = {row['update']: row for row in pol['timeline']}
    final = pol['timeline'][-1]
    decomp = a['decomposition']
    ratios = a['span']['ratios']
    winners = a['span']['narrow_winners']
    eng = [min(v['english'][0] for v in winners.values()), max(v['english'][1] for v in winners.values())]
    own_lang = [min(v['own'] for v in winners.values()), max(v['own'] for v in winners.values())]
    canonical_tpb = a['span']['canonical_tokens_per_byte']
    trend = m['trends']
    hindi = next(v for v in trend.values() if 'Hindi' in v['winner'])
    arabic = next(v for v in trend.values() if 'Arabic' in v['winner'])
    hindi_update = next(int(key) for key, v in trend.items() if 'Hindi' in v['winner'])
    arabic_update = next(int(key) for key, v in trend.items() if 'Arabic' in v['winner'])
    run_job = next(job for job in jobs['jobs'] if job['part'].startswith('The run'))
    limit_hours = elapsed_seconds(run_job['timelimit']) / 3600
    per_ex = r['per_example_since_6000']
    zone = f'UTC{jobs["utc_offset_hours"]:+d}'.replace('-', '−')
    unfinished = end['unfinished_save']
    gb = lambda value: f'{value / 1e9:,.2f} GB'
    pilot = a['pilot']
    narrow_slope = [min(-row['slope_per_1000'] for row in k['narrow_slopes']), max(-row['slope_per_1000'] for row in k['narrow_slopes'])]
    fixed = k['web_ar_fixed_vocab']
    outlook = a['outlook']
    lex = {(row['first'], row['last']): row for row in o['lexical']}
    lex_late = lex[tuple(a['windows']['late'])]
    lex_web_ar_start = next(row for row in o['lexical'] if row['web-ar']['proposals'] >= 30)
    replay = pol['replay']
    kinds_late = {row['kind']: row for row in k['rows'] if row['first'] == 18001}
    kinds_early = {row['kind']: row for row in k['rows'] if row['first'] == 8001}
    code = prov['code']
    github = f'https://github.com/{code["repository"]}'
    hub = (f'https://huggingface.co/{receipts["repo"]}/tree/{cp["latest_commit"]}/{receipts["folder"]}'
           if cp['latest_commit'] else f'https://huggingface.co/{receipts["repo"]}/tree/main/{receipts["folder"]}')
    outside_late = [row for row in o['by2000'] if row['first'] > 16000]
    outside_late_count = sum(row['proposals'] for row in outside_late)
    steady = [row['regret_per_byte'] for row in o['by2000'] if row['first'] > 6000 and row['last'] <= 16000]
    if min(row['regret_per_byte'] for row in outside_late) < max(steady):
        raise ValueError('Regret per byte outside the niche no longer rises late; the README says it does')
    d1 = decomp[1]
    lines = [
        f'# Online tokenizer training with the gap reward: updates 1–{run["updates"]:,} of {a["planned"]:,}', '',
        f"The upstream author's on-the-fly tokenizer training ([{code['repository']}]({github}), branch "
        f"[`{code['branch']}`]({github}/tree/{code['branch']}), commit [`{code['commit']}`]({github}/commit/{code['commit']})) "
        f"was run from the {prov['start']['run']} checkpoint on one Tillicum H200 (job "
        f"{run_job['job']}), with one change: the tokenizer policy is rewarded with the paired transfer gap (\"regret\") "
        f'instead of raw BPB (bits per byte). It was planned for {a["planned"]:,} updates and **stopped at update '
        f'{run["updates"]:,} when '
        f"the job reached its {limit_hours:.0f}-hour time limit**; the last {run['missing']:,} updates did not run, and the run is "
        'incomplete. What it shows:', '',
        f'- **The policy\'s proposals narrowed in steps.** It dropped the regex splitting rule, then moved to one-domain tokenizers, '
        f'then to web text only, then to one language inside web. In updates {L}, {late["share_narrow"]:.1%} of proposals '
        f'were built from web text alone that was at least {a["constants"]["kind_share"]:.0%} Arabic, Hindi or Russian, '
        f'against {b(10001, 11000)["share_narrow"]:.1%} in 10,001–11,000.',
        f'- **Regret per byte rose because of what the policy picked.** The average went '
        f'from {r["flat"]["low"]:.3f}–{r["flat"]["high"]:.3f} (blocks of 1,000 updates to '
        f'{r["flat"]["last"]:,}) to {late["regret_per_byte"]:.4f} in {L}. Per example it did not rise (between '
        f'{per_ex["low"]:.2f} and {per_ex["high"]:.2f} nats in every block of 1,000 updates from {per_ex["first"]:,} to '
        f'{per_ex["last"]:,}), while the text scored per example fell from {r["first500"]["bytes_per_example"]:.0f} bytes '
        f'(updates {span_text(r["first500"]["first"], r["first500"]["last"])}) to {last500["bytes_per_example"]:.0f} '
        f'({span_text(last500["first"], last500["last"])}). From {span_text(*d1["before"])} ({d1["mean_before"]:.4f}) to '
        f'{span_text(*d1["after"])} ({d1["mean_after"]:.4f}) the average rose by {d1["change"]:.4f}; with shares and means '
        f'weighted symmetrically, the change in which kinds of tokenizer were proposed accounts for '
        f'{d1["symmetric_mix"]:+.4f} and changes within kinds for {d1["symmetric_within"]:+.4f}.',
        f'- **The model kept learning the narrow tokenizers; tokenizers not built from web text alone stopped improving.** '
        f'At matched settings the narrow kinds\' regret per byte fell by {narrow_slope[0]:.4f}–{narrow_slope[1]:.4f} per '
        f'1,000 updates after update {k["slopes_after"]:,}. For tokenizers built from one other domain, or from two or more '
        f'domains, it stayed at {min(steady):.3f}–{max(steady):.3f} in every block of 2,000 updates from 6,001 to 16,000 and '
        f'rose slightly after that, on few proposals ({outside_late_count}); the hypernetwork\'s lexical alignment loss '
        f'(a side loss, not part of the reward) on one-other tokenizers has risen since about update '
        f'{o["lexical_trough"]["last"]:,}. Whether this means transfer to tokenizers in general got worse is not '
        'established: the held-out evaluation over the 1,000 pool tokenizers was not run on these checkpoints, and there is '
        f'no matched {prov["start"]["run"]} continuation.',
        f'- **The held-out checks cannot show progress on tokenizers in general.** Since update {hindi["first"]:,} they score one fixed '
        f'Hindi-only tokenizer (gap {hindi["gap_first"]:+.3f} at {hindi["first"]:,}, {hindi["gap_last"]:+.3f} at {hindi["last"]:,}); '
        f'the model\'s own held-out BPB has stayed at {m["own_since_4000"][0]:.3f}–{m["own_since_4000"][1]:.3f} since update '
        '4,000.', '',
        '## What ran', '',
        "One update proposes a tokenizer, builds it, and trains the model once on text read through it. The settings:", '',
        '| Item | As run |', '| --- | --- |',
        f'| Code | {prov["code"]["repository"]}, branch `{prov["code"]["branch"]}`, commit `{prov["code"]["commit"]}`, plus '
        f'one patch of {len(patch["files"])} files (SHA-256 {short(patch["sha256"])}) |',
        f'| Start | LM, hypernetwork and AdamW state of {prov["start"]["run"]}: {prov["start"]["repository"]}, revision '
        f'{short(prov["start"]["revision"])}, `{prov["start"]["folder"]}`. The tokenizer policy starts from zero. |',
        f'| Inputs | {prov["inputs"]["repository"]}, revision {short(prov["inputs"]["revision"])} |',
        f'| Proposal | Vocabulary size {design["vocab_min"]:,}–{design["vocab_max"]:,}; splitting rule regex, line256 or '
        f'no-regex; a non-empty subset of {design["domains"]} domains with shares; language subsets and shares for web and '
        f'for Wikipedia ({design["languages"]} languages). A byte-level Unigram tokenizer is built from a '
        f'{design["sample_mb"]} MB sample with those shares. |',
        f'| Batch | {design["examples"]} windows of up to {design["window_characters"]} characters, drawn with a fixed seed '
        'before the policy proposes, so the policy does not choose them. How much of each window is used depends on the '
        'proposed tokenizer, and so can which windows are replaced (see the fit rule). Each is cut near its midpoint into a '
        "prefix, read through the new tokenizer, and a continuation in the model's own tokens, which is scored. |",
        f'| Fit rule | BOS, prefix and continuation must fit in {design["positions"]} positions: 1 + max(new-tokenizer prefix '
        f'tokens, own-tokenizer prefix tokens) + continuation tokens. A window that does not fit, or has no usable cut, is '
        f'cut to {design["shorten_to"]:.0%} and retried until it is shorter than {design["shortest_window"]} characters. A '
        'window that cannot be turned into an example is replaced by the next text from the same source (the same domain, '
        "or the same language of web or Wikipedia), which moves that source's later windows one place along. |",
        "| Reward | Continuation BPB of the training pass minus the own-tokenizer BPB of a no-gradient pass on the same "
        'continuations (both divided by the bytes of the scored continuations). |',
        f'| Policy | Context-free REINFORCE over {design["policy_parameters"]} parameters: advantage = reward minus an EMA '
        f'baseline (decay {design["baseline_decay"]}), one Adam step at learning rate {design["learning_rate"]}, entropy '
        f'weight {config["entropy"]}, no floor. |',
        f'| Seeds | seed {config["seed"]}, action seed {config["action_seed"]}, generation seed {config["generation_seed"]} |',
        f'| Saves | weights every {config["weights_every"]} updates, full restart every {config["full_restart_every"]:,} |',
        f'| Held-out checks | planned at updates ' + ', '.join(f'{step:,}' for step in config['milestones'][:4])
        + f' and every 1,000 to {config["milestones"][-1]:,} ({len(config["milestones"])}); {len(m["rows"])} ran, the last '
        f'at {m["last"]:,} |',
        f'| Software | torch {source["packages"]["torch"]}, transformers {source["packages"]["transformers"]}, tokenizers '
        f'{source["packages"]["tokenizers"]}; launcher SHA-256 {short(config["launcher"])}, trainer manifest '
        f'{short(config["trainer"])} |', '',
        f'**The one change from {prov["code"]["commit"]}.** In {prov["code"]["commit"]} the policy was rewarded with the raw '
        'transferred BPB; here it is rewarded with the gap, and the "highest reward so far" that the held-out checks score is '
        'the highest gap. The patch changes ' + ', '.join(f'`{name}`' for name in patch['files']) + '. The reason, as the '
        f'patch records it: in a {patch["rehearsal"]["updates"]}-update rehearsal of {patch["rehearsal"]["commit"]} on '
        f'Tillicum, the raw-BPB reward had a correlation of {patch["rehearsal"]["raw_bpb_canonical_correlation"]:.2f} with the '
        f'own-tokenizer BPB of the same batches ({patch["rehearsal"]["variance_share_percent"]}% of its variance was the '
        'difficulty of the text batch). The owner approved the change before the run.', '',
        '## How it ended', '',
        f'The job ran into its {limit_hours:.0f}-hour limit without reacting to the stop signal. Times are cluster time ({zone}).', '',
        '| Time | Event |', '| --- | --- |',
        f'| {clock(run_job["submit"])} | Job {run_job["job"]} submitted ({run_job["qos"]} QoS, limit {run_job["timelimit"]}) |',
        f'| {clock(run_job["start"])} | Job started on {run_job["node"]}; first update logged at {clock(end["first_update_logged"])[11:]} |',
        f'| {clock(end["signal_due"])} | {end["stop_signal"]} due, {end["signal_lead_seconds"] // 60} minutes before the '
        f'limit (start plus the time limit: {clock(end["limit"])[11:]}). The launcher should finish the update, write a '
        'full restart and report "stopped". No reaction. |',
        f'| {clock(end["signal_sent_by_hand"])} | The same signal sent by hand (time recorded when it was sent; it is in '
        'none of the files this report reads). No reaction. |',
        f'| {clock(end["job_end"])} | Slurm ends the job, {end["seconds_past_limit"]} s after its limit (sacct end, state '
        f'{end["job_state"]}) |',
        f'| {clock(end["last_updates"][-2]["logged"])}, {clock(end["last_updates"][-1]["logged"])[11:]} | Updates '
        f'{end["last_updates"][-2]["step"]:,} and {end["last_updates"][-1]["step"]:,} logged; the launcher starts a full save |',
        f'| {clock(end["batch"]["end"])} | The batch step is killed ({end["batch"]["state"]}, exit {end["batch"]["exit"]}) '
        'before the save is finished |', '',
        f'The last logged update is **{end["last_update"]:,}**; `status.json` still says stage "{end["status_stage"]}", and the '
        'log has no "stopped" row. Why the signal had no effect is not known. The kill left an unfinished save of update '
        f'{end["last_update"]:,}: its {"" if not unfinished["missing"] else "partial "}files ' + ', '.join(
            f'`{name}`' for name in unfinished['same_size']) + f' have the sizes of the step-{unfinished["compared_with"]:,} '
        'full restart' + (' (' + ', '.join(f'`{name}`' for name in unfinished['different_size'])
                          + ', whose size varies from save to save, differs)' if unfinished['different_size'] else '')
        + ', but it has no manifest, was not validated and is not published. Its policy parameters equal the '
        f'policy replayed through update {end["last_update"]:,} up to floating-point rounding (largest difference '
        f'{replay["unfinished_difference"]:.0e}). No resume was submitted: the owner put it on hold. (While the job was '
        f'still training, the resume helper was run {end["resume"]["check_runs"]} times in check-only mode; each run '
        f'refused and none submitted a job.) A resume would restart from the full restart at {cp["latest_full"]:,}.', '',
        '## Checkpoints and verification', '',
        f'The run saved {cp["folders"]} step folders; '
        + (f'every one has an upload receipt.' if cp['published'] == cp['folders']
           else f'an upload receipt exists for {cp["published"]} of them.'), '',
        '| Step folders | Kind | Files each | Size each | On Hugging Face |', '| --- | --- | ---: | ---: | --- |']
    groups = {}
    for row in checkpoints:
        key = (row['kind'], row['published'])
        groups.setdefault(key, []).append(row)
    for (kind_name, published), rows in sorted(groups.items(), key=lambda item: (item[0][1] != 'yes', item[0][0])):
        steps = [row['step'] for row in rows]
        listing = (', '.join(f'{s:,}' for s in steps) if len(steps) <= 9
                   else f'{steps[0]:,}–{steps[-1]:,}, every {config["weights_every"]:,} between the full restarts '
                        f'({len(steps)})')
        lines.append(f'| {listing} | {"full restart" if kind_name.startswith("full") else "weights only"} | {rows[0]["files"]} '
                     f'| {gb(rows[0]["bytes"])} | {"yes, receipt" if published == "yes" else "no receipt"} |')
    lines += [f'| {end["last_update"]:,} (unfinished) | full restart, not finished | {len(unfinished["files"])} | '
              f'{gb(sum(unfinished["files"].values()))} | no |', '',
              f'Each folder is uploaded from the cluster to [{receipts["repo"]}, folder {receipts["folder"]}]({hub}) '
              + (f'(linked at commit `{cp["latest_commit"][:7]}`, the newest receipt\'s; each folder\'s commit is in '
                 '[data/checkpoints.csv](data/checkpoints.csv)), ' if cp['latest_commit'] else '')
              + f'as `{receipts["folder"]}/step-NNNNNN/` with its `manifest.json`, compared with its manifest on the Hub, '
              'and given a receipt. For this report every receipt was checked again against its manifest: the manifest\'s '
              'SHA-256, and each file\'s path, size and SHA-256. The first folder\'s receipt was written at '
              f'{clock(cp["first_verified"])} UTC, the last folder\'s at {clock(cp["last_verified"])} UTC. Weights-only folders hold '
              '`lm.pt`, `hypernet/` and `policy.pt`; full restarts also hold `optimizer.pt` and `state.pt`. '
              + receipts_text(cp), '',
              '## Held-out checks during the run', '',
              f'Each check scores {design["panel_passages"]} fixed passages from {design["panel_domains"]} domains, dropout '
              "off, with the model's own tokenizer and with the single highest-gap training tokenizer so far.", '',
              f'![Held-out checks]({FIGURES["heldout"]}.png)', '',
              '| Update | Tokenizer scored (found at update) | Held-out gap | Own-tokenizer BPB | Own BPB, legal-en |',
              '| ---: | --- | ---: | ---: | ---: |']
    for row in m['rows']:
        lines.append(f'| {row["update"]:,} | {row["winner"]}, {row["vocab"]:,}, {row["split"]} ({row["winner_update"]:,}) | '
                     f'{row["heldout_gap"]:+.4f} | {row["own_bpb"]:.4f} | {row["own_by_domain"]["legal-en"]:.4f} |')
    lines += ['', f'The checks scored {m["tokenizers"]} tokenizers in all, none of them broad since update {m["last_broad"]:,}. '
              f'The update-{arabic_update:,} Arabic-only tokenizer\'s gap fell from {arabic["gap_first"]:+.3f} to '
              f'{arabic["gap_last"]:+.3f} between checks {arabic["first"]:,} and {arabic["last"]:,}; the update-{hindi_update:,} '
              f'Hindi-only tokenizer\'s from {hindi["gap_first"]:+.3f} at {hindi["first"]:,} to {hindi["gap_last"]:+.3f} at '
              f'{hindi["last"]:,} ({hindi["slope_per_1000"]:+.4f} per 1,000 updates, standard error {hindi["slope_se"]:.4f}). '
              f'Own-tokenizer BPB went from {m["own_first"]:.3f} (update 100) to {m["own_at_4000"]:.3f} (4,000) and has '
              f'stayed at {m["own_since_4000"][0]:.3f}–{m["own_since_4000"][1]:.3f}. Almost all of that early drop is legal-en '
              f'({m["legal"]["first"]:.3f} to {m["legal"]["at_5000"]:.3f} by 5,000, then up to {m["legal"]["last"]:.3f} by '
              f'{m["last"]:,}); the other eight domains moved by at most '
              f'{math.ceil(m["others_largest_change"] * 1000) / 1000:.3f} between the first and last checks.', '',
              '## Training reward', '',
              f'The reward of every update, with a {a["constants"]["moving_average"]}-update moving average:', '',
              f'![Regret at every update]({FIGURES["updates"]}.png)', '',
              '| Updates | Regret per byte (BPB) | Regret per example (nats) | Bytes scored per example | Own-tokenizer BPB |',
              '| --- | ---: | ---: | ---: | ---: |']
    lines += [f'| {span_text(row["first"], row["last"])} | {row["regret_per_byte"]:.4f} | {row["regret_per_example"]:.3f} | '
              f'{row["bytes_per_example"]:.1f} | {row["own_bpb"]:.4f} |' for row in r['by1000']]
    lines += ['', f'Regret per byte stayed between {r["flat"]["low"]:.4f} and {r["flat"]["high"]:.4f} in every block of 1,000 '
              f'updates up to update {r["flat"]["last"]:,}, then rose to {brief["regret_per_byte"]:.4f} in '
              f'{lw(a["windows"]["brief_late"])} and '
              f'{late["regret_per_byte"]:.4f} in {L}. The highest single reward was {r["highest"]["gap"]:+.4f} at update '
              f'{r["highest"]["update"]:,}; {r["negative"]} of {run["updates"]:,} rewards were below zero. The own-tokenizer BPB '
              'of the batches rose too, although the policy does not choose the text: the scored part of each window '
              f'depends on the tokenizer (see below). Every update scored {source["train_checks"]["valid_examples"]} examples. '
              f'{run["rejected_examples"]} windows in {run["updates_with_rejected_examples"]} updates (the first at update '
              f'{run["first_rejected_example"]:,}) could not be turned into an example and were replaced by the next '
              'text from the same source (see the fit rule); the log does not record whether the proposed tokenizer or the '
              f'text was the reason. In {run["at_128_positions"]:,} updates the longest example '
              f'filled all {design["positions"]} positions.', '',
              '## What the policy proposed', '',
              '**Definitions.** The kind of a proposal: if web is the only domain with a share above zero and its largest '
              f'language share is at least {a["constants"]["kind_share"]:.0%}, the kind is web-<language> (web-ar for Arabic, '
              'web-hi for Hindi, web-ru for Russian, and so on); other web-only proposals are web-mixed; a proposal with '
              'exactly one domain other than web is one-other; one with two or more domains is multi. "Narrow" means '
              'web-ar, web-hi or web-ru. Regret per byte is the reward of the update (`gap_bpb`); regret per example is the '
              f'loss difference of the two passes in nats divided by the {design["examples"]} examples; bytes per example '
              f'is the scored text in bytes divided by {design["examples"]}.', '',
              'What each proposed tokenizer was built from, per 500 updates (the table gives blocks of 2,000 updates):', '',
              f'![Proposals by kind]({FIGURES["proposals"]}.png)', '',
              '| Updates | Regex | No-regex | One domain | Web only | Narrow (web-ar, web-hi, web-ru) | web-ar | Mean vocabulary |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines += [f'| {span_text(row["first"], row["last"])} | {row["share_regex"]:.1%} | {row["share_no_regex"]:.1%} | '
              f'{row["share_one_domain"]:.1%} | {row["share_web_only"]:.1%} | {row["share_narrow"]:.1%} | '
              f'{row["share_web-ar"]:.1%} | {row["mean_vocab"]:,.0f} |' for row in r['by2000']]
    lines += ['', f'First the regex splitting rule went: {r["first500"]["share_regex"]:.1%} of proposals in updates 1–500, '
              f'{p["regex_since_5000"][0]:.1%}–{p["regex_since_5000"][1]:.1%} in every block of 1,000 updates from 5,001. '
              'Then one-domain '
              f'tokenizers: the policy\'s probability of one domain was {pol["start"]["p_one_domain"]:.3f} at the start, '
              f'{timeline[2000]["p_one_domain"]:.2f} at 2,000, {timeline[4000]["p_one_domain"]:.2f} at 4,000, '
              f'{timeline[10000]["p_one_domain"]:.2f} at 10,000 and {final["p_one_domain"]:.3f} at {final["update"]:,}. Then web '
              f'among the single domains: web only was {b(5001, 6000)["share_web_only"]:.0%} of proposals in 5,001–6,000, '
              f'{b(11001, 12000)["share_web_only"]:.0%} in 11,001–12,000 and {late["share_web_only"]:.1%} in {L}. Then one '
              f'language inside web: narrow proposals were {b(10001, 11000)["share_narrow"]:.0%} in 10,001–11,000, '
              f'{brief["share_narrow"]:.0%} in {lw(a["windows"]["brief_late"])} and {late["share_narrow"]:.1%} in {L}; web-ar '
              f'was {last500["share_web-ar"]:.1%} in {span_text(last500["first"], last500["last"])}. (That step shows late '
              'in proposals because a one-language web proposal also needs web alone; the policy\'s probability of one web '
              f'language rose alongside that of web only: {timeline[5000]["p_web_one_language"]:.3f} and '
              f'{timeline[5000]["p_web_only"]:.3f} at the 5,000 save, {timeline[9000]["p_web_one_language"]:.3f} and '
              f'{timeline[9000]["p_web_only"]:.3f} at 9,000.) Mean vocabulary was '
              f'{p["vocab_until_10000"][0]:,.0f}–{p["vocab_until_10000"][1]:,.0f} in every block of 1,000 updates until '
              '10,000 and '
              f'{late["mean_vocab"]:,.0f} in {L}; no-regex was {late["share_no_regex"]:.1%} there. The policy narrowed by '
              'choosing smaller subsets, not by making shares more peaked: at its last save the Dirichlet concentrations were '
              f'{pol["concentrations"]["domains"][0]:.2f}–{pol["concentrations"]["domains"][1]:.2f} for domains and '
              f'{pol["concentrations"]["web"][0]:.2f}–{pol["concentrations"]["web"][1]:.2f} for web languages (at 1, every '
              'split of the shares among the chosen members is equally likely).', '',
              '**Its own probabilities.** Computed exactly from the saved parameters (every subset enumerated), with a '
              'port of `scripts/direct_tokenizer_policy.py`:', '',
              f'![Policy probabilities]({FIGURES["policy"]}.png)', '',
              f'The port agrees with what the policy drew. In blocks of 1,000 updates, the numbers of draws with one domain, '
              'with web as the only domain, with web as the only domain and Arabic as its only language, and with the regex '
              f'rule are within {replay["largest_z"]:.1f} standard errors of the numbers its '
              f'probabilities predict, in all {replay["cells"]} block-and-event cells with at least '
              f'{replay["least_expected"]} draws expected both with and without the event. ' + ''.join(
                  f'In {span_text(cell["first"], cell["last"])} it drew {cell["observed"]:.0f} {EVENT_NAMES[cell["event"]]} '
                  f'proposal{"s" if cell["observed"] != 1 else ""} where {cell["expected"]:.2f} were expected. '
                  for cell in replay['rare_drawn'])
              + 'The counts are in [analysis.json](analysis.json), `policy.replay.checks`.', '',
              '## Why the average rises', '',
              f'**By kind.** Mean regret per byte (and number of proposals) per 2,000 updates from update {k["trend_after"] + 1:,}, '
              f'and its trend after update {k["trend_after"]:,} (slope per 1,000 updates ± standard error):', '',
              '| Kind | ' + ' | '.join(span_text(f, l) for f, l in sorted({(row['first'], row['last']) for row in k['rows']
                                                                          if row['first'] > k['trend_after']})) + ' | Trend |',
              '| --- |' + ' ---: |' * (len({row['first'] for row in k['rows'] if row['first'] > k['trend_after']}) + 1)]
    spans = sorted({(row['first'], row['last']) for row in k['rows'] if row['first'] > k['trend_after']})
    cells = {(row['kind'], row['first']): row for row in k['rows']}
    for name in KINDS:
        values = [cells.get((name, first)) for first, _ in spans]
        trend_ = k['trends'][name]
        lines.append(f'| {name} | ' + ' | '.join(f'{v["regret_per_byte"]:.4f} ({v["proposals"]:,})' if v else '–'
                                                 for v in values)
                     + f' | {trend_["slope_per_1000"]:+.4f} ± {trend_["se"]:.4f} |')
    mixed = [row['arhiru_share'] for row in k['rows'] if row['kind'] == 'web-mixed' and row['first'] > k['trend_after']]
    by_kind = lambda name: [row for row in k['rows'] if row['kind'] == name and row['first'] > k['trend_after']]
    one_other, multi = by_kind('one-other'), by_kind('multi')
    multi_step = next(row for row in multi if row['regret_per_byte'] > multi[0]['regret_per_byte'] + .002)
    if not (all(row['regret_per_byte'] > multi[0]['regret_per_byte'] + .002 for row in multi if row['first'] >= multi_step['first'])
            and all(row['regret_per_byte'] < one_other[0]['regret_per_byte'] + .001 for row in one_other if row['first'] <= 16000)
            and all(row['regret_per_byte'] > one_other[0]['regret_per_byte'] + .001 for row in one_other if row['first'] > 16000)):
        raise ValueError('One-other and multi no longer move as the README says')
    trend_text = lambda name: f'{k["trends"][name]["slope_per_1000"]:+.4f} ± {k["trends"][name]["se"]:.4f}'
    lines += ['', 'Within the narrow kinds regret per byte fell; no other single-language web kind rose by more than two '
              'standard errors. '
              f'web-mixed rose from {kinds_early["web-mixed"]["regret_per_byte"]:.4f} to '
              f'{kinds_late["web-mixed"]["regret_per_byte"]:.4f} while the Arabic, Hindi and Russian share of its web text went '
              f'from {mixed[0]:.2f} to {mixed[-1]:.2f}; per example its regret fell from '
              f'{kinds_early["web-mixed"]["regret_per_example"]:.2f} to {kinds_late["web-mixed"]["regret_per_example"]:.2f} '
              f'nats while its bytes per example fell from {kinds_early["web-mixed"]["bytes_per_example"]:.0f} to '
              f'{kinds_late["web-mixed"]["bytes_per_example"]:.0f}. One-other rose only after update 16,000, on few proposals '
              '(' + ' and '.join(f'{row["regret_per_byte"]:.4f} on {row["proposals"]}' for row in one_other if row['first'] > 16000)
              + f'); its own trend, {trend_text("one-other")}, cannot be told from zero. Multi rose from '
              f'{multi[0]["regret_per_byte"]:.3f} to {multi_step["regret_per_byte"]:.3f} in '
              f'{span_text(multi_step["first"], multi_step["last"])} and stayed there (trend {trend_text("multi")}). Pooled, '
              'with vocabulary, splitting rule and domain held fixed, their trend is '
              f'{o["trend"]["slope_per_1000"]:+.5f} ± {o["trend"]["se"]:.5f} per 1,000 updates (see Warning signs). At matched '
              'vocabulary, splitting rule and share of the main web language, regret per byte '
              f'after update {k["slopes_after"]:,} fell per 1,000 updates by ' + ', '.join(
                  f'{-row["slope_per_1000"]:.4f} (standard error {row["se"]:.4f}) for {row["kind"]}' for row in k['narrow_slopes'])
              + f'. For web-ar at vocabulary {a["constants"]["large_vocab"]:,} or more, regret per example fell from '
              f'{fixed[0]["regret_per_example"]:.2f} '
              f'nats ({span_text(fixed[0]["first"], fixed[0]["last"])}) to {fixed[1]["regret_per_example"]:.2f} '
              f'({span_text(fixed[1]["first"], fixed[1]["last"])}) and {fixed[2]["regret_per_example"]:.2f} '
              f'({span_text(fixed[2]["first"], fixed[2]["last"])}).', '',
              '**The shorter scored text.** Per example, the regret did not rise; the scored text got shorter:', '',
              f'![Regret per byte and per example]({FIGURES["per_byte"]}.png)', '',
              f'A narrow tokenizer needs almost one token per byte for English, code '
              f'and other Latin-script prefixes: on the held-out passages the two narrow winners needed {eng[0]:.2f}–{eng[1]:.2f} '
              f'tokens per prefix byte on code, legal-en, math-en, medical-en and web-en, against {own_lang[0]:.2f}–'
              f'{own_lang[1]:.2f} on their own language. The model\'s own tokenizer needs about {canonical_tpb:.2f} tokens per '
              'byte on the scored continuations of training batches (one-other and multi updates). Under the '
              f'{design["positions"]}-position rule such windows are cut shorter, and both halves of the reward are divided by '
              'fewer bytes.', '',
              '**Narrow against one other domain.** Narrow over one-other, by window:', '',
              '| Updates | Proposals (narrow, one-other) | Per byte | Per example | One-other bytes per example ÷ narrow | '
              'Share of the per-byte ratio due to shorter text (log scale) |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    lines += [f'| {span_text(row["first"], row["last"])} | {row["narrow"]:,}, {row["one_other"]:,} | {row["per_byte"]:.2f}× | '
              f'{row["per_example"]:.2f}× | {row["fewer_bytes"]:.2f}× | {row["bytes_share_of_log_ratio"]:.0%} |' for row in ratios]
    lines += ['', 'Per byte ≈ per example × the bytes ratio (exact for each update, approximate for these averages). The '
              'narrow kind\'s higher regret per byte is mostly, and after update '
              f'{ratios[-1]["first"] - 1:,} entirely, the shorter text: a share above 100% means narrow is lower per example. '
              'Inside a kind, regret per example does not rise with '
              f'bytes per example (updates {k["within_after"] + 1:,} on, change in regret per example in nats for every 10 more '
              'bytes per example: ' + ', '.join(
                  f'{row["kind"]} {row["nats_per_10_bytes"]:+.3f} ± {row["se"]:.3f}' for row in k['within_kind'])
              + '). That the gap is a per-window cost which a shorter span inflates is supported only indirectly: the log has no '
              'per-token losses and no common spans.', '',
              '**The decomposition.** The change in mean regret per byte over the '
              f'{len(KINDS)} kinds, split into the change in kind shares and the changes within kinds. Each part needs a '
              'weighting; the table uses the symmetric one (share changes at the average of the two kind means, mean changes '
              'at the average of the two shares):', '',
              '| From | To | Change | Kind shares | Within kinds |', '| --- | --- | ---: | ---: | ---: |']
    lines += [f'| {span_text(*row["before"])} ({row["mean_before"]:.4f}) | {span_text(*row["after"])} ({row["mean_after"]:.4f}) | '
              f'{row["change"]:+.4f} | {row["symmetric_mix"]:+.4f} | {row["symmetric_within"]:+.4f} |' for row in decomp]
    lines += ['', 'With shares and means weighted symmetrically, the shift in kinds accounts for slightly more than the whole '
              'rise and the within-kind change is small and negative; its sign depends on the weighting. With the share '
              'changes at the earlier kind means and the mean changes at the later shares, the two rows split into '
              + ', and '.join(f'{row["mix"]:+.4f} and {row["within"]:+.4f}' for row in decomp) + '; the other way round, into '
              + ', and '.join(f'{row["reverse_mix"]:+.4f} and {row["reverse_within"]:+.4f}' for row in decomp)
              + ' (kind shares, then within kinds). In every weighting the shift in kinds accounts for at least '
              f'{math.floor(100 * min(min(row["mix"], row["reverse_mix"], row["symmetric_mix"]) / row["change"] for row in decomp)):.0f}% '
              'of the rise.', '',
              '## Why the narrowing shows late', '',
              "The narrow corner paid from its first draws, but the policy's probability of it started very small, and it is "
              'the product of four choices. From the saved parameters:', '',
              '| Update | One domain | Web in the subset | Web only | Web only, Arabic only (exact subset) | ln of that |',
              '| ---: | ---: | ---: | ---: | ---: | ---: |']
    shown = [0, 2000, 5000, 9000, 12000, 17000] + [final['update']]
    lines += [f'| {u:,} | {timeline[u]["p_one_domain"]:.4f} | {timeline[u]["p_web_in"]:.4f} | {timeline[u]["p_web_only"]:.4f} | '
              f'{timeline[u]["p_web_only_ar"]:.3g} | {timeline[u]["ln_p_web_only_ar"]:.2f} |' for u in shown if u in timeline]
    lines += ['', f'Before update 8,000 the policy drew {pol["narrow_early"]["proposals"]} narrow proposals, with a mean '
              f'advantage of {pol["narrow_early"]["advantage"]:+.3f} (update 934 alone {pol["update_934"]["advantage"]:+.3f}). '
              f'But P(web only, Arabic only) started at {pol["start"]["p_web_only_ar"]:.3g} = (0.25/{design["domains"] ** 2}) × '
              f'(0.25/{design["languages"] ** 2}): the starting policy gives a subset of one domain 0.25/{design["domains"] ** 2} '
              f'of the domain draws and a subset of one language 0.25/{design["languages"] ** 2} of the language draws.', '',
              'That probability is the product of four: the probability of one domain, web\'s share of the single-domain '
              'draws, the probability of one web language, and Arabic\'s share of the single-language draws.', '',
              '| Update | One domain | Web, among single domains | One web language | Arabic, among single web languages |',
              '| ---: | ---: | ---: | ---: | ---: |']
    choices = pol['choices']
    choice = {row['update']: row for row in choices['rows']}
    lines += [f'| {u:,} | {choice[u]["one_domain"]:.4f} | {choice[u]["web_given_one_domain"]:.4f} | '
              f'{choice[u]["one_language"]:.4f} | {choice[u]["arabic_given_one_language"]:.4f} |' for u in shown if u in choice]
    c2, c5, c9, c12 = (choice[u] for u in (2000, 5000, 9000, 12000))
    begin, doubled, signal = choices['start'], choices['doubled'], pol['signal']
    cell = lambda d: (f'{d["difference"]:+.4f}'.replace('-0.0000', '0.0000').replace('+0.0000', '0.0000')
                      + f' ± {d["standard_error"]:.4f} ({d["proposals"][0]:,}, {d["proposals"][1]:,})')
    domain_span = span_text(signal['domain']['first'], signal['domain']['last'])
    language_span = span_text(signal['language']['first'], signal['language']['last'])
    until = choices['web_share_not_above_start_until']
    lines += ['', 'The four did not rise together, and their rises overlapped. Dated by the save at which each had '
              f'doubled: one domain came first (by the {doubled["one_domain"]:,} save; {c2["one_domain"]:.3f} at 2,000, from '
              f'{begin["one_domain"]:.3f}), then one web language (by {doubled["one_language"]:,}; {c2["one_language"]:.3f} at '
              f'2,000, from {begin["one_language"]:.3f}, {c5["one_language"]:.3f} at 5,000 and {c9["one_language"]:.3f} at '
              f'9,000), then web\'s share of the single-domain draws (by {doubled["web_given_one_domain"]:,}; it stayed at or '
              f'just below its starting {begin["web_given_one_domain"]:.3f} through the {until:,} save, '
              f'{c2["web_given_one_domain"]:.3f} at 2,000, and was {c5["web_given_one_domain"]:.3f} at 5,000 and '
              f'{c9["web_given_one_domain"]:.3f} at 9,000), and Arabic\'s share of the single-language draws last (by '
              f'{doubled["arabic_given_one_language"]:,}; {c9["arabic_given_one_language"]:.3f} at the 9,000 save, from '
              f'{begin["arabic_given_one_language"]:.3f}, and {c12["arabic_given_one_language"]:.3f} at 12,000).', '',
              'The log shows which draws paid more for each choice. The mean advantage of one group of draws minus '
              'another\'s, ± its standard error, with the number of proposals in the two groups:', '',
              '| Comparison | Updates | Draws | Difference |', '| --- | --- | --- | ---: |']
    lines += [f'| {"Web in the draw, against web not in it" if i == 0 else ""} | {domain_span if i == 0 else ""} | '
              f'of {row["draws"]} | {cell(row)} |' for i, row in enumerate(signal['domain']['rows'])]
    for key, label in (('one_language', 'One web language, against several'),
                       ('narrow_three', 'Arabic, Hindi or Russian alone, against another single web language')):
        lines += [f'| {label if i == 0 else ""} | {language_span if i == 0 else ""} | from {row["proposals_from"]} | '
                  f'{cell(row[key])} |' for i, row in enumerate(signal['language']['rows'])]
    full = signal['full_set']
    lines += [f'| Arabic alone, against Hindi or Russian alone | {language_span} | from web alone | '
              f'{cell(signal["language"]["arabic_against_two"])} |',
              f'| All eight web languages, against fewer | {span_text(full["first"], full["last"])} | from web and other '
              f'domains | {cell(full)} |']
    ones, narrows = signal['single_domain_proposals'], signal['web_alone_one_language_proposals']
    trio = lambda row: ', '.join(f'{row[name]:.3f}' for name in NARROW_SHARES[:-1]) + f' and {row[NARROW_SHARES[-1]]:.3f}'
    lines += ['', 'Web paid more than the other domains only in single-domain draws; in draws of five to eight domains it '
              'paid slightly less. A single web language, and a single Arabic, Hindi or Russian, paid more only in '
              'proposals built from web alone, where Arabic did not pay clearly more than Hindi or Russian. Such draws '
              f'were rare at first: single-domain proposals were {ones[0]["proposals"]:,} of the '
              f'first 1,000 updates and {ones[1]["proposals"]:,} of {span_text(ones[1]["first"], ones[1]["last"])}; proposals '
              f'from web alone with a single language were {narrows[0]["proposals"]:,} of the first 5,000 updates, '
              f'{narrows[1]["proposals"]:,} of {span_text(narrows[1]["first"], narrows[1]["last"])} and '
              f'{narrows[2]["proposals"]:,} of {span_text(narrows[2]["first"], narrows[2]["last"])}. That fits web\'s share '
              'first dipping and then rising late, and Arabic\'s share rising last: Arabic\'s, Hindi\'s and Russian\'s '
              f'shares of the single-language draws were {trio(c9)} at the 9,000 save and {trio(c12)} at 12,000. One web '
              'language rose before proposals from web alone were common: in proposals mixing web with other domains, '
              'drawing all eight web languages paid slightly less than drawing fewer (last row), which lowers the '
              'probability of the full set in favour of smaller ones. These are comparisons of advantages between groups of '
              'draws; they do not test what the policy would have learned without those draws. '
              'The language parameters change only in updates that draw web (in '
              f'{pol["updates_drawing_web"]["1-1000"]} of the first 1,000 updates and {pol["updates_drawing_web"]["5001-6000"]} '
              f'of 5,001–6,000, rejected draws included), and P(web in the subset) fell to '
              f'{pol["web_in_low"]["value"]:.2f} at the '
              f'{pol["web_in_low"]["update"]:,} save before recovering. P(web only, Arabic only) rose at every save and '
              f'passed 1% at the {pol["crossings"]["ar_1"]:,} save and 10% at the {pol["crossings"]["ar_10"]:,} save.', '',
              f'Replaying the policy\'s Adam updates from zero, from the logged draws (including the {run["rejected_draws"]} '
              f'rejected draws) and the logged advantages, reproduces all {replay["snapshots"]} saved parameter sets to within '
              f'1e-14 (largest {replay["largest_difference"]:.0e} here, and {replay["unfinished_difference"]:.0e} for the '
              'unfinished save; this is floating-point rounding), and every logged advantage equals that update\'s reward minus '
              f'the EMA (decay {design["baseline_decay"]}) of the earlier rewards'
              + (', exactly' if replay['advantage_minus_baseline_difference'] == 0 else
                 f' to within {replay["advantage_minus_baseline_difference"]:.0e}')
              + '. So nothing was scheduled, there was no restart, and the reward did not change. The policy is converging: '
              f'P(web only) was {pol["previous"]["p_web_only"]:.3f} at the {pol["previous"]["update"]:,} save and '
              f'{final["p_web_only"]:.3f} at {final["update"]:,}, and it was still moving toward Arabic (web only, Arabic only: '
              f'{pol["previous"]["p_web_only_ar"]:.3f} to {final["p_web_only_ar"]:.3f}) and smaller vocabularies (mean '
              f'{pol["previous"]["mean_vocab"]:,.0f} to {final["mean_vocab"]:,.0f}). The '
              'narrow kind\'s mean advantage fell from ' + f'{outlook["narrow_advantage"][0]["advantage"]:+.3f} '
              f'({span_text(outlook["narrow_advantage"][0]["first"], outlook["narrow_advantage"][0]["last"])}) to '
              + next(f'{row["advantage"]:+.4f} ({span_text(row["first"], row["last"])})' for row in outlook['narrow_advantage']
                     if row['first'] == a['windows']['late'][0])
              + ' as it became the baseline. If the shorter span is what pays: had a narrow proposal the same regret per '
              f'example as a one-other proposal, its shorter text alone would give about '
              f'{outlook["parity"]["narrow_at_parity"]:.3f} per byte, against the one-other tokenizers\' '
              f'{outlook["parity"]["one_other_per_byte"]:.3f} ({span_text(outlook["parity"]["first"], outlook["parity"]["last"])}), '
              'so the policy has no reason to leave; this is an extrapolation.', '',
              "## The pilot's +0.255", '',
              f'The write-up\'s frozen direct-policy search froze {prov["start"]["run"]}, let the same policy propose '
              f'{pilot["unique_tokenizers"]:,} tokenizers and reported the held-out gap of the best setting so far. Its winning '
              'updates, set against this run\'s batches of the same update numbers:', '',
              '| Search prefix | Pilot winner (update) | Pilot held-out gap | Rank of this run\'s batch at that update, by '
              'own-tokenizer BPB | '
              'This run\'s held-out gap at that check |', '| ---: | ---: | ---: | ---: | ---: |']
    lines += [f'| {row["prefix"]:,} | {row["pilot_update"]:,} | {row["pilot_gap"]:+.3f} | {row["rank"]} of {row["prefix"]:,} | '
              f'{row["run_gap"]:+.3f} |' for row in pilot['rows']]
    swaps = [u for u in run['rejected_example_updates'] if u <= pilot['unique_tokenizers']]
    swap_note = (f' Within those {pilot["unique_tokenizers"]:,} updates this run replaced '
                 + (f'one window (at update {swaps[0]:,})' if len(swaps) == 1
                    else f'{len(swaps)} windows (the first at update {swaps[0]:,})')
                 + ', so from that update on its batches can differ from the pilot\'s in the windows of one source, and the '
                 'pilot may have replaced others.' if swaps else '')
    lines += ['', f'With raw BPB as the yardstick, {n["early"]["raw_bpb_batch_r2"]:.0%} of its variation in updates 1–2,000 '
              'here is the batch (own-tokenizer BPB and bytes per example). So the pilot\'s winners look like hard text '
              f'batches; this is an inference, since the pilot\'s script and log are not in the repository.{swap_note} On the '
              'pilot\'s own '
              f'narrowing statistic (share of proposals with more than {a["constants"]["one_domain_share"]:.0%} on one domain) '
              'the two runs kept pace: '
              f'{p["one_domain_above_80"]["first"]:.1%} then {p["one_domain_above_80"]["later"]:.1%} here (updates 1–500, '
              f'1,501–2,000) against {pilot["above_80"]["steps_1_to_500"]:.1%} then {pilot["above_80"]["steps_1501_to_2000"]:.1%}. '
              'The held-out numbers are not like for like: the winner is chosen differently, the model trains here, and each '
              f'number is one draw. This run\'s reward rates math-only proposals as average ({p["math_only"]["proposals"]} '
              f'proposals, mean {p["math_only"]["mean"]:+.3f}, highest {p["math_only"]["highest"]:+.3f}), so none was ever '
              'sent to the held-out check; whether this model would also show a gap as large as the pilot\'s on one is not '
              'known.', '',
              '## Noise', '',
              'One reward is one draw of the batch and of dropout:', '',
              '| Measure | Value |', '| --- | ---: |',
              f'| Standard deviation of regret per byte, updates 1–2,000 | {n["early"]["sd"]:.4f} |',
              f'| Share of that variance explained by the tokenizer settings ({n["early"]["features"]} features) | '
              f'{n["early"]["settings_r2"]:.0%} |',
              f'| … by the regex splitting rule alone | {n["early"]["regex_r2"]:.0%} |',
              f'| … by batch difficulty and scored length (own-tokenizer BPB, bytes per example) | {n["early"]["batch_r2"]:.0%} |',
              f'| Regex against the other rules, updates 1–2,000 | {n["early"]["regex_effect"]:+.3f} |',
              f'| Narrow proposals against all, updates 1–8,000 | {n["narrow_effect"]:+.3f} |',
              f'| Standard deviation among near-identical narrow tokenizers on different batches, '
              f'{span_text(n["late"]["first"], n["late"]["last"])} | {n["late"]["sd_range"][0]:.4f}–{n["late"]["sd_range"][1]:.4f} |',
              f'| Standard deviation from dropout alone (write-up, one tokenizer, same text) | {n["dropout_sd"]:.5f} |',
              f'| Proposals of each needed to tell web-ar from web-hi at 2 standard errors, '
              f'{span_text(n["late"]["first"], n["late"]["last"])} | '
              f'{math.ceil(n["late"]["samples_for_two_se"])}–{math.ceil(n["late"]["samples_for_two_se_each_sd"])} |',
              '', 'Large effects show in single draws; a difference such as Arabic against Hindi only after many. The six '
              'tokenizer features are: ' + ', '.join(n['early']['feature_names'][:-1]) + ' and '
              + n['early']['feature_names'][-1] + '. The web-ar against web-hi count uses the raw difference of the two kinds\' '
              f'mean regret per byte ({n["late"]["ar_minus_hi"]:.4f}, not at matched settings): '
              f'{math.ceil(n["late"]["samples_for_two_se"])} with web-ar\'s standard deviation for both kinds, '
              f'{math.ceil(n["late"]["samples_for_two_se_each_sd"])} with each kind\'s own. Groups of '
              f'near-identical tokenizers: same kind and splitting rule, vocabulary within {a["constants"]["vocab_band"]:,} of '
              'the group median (standard deviation, proposals: '
              + ', '.join(f'{g["kind"]} {g["split"]} {g["sd"]:.4f}, {g["proposals"]}' for g in n['late']['groups']) + ').', '',
              '## Warning signs for non-web tokenizers', '',
              'Tokenizers not built from web text alone (one other domain, or two or more domains) per 2,000 updates, and the '
              "hypernetwork's lexical alignment loss (`lexical_loss`) per 1,000. The lexical alignment loss is a side loss the "
              'hypernetwork is also trained on (weight 0.5, per the write-up); it is not part of BPB or of the reward.', '',
              '| Updates | Proposals | Regret per byte |', '| --- | ---: | ---: |']
    lines += [f'| {span_text(row["first"], row["last"])} | {row["proposals"]:,} | {row["regret_per_byte"]:.4f} |'
              for row in o['by2000']]
    lines += ['', '| Updates | Lexical loss, one-other (proposals) | Lexical loss, web-ar (proposals) |', '| --- | ---: | ---: |']
    lines += [f'| {span_text(row["first"], row["last"])} | {row["one-other"]["lexical_loss"]:.4f} ({row["one-other"]["proposals"]}) | '
              + (f'{row["web-ar"]["lexical_loss"]:.4f} ({row["web-ar"]["proposals"]})' if row['web-ar']['proposals'] else '–')
              + ' |' for row in o['lexical'] if row['first'] > 8000]
    middle = [row['regret_per_byte'] for row in o['by2000'] if row['first'] > 8000 and row['last'] <= 16000]
    after = [row['regret_per_byte'] for row in outside_late]
    multi_lexical = [row['lexical_loss'] for row in multi]
    if multi_lexical[-1] > multi_lexical[0] or min(after) < max(middle):
        raise ValueError('The non-web paragraph no longer describes the numbers')
    lines += ['', f'Their regret per byte went from {o["by2000"][0]["regret_per_byte"]:.4f} to '
              f'{o["by2000"][3]["regret_per_byte"]:.3f} by update 8,000, stayed at {min(middle):.3f}–{max(middle):.3f} through '
              f'16,000, and was {min(after):.3f}–{max(after):.3f} after that, on {outside_late_count} proposals. With '
              'vocabulary, splitting '
              f'rule and domain held fixed, its trend after update 8,000 is {o["trend"]["slope_per_1000"]:+.5f} per 1,000 updates '
              f'(standard error {o["trend"]["se"]:.5f}; {o["trend"]["raw_slope_per_1000"]:+.5f} without the controls). The '
              'lexical loss on one-other tokenizers fell until '
              f'{span_text(o["lexical_trough"]["first"], o["lexical_trough"]["last"])} ({o["lexical_trough"]["value"]:.3f}) and '
              f'has risen since ({lex_late["one-other"]["lexical_loss"]:.3f} in {L}), while for web-ar it fell from '
              f'{lex_web_ar_start["web-ar"]["lexical_loss"]:.3f} ({span_text(lex_web_ar_start["first"], lex_web_ar_start["last"])}) '
              f'to {lex_late["web-ar"]["lexical_loss"]:.3f}. For multi tokenizers it has not risen: it stayed between '
              f'{min(multi_lexical):.3f} and {max(multi_lexical):.3f} in every block of 2,000 updates from '
              f'{multi[0]["first"]:,} (on few proposals late: '
              + ' and '.join(f'{row["proposals"]}' for row in multi if row['first'] > 16000)
              + '). Held-out own-tokenizer BPB on legal-en rose by '
              f'{m["legal"]["rise_since_5000"]:.3f} from the 5,000 check to the {m["last"]:,} check.', '',
              '## Jobs and cost', '',
              f'The experiment ran {len(jobs["jobs"])} jobs, each with one H200 and the default {run_job["allocation"]["cpu"]} CPUs '
              f'and {run_job["allocation"]["mem"]}, costed at ${jobs["usd_per_gpu_hour"]:.2f} per H200-hour:', '',
              '| Job | Part | State | Elapsed | Start | End | Node | H200-hours | Cost |',
              '| --- | --- | --- | --- | --- | --- | --- | ---: | ---: |']
    lines += [f'| {job["job"]} | {job["part"]} | {job["state"]} ({job["exit"]}) | {job["elapsed"]} | {clock(job["start"])} | '
              f'{clock(job["end"])} | {job["node"]} | {job["gpu_hours"]:.2f} | ${job["cost_usd"]:.2f} |' for job in jobs['jobs']]
    usage = a['jobs']['hyakusage']
    lines += [f'| **Total** | | | | | | | **{a["jobs"]["total_gpu_hours"]:.2f}** | **${a["jobs"]["total_cost"]:.2f}** |', '',
              f'Times are cluster time ({zone}), from `sacct`. The account\'s usage report (`hyakusage`, '
              f'{usage["period"][0]} to {usage["period"][1]}) lists {usage["jobs"]} jobs, {usage["billable_gpu_hours"]:.2f} '
              f'billable GPU-hours and ${usage["cost_usd"]:.2f}. The run took {run["seconds_per_update"]:.2f} s per update with '
              f'checks, saves and start-up included (logged update times average {run["mean_logged_seconds"]:.2f} s).', '',
              '## What is not established', '',
              '- Whether narrow tokenizers are harder per byte than broad ones when scored on identical text. A test on one '
              'saved checkpoint would settle it: regenerate logged narrow, non-web and web-mixed tokenizers from their settings '
              "and seed, score them and the model's own tokenizer on identical prefixes and continuations with dropout off, "
              'and compare per byte, per window and per token position. It needs a GPU job; it was not run.',
              '- Whether training mostly on narrow tokenizers hurt transfer to tokenizers in general. The held-out evaluation '
              'over the 1,000 pool tokenizers (`heldout-pool-4992`) was not run on this run\'s checkpoints, and there is no '
              f'{prov["start"]["run"]} run continued over the same {a["planned"]:,} updates to compare with.',
              "- The pilot's exact reward, batches and selection rule (inferred from the write-up, the "
              f'{prov["code"]["commit"]} code and the rank coincidences).',
              '- Why the stop signal had no effect.',
              f'- What the last {run["missing"]:,} updates would have shown.', '',
              '---', '',
              '[Blocks per 500 updates](blocks.csv) · [Kinds per 2,000 updates](kinds.csv) · [Policy per save](policy.csv) · '
              '[Held-out checks](milestones.csv) · [Analysis](analysis.json) · [Inputs](data/) · [Manifest](manifest.json) · '
              'PDFs: ' + ' · '.join(f'[{name.replace("_", " ")}]({name}.pdf)' for name in FIGURES.values()), '',
              '`data/` holds the compact inputs that `scripts/extract_online_tokenizer_regret.py` read from the run\'s records '
              f'(events.jsonl SHA-256 {short(source["events"]["sha256"])}, {source["events"]["bytes"]:,} bytes; every input\'s '
              'hash is in `data/source.json`). `scripts/report_online_tokenizer_regret.py` builds the rest of this folder from '
              'them alone.']
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------------------------------------- output
def csv_text(rows, digits=6):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows({key: f'{value:.{digits}f}' if isinstance(value, float) else value for key, value in row.items()}
                     for row in rows)
    return stream.getvalue()


def tables(a):
    blocks_csv = [{key: value for key, value in row.items()} for row in a['reward']['by500']]
    kinds_csv = [{key: ('' if value is None else value) for key, value in row.items()} for row in a['kinds']['rows']]
    replay = {row['update']: row for row in a['policy']['timeline']}
    policy_csv = [dict(update=row['update'], **{key: row[key] for key in (
        'p_one_domain', 'p_web_in', 'p_web_only', 'p_web_one_language', 'p_web_only_ar', 'p_web_only_hi', 'p_web_only_ru',
        'p_regex', 'p_line256', 'p_no_regex', 'mean_vocab', 'ln_p_web_only_ar')}) for row in replay.values()]
    milestones_csv = [dict(update=row['update'], winner_update=row['winner_update'], winner=row['winner'], vocab=row['vocab'],
                           split=row['split'], training_gap=row['training_gap'], heldout_gap=row['heldout_gap'],
                           own_bpb=row['own_bpb'], winner_bpb=row['winner_bpb'],
                           **{f'own_{name}': value for name, value in row['own_by_domain'].items()})
                      for row in a['milestones']['rows']]
    return {'blocks.csv': csv_text(blocks_csv), 'kinds.csv': csv_text(kinds_csv), 'policy.csv': csv_text(policy_csv, 8),
            'milestones.csv': csv_text(milestones_csv)}


def private_files(folder):
    """Report text files holding a local or unmasked cluster path, an email address, a token or the local account name."""
    patterns = [r'(?<![\w.~-])/(?:Users|home|private|tmp|var|root|mnt|scratch)/', r'/gpfs/(?![\w./-]*<user>)',
                r'(?<![\w.])~/', r'[\w.+-]+@[\w-]+(?:\.[\w-]+)+', r'\bhf_[A-Za-z0-9]{30,}']
    for name in {getpass.getuser(), Path.home().name}:
        if len(name) > 2:
            patterns.append(r'(?<![\w-])' + re.escape(name) + r'(?![\w-])')
    pattern = re.compile('|'.join(patterns), re.I)
    found = []
    for path in sorted(folder.rglob('*')):
        if path.is_file() and path.suffix in {'.md', '.json', '.csv', '.gz'}:
            text = gzip.decompress(path.read_bytes()).decode() if path.suffix == '.gz' else path.read_text(errors='replace')
            if pattern.search(text):
                found.append(path.relative_to(folder).as_posix())
    return found


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(folder):
    """Bytes and SHA-256 of every file under folder by relative path; dot files and manifest.json are left out."""
    files = {}
    for path in sorted(folder.rglob('*')):
        relative = path.relative_to(folder)
        if path.is_file() and relative.as_posix() != 'manifest.json' and not any(part.startswith('.') for part in relative.parts):
            files[relative.as_posix()] = dict(bytes=path.stat().st_size, sha256=sha256(path))
    return dict(files=files)


def json_text(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'


def build(report):
    """Write everything but data/ into report, from report/data alone."""
    d = load(report / 'data')
    analysis = analyze(d)
    records = analysis['records']
    text = readme(analysis, records['source'], records['jobs'], records['receipts'], records['checkpoints'])
    plot_all(analysis, d['updates'], report)
    for name, content in tables(analysis).items():
        (report / name).write_text(content)
    (report / 'analysis.json').write_text(json_text(analysis))
    (report / 'README.md').write_text(text)
    private = private_files(report)
    if private:
        raise ValueError('Absolute path, email address, token or account name in ' + ', '.join(private)
                         + '; manifest.json not written')
    (report / 'manifest.json').write_text(json_text(manifest(report)))
    return analysis


def outputs(report):
    names = ['README.md', 'analysis.json', 'manifest.json', 'blocks.csv', 'kinds.csv', 'policy.csv', 'milestones.csv']
    return names + [f'{stem}.{suffix}' for stem in FIGURES.values() for suffix in ('png', 'pdf')]


def differences(report):
    """The output files of report that differ from a rebuild of its data/ in a temporary folder."""
    with tempfile.TemporaryDirectory() as temporary:
        copy = Path(temporary) / 'report'
        shutil.copytree(report / 'data', copy / 'data')
        build(copy)
        return [name for name in outputs(copy) if not (report / name).is_file()
                or not filecmp.cmp(copy / name, report / name, shallow=False)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--report', type=Path, default=REPORT,
                        help='Report folder; its data/ holds the inputs (default reports/online-tokenizer-regret-20k)')
    parser.add_argument('--check', action='store_true', help='Rebuild in a temporary folder and compare; write nothing')
    args = parser.parse_args()
    if args.check:
        different = differences(args.report)
        if different:
            print('Differs from a rebuild: ' + ', '.join(different))
            sys.exit(1)
        print(f'{args.report.name}: every file matches a rebuild')
        return
    analysis = build(args.report)
    print(json.dumps(dict(updates=analysis['run']['updates'], late_regret_per_byte=round(analysis['reward']['late']['regret_per_byte'], 4),
                          replay=analysis['policy']['replay']['largest_difference'],
                          published=analysis['checkpoints']['published'])))


if __name__ == '__main__':
    main()
