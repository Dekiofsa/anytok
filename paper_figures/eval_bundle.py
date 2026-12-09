"""Reader for the public score bundle behind the 20k/40k endpoint comparison.

Source: Hugging Face dataset cminst/anytok-eval-results, revision
dc285d2037804a902a9404103ac36dc6e63a7aaa (published 2026-12-09 UTC). To fetch it again:

    hf download cminst/anytok-eval-results --repo-type dataset \
        --revision dc285d2037804a902a9404103ac36dc6e63a7aaa --local-dir <BUNDLE>

Every file is checked against the bundle's own MANIFEST.sha256 before it is read, and only
the JSON score files are read: none of the bundle's scripts is imported or run.

Protocol (the same for every model and tokenizer): 156 fixed passages in 9 domains, the
context read through the tokenizer under test, 32 continuation tokens scored per passage
(4,992 tokens, 14,429 bytes). BPB = bits per byte of the continuation, as the plain mean of
the nine domains' values (not pooled over all bytes); transfer gap = BPB minus the same
model's BPB with its own tokenizer. This is not the per-checkpoint "heldout-pool-4992"
evaluation of fig_pool_heldout: the counts are the same, but own-tokenizer BPB differs
(1.0204 here against 0.9727 there for Uniform at 20k), so absolute values from the two do
not share an axis. Their transfer gaps agree closely (pool mean 0.0695 against 0.0704).

Models (key: checkpoint)
  uniform20  Uniform sampling over the 1,000-tokenizer pool, 20,000 updates
  uniform40  the same run continued to 40,000 updates
  online     uniform20 plus 20,000 updates of on-the-fly tokenizer generation with a
             learned policy (40,000 updates in total): AutoZeTT
  regret40   Candidate-minus-canonical RL over the pool, 40,000 updates
  zett20/40  the ZeTT sampler run (a fresh random Unigram tokenizer every update)
and, on the 12 matched tokenizers only, at 20,000 updates: raw_bpb (Raw-BPB RL),
regret20 (Candidate-minus-canonical RL) and predictor (Hardness predictor).
"""
import csv
import gzip
import hashlib
import io
import json

import numpy as np

import style as S

BUNDLE = S.ROOT / 'modal_results/archive/2026-11-scratch/b5e42a0f-paper-figures/eval-results-dc285d2'
DATA = BUNDLE / 'reports/online20-vs-uniform20-regret40/data'
SHA256 = {
    'dashboard.json': '9f700b65e9b0aae49c7d85305ff99ea306041663f7577c90324e7e866aae1945',
    'fast-unigram-panel.json': 'c86f72f96e5217cbef82bd904c0e0edf563f4ad98a2e9a801aa1a0406e97b91c',
    'regret40-end-to-end-extension.json': '799aa4b02b978cbf2624d47132e48480331237361de1ec67fb9aa731053e6eb5',
    'uniform40-end-to-end-extension.json': '82c9ee70183b555b4d8c11012ad9ca2b6b9ad2384b559193a6219902fb41eae4',
    'zett-end-to-end-extension.json': '663a3a82e48846794287a9c5811ff2fb5496657d99066f0f12c207fb10310eaf',
    'zett40-end-to-end-extension.json': '9002048457549998f23324e83b1dbec8a3163fbf18d1404b1863b9c2f477f7b2',
}
EXTENSIONS = {'uniform40': 'uniform40-end-to-end-extension.json', 'regret40': 'regret40-end-to-end-extension.json',
              'zett20': 'zett-end-to-end-extension.json', 'zett40': 'zett40-end-to-end-extension.json'}
MAIN_MODELS = ('uniform20', 'uniform40', 'online', 'regret40', 'zett20', 'zett40')
GROUPS = ('original-pool', 'fresh-uniform-generator', 'seen-online-training', 'fresh-final-policy', 'heldout-ood')

_cache = {}


def read(name):
    """One of the bundle's JSON score files, after its sha256 has been checked."""
    if name not in _cache:
        blob = (DATA / name).read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        assert digest == SHA256[name], f'{name}: sha256 {digest} is not the bundle revision this figure was checked against'
        _cache[name] = json.loads(blob)
    return _cache[name]


def main_panel(algorithm=None):
    """The 1,312-tokenizer panel as arrays (or only the rows of one algorithm, e.g. 'unigram').

    Returns a dict with: id, group, algorithm, pretokenizer, vocab_size, largest_share (the
    largest share of any one text source in the tokenizer's training mixture), bpb[model],
    gap[model] and canonical[model] (each model's own-tokenizer BPB).
    """
    dashboard = read('dashboard.json')
    rows = dashboard['rows']
    assert len(rows) == 1312
    systems = {}
    canonical = {'uniform20': dashboard['canonical']['uniform_bpb'], 'online': dashboard['canonical']['online20_bpb']}
    for key, name in EXTENSIONS.items():
        extension = read(name)
        systems[key] = {row['id']: row['system'] for row in extension['main']}
        assert set(systems[key]) == {row['id'] for row in rows}, key
        canonical[key] = extension['canonical_bpb']
    keep = [row for row in rows if algorithm is None or row['algorithm'] == algorithm]
    bpb = {'uniform20': np.array([row['uniform_bpb'] for row in keep]),
           'online': np.array([row['online20_bpb'] for row in keep])}
    gap = {'uniform20': np.array([row['uniform_gap_bpb'] for row in keep]),
           'online': np.array([row['online20_gap_bpb'] for row in keep])}
    for key in EXTENSIONS:
        bpb[key] = np.array([systems[key][row['id']]['bpb'] for row in keep])
        gap[key] = np.array([systems[key][row['id']]['gap_bpb'] for row in keep])
    for key in MAIN_MODELS:      # the gap is the BPB minus one own-tokenizer BPB per model
        assert np.abs(bpb[key] - gap[key] - canonical[key]).max() < 1e-9, key
    # the dashboard repeats two of the extension files' columns: they must agree
    assert np.abs(np.array([row['regret40_bpb'] for row in keep]) - bpb['regret40']).max() < 1e-12
    assert np.abs(np.array([row['zett_bpb'] for row in keep]) - bpb['zett20']).max() < 1e-12
    assert dashboard['protocol']['scored_continuation_tokens_per_tokenizer'] == 4992 and dashboard['canonical']['scored_bytes'] == 14429
    for key, name in EXTENSIONS.items():
        protocol = read(name)['protocol']
        assert protocol['scored_tokens_per_score'] == 4992 and protocol['scored_bytes_per_score'] == 14429, key
    # The files name no checkpoint for the panel's Uniform-20k and AutoZeTT columns. Their own-tokenizer BPB is
    # bit for bit that of the 12-tokenizer panel, which does name them (see matched_panel).
    named = {model['model']: model for model in read('fast-unigram-panel.json')['models']}
    assert named['uniform']['canonical_bpb'] == canonical['uniform20'] and named['online20']['canonical_bpb'] == canonical['online']
    for row in keep:                    # the 12 held-out BPE tokenizers carry no training mixture
        assert not row['training_mix'] or abs(sum(row['training_mix'].values()) - 1.0) < 1e-6, row['id']
    return dict(
        id=np.array([row['id'] for row in keep]),
        group=np.array([row['group'] for row in keep]),
        algorithm=np.array([row['algorithm'] for row in keep]),
        pretokenizer=np.array([row['pretokenizer'] for row in keep]),
        vocab_size=np.array([row['vocab_size'] for row in keep]),
        largest_share=np.array([max(row['training_mix'].values()) if row['training_mix'] else np.nan for row in keep]),
        bpb=bpb, gap=gap, canonical=canonical,
    )


MATCHED_MODELS = ('uniform20', 'raw_bpb', 'regret20', 'predictor', 'zett20', 'uniform40', 'regret40', 'zett40', 'online')


def matched_panel():
    """The 12 matched Unigram tokenizers under all nine checkpoints.

    Returns ids (12), bpb[model] (12 values, in the order of ids), canonical[model] and
    checkpoint[model] = (repository, revision, folder).
    """
    panel = read('fast-unigram-panel.json')
    rename = {'uniform': 'uniform20', 'raw_bpb': 'raw_bpb', 'regret': 'regret20', 'hardness': 'predictor', 'online20': 'online'}
    blocks = {rename[model['model']]: model for model in panel['models']}
    assert set(blocks) == set(rename.values())
    for key, name in EXTENSIONS.items():
        blocks[key] = read(name)['fast']
    ids = [tokenizer['id'] for tokenizer in blocks['uniform20']['tokenizers']]
    assert len(ids) == 12 and len(set(ids)) == 12
    bpb, canonical, checkpoint = {}, {}, {}
    steps = {'uniform20': 20000, 'raw_bpb': 20000, 'regret20': 20000, 'predictor': 20000, 'zett20': 20000,
             'uniform40': 40000, 'regret40': 40000, 'zett40': 40000,
             'online': 20000}      # the online run's own counter: Uniform's 20,000 updates come before it
    assert len({blocks[key]['plan_sha256'] for key in MATCHED_MODELS}) == 1
    for key in MATCHED_MODELS:
        block = blocks[key]
        assert block['step'] == steps[key] == block['checkpoint']['step'], key
        by_id = {tokenizer['id']: tokenizer for tokenizer in block['tokenizers']}
        assert set(by_id) == set(ids), key
        bpb[key] = np.array([by_id[i]['bpb'] for i in ids])
        canonical[key] = block['canonical_bpb']
        assert block['scored_tokens_per_tokenizer'] == 4992 and block['scored_bytes_per_tokenizer'] == 14429, key
        for i in ids:
            assert abs(by_id[i]['bpb'] - by_id[i]['gap_bpb'] - canonical[key]) < 1e-9, (key, i)
        source = block['checkpoint']
        checkpoint[key] = (source['repo'], source['revision'], source['prefix'])
    return dict(ids=ids, bpb=bpb, canonical=canonical, checkpoint=checkpoint)


# ---- the per-checkpoint scores of the 1,000 pool tokenizers (added to the dataset on 2026-12-09 UTC, revision b3b7d33)

POOL_BUNDLE = S.ROOT / 'modal_results/archive/2026-11-scratch/b5e42a0f-paper-figures/eval-results-b3b7d33'
POOL_SCORES = POOL_BUNDLE / 'pool-trajectories/export/scores.csv.gz'
POOL_SCORES_SHA256 = '4d801ecc94234c6aac53150c6d96103d8fc80be20400bb97dcd482dc694f4d65'
POOL_COVERAGE = {'uniform': 40, 'regret': 41, 'predictor': 49, 'raw-bpb': 42}       # checkpoints per run, 172 in all


def pool_trajectories():
    """The held-out pool evaluation ("heldout-pool-4992") at every scored checkpoint of the four pool runs.

    One row per checkpoint and pool tokenizer: 172 checkpoints x 1,000 tokenizers. This is the per-checkpoint
    evaluation, not the endpoint panel above (same counts of passages, tokens and bytes, another plan).
    Returns gap[run][step] (1,000 transfer gaps, by pool index), canonical[run][step] (own-tokenizer BPB by the
    file it was read from), platform[run][step] (how many of the 1,000 tokenizers each machine scored) and pool
    (algorithm, pre-split, vocabulary size by pool index).

    Coverage: Uniform every 500 updates to 20,000; Raw-BPB RL 0 to 20,000 and 16,409; Candidate-minus-canonical
    RL ("regret") 500 to 8,000 with 2,912 and 5,288, then 9,000 to 20,000 (8,500 was not scored); Hardness
    predictor every 500 to 20,000 plus nine saves in between. It holds one number per tokenizer, not the
    per-passage scores, so intervals from resampling passages cannot be computed from it.
    Scored on four machines: Uniform on L40S; Raw-BPB RL on Tillicum H200; "regret" on L40S to 8,000 and on a
    Modal H200 after; the predictor on L40S to 7,000 and on an RTX PRO 6000 after, where the eight checkpoints
    7,500 to 11,000 keep the L40S scores of the 69 to 86% of tokenizers the first sweep had finished. In those
    eight each tokenizer's gap is taken against the own-tokenizer BPB of the machine that scored it; the two
    machines' own-tokenizer BPB differ by at most 0.0006.
    """
    blob = POOL_SCORES.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    assert digest == POOL_SCORES_SHA256, f'scores.csv.gz: sha256 {digest} is not the revision this figure was checked against'
    gap, canonical, platform, pool = {}, {}, {}, {}
    rows = 0
    with gzip.open(io.BytesIO(blob), 'rt', newline='') as stream:
        for row in csv.DictReader(stream):
            run, step = row['checkpoint'].rsplit('-', 1)
            step, index = int(step), int(row['tokenizer'])
            gap.setdefault(run, {}).setdefault(step, np.full(1000, np.nan))[index] = float(row['gap_bpb'])
            assert abs(float(row['transferred_bpb']) - float(row['canonical_bpb']) - float(row['gap_bpb'])) < 1e-9
            files = canonical.setdefault(run, {}).setdefault(step, {})
            assert files.setdefault(row['canonical_file'], float(row['canonical_bpb'])) == float(row['canonical_bpb'])
            machines = platform.setdefault(run, {}).setdefault(step, {})
            machines[row['scoring_platform']] = machines.get(row['scoring_platform'], 0) + 1
            properties = (row['algorithm'], row['pretokenizer'], int(row['vocab']))
            assert pool.setdefault(index, properties) == properties
            rows += 1
    assert rows == 172000 and {run: len(steps) for run, steps in gap.items()} == POOL_COVERAGE
    assert all(not np.isnan(values).any() for steps in gap.values() for values in steps.values())
    assert sorted(pool) == list(range(1000))
    # one machine per checkpoint, except the eight predictor checkpoints that two machines share
    mixed = sorted((run, step) for run, steps in platform.items() for step, machines in steps.items() if len(machines) > 1)
    assert mixed == [('predictor', step) for step in range(7500, 11001, 500)], mixed
    assert all(abs(max(files.values()) - min(files.values())) < 0.0006 for steps in canonical.values() for files in steps.values())
    return dict(gap=gap, canonical=canonical, platform=platform, pool=[pool[index] for index in range(1000)])
