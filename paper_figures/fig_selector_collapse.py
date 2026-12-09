"""Figure: the two REINFORCE selectors settle on one tokenizer, and not on a hard one.

Data
  Raw-BPB RL: the run's per-update log (the cleaned table built from events.jsonl; its pick
    counts are checked against the committed policy.json) and the step-20,000 ranking of all
    1,000 pool tokenizers (reports/rawbpb-pool-ranking-20000).
  Candidate-minus-canonical RL: its per-update log for updates 1 to 20,000
    (reports/regret-rl-20k-continuation/data/updates.csv.gz).

Panels
  (a) share of the last 500 picks that went to the single most-picked tokenizer
  (b) Raw-BPB RL after 20,000 updates: each pool tokenizer's probability under the policy
      against its rank by transfer gap

For the caption (kept out of the plot on purpose): the favourite in (b) is tokenizer #824,
with 97.9% of the probability and rank 633 of 1,000; the hardest tokenizer has 2.5e-10.
96% of the variance of Raw-BPB RL's learning signal comes from the batch's text, not the
tokenizer. The Hardness predictor's pick log is not published. The version with these
panels (and Candidate-minus-canonical RL's policy at 6,500) is drafts/detailed/fig_selector_collapse.py.
"""
import csv
import gzip
import json

import numpy as np

import style as S
from style import plt

LOG = S.ROOT / 'modal_results/archive/2026-11-scratch/7b43dee0-log-analysis/analysis/table.npz'
RAW_RANKING = S.ROOT / 'reports/rawbpb-pool-ranking-20000/tokenizer-ranking.csv'
RAW_POLICY = S.ROOT / 'reports/rawbpb-pool-ranking-20000/policy.json'
GAP_LOG = S.ROOT / 'reports/regret-rl-20k-continuation/data/updates.csv.gz'
WINDOW = 500


def favourite_share(picks, window=WINDOW):
    """For each update t >= window: the most-picked tokenizer of the last `window` picks and its share."""
    counts = np.zeros(1000, dtype=int)
    steps, share, favourite = [], [], []
    for t, pick in enumerate(picks, 1):
        counts[pick] += 1
        if t > window:
            counts[picks[t - window - 1]] -= 1
        if t >= window:
            top = int(counts.argmax())
            steps.append(t)
            share.append(counts[top] / window)
            favourite.append(top)
    return np.array(steps), np.array(share), np.array(favourite)


def load():
    log = np.load(LOG)
    raw = log['tokenizer_pool_index']
    assert len(raw) == 20000 and list(log['step']) == list(range(1, 20001))
    assert (np.bincount(raw, minlength=1000) == np.array(json.loads(RAW_POLICY.read_text())['counts'])).all()
    with gzip.open(GAP_LOG, 'rt', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row['step']) for row in rows] == list(range(1, 20001))
    gap = np.array([int(row['tokenizer_pool_index']) for row in rows])
    with RAW_RANKING.open(newline='') as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == 1000
    ranking = dict(index=np.array([int(row['index']) for row in table]), rank=np.array([int(row['rank']) for row in table]),
                   probability=np.array([float(row['policy_probability']) for row in table]))
    curves = {'raw_bpb': favourite_share(raw), 'gap': favourite_share(gap)}
    # the windows the draft's bar chart reports: (tokenizer, picks out of the last 500)
    for (key, at), (tokenizer, picks) in {('raw_bpb', 8000): (103, 252), ('raw_bpb', 14000): (170, 481),
                                          ('raw_bpb', 20000): (824, 396), ('gap', 6500): (771, 478),
                                          ('gap', 8500): (771, 499), ('gap', 18000): (443, 499)}.items():
        steps, share, favourite = curves[key]
        i = at - WINDOW
        assert steps[i] == at and favourite[i] == tokenizer and round(share[i] * WINDOW) == picks, (key, at)
    top = int(ranking['probability'].argmax())
    assert ranking['index'][top] == 824 and ranking['rank'][top] == 633 and round(ranking['probability'][top], 3) == 0.979
    return curves, ranking


def main():
    S.apply_plain()
    curves, ranking = load()
    fig, (left, right) = plt.subplots(1, 2, figsize=(S.FULL, S.t(2.3, 2.55)))

    rng = np.random.default_rng(20261208)                      # what uniform picking gives: about 0.8%
    expected = np.mean([np.bincount(row, minlength=1000).max() for row in rng.integers(0, 1000, size=(2000, WINDOW))]) / WINDOW
    uniform = S.METHODS['uniform']
    handles = [left.axhline(100 * expected, color=uniform['color'], ls=uniform['ls'], lw=1.1,
                            label=S.t(S.NAME['uniform'], 'Uniform (expected)'))]
    for key in ('raw_bpb', 'gap'):
        steps, share, _ = curves[key]
        line, = left.plot(steps, 100 * share, color=S.METHODS[key]['color'], lw=1.2, label=S.NAME[key])
        handles.append(line)
    left.set_xlim(0, 20000)
    left.set_ylim(*S.t((0, 100), (-3, 103)))      # repo look: room for the lines at 0% and 100%
    left.set_yticks([0, 25, 50, 75, 100], S.t(['0', '25', '50', '75', '100'], ['0%', '25%', '50%', '75%', '100%']))
    S.k_ticks(left, [0, 5000, 10000, 15000, 20000])
    left.yaxis.grid(True)
    left.set_xlabel(S.t('Training updates', 'Training step'))
    left.set_ylabel(S.t('Share of the last 500 picks (%)', 'Share of the last 500 picks'))
    S.heading(left, 'a', S.t('Picks going to the most-picked tokenizer', 'Picks on the most-picked tokenizer'))

    color = S.METHODS['raw_bpb']['color']
    probability, rank = ranking['probability'], ranking['rank']
    top = int(probability.argmax())
    rest = np.arange(len(rank)) != top
    right.scatter(rank[rest], probability[rest], s=4, color=color, alpha=0.5, linewidth=0, zorder=2)
    star = right.scatter(rank[top], probability[top], s=55, marker='*', color=S.t(S.METHODS['online']['color'], S.INK),
                         linewidth=0, zorder=3, label='Most-picked tokenizer')
    if S.THEME == 'repo':                # name the point itself (it leads the last 500 picks: 396 of them)
        right.annotate('most picked in the last 500', xy=(rank[top], probability[top]), xytext=(-8, 0), textcoords='offset points',
                       ha='right', va='center', fontsize=7.8, color=S.INK2)
    right.set_yscale('log')
    right.set_ylim(1e-11, 6)
    right.set_yticks([1, 1e-3, 1e-6, 1e-9], S.t(['1', '$10^{-3}$', '$10^{-6}$', '$10^{-9}$'], ['1', '1e−3', '1e−6', '1e−9']))
    right.yaxis.set_minor_locator(plt.NullLocator())
    right.set_xlim(-25, 1025)
    right.set_xticks([1, 250, 500, 750, 1000])
    right.set_xlabel(S.t('Tokenizers ranked by transfer gap (1 = hardest)', 'Tokenizer rank by transfer gap (1 = hardest)'))
    right.set_ylabel(S.t('Probability under the policy', 'Selection probability (log scale)'))
    if S.THEME == 'paper':
        right.legend(handles=[star], loc='upper left', handletextpad=0.2)
    S.heading(right, 'b', S.t('Raw-BPB RL after 20k updates', 'Raw-BPB RL policy after 20k steps'))
    S.legend_above(fig, handles)
    S.table('fig_selector_collapse', ['step', 'method', 'top_share_of_last_500_picks'],
            [(int(step), S.NAME[key], f'{share:.3f}') for key in ('raw_bpb', 'gap') for step, share in zip(*curves[key][:2])]
            + [('all', 'Uniform (expected, 2,000 simulated windows)', f'{expected:.5f}')])
    S.table('fig_selector_collapse_policy', ['pool_index', 'rank_by_transfer_gap', 'selection_probability'],
            [(int(i), int(r), f'{p:.6g}') for i, r, p in zip(ranking['index'], rank, probability)])
    print(S.save(fig, 'fig_selector_collapse'))


if __name__ == '__main__':
    main()
