"""Figure: the four methods at 40,000 updates, by three properties of the tokenizer.

The team's talk in paper form (its charts by source concentration, splitting rule and
vocabulary size), from the public score bundle cminst/anytok-eval-results (eval_bundle.py),
with every model at 40,000 updates. Mean transferred BPB over the 640 Unigram tokenizers
of each group; lower is better.

  ZeTT sampler                  a fresh random Unigram tokenizer every update
  Uniform                       uniform sampling from the 1,000-tokenizer pool
  Candidate-minus-canonical RL  the pool-based RL selector
  AutoZeTT                      Uniform's first 20,000 updates, then 20,000 of online generation

For the caption (kept out of the plot on purpose): the groups where Uniform does badly are
the groups that hold the tokenizers AutoZeTT's own policy made (157 of the 160 with a 90%
source, 141 of the 289 split without regex, 85 of the 128 smallest). On the pool's own
Unigram tokenizers AutoZeTT is slightly worse than Uniform in every group (+0.003 to +0.010).
The version that draws this is drafts/detailed/fig_results_by_property.py.
"""
import numpy as np
from matplotlib.patches import Patch

import eval_bundle as E
import style as S
from style import plt

METHODS = [('zett40', 'zett'), ('uniform40', 'uniform'), ('regret40', 'gap'), ('online', 'online')]
VOCAB_EDGES = list(range(32000, 128000, 12000))        # eight bins; the last one includes 128,000
BASE = 1.0                                             # the bars start here

# The bundle's own report page: group sizes, and the means of ZeTT sampler 40k, Uniform 40k,
# Candidate-minus-canonical RL 40k and AutoZeTT in each group.
REPORT = {
    'concentration': ([164, 271, 45, 160],
                      [(1.1292, 1.0695, 1.0782, 1.0713), (1.1215, 1.0726, 1.0842, 1.0672),
                       (1.1361, 1.1501, 1.1896, 1.0701), (1.1408, 1.2600, 1.3441, 1.0768)]),
    'splitting': ([169, 289, 182],
                  [(1.0715, 1.0561, 1.0708, 1.0607), (1.1521, 1.1614, 1.2030, 1.0760), (1.1468, 1.1280, 1.1572, 1.0721)]),
    'vocabulary': ([128, 95, 67, 72, 79, 77, 60, 62],
                   [(1.1279, 1.1897, 1.2544, 1.0735), (1.1302, 1.1417, 1.1796, 1.0687), (1.1271, 1.1217, 1.1496, 1.0700),
                    (1.1286, 1.0949, 1.1138, 1.0690), (1.1254, 1.0907, 1.1081, 1.0700), (1.1262, 1.0969, 1.1150, 1.0696),
                    (1.1364, 1.1034, 1.1201, 1.0716), (1.1361, 1.0946, 1.1094, 1.0735)]),
}


def load():
    d = E.main_panel('unigram')
    share, split, vocab = d['largest_share'], d['pretokenizer'], d['vocab_size']
    groups = {
        'concentration': [(share >= low) & (share < high) for low, high in ((0, .25), (.25, .5), (.5, .9), (.9, 1.01))],
        'splitting': [split == key for key in ('regex', 'no-regex', 'line256')],
        'vocabulary': [(vocab >= low) & (vocab < low + 12000 + (1 if low == VOCAB_EDGES[-1] else 0)) for low in VOCAB_EDGES],
    }
    means = {}
    for name, masks in groups.items():
        sizes, expected = REPORT[name]
        assert [int(mask.sum()) for mask in masks] == sizes and sum(sizes) == 640, name
        means[name] = {key: np.array([d['bpb'][key][mask].mean() for mask in masks]) for key, _ in METHODS}
        for index, row in enumerate(expected):
            for (key, _), value in zip(METHODS, row):
                assert abs(means[name][key][index] - value) < 6e-5, (name, key, value)
    return means


def bars(ax, means, ticks):
    width = 0.2
    x = np.arange(len(ticks))
    for place, (key, style_key) in enumerate(METHODS):
        ax.bar(x + (place - 1.5) * width, means[key] - BASE, width * 0.9, bottom=BASE, color=S.fill(style_key), linewidth=0)
    ax.set_xticks(x, ticks)
    ax.tick_params(axis='x', length=0)


def lines(ax, means, ticks):
    x = np.arange(len(ticks))
    for key, style_key in METHODS:
        focus = S.THEME == 'repo' and style_key == 'online'           # the repository's style: a heavier line for the focus method
        if S.THEME == 'repo':             # thin baselines with their own marker shapes, a heavy focus line (as in the talk)
            ax.plot(x, means[key], color=S.fill(style_key), marker=S.t('o', S.METHODS[style_key]['marker']),
                    lw=2.0 if focus else 1.1, ms=3.6 if focus else 2.8, zorder=4 if focus else 3)
        else:
            ax.plot(x, means[key], color=S.fill(style_key), marker='o', zorder=3)
    ax.set_xticks(x, ticks)
    if S.THEME == 'repo':
        ax.tick_params(axis='x', length=0)


def main():
    S.apply_plain()
    means = load()
    fig, axes = plt.subplots(1, 3, figsize=(S.FULL, S.t(2.25, 2.55)), sharey=True,
                             gridspec_kw=dict(width_ratios=S.t([1.15, 0.9, 1.45], [1.15, 1.12, 1.28])))
    bars(axes[0], means['concentration'], S.t(['<25%', '25–50%', '50–90%', '≥90%'], ['0–25', '25–50', '50–90', '90–100']))
    bars(axes[1], means['splitting'], ['Regex', 'No regex', 'Line ≤256'])
    lines(axes[2], means['vocabulary'], S.t(['38k', '50k', '62k', '74k', '86k', '98k', '110k', '122k'],
                                            ['38', '50', '62', '74', '86', '98', '110', '122']))
    top = S.t(1.36, 1.39)
    assert max(values.max() for group in means.values() for values in group.values()) < top
    axes[0].set_ylim(BASE, top)
    axes[0].set_yticks([1.0, 1.1, 1.2, 1.3])
    axes[0].set_ylabel(S.t('BPB (lower is better)', 'Mean raw BPB · lower is better\n40k steps · clipped scale'))
    axes[0].set_xlabel(S.t('Largest share of one text source', 'Largest share of one text source (%)'))
    if S.THEME == 'paper':                # the repo look: the panel titles already say these two
        axes[1].set_xlabel('Splitting rule')
    axes[2].set_xlabel(S.t('Vocabulary size', 'Vocabulary size (thousands)'))
    for ax in axes:
        ax.yaxis.grid(True)
        if S.THEME == 'repo':
            ax.tick_params(axis='x', labelsize=7.6)
    if S.THEME == 'repo':
        for ax in axes[1:]:
            ax.tick_params(axis='y', length=0)
    S.heading(axes[0], 'a', 'Source concentration')
    S.heading(axes[1], 'b', 'Splitting rule')
    S.heading(axes[2], 'c', 'Vocabulary size')
    S.legend_above(fig, [Patch(facecolor=S.fill(style_key), label=S.NAME[style_key]) for _, style_key in METHODS])
    S.table('fig_results_by_property', ['panel', 'group', 'method', 'mean_raw_bpb'],
            [(panel, group, S.NAME[style_key], f'{means[panel][key][index]:.4f}')
             for panel, groups in (('concentration', ['<25%', '25-50%', '50-90%', '>=90%']),
                                   ('splitting', ['regex', 'no-regex', 'line256']),
                                   ('vocabulary', ['32-43k', '44-55k', '56-67k', '68-79k', '80-91k', '92-103k', '104-115k', '116-128k']))
             for index, group in enumerate(groups) for key, style_key in METHODS])
    print(S.save(fig, 'fig_results_by_property'))


if __name__ == '__main__':
    main()
