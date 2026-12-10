"""Figure: every method on the same 12 new Unigram tokenizers, at 20k and at 40k updates.

Data: the public score bundle cminst/anytok-eval-results (eval_bundle.py). The 12 tokenizers
are the Unigram counterparts of the bundle's 12 held-out byte-level BPE tokenizers; none is
in the pool. Each bar is a method's mean transferred BPB over the 12. This is the only place
where all four pool methods are scored at 20,000 updates with one protocol.

For the caption (kept out of the plot on purpose): one run per method; the 20k differences
between the pool methods (0.0005 to 0.007) are within the spread between tokenizers; AutoZeTT
is lower than Uniform at 40k on all 12, by 0.021 BPB, of which 0.007 is transfer gap; on the
12 BPE counterparts the order at 40k is the reverse. The version that shows the 12 tokenizers
one by one is drafts/detailed/fig_matched_tokenizers.py.
"""
import numpy as np

import eval_bundle as E
import style as S
from style import plt

BASE = 1.0
BLOCKS = [
    ('20k updates', [('uniform20', 'uniform'), ('raw_bpb', 'raw_bpb'), ('regret20', 'gap'), ('predictor', 'predictor'),
                     ('zett20', 'zett')]),
    ('40k updates', [('uniform40', 'uniform'), ('regret40', 'gap'), ('zett40', 'zett'), ('online', 'online')]),
]
# the repository's look: its fixed method order (ZeTT sampler, Uniform, Regret RL, ..., Online-RL last)
REPO_BLOCKS = [
    ('20k training steps', [('zett20', 'zett'), ('uniform20', 'uniform'), ('regret20', 'gap'), ('raw_bpb', 'raw_bpb'),
                            ('predictor', 'predictor')]),
    ('40k training steps', [('zett40', 'zett'), ('uniform40', 'uniform'), ('regret40', 'gap'), ('online', 'online')]),
]
# the bundle's own report and the earlier page's five-way table
EXPECTED = {'uniform20': 1.1047, 'raw_bpb': 1.1052, 'regret20': 1.1115, 'predictor': 1.1024, 'online': 1.0605,
            'uniform40': 1.0818, 'regret40': 1.0938, 'zett20': 1.1727, 'zett40': 1.1497}


def load():
    d = E.matched_panel()
    mean = {key: float(values.mean()) for key, values in d['bpb'].items()}
    for key, value in EXPECTED.items():
        assert abs(mean[key] - value) < 5e-5, (key, mean[key])
    return mean


def main():
    S.apply_plain()
    mean = load()
    names = dict(S.NAME)
    if S.THEME == 'paper':
        names['gap'] = 'Candidate-minus-\ncanonical RL'              # two lines: the figure is one column wide
    fig, axes = plt.subplots(2, 1, figsize=(S.COL, S.t(2.75, 3.1)), sharex=True, gridspec_kw=dict(height_ratios=[5, 4]))
    written = []
    for ax, letter, (title, rows) in zip(axes, 'ab', S.t(BLOCKS, REPO_BLOCKS)):
        places = np.arange(len(rows))[::-1]
        values = np.array([mean[key] for key, _ in rows])
        ax.barh(places, values - BASE, left=BASE, height=S.t(0.62, 0.58), color=[S.fill(style_key) for _, style_key in rows], linewidth=0)
        for place, value in zip(places, values):
            ax.text(value + 0.003, place, f'{value:.4f}', ha='left', va='center', fontsize=S.t(7.5, 8), fontweight=S.t('normal', 'medium'))
        written += [(title, S.NAME[style_key], f'{value:.4f}') for (_, style_key), value in zip(rows, values)]
        ax.set_yticks(places, [names[style_key] for _, style_key in rows])
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        S.heading(ax, letter, title, size=S.t(None, 9))
    axes[1].set_xlim(BASE, 1.215)
    axes[1].set_xticks([1.0, 1.05, 1.10, 1.15, 1.20])
    axes[1].set_xlabel(S.t('Mean BPB on 12 new tokenizers (lower is better)',
                           'Mean raw BPB · lower is better\n12 new Unigram tokenizers · clipped scale'), fontsize=S.t(8.5, 8))
    S.table('fig_matched_tokenizers', ['updates', 'method', 'mean_raw_bpb'], written)
    print(S.save(fig, 'fig_matched_tokenizers'))


if __name__ == '__main__':
    main()
