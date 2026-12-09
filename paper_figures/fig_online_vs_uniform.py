"""Figure: AutoZeTT against Uniform sampling at equal updates, on 640 Unigram tokenizers.

Data: the public score bundle cminst/anytok-eval-results (eval_bundle.py). Both models
have 40,000 updates: Uniform is the pool run continued to 40,000; AutoZeTT is Uniform's
first 20,000 updates plus 20,000 of online tokenizer generation with a learned policy.

Panels
  (a) one dot per tokenizer: transferred BPB under each model; below the line AutoZeTT is lower
  (b) AutoZeTT's mean BPB minus Uniform's, for all 640 and by where the tokenizer came from

For the caption (kept out of the plot on purpose): equal updates is not equal text;
AutoZeTT is lower on 332 of the 640; 0.039 of the 0.053 is transfer gap and 0.014 is its
lower own-tokenizer BPB; the 200 tokenizers from the policy carry 97% of the mean change;
9 of the 100 "proposed in training" were never trained on by the final model.
The version with these details drawn is drafts/detailed/fig_online_vs_uniform.py.
"""
import numpy as np

import eval_bundle as E
import style as S
from style import plt

ORIGINS = [('original-pool', 'Pool'), ('fresh-uniform-generator', 'New, initial generator'),
           ('seen-online-training', 'Proposed in training'), ('fresh-final-policy', 'New, final policy')]
MINUS = '−'


def signed(value):
    return f'{"+" if value > 0 else MINUS}{abs(value):.3f}'


def load():
    d = E.main_panel('unigram')
    change = d['bpb']['online'] - d['bpb']['uniform40']
    assert abs(change.mean() - -0.0533) < 5e-5 and int((change < 0).sum()) == 332      # the bundle's report page
    expected = {'original-pool': (340, 0.0069), 'fresh-uniform-generator': (100, -0.0330),
                'seen-online-training': (100, -0.1575), 'fresh-final-policy': (100, -0.1738)}
    rows = [('All 640', float(change.mean()))]
    for key, label in ORIGINS:
        mask = d['group'] == key
        count, value = expected[key]
        assert int(mask.sum()) == count and abs(change[mask].mean() - value) < 5e-5, key
        rows.append((f'{label} ({count})', float(change[mask].mean())))
    return d, rows


def main():
    S.apply_plain()
    d, rows = load()
    orange = S.METHODS['online']['color']
    fig, (left, right) = plt.subplots(1, 2, figsize=(S.FULL, S.t(2.4, 2.6)), gridspec_kw=dict(width_ratios=S.t([1.0, 1.2], [1.0, 1.3])))

    x, y = d['bpb']['uniform40'], d['bpb']['online']
    pool = d['group'] == 'original-pool'
    low, high = 1.02, 1.31
    assert x.min() > low and y.min() > low and x.max() < high and y.max() < high
    left.plot([low, high], [low, high], color=S.REF, lw=0.9, ls=(0, (4, 2)), zorder=1)
    left.scatter(x[pool], y[pool], s=6, color=S.QUIET, alpha=S.t(0.55, 0.75), linewidth=0, zorder=2, label=S.t('Pool tokenizers (340)', 'Pool (340)'))
    left.scatter(x[~pool], y[~pool], s=6, color=S.t(orange, S.INK), alpha=S.t(0.6, 0.55), linewidth=0, zorder=3,
                 label=S.t('Generated tokenizers (300)', 'Generated (300)'))
    left.set_xlim(low, high)
    left.set_ylim(low, high)
    if S.THEME == 'repo':                # equal scales: distance from the diagonal means the same on both axes
        left.set_box_aspect(1)
    left.set_xticks([1.05, 1.10, 1.15, 1.20, 1.25, 1.30])
    left.set_yticks([1.05, 1.10, 1.15, 1.20, 1.25, 1.30])
    left.set_xlabel(S.t('BPB with Uniform', 'Uniform (40k steps) raw BPB'))
    left.set_ylabel(S.t('BPB with AutoZeTT', 'Online-RL raw BPB'))
    left.legend(loc='upper left', markerscale=1.6, handletextpad=0.2)
    if S.THEME == 'repo':               # the repository's style: name the reference line and say which side is better
        left.text(1.24, 1.25, 'y = x', rotation=45, rotation_mode='anchor', transform_rotates_text=True, ha='center',
                  va='bottom', fontsize=7.5, color=S.INK2)
        left.text(1.30, 1.14, 'below the line:\nOnline-RL is better', ha='right', va='center', fontsize=7.5, color=S.INK2)
    S.heading(left, 'a', S.t('Each tokenizer', '640 Unigram tokenizers'))

    places = np.arange(len(rows))[::-1]
    values = np.array([value for _, value in rows])
    right.barh(places, values, height=0.58, color=[S.BETTER if value < 0 else S.WORSE for value in values], linewidth=0, zorder=2)
    right.axvline(0, color=S.INK, lw=0.8, zorder=3)
    printed = []
    for place, value in zip(places, values):
        printed.append(signed(value))
        right.text(value + (0.004 if value > 0 else -0.004), place, signed(value), ha='left' if value > 0 else 'right',
                   va='center', fontsize=S.t(7.5, 8), fontweight=S.t('normal', 'semibold'))
    assert printed == ['−0.053', '+0.007', '−0.033', '−0.157', '−0.174'], printed
    right.set_yticks(places, [label for label, _ in rows])
    right.tick_params(axis='y', length=0)
    right.set_xlim(-0.215, 0.04)
    right.set_xticks([-0.2, -0.1, 0.0], [f'{MINUS}0.2', f'{MINUS}0.1', '0'])
    right.xaxis.grid(True)
    right.set_xlabel(S.t('BPB relative to Uniform', 'Online-RL minus Uniform (40k) raw BPB\nnegative is better'))
    S.heading(right, 'b', S.t('Mean difference, by origin of the tokenizer', 'Mean change by tokenizer origin'))
    S.table('fig_online_vs_uniform', ['group', 'online_rl_minus_uniform_raw_bpb'], [(label, f'{value:.4f}') for label, value in rows])
    S.table('fig_online_vs_uniform_points', ['tokenizer', 'origin', 'uniform_40k_raw_bpb', 'online_rl_raw_bpb'],
            [(i, g, f'{a:.5f}', f'{b:.5f}') for i, g, a, b in zip(d['id'], d['group'], x, y)])
    print(S.save(fig, 'fig_online_vs_uniform'))


if __name__ == '__main__':
    main()
