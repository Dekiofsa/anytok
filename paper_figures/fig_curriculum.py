"""Figure: what the online policy proposes over its 20,000 updates, and the reward it gets.

Data: the completed online run's log (reports/online-tokenizer-regret-20k/data/updates.csv.gz),
read with the report's own loader so each proposal's kind is classified exactly as there.

Panels
  (a) share of proposed tokenizers built from several domains, from one domain, and from web
      text in one language, per 500 updates
  (b) the policy's reward (the transfer gap on the training batch, in bits per scored byte),
      per 1,000 updates: all proposals, and each of the three kinds on its own

For the caption (kept out of the plot on purpose): the reward over all proposals rises
mainly because the policy moves to the narrow kinds, which pay more per scored byte (the
shift in kinds accounts for at least 89% of the rise; HANDOFF section 10). Per example the
gap falls, and the kinds end level (4.6 to 4.9 nats), because single-language tokenizers
are scored on fewer bytes per example. The version with five kinds and the per-example
panel is drafts/detailed/fig_curriculum.py.
"""
import csv
import sys

import numpy as np
from matplotlib.patches import Patch

import style as S
from style import plt

sys.path.insert(0, str(S.ROOT / 'scripts'))
import report_online_tokenizer_regret as R  # noqa: E402

REPORT = S.ROOT / 'reports/online-tokenizer-regret-20k'
# the report's kinds, folded into three: broad to narrow
KINDS = [('several', 'Several domains'), ('one', 'One domain'), ('language', 'Web text in one language')]   # colours: S.RAMP
MIN_PROPOSALS = 20


def kind_of(row):
    kind = row['kind']
    if kind == 'multi':
        return 'several'
    return 'one' if kind in ('one-other', 'web-mixed') else 'language'


def load():
    rows = R.read_updates(REPORT / 'data' / 'updates.csv.gz')
    assert len(rows) == 20000
    kinds = np.array([kind_of(row) for row in rows])
    reward = np.array([row['gap_bpb'] for row in rows])
    # The 500-update shares must reproduce the report's blocks.csv.
    with (REPORT / 'blocks.csv').open(newline='') as stream:
        blocks = list(csv.DictReader(stream))
    assert len(blocks) == 40
    web_mixed = np.array([row['kind'] == 'web-mixed' for row in rows])
    for block in blocks:
        span = slice(int(block['first']) - 1, int(block['last']))
        assert abs((kinds[span] == 'several').mean() - float(block['share_multi'])) < 1e-9
        assert abs(((kinds[span] == 'language') | web_mixed[span]).mean() - float(block['share_web_only'])) < 1e-9
        assert abs(((kinds[span] == 'one') & ~web_mixed[span]).mean() - float(block['share_one_other'])) < 1e-9
    return kinds, reward


def main():
    S.apply_plain()
    kinds, reward = load()
    kinds_drawn = [(key, label, color) for (key, label), color in zip(KINDS, S.RAMP)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(S.FULL, S.t(2.3, 2.55)))

    edges = np.arange(0, 20001, 500)
    shares = [np.array([(kinds[a:b] == key).mean() for a, b in zip(edges[:-1], edges[1:])]) for key, *_ in KINDS]
    stack = np.array([np.append(share, share[-1]) for share in shares[::-1]])          # the narrow kind at the bottom
    left.stackplot(edges, 100 * stack, step='post', colors=[color for *_, color in kinds_drawn][::-1], linewidth=0)
    left.set_xlim(0, 20000)
    left.set_ylim(0, 100)
    left.set_yticks([0, 25, 50, 75, 100], S.t(['0', '25', '50', '75', '100'], ['0%', '25%', '50%', '75%', '100%']))
    S.k_ticks(left, [0, 5000, 10000, 15000, 20000])
    left.set_xlabel(S.t('Updates with the online policy', 'Online-training step'))
    left.set_ylabel(S.t('Proposed tokenizers (%)', 'Share of proposed tokenizers'))
    S.heading(left, 'a', 'What the policy proposes')

    edges = np.arange(0, 20001, 1000)
    centres = (edges[:-1] + edges[1:]) / 2
    plotted = []
    for key, label, color in kinds_drawn:
        points = [(centre, reward[a:b][kinds[a:b] == key].mean()) for centre, a, b in zip(centres, edges[:-1], edges[1:])
                  if (kinds[a:b] == key).sum() >= MIN_PROPOSALS]
        right.plot(*zip(*points), color=color, lw=S.t(1.3, 1.5))
        plotted += [(int(centre), label, f'{value:.5f}') for centre, value in points]
    overall = [reward[a:b].mean() for a, b in zip(edges[:-1], edges[1:])]
    assert abs(reward[:1000].mean() - 0.0454) < 5e-5 and abs(reward[-1000:].mean() - 0.0671) < 5e-5    # 0.045 to 0.067
    right.plot(centres, overall, color=S.INK, lw=1.7, marker='o', ms=3.2)
    right.set_xlim(0, 20000)
    right.set_ylim(0.03, 0.09)
    right.set_yticks([0.04, 0.06, 0.08])
    S.k_ticks(right, [0, 5000, 10000, 15000, 20000])
    right.yaxis.grid(True)
    right.set_xlabel(S.t('Updates with the online policy', 'Online-training step'))
    right.set_ylabel(S.t('Reward: transfer gap (BPB)', 'Transferred minus\ncanonical BPB'))
    S.heading(right, 'b', S.t('Reward', 'Reward (transfer gap) per 1,000 steps'))

    handles = [Patch(facecolor=color, label=label) for _, label, color in kinds_drawn]
    handles.append(plt.Line2D([], [], color=S.INK, lw=1.7, marker='o', ms=3.2, label='All proposals'))
    S.legend_above(fig, handles)
    plotted += [(int(centre), 'All proposals', f'{value:.5f}') for centre, value in zip(centres, overall)]
    S.table('fig_curriculum', ['block_centre_step', 'proposals', 'mean_reward_bpb'], plotted)
    S.table('fig_curriculum_shares', ['block_first_step', 'block_last_step', 'kind', 'share_of_proposals'],
            [(a + 1, b, label, f'{share[j]:.4f}') for (key, label), share in zip(KINDS, shares)
             for j, (a, b) in enumerate(zip(np.arange(0, 20000, 500), np.arange(500, 20001, 500)))])
    print(S.save(fig, 'fig_curriculum'))


if __name__ == '__main__':
    main()
