"""Figure: choosing tokenizers from the fixed pool, scored on held-out text through training.

Data: the held-out pool evaluation at every scored checkpoint, from the public dataset
cminst/anytok-eval-results, folder pool-trajectories (eval_bundle.pool_trajectories): all
1,000 pool tokenizers on 156 fixed passages. All four methods now reach 20,000 updates.

Panels
  (a) mean transfer gap over the 1,000 tokenizers
  (b) each selector's mean gap minus Uniform's at the same update

For the caption (kept out of the plot on purpose): the tokenizers are the training pool,
only the text is held out; Uniform's own checkpoint at 5,000 scores oddly, which is the
spike there; Candidate-minus-canonical RL has no score at 8,500; the scores come from four
machines; where passages can be resampled (all of Raw-BPB RL, the other two up to 8,000 and
7,000) a difference of about 0.005 either way is inside the 95% interval. The version with
those intervals and the nine tokenizer groups is drafts/detailed/fig_pool_heldout.py.
"""
import csv

import numpy as np

import eval_bundle as E
import style as S
from style import plt

REPORT = S.ROOT / 'reports/rawbpb-heldout-pool'
RUNS = [('uniform', 'uniform'), ('raw-bpb', 'raw_bpb'), ('regret', 'gap'), ('predictor', 'predictor')]   # run -> style key


def load():
    gap = E.pool_trajectories()['gap']
    mean = {run: {step: float(values.mean()) for step, values in steps.items()} for run, steps in gap.items()}
    difference = {}
    for run, _ in RUNS[1:]:
        steps = sorted(set(mean[run]) & set(mean['uniform']))
        difference[run] = (np.array(steps), np.array([mean[run][step] - mean['uniform'][step] for step in steps]))
    # the draft's own numbers for Raw-BPB RL, and the committed comparison of Raw-BPB RL with Uniform
    for step, value in ((0, 0.4692), (8000, 0.1221), (20000, 0.0697)):
        assert abs(mean['raw-bpb'][step] - value) < 5e-5, (step, mean['raw-bpb'][step])
    with (REPORT / 'comparison.csv').open(newline='') as stream:
        published = {int(row['step']): float(row['difference']) for row in csv.DictReader(stream) if row['run'] == 'uniform'}
    steps, values = difference['raw-bpb']
    assert len(steps) == len(published) == 40
    assert max(abs(value - published[int(step)]) for step, value in zip(steps, values)) < 1e-9
    # where the three selectors end
    for run, value in (('raw-bpb', -0.0007), ('regret', 0.0036), ('predictor', -0.0002)):
        steps, values = difference[run]
        assert steps[-1] == 20000 and abs(values[-1] - value) < 5e-5, (run, values[-1])
    return mean, difference


def main():
    S.apply_plain()
    mean, difference = load()
    fig, (left, right) = plt.subplots(1, 2, figsize=(S.FULL, S.t(2.3, 2.55)))
    handles = []
    for run, style_key in RUNS[1:] + RUNS[:1]:                       # Uniform drawn last, on top
        look = S.METHODS[style_key]
        steps = [step for step in sorted(mean[run]) if S.THEME == 'paper' or step > 0]   # repo look: only Raw-BPB RL has step 0
        dashed = S.THEME == 'repo' and style_key == 'predictor'                          # a second cue for the two dark lines
        line, = left.plot(steps, [mean[run][step] for step in steps], color=look['color'], ls=(0, (3.5, 1.5)) if dashed else look['ls'],
                          label=S.NAME[style_key])
        handles.append(line)
    left.set_yscale('log')
    left.set_ylim(0.06, S.t(0.52, 0.33))
    ticks = S.t([0.07, 0.1, 0.2, 0.3, 0.5], [0.07, 0.1, 0.2, 0.3])
    left.set_yticks(ticks, [f'{tick:g}' for tick in ticks])
    left.yaxis.set_minor_formatter(plt.NullFormatter())
    left.set_xlim(0, 20000)
    S.k_ticks(left, [0, 5000, 10000, 15000, 20000])
    left.yaxis.grid(True)
    left.set_xlabel(S.t('Training updates', 'Training step'))
    left.set_ylabel(S.t('Transfer gap (BPB)', 'Transferred − canonical BPB\nlog scale · lower is better'))
    S.heading(left, 'a', S.t('Transfer gap on the 1,000 pool tokenizers', 'Held-out transfer gap, 1,000 pool tokenizers'))

    uniform = S.METHODS['uniform']
    right.axhline(0, color=uniform['color'], ls=uniform['ls'], zorder=2)
    for run, style_key in RUNS[1:]:
        steps, values = difference[run]
        dashed = S.THEME == 'repo' and style_key == 'predictor'
        right.plot(steps, values, color=S.METHODS[style_key]['color'], ls=(0, (3.5, 1.5)) if dashed else '-', zorder=3)
    low, high = -0.012, 0.035
    assert all(values.min() > low and values.max() < high for _, values in difference.values())
    right.set_ylim(low, high)
    right.set_yticks([-0.01, 0, 0.01, 0.02, 0.03], ['−0.01', '0', '+0.01', '+0.02', '+0.03'])
    right.set_xlim(0, 20000)
    S.k_ticks(right, [0, 5000, 10000, 15000, 20000])
    right.yaxis.grid(True)
    right.set_xlabel(S.t('Training updates', 'Training step'))
    right.set_ylabel(S.t('Gap minus Uniform’s (BPB)', 'Gap − Uniform’s gap (BPB)\nnegative is better'))
    S.heading(right, 'b', S.t('Difference from Uniform', 'Transfer gap minus Uniform’s'))
    S.legend_above(fig, [handles[-1]] + handles[:-1])
    S.table('fig_pool_heldout', ['step', 'method', 'mean_transferred_minus_canonical_bpb'],
            [(step, S.NAME[style_key], f'{mean[run][step]:.5f}') for run, style_key in RUNS for step in sorted(mean[run]) if step > 0])
    S.table('fig_pool_heldout_differences', ['step', 'method', 'transfer_gap_minus_uniform_gap_bpb'],
            [(int(step), S.NAME[style_key], f'{value:.5f}') for run, style_key in RUNS[1:] for step, value in zip(*difference[run])])
    print(S.save(fig, 'fig_pool_heldout'))


if __name__ == '__main__':
    main()
