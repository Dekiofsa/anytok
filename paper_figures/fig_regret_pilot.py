"""Figure: a specialist's regret against the plain transfer gap (the PAIRED-style pilot).

Data: modal_results/paired_pilot/analysis.json (52 tuning runs, 2026-12-08). At two checkpoints
(Uniform at 20,000 updates, and the online policy's model 20,000 updates later) a copy of the
hypernetwork is tuned for 200 steps on one tokenizer with the language model frozen, and its
loss on 156 fixed passages is read at steps 0, 10, 25, 50, 100 and 200. Two seeds per tokenizer.

  transfer gap at step 0   = the plain gap (transferred minus own-tokenizer BPB)
  regret                   = the drop in that loss from step 0 to step 200

Panels
  (a), (b) the gap along the specialist's 200 steps, at each checkpoint (mean of the two seeds)
  (c), (d) regret against the plain gap, at each checkpoint (different scales): the large marker
           is the mean of the two seeds, the small ones joined by a line are the seeds

The two checkpoints differ by 20,000 updates as well as by what was practised, so the figure
cannot say which of the two removed the regret.
"""
import json

import numpy as np

import style as S
from style import plt

SOURCE = S.ROOT / 'modal_results/paired_pilot/analysis.json'
STEPS = [0, 10, 25, 50, 100, 200]
# pilot group -> class shown. N: Arabic, Hindi, Russian web only. F: medical only, Spanish web only,
# Chinese web only. X: legal only with regex. O: ordinary mixtures. R: early regex mixtures. H: scrambled.
CLASS_OF = {'N': 'narrow', 'F': 'single', 'X': 'single', 'O': 'broad', 'R': 'broad', 'H': 'scrambled'}
CLASSES = {
    'narrow': dict(label='Web text in one language: Arabic, Hindi or Russian', color='#0072B2', marker='o', ls='-'),
    'single': dict(label='Another single language or domain: Spanish, Chinese, medical, legal', color='#009E73',
                   marker='^', ls='-'),
    'broad': dict(label='Mixtures of several domains, all languages', color=S.NEUTRAL, marker='s', ls='-'),
    'scrambled': dict(label='Scrambled vocabulary', color='#CC79A7', marker='D', ls=(0, (3, 1.3))),
}


def load():
    data = json.loads(SOURCE.read_text())
    seeds = {}
    for run in data['runs']:
        seeds.setdefault((run['checkpoint'], run['tokenizer']), []).append(run['panel']['0']['bpb'])
    cells = {}
    for cell in data['cells']:
        drop = {0: cell['panel']['0'], 10: cell['panel']['10'], 25: cell['panel']['25'], 50: cell['panel']['50'],
                100: cell['panel']['100'], 200: 0.0}          # loss above its step-200 value
        gap = [cell['gap0_panel'] - (drop[0] - drop[step]) for step in STEPS]
        key = cell['checkpoint'], cell['tokenizer']
        assert len(seeds[key]) == 2 and abs(np.mean(seeds[key]) - cell['panel']['0']) < 1e-12
        cells[key] = dict(group=cell['group'], kind=CLASS_OF[cell['group']], gap=np.array(gap),
                          gap0=cell['gap0_panel'], regret=cell['panel']['0'], seeds=sorted(seeds[key]))
    assert len(cells) == 26 and len(data['runs']) == 52
    # Spot checks against the plan's result table (panel, mean of the two seeds).
    check = cells['uniform20k', 'u15366-N']
    assert round(check['gap0'], 4) == 0.2975 and round(check['regret'], 4) == 0.1664
    check = cells['online20k', 'u05335-N']
    assert round(check['gap0'], 4) == 0.0878 and round(check['regret'], 4) == -0.0007
    # At the later checkpoint every seed of the three single-language (ar, hi, ru) tokenizers is below every
    # seed of the three ordinary mixtures (the checked statement in the pilot's results).
    narrow = [value for (where, _), cell in cells.items() if where == 'online20k' and cell['group'] == 'N'
              for value in cell['seeds']]
    ordinary = [value for (where, _), cell in cells.items() if where == 'online20k' and cell['group'] == 'O'
                for value in cell['seeds']]
    assert max(narrow) < min(ordinary)
    rho = data['summary']['uniform20k']['panel']['spearman_U_gap']
    assert data['summary']['uniform20k']['panel']['tokenizers'] == 12
    return cells, rho


def panel_curves(ax, cells, checkpoint, letter, title, ylabel):
    for (where, _name), cell in sorted(cells.items(), key=lambda item: item[1]['kind'] != 'broad'):
        if where != checkpoint:
            continue
        look = CLASSES[cell['kind']]
        ax.plot(STEPS, cell['gap'], color=look['color'], ls=look['ls'], lw=0.95, marker=look['marker'], ms=2.6,
                mec='white', mew=0.35, zorder=3 if cell['kind'] != 'broad' else 2)
    ax.set_xscale('symlog', linthresh=10, linscale=0.45)
    ax.set_xticks(STEPS, [str(step) for step in STEPS])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(-1.2, 240)
    ax.set_ylim(0.02, 0.31)
    ax.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    ax.yaxis.grid(True)
    ax.set_xlabel('Specialist tuning steps')
    if ylabel:
        ax.set_ylabel('Transfer gap on held-out text (BPB)')
    else:
        ax.tick_params(axis='y', labelleft=False)
    S.panel(ax, letter, title)


def panel_scatter(ax, cells, checkpoint, letter, title, limits, note=None):
    ax.axhline(0, color=S.REF, lw=0.6, zorder=1)
    for (where, _name), cell in cells.items():
        if where != checkpoint:
            continue
        look = CLASSES[cell['kind']]
        ax.plot([cell['gap0']] * 2, cell['seeds'], color=look['color'], lw=0.7, marker='_', ms=3.2, mew=0.7,
                zorder=2)
        ax.plot(cell['gap0'], cell['regret'], ls='none', marker=look['marker'], ms=4.0, color=look['color'],
                mec='white', mew=0.5, zorder=3)
    (x0, x1, xticks), (y0, y1, yticks) = limits
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xlabel('Plain transfer gap (BPB)')
    if note:
        ax.text(0.04, 0.97, note, transform=ax.transAxes, ha='left', va='top', fontsize=6.5, color=S.INK2,
                linespacing=0.95)
    S.panel(ax, letter, title)


def main():
    S.apply()
    cells, rho = load()
    fig, axes = plt.subplots(1, 4, figsize=(S.FULL, 2.42), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.02, 1.02]))
    panel_curves(axes[0], cells, 'uniform20k', 'a', 'Tuning at Uniform, 20k', ylabel=True)
    panel_curves(axes[1], cells, 'online20k', 'b', 'Tuning at AutoZeTT', ylabel=False)
    panel_scatter(axes[2], cells, 'uniform20k', 'c', 'Regret vs. gap, Uniform',
                  ((0.03, 0.32, [0.1, 0.2, 0.3]), (-0.012, 0.19, [0, 0.05, 0.10, 0.15])),
                  note=f'rank corr. {rho:.2f}\n(12 logged tokenizers)')
    axes[2].set_ylabel('Regret: drop over 200 steps (BPB)')
    panel_scatter(axes[3], cells, 'online20k', 'd', 'AutoZeTT (zoomed in)',
                  ((0.036, 0.098, [0.04, 0.06, 0.08]), (-0.0042, 0.0185, [0, 0.005, 0.010, 0.015])))
    handles = [plt.Line2D([], [], color=look['color'], ls=look['ls'], lw=0.95, marker=look['marker'], ms=3.4,
                          mec='white', mew=0.4) for look in CLASSES.values()]
    counts = {kind: sum(1 for (where, _), cell in cells.items() if where == 'uniform20k' and cell['kind'] == kind)
              for kind in CLASSES}
    assert counts == {'narrow': 3, 'single': 4, 'broad': 5, 'scrambled': 1}, counts
    fig.legend(handles, [f"{look['label']} ($n$ = {counts[kind]})" for kind, look in CLASSES.items()],
               loc='outside lower center', ncols=2, columnspacing=2.2, handlelength=2.4)
    print(S.save(fig, 'fig_regret_pilot'))
    print('rank agreement of regret with the plain gap at Uniform 20k (12 logged tokenizers):', round(rho, 3))


if __name__ == '__main__':
    main()
