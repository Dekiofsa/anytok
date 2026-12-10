"""Shared look for the paper figures (ICML two-column layout).

Every figure script imports this module, so names, colours and sizes change in one place.

Sizes: a figure is drawn at its final printed width (COL or FULL) and saved without
rescaling, so 8 pt text in the script is 8 pt on the page when the PDF is included with
\\includegraphics[width=\\columnwidth] (or \\textwidth for the full-width ones).

Fonts: Times New Roman with STIX math, to match the paper's body text. Fonts are embedded
as TrueType (no Type 3), which the ICML checker requires.

Colours: the Okabe-Ito set. The hues below were checked with the palette validator
(all pairs, light surface): lightness band, chroma floor and the normal-vision floor pass;
the worst colour-blind pair (green / purple) is in the band that needs a second cue, so
every series also has its own marker or line style. Contrast is >= 3:1 for all but the
sky blue of the ZeTT sampler, whose marks are drawn with a darker edge.
"""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'out'

COL = 3.25    # one ICML column, inches
FULL = 6.75   # full text width, inches

INK = '#1a1a1a'        # text, axes
INK2 = '#555555'       # secondary text
GRID = '#e3e3e3'       # hairline grid
REF = '#8a8a8a'        # reference lines
NEUTRAL = '#888888'    # context marks (3.5:1 on white)
ZETT_EDGE = '#1f6f9f'  # edge for the light sky-blue ZeTT sampler marks

# One entry per training method, named as in the paper draft. Change a label here and every figure follows.
# 'short' is the form for tight places (the long name is broken over two lines, as the draft's own figures do).
METHODS = {
    'uniform':   dict(label='Uniform sampling', short='Uniform', color='#2b2b2b', ls=(0, (4, 1.6)), marker='o'),
    'raw_bpb':   dict(label='Raw-BPB RL', short='Raw-BPB RL', color='#0072B2', ls='-', marker='s'),
    'gap':       dict(label='Candidate-minus-canonical RL', short='Candidate-minus-\ncanonical RL', color='#CC79A7', ls='-',
                      marker='D'),
    'predictor': dict(label='Hardness predictor', short='Hardness predictor', color='#009E73', ls='-', marker='^'),
    'online':    dict(label='AutoZeTT (online policy)', short='AutoZeTT', color='#D55E00', ls='-', marker='o'),
    # Okabe-Ito sky blue: passes the all-pairs checks with the four hues above, but it is light on white
    # (2.3:1), so its marks get a dark edge (ZETT_EDGE) and it is always named by a label or legend
    'zett':      dict(label='ZeTT sampler', short='ZeTT sampler', color='#56B4E9', ls=(0, (1, 1.5)), marker='v'),
}


def apply():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'],
        'mathtext.fontset': 'stix',
        'font.size': 8,
        'axes.labelsize': 8,
        'axes.titlesize': 8,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'legend.frameon': False,
        'legend.handlelength': 1.9,
        'legend.handletextpad': 0.5,
        'legend.borderaxespad': 0.3,
        'legend.labelspacing': 0.3,
        'axes.linewidth': 0.6,
        'axes.edgecolor': INK,
        'axes.labelcolor': INK,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.axisbelow': True,
        'axes.labelpad': 2.5,
        'text.color': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.minor.width': 0.4,
        'ytick.minor.width': 0.4,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'xtick.minor.size': 1.5,
        'ytick.minor.size': 1.5,
        'xtick.major.pad': 2,
        'ytick.major.pad': 2,
        'lines.linewidth': 1.2,
        'lines.markersize': 3.2,
        'patch.linewidth': 0.5,
        'grid.color': GRID,
        'grid.linewidth': 0.5,
        'grid.linestyle': '-',
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'figure.constrained_layout.use': True,
        'figure.constrained_layout.h_pad': 0.03,
        'figure.constrained_layout.w_pad': 0.03,
        'figure.constrained_layout.hspace': 0.04,
        'figure.constrained_layout.wspace': 0.04,
    })


# ---- the plain look of the data figures (2026-12-08: the user found the first versions too detailed)
# One idea per panel, standard chart types, short names, nothing written inside the plots.
# The detailed versions are kept in drafts/detailed/.

NAME = {'uniform': 'Uniform', 'raw_bpb': 'Raw-BPB RL', 'gap': 'Candidate-minus-canonical RL', 'predictor': 'Hardness predictor',
        'zett': 'ZeTT sampler', 'online': 'AutoZeTT'}
FILL = {'uniform': '#5b5b5b'}       # Uniform as a bar: a dark grey instead of the near-black of its line
QUIET = '#8a8a8a'                   # marks that are context, not a method
RAMP = ['#f0c29f', '#d9813c', '#7a3300']      # three ordered kinds, light to dark
BETTER = WORSE = METHODS['online']['color']   # bars of a signed difference from a baseline

# ---- a second look: the repository's own plotting style (2026-12-08: "follow the repo plotting style")
# From the upstream skill .agents/skills/anytok-plotting-style/SKILL.md (commit 7af10a93; a copy is in
# modal_results/archive/2026-11-scratch/b5e42a0f-paper-figures/plotting-style-skill-7af10a9/): Manrope, the four-method
# colours with the quiet baselines and the saturated green focus method, light grey grid and spines, short display
# names, labels such as "Mean raw BPB · lower is better". The figure scripts are the same; `use('repo')` before
# drawing switches the look and sends the output to out/repo_style/.
#
# One colour per method across the whole set (the skill: "a method must not change color from one panel to the next").
# The four-method colours are the skill's. Raw-BPB RL and the Hardness predictor take rose and purple from its
# general palette: the only two of its five hues that none of the four-method colours shares (its blue, orange and
# green have the hue of Uniform's blue-grey, Regret RL's clay and Online-RL's green). Upstream's own pool-trajectory
# plot gives Uniform blue, the regret selector purple, the predictor green and Raw-BPB RL orange; those are not used
# here, because the same methods would then change colour between the figures.
THEME = 'paper'
REPO_METHODS = {'zett': '#A6AAAC', 'uniform': '#8EA4B0', 'gap': '#B6927D', 'online': '#237A57', 'raw_bpb': '#C34F61',
                'predictor': '#8657BC'}
REPO_NAMES = {'zett': 'ZeTT sampler', 'uniform': 'Uniform', 'gap': 'Regret RL', 'online': 'Online-RL',
              'raw_bpb': 'Raw-BPB RL', 'predictor': 'Hardness predictor'}
REPO_ROSE = '#C34F61'
FONT_FILE = ROOT / 'monitoring/web/Manrope.ttf'
FONT_CACHE = Path(__file__).resolve().parent / '.fontcache'


def use(theme):
    """Choose the look of every figure drawn afterwards: 'paper' (the first plain set) or 'repo'."""
    global THEME, INK, INK2, GRID, REF, OUT, QUIET, RAMP, BETTER, WORSE
    assert theme in ('paper', 'repo') and THEME == 'paper', 'choose the look once, before any figure is drawn'
    if theme == 'paper':
        return
    THEME = 'repo'
    INK, INK2, GRID, REF = '#30332F', '#68727A', '#EFF0ED', '#9AA1A6'
    # context marks in a grey no method uses; difference bars in one colour (the sign is in the zero line and the values)
    QUIET, BETTER, WORSE = '#C9CCC7', REPO_METHODS['online'], REPO_METHODS['online']
    RAMP = ['#9CC8B2', '#4F9374', '#1F6B4C']                 # the focus green, light to dark (lightest still visible as a line)
    for key, color in REPO_METHODS.items():
        METHODS[key].update(color=color, ls='-', label=REPO_NAMES[key], short=REPO_NAMES[key])
    NAME.update(REPO_NAMES)
    FILL.clear()
    OUT = OUT / 'repo_style'


def t(paper, repo):
    """A piece of text that differs between the two looks."""
    return repo if THEME == 'repo' else paper


def manrope():
    """Register static cuts of the repository's variable Manrope font, so that weights work in Matplotlib."""
    from fontTools.ttLib import TTFont
    from fontTools.varLib import instancer
    from matplotlib import font_manager
    FONT_CACHE.mkdir(exist_ok=True)
    for weight in (400, 500, 600, 700):     # the font's named weights; 600 stands in for the skill's 650
        path = FONT_CACHE / f'Manrope-{weight}.ttf'
        if not path.exists():
            font = TTFont(FONT_FILE, recalcTimestamp=False)
            instancer.instantiateVariableFont(font, {'wght': weight}, updateFontNames=True).save(path)
        font_manager.fontManager.addfont(str(path))


def fill(key):
    """Bar colour of a method."""
    return FILL.get(key, METHODS[key]['color'])


def apply_plain():
    apply()
    if THEME == 'repo':
        manrope()
        plt.rcParams.update({           # the skill's Matplotlib starting point, for a two-column paper figure
            'font.family': 'Manrope', 'font.size': 8.5, 'font.weight': 'normal', 'axes.titlesize': 10, 'axes.titleweight': 'semibold',
            'axes.labelsize': 9, 'axes.labelweight': 'medium', 'axes.labelcolor': INK, 'axes.edgecolor': '#BFC3BD',
            'axes.linewidth': 0.8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'xtick.color': INK2, 'ytick.color': INK2,
            'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'text.color': INK, 'legend.fontsize': 8,
            'legend.frameon': False, 'legend.handlelength': 1.6, 'grid.color': GRID, 'grid.linewidth': 0.6,
            'grid.alpha': 1.0, 'lines.linewidth': 1.6, 'lines.markersize': 3.4, 'axes.labelpad': 5,
            'mathtext.fontset': 'custom', 'mathtext.rm': 'Manrope', 'mathtext.it': 'Manrope', 'mathtext.bf': 'Manrope:bold',
            'savefig.facecolor': 'white', 'axes.titlepad': 7,
            # breathing room sideways, not taller (2026-12-08: "a bit cramped", then "i meant wider, not taller")
            'figure.constrained_layout.w_pad': 0.08, 'figure.constrained_layout.h_pad': 0.04,
            'figure.constrained_layout.wspace': 0.16, 'figure.constrained_layout.hspace': 0.06})
        return
    plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 8.5, 'axes.titlesize': 8.5, 'xtick.labelsize': 7.5,
                         'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'lines.linewidth': 1.5, 'lines.markersize': 3.6,
                         'legend.handlelength': 1.7, 'axes.labelpad': 3.0})


def heading(ax, letter, text, size=None):
    """A plain panel title: (a) Text."""
    if THEME == 'repo':
        ax.set_title(f'({letter})  {text}', loc='left', pad=7, fontsize=size)
    else:
        ax.set_title(f'({letter}) {text}', loc='left', fontsize=8.5, pad=5)


def table(name, header, rows):
    """The plotted numbers as a tidy CSV next to the figure (the repository's style asks for one)."""
    if THEME != 'repo':
        return
    import csv
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f'{name}.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def legend_above(fig, handles, ncol=None):
    """One row of names above the panels."""
    return fig.legend(handles=handles, loc='outside upper center', ncol=ncol or len(handles), columnspacing=t(1.8, 2.6),
                      handletextpad=0.5, borderaxespad=0.1)


PANEL_HEADINGS = True   # False leaves only the (a), (b) tags, for a caption that says the rest


def panel(ax, letter, title=None, x=0.0, y=1.04):
    """Panel tag above the top-left corner: a bold (a) and an optional short heading."""
    text = rf'$\mathbf{{({letter})}}$'
    if title and PANEL_HEADINGS:
        text += ' ' + title
    ax.text(x, y, text, transform=ax.transAxes, ha='left', va='bottom', fontsize=8, color=INK)


def k_ticks(ax, ticks, axis='x'):
    """Update counts as 0, 5k, 10k, ..."""
    labels = ['0' if t == 0 else f'{t / 1000:g}k' for t in ticks]
    if axis == 'x':
        ax.set_xticks(ticks, labels)
    else:
        ax.set_yticks(ticks, labels)


def save(fig, name):
    """PDF for the paper, PNG for a quick look. Both at the figure's exact size.

    The layout is settled first. With a legend or a note outside its axes, one pass of
    constrained layout is not enough, and the PDF (written first) used to come out with a
    different layout from the PNG (written second): a legend ran off the page in the PDF
    while the PNG looked right. Check the PDF itself, not only the PNG.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    fig.set_dpi(72)                     # the PDF's own resolution, so text is measured as it will be drawn
    for _ in range(5):
        fig.draw_without_rendering()
    if THEME == 'repo':                 # the repository's style also asks for an SVG
        fig.savefig(OUT / f'{name}.svg')
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=300)
    plt.close(fig)
    return OUT / f'{name}.pdf'
