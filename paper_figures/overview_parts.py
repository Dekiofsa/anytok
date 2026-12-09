"""Shared pieces for the Figure 1 versions (fig_overview_flow.py, _streams.py, _loop.py; earlier drafts are in drafts/).

The look is the team's reference picture: dark policy box, white generator box with sliders,
pastel token pieces, purple ZeTT hypernetwork, embedding columns, blue language model, in the
repo's Manrope font. Everything is drawn in inches on one canvas, so sizes are printed sizes.

The wording of the two returning arrows lives here, so every version says the same thing.
It follows what the trainer does (scripts/online_tokenizer_training.py at d60ee75 in the worktree
modal_results/worktrees/online-regret, checked against the run's log):
  - the reward is the paired transfer gap: the language-model loss on the scored continuations
    (in bits per byte) when the context is read through the new tokenizer, minus the loss on the
    same continuations when the context is read with the model's own tokenizer. Only the context
    is re-tokenized; the continuation is always in the model's own tokens. It is not the raw loss:
    the logged policy advantage replays exactly from the gap on all 20,000 updates;
  - the same pass updates both the hypernetwork and the language model's body. The model's own
    embedding table and its output head stay frozen, and the hypernetwork also gets a lexical loss;
  - the hypernetwork is this project's port of the ZeTT architecture, trained here ("ZeTT-style");
  - the policy has no inputs and does not choose the text the student trains on.
The full check (nine Opus agents: readers, skeptics, a critic) is kept in
modal_results/archive/2026-11-scratch/b5e42a0f-paper-figures/verify-method-facts.json.
"""
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.textpath import TextPath
import numpy as np

import style as S
from style import plt

CACHE = S.OUT.parent / '.fontcache'

INK = '#1f1f1f'
SOFT = '#6b6b6b'
POLICY = '#26262b'
KNOB = '#684bb7'
CHIPS = [('Tok', '#f6cdbe'), ('eniz', '#f8e3ae'), ('ers', '#d3e8c6')]
HYPER = ('#5535a6', '#a887e0')                          # left and right end of the gradient
EMBED = ['#b198e2', '#9479cc', '#765ab6', '#51349b']    # top to bottom
MODEL = '#2e5f7f'
GHOST = '#9a9a9a'                                       # the model's own tokenizer path
GHOST_FILL = '#ededed'
GHOST_EMBED = ['#dcdcdc', '#c4c4c4', '#ababab', '#8f8f8f']

REWARD = 'reward: continuation loss with the new-tokenizer context, minus with the model’s own tokenizer'
REWARD_PATHS = 'reward: continuation loss on the new-tokenizer path minus on the own-tokenizer path'
TRAIN = 'both trained to lower the continuation loss'

SIZE = 8.0          # box labels, points
NOTE = 6.6          # small grey notes
LABEL = 7.2         # arrow labels
BOX_H = 0.52
REACH = 0.035       # space between an arrow tip and the thing it points at


def manrope(weight):
    """A static instance of the repo's variable Manrope font (monitoring/web/Manrope.ttf)."""
    from fontTools.ttLib import TTFont
    from fontTools.varLib import instancer
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f'Manrope-{weight}.ttf'
    if not path.exists():
        font = TTFont(S.ROOT / 'monitoring/web/Manrope.ttf', recalcTimestamp=False)
        instancer.instantiateVariableFont(font, {'wght': weight}, updateFontNames=True).save(path)
    return FontProperties(fname=str(path))


BOLD, REGULAR, MONO = manrope(700), manrope(500), FontProperties(family='Menlo')


def canvas(height):
    S.apply()
    fig = plt.figure(figsize=(S.FULL, height), layout='none')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, S.FULL)
    ax.set_ylim(0, height)
    ax.axis('off')
    return fig, ax


def width_of(text, size, font):
    """Printed width of the widest line, in inches."""
    return max(TextPath((0, 0), line, size=size, prop=font).get_extents().width for line in text.split('\n')) / 72


def rounded(ax, x, y, w, h, face, edge='none', lw=0.0, radius=0.075, zorder=2, ls='-'):
    patch = FancyBboxPatch((x + radius, y + radius), w - 2 * radius, h - 2 * radius,
                           boxstyle=f'round,pad={radius},rounding_size={radius}', facecolor=face, edgecolor=edge,
                           linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(patch)
    return patch


def arrow(ax, start, end, lw=1.0, head=6.5, color=INK, zorder=4, ls='-'):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=head, lw=lw, color=color, linestyle=ls,
                                 shrinkA=0, shrinkB=0, zorder=zorder, joinstyle='miter', capstyle='butt'))


def path(ax, points, color=INK, lw=1.0, head=6.5, zorder=4):
    """A right-angled line through the points, with an arrowhead at the last one."""
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, color=color, lw=lw, solid_joinstyle='miter', solid_capstyle='butt', zorder=zorder)
    arrow(ax, points[-2], points[-1], lw=lw, head=head, color=color, zorder=zorder)


def note(ax, x, y, text, ha='center', va='top', size=NOTE, color=SOFT):
    ax.text(x, y, text, ha=ha, va=va, color=color, fontproperties=REGULAR, fontsize=size, linespacing=1.15, zorder=6)


def label(ax, x, y, text, ha='center', va='bottom', size=LABEL):
    ax.text(x, y, text, ha=ha, va=va, color=SOFT, fontproperties=REGULAR, fontsize=size, linespacing=1.15, zorder=6)


# ---- the pieces. Each has a width function and a draw function taking its left edge and mid height.

def crosshair(ax, x, y, color='white'):
    ax.add_patch(Circle((x, y), 0.070, facecolor='none', edgecolor=color, lw=1.0, zorder=5))
    ax.add_patch(Circle((x, y), 0.024, facecolor=color, edgecolor='none', zorder=5))
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ax.plot([x + dx * 0.070, x + dx * 0.105], [y + dy * 0.070, y + dy * 0.105], color=color, lw=1.0,
                solid_capstyle='round', zorder=5)


def sliders(ax, x, y, width=0.21):
    for row, at in ((0.075, 0.30), (0.0, 0.74), (-0.075, 0.46)):
        ax.plot([x - width / 2, x + width / 2], [y + row, y + row], color=KNOB, lw=1.0, solid_capstyle='round', zorder=5)
        ax.add_patch(Circle((x - width / 2 + at * width, y + row), 0.030, facecolor='white', edgecolor=KNOB, lw=1.0,
                            zorder=6))


POLICY_NAME, GENERATOR_NAME, HYPER_NAME, MODEL_NAME = ('RL adversary\npolicy', 'Tokenizer\ngenerator',
                                                       'ZeTT-style\nhypernetwork', 'Language\nmodel')


def policy_width(size=SIZE):
    return 0.11 + 0.21 + 0.085 + width_of(POLICY_NAME, size, BOLD) + 0.13


def draw_policy(ax, x, mid, size=SIZE, h=BOX_H):
    rounded(ax, x, mid - h / 2, policy_width(size), h, POLICY)
    crosshair(ax, x + 0.11 + 0.105, mid)
    ax.text(x + 0.11 + 0.21 + 0.085, mid, POLICY_NAME, ha='left', va='center', color='white', fontproperties=BOLD,
            fontsize=size, linespacing=1.12, zorder=5)


def generator_width(size=SIZE):
    return 0.12 + 0.21 + 0.095 + width_of(GENERATOR_NAME, size, BOLD) + 0.13


def draw_generator(ax, x, mid, size=SIZE, h=BOX_H):
    rounded(ax, x, mid - h / 2, generator_width(size), h, 'white', '#2b2b2b', 0.9)
    sliders(ax, x + 0.12 + 0.105, mid)
    ax.text(x + 0.12 + 0.21 + 0.095, mid, GENERATOR_NAME, ha='left', va='center', color=INK, fontproperties=BOLD,
            fontsize=size, linespacing=1.12, zorder=5)


def chip_widths(words, size=7.6, pad=0.062):
    return [width_of(word, size, MONO) + 2 * pad for word in words]


def chips_width(words, size=7.6, pad=0.062, gap=0.045):
    return sum(chip_widths(words, size, pad)) + gap * (len(words) - 1)


def draw_chips(ax, x, mid, words, faces, size=7.6, pad=0.062, gap=0.045, h=0.27, edge=INK, ink=INK):
    for word, face, w in zip(words, faces, chip_widths(words, size, pad)):
        rounded(ax, x, mid - h / 2, w, h, face, edge, 0.8, radius=0.04, zorder=3)
        ax.text(x + w / 2, mid - 0.004, word, ha='center', va='center', color=ink, fontproperties=MONO, fontsize=size,
                zorder=5)
        x += w + gap


def hyper_width(size=SIZE):
    return width_of(HYPER_NAME, size, BOLD) + 0.30


def draw_hyper(ax, x, mid, size=SIZE, h=BOX_H):
    w = hyper_width(size)
    ramp = np.linspace(0, 1, 256)[None, :, None]
    image = (1 - ramp) * np.array(to_rgb(HYPER[0])) + ramp * np.array(to_rgb(HYPER[1]))
    patch = rounded(ax, x, mid - h / 2, w, h, 'none', zorder=3)
    shown = ax.imshow(image, extent=(x, x + w, mid - h / 2, mid + h / 2), aspect='auto', interpolation='bicubic', zorder=2)
    shown.set_clip_path(patch)
    ax.text(x + w / 2, mid, HYPER_NAME, ha='center', va='center', color='white', fontproperties=BOLD, fontsize=size,
            linespacing=1.12, zorder=5)


def embed_width(columns=3, col_w=0.105, col_gap=0.05):
    return columns * col_w + (columns - 1) * col_gap


def draw_embed(ax, x, mid, shades=EMBED, columns=3, col_w=0.105, col_gap=0.05, h=BOX_H, cell_gap=0.018):
    cell_h = (h - cell_gap * (len(shades) - 1)) / len(shades)
    for column in range(columns):
        cx = x + column * (col_w + col_gap)
        for row, shade in enumerate(shades):
            top = mid + h / 2 - row * (cell_h + cell_gap)
            ax.add_patch(FancyBboxPatch((cx + 0.012, top - cell_h + 0.012), col_w - 0.024, cell_h - 0.024,
                                        boxstyle='round,pad=0.012,rounding_size=0.016', facecolor=shade,
                                        edgecolor='none', zorder=3))


def model_width(size=SIZE):
    return width_of(MODEL_NAME, size, BOLD) + 0.30


def draw_model(ax, x, low, high, size=SIZE):
    """The language model box from low to high (it may span two rows)."""
    w = model_width(size)
    rounded(ax, x, low, w, high - low, MODEL)
    ax.text(x + w / 2, (low + high) / 2, MODEL_NAME, ha='center', va='center', color='white', fontproperties=BOLD,
            fontsize=size, linespacing=1.12, zorder=5)


def spread(widths, total=S.FULL, margin=0.06, inset=0.0):
    """Left edges for pieces of the given widths, with equal gaps. `inset` is extra room kept at both ends."""
    gap = (total - 2 * margin - 2 * inset - sum(widths)) / (len(widths) - 1)
    assert gap > 0.13, f'no room for the arrows: {gap:.3f} in'
    lefts, cursor = [], margin + inset
    for w in widths:
        lefts.append(cursor)
        cursor += w + gap
    return lefts, gap


def save(fig, name):
    out = S.save(fig, name)
    print(out)
    return out


# ---- smooth connectors (for the simpler, smoother versions)

def smooth(ax, points, radius=0.14, color=INK, lw=1.0, head=6.5, zorder=4, arrow_end=True, ls='-'):
    """A line through the points whose corners are rounded with the given radius (inches), with an
    arrowhead at the last point. Use it instead of sharp right-angled elbows."""
    import math

    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath

    def toward(a, b, distance):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        t = min(distance / length, 0.5) if length else 0.0
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)

    verts, codes = [tuple(points[0])], [MPath.MOVETO]
    for before, corner, after in zip(points[:-2], points[1:-1], points[2:]):
        verts += [toward(corner, before, radius), tuple(corner), toward(corner, after, radius)]
        codes += [MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
    last = tuple(points[-1])
    stop = toward(last, points[-2], 0.05) if arrow_end else last      # the head covers the last 0.05 in
    verts.append(stop)
    codes.append(MPath.LINETO)
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor='none', edgecolor=color, lw=lw, linestyle=ls,
                           capstyle='round', joinstyle='round', zorder=zorder))
    if arrow_end:
        arrow(ax, toward(last, points[-2], 0.10), last, lw=lw, head=head, color=color, zorder=zorder)


def arc(ax, start, end, bend=0.3, color=INK, lw=1.0, head=6.5, zorder=4, ls='-'):
    """One smooth curved arrow from start to end. bend > 0 bows it to the left of the direction of travel."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=head, lw=lw, color=color, linestyle=ls,
                                 connectionstyle=f'arc3,rad={bend}', shrinkA=0, shrinkB=0, zorder=zorder,
                                 capstyle='round', joinstyle='round'))


def pill(ax, x, y, w, h, face, edge='none', lw=0.0, zorder=2):
    """A box with fully rounded ends."""
    return rounded(ax, x, y, w, h, face, edge, lw, radius=min(h, w) / 2 - 1e-3, zorder=zorder)
