"""Figure 1, the plain flow (the judges' first choice, with the changes they asked for).

One calm row read left to right (adversary, generator, the context in new-tokenizer pieces,
hypernetwork, predicted embeddings, language model), with two smooth returning lines: the
reward above, back to the adversary, and the training signal below, into both the hypernetwork
and the language model. Everything else is left to the caption.

Changes made after three judges compared nine candidates: the training label says "both"; a short
label sits under the token pieces ("input text", the user's wording; it was "context"); the reward label sits in a break of its line; all
connectors share one grey; the generator's outline is lighter; the hypernetwork's gradient ends
darker so its white name stays readable; the returning lines start on their boxes.
Wording follows the verified facts in overview_parts.py.
"""
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyBboxPatch

import overview_parts as P

HEIGHT = 1.50
MID = 0.78                       # height of the row's centre line
BOX_H = 0.46
RADIUS = 0.11               # corner radius of the boxes
SIZE = 7.6                  # box names, points
LABEL = 7.2                 # the two loop labels
MARGIN = 0.05
LINE = '#333333'
LW = 0.85
LOOP = LINE                 # the two returning lines: the same grey as the flow
AWAY = 0.30                 # distance of the returning lines from the boxes
HEAD = 6.0
REACH = 0.045               # space between a line's end and the thing it touches
LOOP_R = 0.10               # corner radius of the returning lines (0.17 at first; tightened at the user's request)

CHIP_EDGE = ['#e0a690', '#d9bd72', '#a6c891']


def box(ax, x, w, face, edge='none', lw=0.0):
    return P.rounded(ax, x, MID - BOX_H / 2, w, BOX_H, face, edge, lw, radius=RADIUS)


def crosshair(ax, x, y, r=0.058, color='white'):
    ax.add_patch(Circle((x, y), r, facecolor='none', edgecolor=color, lw=0.9, zorder=5))
    ax.add_patch(Circle((x, y), r * 0.33, facecolor=color, edgecolor='none', zorder=5))
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ax.plot([x + dx * r, x + dx * r * 1.5], [y + dy * r, y + dy * r * 1.5], color=color, lw=0.9,
                solid_capstyle='round', zorder=5)


def sliders(ax, x, y, width=0.18, step=0.064, knob=0.026):
    for row, at in ((step, 0.30), (0.0, 0.74), (-step, 0.46)):
        ax.plot([x - width / 2, x + width / 2], [y + row, y + row], color=P.KNOB, lw=0.9, solid_capstyle='round',
                zorder=5)
        ax.add_patch(Circle((x - width / 2 + at * width, y + row), knob, facecolor='white', edgecolor=P.KNOB, lw=0.9,
                            zorder=6))


ICON = 0.18                 # icon footprint
PAD_L, ICON_GAP, PAD_R = 0.10, 0.075, 0.12


def icon_box_width(name):
    return PAD_L + ICON + ICON_GAP + P.width_of(name, SIZE, P.BOLD) + PAD_R


def text_box_width(name):
    return P.width_of(name, SIZE, P.BOLD) + 0.25


def chip_widths(words, size=7.2, pad=0.055):
    return [P.width_of(w, size, P.MONO) + 2 * pad for w in words]


CHIP_GAP, CHIP_H = 0.04, 0.25


def chips_width(words):
    return sum(chip_widths(words)) + CHIP_GAP * (len(words) - 1)


COL_W, COL_GAP, CELL_GAP = 0.085, 0.04, 0.016


def embed_width():
    return 3 * COL_W + 2 * COL_GAP


def draw_icon_box(ax, x, name, face, ink, edge='none', lw=0.0, icon=None):
    w = icon_box_width(name)
    box(ax, x, w, face, edge, lw)
    icon(ax, x + PAD_L + ICON / 2, MID)
    ax.text(x + PAD_L + ICON + ICON_GAP, MID, name, ha='left', va='center', color=ink, fontproperties=P.BOLD,
            fontsize=SIZE, linespacing=1.12, zorder=5)


def draw_gradient_box(ax, x, name, left, right):
    w = text_box_width(name)
    ramp = np.linspace(0, 1, 256)[None, :, None]
    image = (1 - ramp) * np.array(to_rgb(left)) + ramp * np.array(to_rgb(right))
    patch = box(ax, x, w, 'none')
    shown = ax.imshow(image, extent=(x, x + w, MID - BOX_H / 2, MID + BOX_H / 2), aspect='auto',
                      interpolation='bicubic', zorder=2)
    shown.set_clip_path(patch)
    ax.text(x + w / 2, MID, name, ha='center', va='center', color='white', fontproperties=P.BOLD, fontsize=SIZE,
            linespacing=1.12, zorder=5)


def draw_text_box(ax, x, name, face):
    w = text_box_width(name)
    box(ax, x, w, face)
    ax.text(x + w / 2, MID, name, ha='center', va='center', color='white', fontproperties=P.BOLD, fontsize=SIZE,
            linespacing=1.12, zorder=5)


def draw_chips(ax, x, words, faces):
    for word, face, edge, w in zip(words, faces, CHIP_EDGE, chip_widths(words)):
        P.rounded(ax, x, MID - CHIP_H / 2, w, CHIP_H, face, edge, 0.8, radius=0.045, zorder=3)
        ax.text(x + w / 2, MID - 0.004, word, ha='center', va='center', color='#2a2a2a', fontproperties=P.MONO,
                fontsize=7.2, zorder=5)
        x += w + CHIP_GAP


def draw_embed(ax, x, shades=P.EMBED):
    h = BOX_H
    cell_h = (h - CELL_GAP * (len(shades) - 1)) / len(shades)
    for column in range(3):
        cx = x + column * (COL_W + COL_GAP)
        for row, shade in enumerate(shades):
            top = MID + h / 2 - row * (cell_h + CELL_GAP)
            r = 0.018
            ax.add_patch(FancyBboxPatch((cx + r, top - cell_h + r), COL_W - 2 * r, cell_h - 2 * r,
                                        boxstyle=f'round,pad={r},rounding_size={r}', facecolor=shade,
                                        edgecolor='none', zorder=3))


def main():
    fig, ax = P.canvas(HEIGHT)
    words, faces = [w for w, _ in P.CHIPS], [c for _, c in P.CHIPS]
    widths = [icon_box_width(P.POLICY_NAME), icon_box_width(P.GENERATOR_NAME), chips_width(words),
              text_box_width(P.HYPER_NAME), embed_width(), text_box_width(P.MODEL_NAME)]
    lefts, gap = P.spread(widths, margin=MARGIN)
    print(f'gap between pieces: {gap:.3f} in')
    centre = [x + w / 2 for x, w in zip(lefts, widths)]
    low, high = MID - BOX_H / 2, MID + BOX_H / 2

    draw_icon_box(ax, lefts[0], P.POLICY_NAME, P.POLICY, 'white', icon=crosshair)
    draw_icon_box(ax, lefts[1], P.GENERATOR_NAME, 'white', P.INK, edge='#77777d', lw=0.75, icon=sliders)
    draw_chips(ax, lefts[2], words, faces)
    draw_gradient_box(ax, lefts[3], P.HYPER_NAME, P.HYPER[0], '#9172d8')
    draw_embed(ax, lefts[4])
    draw_text_box(ax, lefts[5], P.MODEL_NAME, P.MODEL)

    for i in range(5):
        P.arrow(ax, (lefts[i] + widths[i] + REACH, MID), (lefts[i + 1] - REACH, MID), lw=LW, head=HEAD, color=LINE)

    # the reward: from the language model, over the top, back down into the adversary
    top = high + AWAY
    P.smooth(ax, [(centre[5], high), (centre[5], top), (centre[0], top), (centre[0], high + 0.02)],
             radius=LOOP_R, color=LOOP, lw=LW, head=HEAD)
    ax.text((centre[0] + centre[5]) / 2, top, 'reward: transfer gap', ha='center', va='center', color=P.INK,
            fontproperties=P.REGULAR, fontsize=LABEL, zorder=7,
            bbox=dict(boxstyle='square,pad=0.55', facecolor='white', edgecolor='none'))

    # training: one line below that rises into both the hypernetwork and the language model
    bottom = low - AWAY
    join = (centre[3] + centre[5]) / 2
    for i in (3, 5):
        P.smooth(ax, [(join, bottom), (centre[i], bottom), (centre[i], low - 0.02)], radius=LOOP_R, color=LOOP,
                 lw=LW, head=HEAD)
    P.label(ax, join, bottom - 0.045, 'both trained to lower the continuation loss', va='top', size=LABEL)
    P.note(ax, centre[2], low - 0.05, 'input text', size=7.0)

    P.save(fig, 'fig_overview_flow')


if __name__ == '__main__':
    main()
