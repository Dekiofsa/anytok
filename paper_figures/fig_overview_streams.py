"""Figure 1, two streams: the version that draws the transfer gap itself.

One context leaves on two smooth streams. The coloured one is split by the adversary's new
tokenizer and read through the ZeTT-style hypernetwork; the grey one is the same context read with
the model's own tokenizer. Both enter the one language model, and the adversary's reward is the
difference between the two continuation losses (the transfer gap). The hypernetwork and the
language model are both trained to lower the coloured stream's loss. Everything else is left to
the caption.

Changes made after three judges compared nine candidates: the grey pieces are labelled as the
model's own tokenizer; the training line now starts at the coloured stream's loss, so it is
clear which loss trains both; the token pieces are outlined in their own tone and the
generator's outline is lighter, as in the plain flow. After the last check: two grey embedding
columns for the two grey pieces, and the training line names the continuation loss, because a
first-time reader had taken the loss to be on the context itself. ("Token" + "izers" is how the
model's real tokenizer splits "Tokenizers"; a checker confirmed it against its merge table.) Wording follows the verified facts in
overview_parts.py.
"""
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path as MPath

import overview_parts as P

H = 2.20                      # figure height, inches (the limit is 2.2)
SIZE = 7.8                    # box labels, points
NOTE = 6.8                    # soft notes, points
LW = 0.9                      # connector width, points
HEAD = 6.0
REACH = 0.04                  # space between an arrow tip and what it points at
ELBOW_R = 0.09                # corner radius of the bent lines (0.14 at first; tightened at the user's request)

FLOW = '#6f55c2'              # the coloured stream
GREY = '#a7a7a7'              # the grey stream
GREY_INK = '#5c5c5c'
CONTEXT_EDGE = GREY

Y_TOP = 2.075                 # the reward's return line
Y_ADV = 1.625                 # adversary and generator
Y_NEW = 0.995                 # coloured stream
Y_OWN = 0.375                 # grey stream
Y_MID = (Y_NEW + Y_OWN) / 2
BOX_H = 0.42
HYPER_H = 0.44
EMBED_H = 0.42
OWN_EMBED_H = 0.40
CHIP_H = 0.25

NEW_WORDS = [w for w, _ in P.CHIPS]
NEW_FACES = [c for _, c in P.CHIPS]
OWN_WORDS = ['Token', 'izers']           # the same word as the model's own tokenizer might split it (illustration)


def bezier(ax, a, b, color, lw=LW, head=True, zorder=4, pull=0.5):
    """A smooth S-curve from a to b that leaves and arrives horizontally, with an arrowhead at b."""
    end = (b[0] - 0.10, b[1]) if head else b
    dx = end[0] - a[0]
    verts = [a, (a[0] + pull * dx, a[1]), (end[0] - pull * dx, end[1]), end]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor='none', edgecolor=color, lw=lw, capstyle='round',
                           zorder=zorder))
    if head:
        P.arrow(ax, end, b, lw=lw, head=HEAD, color=color, zorder=zorder)


def text_on_line(ax, x, y, text, color=P.SOFT, size=NOTE, pad=0.05):
    """A short label sitting in a gap cut into a line."""
    ax.text(x, y, text, ha='center', va='center', color=color, fontproperties=P.REGULAR, fontsize=size, zorder=7,
            bbox=dict(boxstyle=f'square,pad={pad * 72 / size:.2f}', facecolor='white', edgecolor='none'))


def soft(ax, x, y, text, ha='center', va='top', color=P.SOFT, size=NOTE):
    ax.text(x, y, text, ha=ha, va=va, color=color, fontproperties=P.REGULAR, fontsize=size, linespacing=1.15,
            zorder=6)


def main():
    fig, ax = P.canvas(H)
    margin = 0.07

    # ---- widths of the pieces
    w_adv = P.policy_width(SIZE)
    w_gen = P.generator_width(SIZE)
    w_new = P.chips_width(NEW_WORDS, size=7.4, pad=0.058, gap=0.04)
    w_own = P.chips_width(OWN_WORDS, size=7.4, pad=0.058, gap=0.04)
    w_hyp = P.hyper_width(SIZE)             # exactly the width draw_hyper() draws
    w_emb = P.embed_width()
    w_mod = P.model_width(SIZE) + 0.04
    w_ctx = P.width_of('Tokenizers', 7.4, P.MONO) + 0.17

    # ---- left: the adversary above the context; the generator above the new tokenizer's pieces
    x_adv = margin
    x_gen = x_adv + w_adv + 0.30
    c_gen = x_gen + w_gen / 2
    x_new = c_gen - w_new / 2                 # the coloured pieces sit right under the generator
    x_own = c_gen - w_own / 2
    x_ctx = margin

    # ---- right: the junction and the return line
    x_out = P.S.FULL - margin - 0.02          # the return line's vertical run
    r_j = 0.075
    x_j = x_out - 0.28                         # the junction's centre
    x_mod = x_j - 0.37 - w_mod
    # the hypernetwork and the embeddings share the room between the pieces and the model equally
    gap = (x_mod - (x_new + w_new) - w_hyp - w_emb) / 3
    x_hyp = x_new + w_new + gap
    x_emb = x_hyp + w_hyp + gap
    c_hyp, c_mod, c_emb = x_hyp + w_hyp / 2, x_mod + w_mod / 2, x_emb + w_emb / 2

    # ---- the pieces
    P.draw_policy(ax, x_adv, Y_ADV, size=SIZE, h=BOX_H)
    P.draw_generator(ax, x_gen, Y_ADV, size=SIZE, h=BOX_H)
    P.rounded(ax, x_gen, Y_ADV - BOX_H / 2, w_gen, BOX_H, 'none', 'white', 1.6, zorder=2)      # hide the dark outline
    P.rounded(ax, x_gen, Y_ADV - BOX_H / 2, w_gen, BOX_H, 'none', '#77777d', 0.75, zorder=2)   # a lighter one
    x_chip = x_new
    for word, face, edge, cw in zip(NEW_WORDS, NEW_FACES, ['#e0a690', '#d9bd72', '#a6c891'],
                                    P.chip_widths(NEW_WORDS, 7.4, 0.058)):
        P.draw_chips(ax, x_chip, Y_NEW, [word], [face], size=7.4, pad=0.058, h=CHIP_H, edge=edge)
        x_chip += cw + 0.04
    P.draw_chips(ax, x_own, Y_OWN, OWN_WORDS, ['#f1f1f1'] * 2, size=7.4, pad=0.058, gap=0.04, h=CHIP_H, edge=GREY,
                 ink=GREY_INK)
    P.draw_hyper(ax, x_hyp, Y_NEW, size=SIZE, h=HYPER_H)
    P.draw_embed(ax, x_emb, Y_NEW, h=EMBED_H)
    own_shift = (0.105 + 0.05) / 2          # two grey columns for the two grey pieces, centred under the three
    P.draw_embed(ax, x_emb + own_shift, Y_OWN, shades=P.GHOST_EMBED, h=OWN_EMBED_H, columns=2)
    mod_low, mod_high = Y_OWN - 0.23, Y_NEW + 0.24
    P.rounded(ax, x_mod, mod_low, w_mod, mod_high - mod_low, P.MODEL, radius=0.09)
    ax.text(c_mod, (mod_low + mod_high) / 2, P.MODEL_NAME, ha='center', va='center', color='white',
            fontproperties=P.BOLD, fontsize=SIZE, linespacing=1.12, zorder=5)

    # the context: one word, before any tokenizer has split it
    P.pill(ax, x_ctx, Y_MID - CHIP_H / 2, w_ctx, CHIP_H, 'white', CONTEXT_EDGE, 0.8, zorder=3)
    ax.text(x_ctx + w_ctx / 2, Y_MID - 0.004, 'Tokenizers', ha='center', va='center', color=P.INK,
            fontproperties=P.MONO, fontsize=7.4, zorder=5)
    soft(ax, x_ctx + w_ctx / 2, Y_MID - CHIP_H / 2 - 0.06, 'input text')      # the user's wording; it was "context"

    # ---- the two streams leave the same context
    fork = (x_ctx + w_ctx + REACH, Y_MID)
    bezier(ax, fork, (x_new - REACH, Y_NEW), FLOW)
    bezier(ax, fork, (x_own - REACH, Y_OWN), GREY)
    soft(ax, x_new + w_new / 2, Y_NEW - CHIP_H / 2 - 0.06, 'new tokenizer')
    soft(ax, x_own + w_own / 2, Y_OWN - CHIP_H / 2 - 0.06, 'model’s own tokenizer')

    # coloured: pieces -> hypernetwork -> embeddings -> language model
    P.arrow(ax, (x_new + w_new + REACH, Y_NEW), (x_hyp - REACH, Y_NEW), lw=LW, head=HEAD, color=FLOW)
    P.arrow(ax, (x_hyp + w_hyp + REACH, Y_NEW), (x_emb - REACH, Y_NEW), lw=LW, head=HEAD, color=FLOW)
    P.arrow(ax, (x_emb + w_emb + REACH, Y_NEW), (x_mod - REACH, Y_NEW), lw=LW, head=HEAD, color=FLOW)
    # grey: pieces -> the model's own embeddings -> language model
    P.arrow(ax, (x_own + w_own + REACH, Y_OWN), (x_emb + own_shift - REACH, Y_OWN), lw=LW, head=HEAD, color=GREY)
    P.arrow(ax, (x_emb + w_emb - own_shift + REACH, Y_OWN), (x_mod - REACH, Y_OWN), lw=LW, head=HEAD, color=GREY)

    # ---- the adversary builds the new tokenizer
    P.arrow(ax, (x_adv + w_adv + REACH, Y_ADV), (x_gen - REACH, Y_ADV), lw=LW, head=HEAD)
    P.arrow(ax, (c_gen, Y_ADV - BOX_H / 2 - REACH), (c_gen, Y_NEW + CHIP_H / 2 + REACH), lw=LW, head=HEAD)

    # ---- the two losses meet: coloured minus grey
    x_r = x_mod + w_mod + REACH
    P.smooth(ax, [(x_r, Y_NEW), (x_j, Y_NEW), (x_j, Y_MID + r_j + 0.03)], radius=ELBOW_R, color=FLOW, lw=LW, head=HEAD)
    P.smooth(ax, [(x_r, Y_OWN), (x_j, Y_OWN), (x_j, Y_MID - r_j - 0.03)], radius=ELBOW_R, color=GREY, lw=LW, head=HEAD)
    ax.add_patch(Circle((x_j, Y_MID), r_j, facecolor='white', edgecolor=P.INK, lw=LW, zorder=5))
    ax.plot([x_j - 0.034, x_j + 0.034], [Y_MID, Y_MID], color=P.INK, lw=1.0, solid_capstyle='round', zorder=6)

    # ---- the reward returns to the adversary
    c_adv = x_adv + w_adv / 2
    P.smooth(ax, [(x_j + r_j, Y_MID), (x_out, Y_MID), (x_out, Y_TOP), (c_adv, Y_TOP),
                  (c_adv, Y_ADV + BOX_H / 2 + REACH)], radius=ELBOW_R, lw=LW, head=HEAD)
    text_on_line(ax, (c_adv + x_out) / 2, Y_TOP, 'reward: transfer gap', color=P.INK)

    # ---- both the hypernetwork and the language model are trained to lower the loss
    # The line starts at the coloured stream's loss, rises beside the language model and returns over it,
    # dropping one branch into the language model and ending in the hypernetwork.
    y_train = Y_ADV
    x_tap = x_r + 0.13
    ax.add_patch(Circle((x_tap, Y_NEW), 0.022, facecolor=FLOW, edgecolor='none', zorder=6))
    P.smooth(ax, [(x_tap, Y_NEW), (x_tap, y_train), (c_hyp, y_train), (c_hyp, Y_NEW + HYPER_H / 2 + REACH)],
             radius=ELBOW_R, color=FLOW, lw=LW, head=HEAD)
    P.smooth(ax, [(c_mod + 0.30, y_train), (c_mod, y_train), (c_mod, mod_high + REACH)],
             radius=ELBOW_R, color=FLOW, lw=LW, head=HEAD)
    text_on_line(ax, (c_hyp + c_mod) / 2 - 0.10, y_train, 'continuation loss trains both', color=FLOW)

    P.save(fig, 'fig_overview_streams')


if __name__ == '__main__':
    main()
