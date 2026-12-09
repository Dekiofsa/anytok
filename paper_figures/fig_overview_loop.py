"""Figure 1, version D2: one smooth loop.

The cycle is the picture. A single rounded track runs left to right along the bottom row (tokenizer
generator, the context's new pieces, the ZeTT-style hypernetwork, its predicted embeddings, the
language model), turns up round the right end, comes back along the top as the reward, reaches the
RL adversary at the top left and turns down round the left end into the generator again. A second,
shorter curve leaves the same point and turns down and back: the hypernetwork and the language model
are both trained on the loss. Everything else is said in the caption.
"""
import numpy as np

import overview_parts as P

ADVERSARY_NAME = 'RL adversary'
REWARD = 'reward: transfer gap'
TRAIN = 'both trained to lower the continuation loss'
LW = 1.0


# ---- smooth connectors with true circular corners

def fillet(points, radii):
    """Vertices of a line through the points whose corners are circular arcs of the given radii."""
    pts = [np.asarray(p, float) for p in points]
    if np.isscalar(radii):
        radii = [radii] * (len(pts) - 2)
    out = [pts[0]]
    for a, c, b, r in zip(pts[:-2], pts[1:-1], pts[2:], radii):
        u = (a - c) / np.linalg.norm(a - c)
        v = (b - c) / np.linalg.norm(b - c)
        theta = np.arccos(np.clip(u @ v, -1, 1))
        t = r / np.tan(theta / 2)
        assert t <= np.linalg.norm(a - c) + 1e-9 and t <= np.linalg.norm(b - c) + 1e-9, 'corner too tight'
        p1, p2 = c + u * t, c + v * t
        bis = (u + v) / np.linalg.norm(u + v)
        centre = c + bis * r / np.sin(theta / 2)
        a1 = np.arctan2(*(p1 - centre)[::-1])
        a2 = np.arctan2(*(p2 - centre)[::-1])
        turn = (a2 - a1 + np.pi) % (2 * np.pi) - np.pi
        for s in np.linspace(0, 1, 48):
            out.append(centre + r * np.array([np.cos(a1 + s * turn), np.sin(a1 + s * turn)]))
    out.append(pts[-1])
    return np.array(out)


def track(ax, points, radii, color='#333333', lw=LW, head=True, zorder=4):
    """A smooth line through the points, ending in an arrowhead (the last segment must be straight)."""
    verts = fillet(points, radii)
    end, before = verts[-1], verts[-2]
    direction = (end - before) / np.linalg.norm(end - before)
    if head:
        verts = verts.copy()
        verts[-1] = end - direction * 0.05                     # the head covers the last bit
    ax.plot(verts[:, 0], verts[:, 1], color=color, lw=lw, solid_capstyle='round', solid_joinstyle='round',
            zorder=zorder)
    if head:
        P.arrow(ax, tuple(end - direction * 0.10), tuple(end), lw=lw, color=color, zorder=zorder)


def group_widths(size=P.SIZE):
    """Icon plus name, for the adversary and the generator."""
    return (0.21 + 0.085 + P.width_of(ADVERSARY_NAME, size, P.BOLD),
            0.21 + 0.095 + P.width_of(P.GENERATOR_NAME, size, P.BOLD))


def pair_width(size=P.SIZE):
    """The adversary and the generator are stacked, so they share one width."""
    return max(group_widths(size)) + 0.24


def draw_adversary(ax, x, mid, size=P.SIZE, h=P.BOX_H):
    w = pair_width(size)
    gx = x + (w - group_widths(size)[0]) / 2
    P.rounded(ax, x, mid - h / 2, w, h, P.POLICY)
    P.crosshair(ax, gx + 0.105, mid)
    ax.text(gx + 0.21 + 0.085, mid, ADVERSARY_NAME, ha='left', va='center', color='white',
            fontproperties=P.BOLD, fontsize=size, zorder=5)


def draw_generator(ax, x, mid, size=P.SIZE, h=P.BOX_H):
    w = pair_width(size)
    gx = x + (w - group_widths(size)[1]) / 2
    P.rounded(ax, x, mid - h / 2, w, h, 'white', '#2b2b2b', 0.9)
    P.sliders(ax, gx + 0.105, mid)
    ax.text(gx + 0.21 + 0.095, mid, P.GENERATOR_NAME, ha='left', va='center', color=P.INK,
            fontproperties=P.BOLD, fontsize=size, linespacing=1.12, zorder=5)


def main():
    h = P.BOX_H
    sep = 0.72                          # between the two rows of the loop
    gap_low = 0.26                      # from a box's bottom to the training curve
    margin = 0.05
    train_label = 0.15                  # room for the training label under its curve
    low_row = margin + train_label + gap_low + h / 2
    top_row = low_row + sep
    height = top_row + h / 2 + margin
    fig, ax = P.canvas(height)

    R = sep / 2                          # the loop's ends are semicircles
    lead = 0.13                          # straight run between a semicircle and a box
    words, faces = [w for w, _ in P.CHIPS], [c for _, c in P.CHIPS]
    widths = [pair_width(), P.chips_width(words), P.hyper_width(), P.embed_width(), P.model_width()]
    left_edge = margin + R + lead
    stub = 0.08                          # straight run out of the language model before the loop turns
    right_edge = P.S.FULL - margin - R - stub
    gap = (right_edge - left_edge - sum(widths)) / (len(widths) - 1)
    lefts, cursor = [], left_edge
    for w in widths:
        lefts.append(cursor)
        cursor += w + gap
    centre = [x + w / 2 for x, w in zip(lefts, widths)]
    print(f'gap between parts {gap:.3f} in, height {height:.3f} in')

    # the bottom row
    draw_generator(ax, lefts[0], low_row)
    x_chip = lefts[1]
    for word, face, edge, cw in zip(words, faces, ['#e0a690', '#d9bd72', '#a6c891'], P.chip_widths(words)):
        P.draw_chips(ax, x_chip, low_row, [word], [face], edge=edge)      # each piece outlined in its own tone
        x_chip += cw + 0.045
    P.draw_hyper(ax, lefts[2], low_row)
    P.draw_embed(ax, lefts[3], low_row)
    P.draw_model(ax, lefts[4], low_row - h / 2, low_row + h / 2)
    for i in range(len(widths) - 1):
        P.arrow(ax, (lefts[i] + widths[i] + P.REACH, low_row), (lefts[i + 1] - P.REACH, low_row))

    # the adversary, top left, above the generator
    adv_x = left_edge
    draw_adversary(ax, adv_x, top_row)
    adv_right = adv_x + pair_width()

    # the loop: language model -> up round the right end -> reward along the top -> adversary
    model_right = lefts[4] + widths[4]
    corner_r = model_right + stub + R
    track(ax, [(model_right + P.REACH, low_row), (corner_r, low_row), (corner_r, top_row), (adv_right + P.REACH, top_row)],
          [R, R])
    # adversary -> down round the left end -> tokenizer generator
    corner_l = left_edge - lead - R
    track(ax, [(adv_x - P.REACH, top_row), (corner_l, top_row), (corner_l, low_row), (lefts[0] - P.REACH, low_row)], [R, R])
    P.label(ax, (adv_right + corner_r) / 2, top_row + 0.055, REWARD)

    # training: the same point turns down and back into the language model and the hypernetwork
    train_y = low_row - h / 2 - gap_low
    Rb = (low_row - train_y) / 2
    corner_b = model_right + stub + Rb
    for target in (centre[4], centre[2]):
        track(ax, [(model_right + P.REACH, low_row), (corner_b, low_row), (corner_b, train_y), (target, train_y),
                   (target, low_row - h / 2 - P.REACH)], [Rb, Rb, 0.10])
    P.label(ax, (centre[2] + centre[4]) / 2, train_y - 0.05, TRAIN, va='top')

    P.save(fig, 'fig_overview_loop')


if __name__ == '__main__':
    main()
