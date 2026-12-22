"""The banners of the notebooks and the README. Run this file to rebuild figs/banners/*.png.

    python figs/src/banners.py            # all banners
    python figs/src/banners.py SE03       # one banner

The drawings are isometric: x runs down to the right, y down to the left and z upwards.
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools')]

from figures import BLUE, GREY, Figure  # noqa: E402

DARK = '#262626'
SILVER = ('#F1F1F1', '#8C8C8C', '#BDBDBD')                       # top, right and left side of a block
STONE = ('#8E8E8E', '#4A4A4A', '#686868')
GOLD = ('#E3C684', '#9A7C3E', '#C4A257')


class Scene:
    """Isometric blocks and lines, with the origin at (cx, cy) inches and ``s`` inches per unit."""

    def __init__(self, f, cx, cy, s):
        self.f, self.cx, self.cy, self.s = f, cx, cy, s

    def at(self, x, y, z=0.0):
        return self.cx + (x - y) * .866 * self.s, self.cy + ((x + y) * .5 - z) * self.s

    def block(self, x, y, z, dx=.86, dy=.86, dz=.86, tone=SILVER):
        """A block with its lowest, furthest corner at (x, y, z). Draw from back to front."""
        a, b, c = x + dx, y + dy, z + dz
        top, right, left = tone
        self.f.curve([self.at(x, y, c), self.at(a, y, c), self.at(a, b, c), self.at(x, b, c)], fill=top)
        self.f.curve([self.at(a, y, z), self.at(a, b, z), self.at(a, b, c), self.at(a, y, c)], fill=right)
        self.f.curve([self.at(x, b, z), self.at(a, b, z), self.at(a, b, c), self.at(x, b, c)], fill=left)

    def tiles(self, n, m, z=0.0, gold=(), dz=.22, x=0.0, y=0.0, tone=SILVER, gap=.14):
        """A plate of n by m tiles."""
        for i in range(n):
            for j in range(m):
                self.block(x + i, y + j, z, 1 - gap, 1 - gap, dz, GOLD if (i, j) in gold else tone)

    def line(self, p, q, colour=GREY, weight=1.0, behind=False):
        self.f.curve([self.at(*p), self.at(*q)], colour=colour, weight=weight)
        if behind:                                                 # blocks have zorder 3, lines 4
            self.f.ax.lines[-1].set_zorder(2.9)


# ---------------------------------------------------------------- the drawings
def array(f):
    """SE00: a 3 x 3 x 3 array with one slice pulled out."""
    s = Scene(f, 9.5, .82, .415)
    for j, tone, out in ((0, SILVER, 0), (1, SILVER, 0), (2, GOLD, 1.37)):
        for z in range(3):
            for i in range(3):
                s.block(i, j + out, 1.05 * z - 2.1, .8, .8, .8, tone)


def tensors(f):
    """SE01: a table, an image and a signal become the same kind of object."""
    s = Scene(f, 8.55, 1.5, .235)
    for k in range(4):                                             # a batch of images
        s.tiles(5, 5, z=k * 1.25 - 2.2, gold=[(i, j) for i in range(5) for j in range(5)] if k == 3 else ())
    s = Scene(f, 10.7, .95, .24)                                 # a signal
    for i in range(9):
        h = [.6, 1.0, 2.6, 1.2, .7, 1.7, .9, .6, .8][i]
        s.block(0, i * 1.0 - 3, -1.8, .8, .74, h, GOLD if i in (2, 5) else SILVER)


def network(f):
    """SE02: layers of neurons, with one path lit up."""
    s = Scene(f, 7.95, 1.5, .3)
    layers = [(0.0, 3, 2), (2.7, 4, 3), (5.4, 4, 3), (7.7, 1, 1)]
    lit = [(1, 1), (2, 1), (2, 2), (0, 0)]
    spots = [[(x * .8, -x * .8 + (j - (m - 1) / 2) * 1.05, (k - (n - 1) / 2) * 1.05) for j in range(m) for k in range(n)]
             for x, n, m in layers]
    chosen = [spots[i][j * layers[i][1] + k] for i, (j, k) in enumerate(lit)]
    middle = [[(x + .35, y + .35, z + .35) for x, y, z in layer] for layer in spots]
    for a, b in zip(middle, middle[1:]):
        for p in a:
            for q in b:
                s.line(p, q, colour='#8A8A8A', weight=.5, behind=True)
    for layer in spots:
        for p in sorted(layer, key=lambda p: (p[1], p[2])):
            s.block(*p, .62, .62, .62, GOLD if p in chosen else SILVER)
    for p, q in zip(chosen, chosen[1:]):
        s.line(tuple(v + .35 for v in p), tuple(v + .35 for v in q), colour=GOLD[0], weight=2.6)


def landscape(f):
    """SE03: a loss surface, and the steps down to its lowest point."""
    n = 9
    s = Scene(f, 9.3, .9, .24)
    path = {(0, 2), (1, 2), (2, 3), (3, 3), (4, 4), (5, 5)}
    for i in range(n):
        for j in range(n):
            far = (i - 5.1) ** 2 + (j - 5.1) ** 2
            h = .3 + (.1 if i + j < 10 else .055) * far * (1 + .12 * math.sin(1.7 * i + j)) ** 2
            s.block(i, j, -1.0, .88, .88, min(h, 3.4), GOLD if (i, j) in path else SILVER)


def code(f):
    """SE04: a page of code with one line that you checked."""
    s = Scene(f, 9.35, .62, .26)
    s.block(0, 0, -.5, 8.2, 8.2, .5, STONE)
    rows = [(0, 3.4), (1, 5.2), (1, 4.0), (2, 3.6), (1, 5.8), (0, 2.6)]
    for r, (indent, width) in enumerate(rows):                     # lines run along x, so they read from left to right
        y = .8 + r * 1.2
        s.block(.7 + indent, y, 0, width, .62, 1.3 if r == 3 else .32, GOLD if r == 3 else SILVER)


def convolution(f):
    """SE05: a 3 x 3 kernel turns a patch of the image into one value of the feature map."""
    s = Scene(f, 9.05, 1.05, .222)
    patch = [(i, j) for i in (3, 4, 5) for j in (2, 3, 4)]
    s.tiles(8, 8, z=-1.6, gold=patch)
    top = (3.6, 2.6, 2.3)
    for x, y in ((3, 2), (5.86, 2), (3, 4.86), (5.86, 4.86)):
        s.line((x, y, -1.38), (top[0] + .43, top[1] + .43, top[2]), colour=GOLD[0], weight=1.4)
    s.tiles(6, 6, z=2.3, x=.6, y=.6, gold=[(3, 2)])


def unet(f):
    """SE06: an encoder, a decoder and the connections between them."""
    s = Scene(f, 7.88, 1.3, .2)
    sizes, depth = [4.6, 3.5, 2.4, 1.5, 2.4, 3.5, 4.6], [0, 1, 2, 3, 2, 1, 0]
    place = [(1.62 * i, -1.62 * i, -1.3 * d) for i, d in enumerate(depth)]
    for a, b in ((0, 6), (1, 5), (2, 4)):                          # skip connections
        (x, y, z), (p, q, r) = place[a], place[b]
        s.line((x + .3, y, z), (p, q, r), colour=GOLD[0], weight=2.2, behind=True)
    for i, ((x, y, z), size) in enumerate(zip(place, sizes)):
        s.block(x, y - size / 2 + .3, z - size / 2, .55, size, size, GOLD if i >= 4 else SILVER)


def attention(f):
    """SE07: one patch looks at all the others."""
    s = Scene(f, 9.15, .8, .33)
    query, strong = (4, 4), {(1, 1): 5, (0, 4): 3, (4, 0): 4, (2, 3): 2, (5, 2): 2.5, (1, 5): 1.5}
    s.tiles(6, 6, z=-1.0, gold=[query, *[k for k, v in strong.items() if v > 2.6]], dz=.3)
    for (i, j), weight in strong.items():
        a, b = (query[0] + .43, query[1] + .43), (i + .43, j + .43)
        rise = .55 * math.dist(a, b)
        f.curve([s.at(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, -.7 + 4 * rise * t * (1 - t))
                 for t in (k / 40 for k in range(41))], colour=GOLD[0], weight=weight)


def pyramid(f):
    """README: seven levels, one for each session, with a path to the top."""
    s = Scene(f, 8.93, 1.17, .215)
    for level in range(7):
        n = 7 - level
        gold = [(n - 1, n // 2)] if level < 6 else [(0, 0)]
        s.tiles(n, n, z=level * .95 - 1.6, x=level / 2, y=level / 2, gold=gold, dz=.8)


BANNERS = {
    'workshop': ('DEEP LEARNING', 'WITH PYTORCH\nHANDS-ON WORKSHOP', pyramid),
    'SE00': ('SESSION // 00', 'BEFORE THE WORKSHOP', array),
    'SE01': ('SESSION // 01', 'PYTORCH THROUGH REAL DATA', tensors),
    'SE02': ('SESSION // 02', 'NEURAL NETWORKS ON\nAIRFOIL NOISE', network),
    'SE03': ('SESSION // 03', 'THE MODERN TRAINING LOOP', landscape),
    'SE04': ('SESSION // 04', 'AI-ASSISTED CODING\nFOR RESEARCH', code),
    'SE05': ('SESSION // 05', 'CNNs FOR ENGINEERING IMAGES', convolution),
    'SE06': ('SESSION // 06', 'TRANSFER LEARNING FOR\nSEGMENTATION', unet),
    'SE07': ('SESSION // 07', 'ATTENTION AND\nFOUNDATION MODELS', attention),
}


def banner(name: str) -> Path:
    head, title, draw = BANNERS[name]
    f = Figure(name, 'banner', 3.34)
    f.box(0, 0, 7.22, 3.34, fill=BLUE, line=False)
    f.box(7.22, 0, 4.78, 3.34, fill=DARK, line=False)
    for panel in f.ax.patches:
        panel.set_zorder(2)                                       # below the lines that run behind the blocks
    f.line(.52, .465, 10.5, .465, colour=GREY, weight=1.2)
    f.text(.52, .52, 6.6, head, 46, colour=GREY)
    f.text(.54, 1.32, 6.6, title, 26, colour=GREY, gap=0)
    f.text(.58, 2.42, 6, 'FACULTY OF\nSCIENCE AND ENGINEERING', 17, colour=GREY, gap=.2)
    draw(f)
    f.picture(Path(__file__).with_name('uom_logo.png'), 10.3, 2.55, 1.4)
    f.ax.images[-1].set_zorder(6)
    return f.save(ROOT / 'figs' / 'banners' / f'{name}.png')


if __name__ == '__main__':
    for name in sys.argv[1:] or BANNERS:
        banner(name)
