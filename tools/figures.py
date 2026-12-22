"""
Draw notebook diagrams as PNG images, in the style of the slides.

Diagrams are plain images, not HTML, so they look the same in Colab, Jupyter and
on GitHub. ``figs/src/SE##.py`` holds the diagrams of a session; running it writes
``figs/SE##/<name>.png``. See ``docs/authoring.md`` for how to use them in a notebook.

The canvas is always 12 inches wide, so text has the same size in every diagram.
Method names match ``tools/deck.py``: positions are in inches from the top left,
sizes in points. Text is JetBrains Mono (``tools/fonts``, SIL Open Font License).

    from figures import Figure

    f = Figure('SE01', 'shape_ladder', height=4)
    f.flow(.5, 1.2, 11, ['IMAGE', 'NETWORK', 'LABEL'], active=(1,))
    f.text(.5, 3, 11, '**Key words** are bold.')
    f.save()
"""

from __future__ import annotations

import math
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties, fontManager  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FONTS = Path(__file__).parent / 'fonts'
REGULAR = FontProperties(fname=FONTS / 'JetBrainsMono-Regular.ttf')
BOLD = FontProperties(fname=FONTS / 'JetBrainsMono-Bold.ttf')
for _font in FONTS.glob('*.ttf'):
    fontManager.addfont(_font)

#: The palette of slides/template.pptx.
BLUE, GREY, DARK, WHITE, ORANGE = '#163794', '#DADADA', '#282431', '#FFFFFF', '#EE4C2C'
MID, GREEN, RED, MUTED = '#5B78C7', '#1C8C7A', '#CF222E', '#8A8FA3'

WIDTH, DPI = 12, 150
MIN_SIZE = 12                          # smaller text is hard to read in a notebook
CHAR = .6                              # JetBrains Mono: every character is 0.6 em wide
LINE = 1.4


class Figure:
    """One diagram. ``dark=True`` gives light text on the blue background."""

    def __init__(self, session: str, name: str, height: float, dark: bool = False):
        self.session, self.name, self.height = session, name, height
        self.fg, self.bg = (GREY, BLUE) if dark else (BLUE, GREY)
        self.fig = plt.figure(figsize=(WIDTH, height), facecolor=self.bg)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, WIDTH)
        self.ax.set_ylim(height, 0)                         # y grows downwards, as on a slide
        self.ax.axis('off')

    def save(self, path=None) -> Path:
        path = Path(path) if path else ROOT / 'figs' / self.session / f'{self.name}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        # No metadata, so rebuilding an unchanged diagram gives the same file.
        self.fig.savefig(path, dpi=DPI, facecolor=self.bg, metadata={'Software': None})
        plt.close(self.fig)
        print(f'Wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}')
        return path

    # ---- text -------------------------------------------------------------
    def text(self, x, y, w, text, size=15, colour=None, align='left', bold=False, h=None, gap=.35):
        """Text wrapped to ``w`` inches. ``**bold**`` marks key words. Returns the bottom edge.

        With ``h``, the text is centred vertically in a box of that height.
        """
        if size < MIN_SIZE:
            raise ValueError(f'{self.name}: {size} pt text is too small, use at least {MIN_SIZE}')
        cw, lh = CHAR * size / 72, LINE * size / 72
        columns = max(1, int(w / cw + 1e-6))
        rows, extra = [], 0.0
        on = bold
        for i, paragraph in enumerate(text.split('\n')):
            chars = []                                       # (character, is it bold?)
            for piece in re.split(r'(\*\*)', paragraph):
                if piece == '**':
                    on = not on
                else:
                    chars += [(c, on) for c in piece]
            plain = ''.join(c for c, _ in chars)
            extra += gap * lh if i and plain else 0
            start = 0
            for line in textwrap.wrap(plain, columns, drop_whitespace=True, break_on_hyphens=False) or ['']:
                start = plain.index(line, start)
                rows.append((extra, chars[start:start + len(line)]))
                start += len(line)
        total = len(rows) * lh + extra
        top = y + (h - total) / 2 if h else y
        for i, (shift, chars) in enumerate(rows):
            left = x + {'left': 0, 'center': (w - len(chars) * cw) / 2, 'right': w - len(chars) * cw}[align]
            base = top + shift + (i + .72) * lh
            j = 0
            while j < len(chars):                            # one call per run of equal weight
                k = j
                while k < len(chars) and chars[k][1] == chars[j][1]:
                    k += 1
                self._run(left + j * cw, base, ''.join(c for c, _ in chars[j:k]), size, chars[j][1], colour or self.fg)
                j = k
        return top + total

    def _run(self, x, y, text, size, bold, colour):
        self.ax.text(x, y, text.replace('$', r'\$'), fontproperties=BOLD if bold else REGULAR, fontsize=size,
                     color=colour, va='baseline', ha='left', zorder=5)

    # ---- shapes -----------------------------------------------------------
    def box(self, x, y, w, h, text='', fill=None, line=None, size=15, colour=None, bold=False, rounded=False,
            oval=False, weight=1.5, align='center'):
        """A rectangle, rounded rectangle or oval with centred text. ``line=False`` hides the outline."""
        style = dict(facecolor=fill or 'none', edgecolor='none' if line is False else (line or self.fg),
                     linewidth=0 if line is False else weight, zorder=3)
        if oval:
            patch = Ellipse((x + w / 2, y + h / 2), w, h, **style)
        elif rounded:
            patch = FancyBboxPatch((x + .12, y + .12), w - .24, h - .24, boxstyle='round,pad=.12,rounding_size=.12', **style)
        else:
            patch = Rectangle((x, y), w, h, **style)
        self.ax.add_patch(patch)
        if text:
            default = self.fg if fill in (None, self.bg, WHITE) else (self.bg if fill == self.fg else WHITE)
            self.text(x + .08, y, w - .16, text, size, colour or default, align, bold, h=h, gap=0)

    def line(self, x1, y1, x2, y2, arrow=False, colour=None, weight=1.8, dash=False, bend=0.0):
        """A straight or bent line, with an arrow head at the end if ``arrow``."""
        self.ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle='-|>,head_width=.25,head_length=.45' if arrow else '-', mutation_scale=16,
            connectionstyle=f'arc3,rad={bend}', color=colour or self.fg, linewidth=weight, shrinkA=0, shrinkB=0,
            linestyle='--' if dash else '-', zorder=4))

    def curve(self, points, colour=None, weight=2.0, fill=None):
        """A line through ``[(x, y), ...]``, or a filled polygon."""
        if fill:
            self.ax.add_patch(Polygon(points, closed=True, facecolor=fill, edgecolor=colour or 'none', linewidth=weight, zorder=3))
        else:
            self.ax.plot(*zip(*points), color=colour or self.fg, linewidth=weight, solid_joinstyle='round', zorder=4)

    def grid(self, x, y, rows, cols, cell, height=None, fills=None, weight=1.0):
        """A grid of cells. ``fills`` maps ``(row, col)`` to a colour, or is a function of both."""
        height = height or cell
        for r in range(rows):
            for c in range(cols):
                fill = fills(r, c) if callable(fills) else (fills or {}).get((r, c))
                self.box(x + c * cell, y + r * height, cell, height, fill=fill, weight=weight)

    def picture(self, image, x, y, w, h=None, cmap='gray', **kw):
        """An image file or array, ``w`` inches wide."""
        data = mpimg.imread(image) if isinstance(image, (str, Path)) else image
        h = h or w * data.shape[0] / data.shape[1]
        self.ax.imshow(data, extent=(x, x + w, y + h, y), cmap=cmap, aspect='auto', zorder=2, **kw)
        self.ax.set_xlim(0, WIDTH)
        self.ax.set_ylim(self.height, 0)
        return h

    # ---- composites -------------------------------------------------------
    def flow(self, x, y, w, labels, h=1.0, size=14, active=(), gap=.5):
        """A row of boxes joined by arrows. ``active`` boxes are filled. Returns the box width."""
        bw = (w - gap * (len(labels) - 1)) / len(labels)
        for i, label in enumerate(labels):
            bx = x + i * (bw + gap)
            self.box(bx, y, bw, h, label, fill=self.fg if i in active else None, size=size)
            if i:
                self.line(bx - gap + .05, y + h / 2, bx - .05, y + h / 2, arrow=True)
        return bw

    def cycle(self, cx, cy, radius, labels, w=1.9, h=.6, size=14, centre='', active=None):
        """Boxes on a ring, joined clockwise by arrows: the training loop of every session."""
        n = len(labels)
        active = range(n) if active is None else active
        pos = [(cx + 1.25 * radius * math.sin(2 * math.pi * k / n), cy - radius * math.cos(2 * math.pi * k / n))
               for k in range(n)]

        def edge(a, b):                                      # where the line a -> b leaves the box around a
            dx, dy = b[0] - a[0], b[1] - a[1]
            t = min((w / 2 + .1) / abs(dx) if dx else 9, (h / 2 + .1) / abs(dy) if dy else 9)
            return a[0] + dx * t, a[1] + dy * t

        for k, (px, py) in enumerate(pos):
            nxt = pos[(k + 1) % n]
            self.line(*edge((px, py), nxt), *edge(nxt, (px, py)), arrow=True)
            self.box(px - w / 2, py - h / 2, w, h, f'{k + 1} {labels[k]}', fill=self.fg if k in active else None,
                     size=size, bold=True)
        if centre:
            self.text(cx - radius, cy - .3, 2 * radius, centre, size, align='center', h=.6)

    def panel(self, rows, x, y, w, size=14, title=''):
        """A dark code panel. ``rows`` is ``[(step, line)]``. Returns the bottom edge."""
        from deck import CODE_TEXT, STEP, Slide
        lh = LINE * size / 72
        h = .7 + lh * len(rows) + .2
        self.box(x, y, w, h, fill=DARK, line=False, rounded=True)
        for i, colour in enumerate(('#FF5F57', '#FEBC2E', '#28C840')):
            self.box(x + .22 + i * .22, y + .2, .13, .13, fill=colour, line=False, oval=True)
        self.text(x + 1.05, y + .12, w - 1.2, title, 12, '#' + CODE_TEXT)
        left = x + (.65 if any(s for s, _ in rows) else .25)
        cw = CHAR * size / 72
        for i, (step, line) in enumerate(rows):
            if len(line) * cw > w - (left - x):
                raise ValueError(f'{self.name}: code line does not fit the panel: {line}')
            base, col = y + .7 + (i + .72) * lh, 0
            self._run(x + .25, base, step, size, True, '#' + STEP)
            for value, colour in Slide._highlight(line):
                self._run(left + col * cw, base, value, size, False, '#' + colour)
                col += len(value)
        return y + h

    def axes(self, x, y, w, h, x_label='', y_label='', size=13):
        """Matplotlib axes in the diagram's style, for charts."""
        ax = self.fig.add_axes((x / WIDTH, 1 - (y + h) / self.height, w / WIDTH, h / self.height), facecolor='none')
        ax.set_xlabel(x_label, fontproperties=REGULAR, fontsize=size, color=self.fg)
        ax.set_ylabel(y_label, fontproperties=REGULAR, fontsize=size, color=self.fg)
        ax.tick_params(colors=self.fg, labelsize=size, labelfontfamily='JetBrains Mono')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(self.fg)
        return ax
