"""Diagrams for Session 0, the pre-read. Run this file to rebuild figs/SE00/*.png and the banner figs/se_00.png."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402
from numpy.polynomial import Polynomial  # noqa: E402

from figures import BLUE, GREY, MID, ORANGE, WHITE, Figure  # noqa: E402

PALE = '#B9C4E4'

# ---------------------------------------------------------------- 1. a class
f = Figure('SE00', 'class_anatomy', 4.9)
f.text(.5, .3, 4, 'YOU WRITE', 14, bold=True)
f.text(5.9, .3, 5.5, 'PYTHON CALLS', 14, bold=True)
for i, (yours, method, words) in enumerate([
        ('Recordings(signals, labels)', '__init__(self, signals, labels)', 'stores the data on self'),
        ('len(data)', '__len__(self)', 'returns the number of samples'),
        ('data[1]', '__getitem__(self, 1)', 'returns sample 1')]):
    y = .85 + i * 1.32
    f.box(.5, y, 4.3, .9, yours, size=15)
    f.line(4.9, y + .45, 5.8, y + .45, arrow=True, weight=2.5, colour=ORANGE)
    f.box(5.9, y, 5.6, .9, fill=f.fg)
    f.text(6.1, y + .1, 5.3, method, 15, colour=WHITE, bold=True)
    f.text(6.1, y + .46, 5.3, words, 13, colour=GREY)
f.save()

# ---------------------------------------------------------------- 2. axes
f = Figure('SE00', 'axes', 5.0)
values = np.array([[2, 4, 6], [1, 1, 4], [3, 5, 7], [6, 2, 1]])
for i, (axis, shape, words) in enumerate([(0, '(4, 3) -> (3,)', '**axis 0**, the rows, disappears'),
                                          (1, '(4, 3) -> (4,)', '**axis 1**, the columns, disappears')]):
    x, c, h = .5 + i * 6, .85, .6
    f.text(x, .25, 5.2, f'a.mean(axis={axis})', 17, bold=True)
    for r in range(4):
        for k in range(3):
            f.box(x + k * c, .95 + r * h, c, h, str(values[r, k]), size=15, colour=f.fg,
                  fill=PALE if (k if axis == 0 else r) == 0 else None)
    for k in range(3 if axis == 0 else 4):
        text = f'{values.mean(axis=axis)[k]:g}'
        if axis == 0:
            f.line(x + (k + .5) * c, 3.4, x + (k + .5) * c, 3.68, arrow=True, colour=ORANGE)
            f.box(x + k * c, 3.72, c, h, text, size=15, fill=f.fg)
        else:
            f.line(x + 3 * c + .08, .95 + (k + .5) * h, x + 3 * c + .42, .95 + (k + .5) * h, arrow=True, colour=ORANGE)
            f.box(x + 3 * c + .47, .95 + k * h, c, h, text, size=15, fill=f.fg)
    f.text(x + (3 if axis == 0 else 0), 3.72 if axis == 0 else 3.6, 2.6 if axis == 0 else 5, shape, 14, bold=True)
    if axis == 0:
        f.text(x, 4.5, 5.4, words, 14)
    else:
        f.text(x, 4.5, 5.6, words, 14)
f.save()

# ---------------------------------------------------------------- 3. broadcasting
f = Figure('SE00', 'broadcasting', 4.6)
for i, (a, b, out, words, colour) in enumerate([
        (('4', '3'), ('', '3'), '(4, 3)', 'the row is used 4 times', BLUE),
        (('4', '1'), ('', '4'), '(4, 4)', 'both are stretched: is that what you want?', ORANGE),
        (('4', '3'), ('', '4'), 'ERROR', '3 and 4 do not fit', MID)]):
    x = .5 + i * 3.9
    for r, dims in enumerate((a, b)):
        f.text(x, .5 + r * .8, 1.0, 'a' if r == 0 else 'b', 16, bold=True, h=.6)
        for k, d in enumerate(dims):
            f.box(x + .5 + k * 1.15, .5 + r * .8, 1.0, .6, d or '1', size=16, line=f.fg if d else f.bg,
                  colour=None if d else '#8A8FA3')
    f.line(x + .5, 2.18, x + 2.65, 2.18, weight=2)
    f.box(x + .5, 2.35, 2.15, .75, out, size=18, fill=colour, line=False, colour=WHITE, bold=True)
    f.text(x + .1, 3.35, 3.2, words, 14)
f.save()

# ---------------------------------------------------------------- 4. a table
f = Figure('SE00', 'table_anatomy', 4.9)
rows = [('S000', '5.362', '25.666', '5.865'), ('S001', '9.529', '23.697', '6.835'), ('S002', '1.870', '26.725', '3.751'),
        ('S008', '5.721', 'NaN', '5.247')]                     # from the table that the notebook creates
heads = ['sample_id', 'concentration', 'temperature', 'rate']
left, wide = [2.0, 4.0, 6.5, 9.0], [2.0, 2.5, 2.5, 2.4]
for x, w, head in zip(left, wide, heads):
    f.box(x, 1.0, w, .6, head, size=14, fill=ORANGE if head == 'rate' else f.fg, bold=True, colour=WHITE)
for r, row in enumerate(rows):
    for x, w, value in zip(left, wide, row):
        f.box(x, 1.6 + r * .58, w, .58, value, size=14, fill=PALE if r == 1 else None, colour=f.fg,
              bold=value == 'NaN')
f.text(4.0, .5, 5.0, 'FEATURES', 14, bold=True, align='center')
f.text(9.0, .5, 2.4, 'TARGET', 14, bold=True, align='center', colour=ORANGE)
f.text(.3, 2.18, 1.4, 'SAMPLE', 14, bold=True, h=.58)
f.line(1.25, 2.47, 1.95, 2.47, arrow=True)
f.line(7.75, 4.35, 7.75, 3.97, arrow=True, colour=ORANGE)
f.text(5.0, 4.4, 5.5, 'a missing value: NaN, "not a number"', 14, align='center')
f.save()

# ---------------------------------------------------------------- 5. the split
f = Figure('SE00', 'split', 3.5)
f.text(.5, .25, 11, 'ALL ROWS, IN RANDOM ORDER', 14, bold=True)
for x, w, name, words, fill in [(.5, 6.0, 'TRAINING', 'fits the parameters', BLUE),
                                (6.6, 2.4, 'VALIDATION', 'compares models', MID),
                                (9.1, 2.4, 'TEST', 'used once', ORANGE)]:
    f.box(x, .75, w, 1.1, name, size=17, fill=fill, line=False, colour=WHITE, bold=True)
    f.text(x, 2.0, w, words, 14, align='center')
f.text(.5, 2.85, 11, 'Split **first**. Then compute means, fill gaps and fit models with the training rows only.', 14)
f.save()

# ---------------------------------------------------------------- 6. overfitting
rng = np.random.default_rng(5)
px = np.sort(rng.uniform(.3, 10, 14))
py = 8 * px / (2 + px) + rng.normal(0, .55, 14)
grid = np.linspace(px[0], px[-1], 200)
f = Figure('SE00', 'overfitting', 4.1)
for i, (degree, head, words) in enumerate([(1, 'UNDERFITS', 'both errors are high'), (3, 'FITS', 'both errors are low'),
                                           (11, 'OVERFITS', 'low training error, high validation error')]):
    x = .5 + i * 3.9
    X, Y = (lambda v, x=x: x + 3.2 * (v / 10)), (lambda v: 3.05 - 2.2 * (v / 9))
    f.text(x, .2, 3.3, head, 16, bold=True)
    f.line(x, 3.05, x + 3.3, 3.05)
    f.line(x, 3.05, x, .7)
    curve = Polynomial.fit(px, py, degree)(grid)
    f.curve([(X(a), Y(np.clip(b, 0, 9.4))) for a, b in zip(grid, curve)], colour=ORANGE, weight=3.5)
    for a, b in zip(px, py):
        f.box(X(a) - .07, Y(b) - .07, .14, .14, fill=BLUE, line=False, oval=True)
    f.text(x, 3.2, 3.5, words, 13)
f.save()

# ---------------------------------------------------------------- 7. gradient descent
f = Figure('SE00', 'downhill', 4.4)
X, Y = (lambda w: 3.6 + 1.55 * w), (lambda w: 3.45 - .62 * w ** 2)
f.line(.7, 3.7, 7.2, 3.7, arrow=True)
f.line(.7, 3.7, .7, .3, arrow=True)
f.text(5.9, 3.8, 1.5, 'weight w', 13)
f.text(.85, .2, 1.2, 'loss', 13)
f.curve([(X(w), Y(w)) for w in np.linspace(-1.85, 2.1, 100)], weight=3)
steps = [-1.75]
for _ in range(5):
    steps.append(steps[-1] * .62)
for a, b in zip(steps, steps[1:]):
    f.line(X(a), Y(a), X(b), Y(b), arrow=True, colour=ORANGE, weight=2.6)
for w in steps:
    f.box(X(w) - .09, Y(w) - .09, .18, .18, fill=ORANGE, line=False, oval=True)
f.text(X(-1.75) + .2, Y(-1.75) - .2, 2, 'start', 14, bold=True)
f.text(7.7, .55, 4.0, '**1** Predict\n**2** Measure the loss\n**3** Find the slope\n**4** Step against the slope', 15, gap=.8)
f.text(7.7, 3.1, 4.0, 'A smaller slope gives a shorter step.', 14)
f.save()

# ---------------------------------------------------------------- the banner
f = Figure('SE00', 'banner', 3.34)
f.box(0, 0, 7.22, 3.34, fill=BLUE, line=False)
f.box(7.22, 0, 4.78, 3.34, fill='#262626', line=False)
f.text(.52, .52, 6.6, 'SESSION // 00', 46, colour=GREY)
f.text(.54, 1.32, 6.6, 'BEFORE THE WORKSHOP', 26, colour=GREY)
f.text(.58, 2.42, 6, 'FACULTY OF\nSCIENCE AND ENGINEERING', 17, colour=GREY, gap=.2)


def cube(cx, cy, s, top, right, left):
    """One isometric cube with its top corner at (cx, cy)."""
    a, b = s * .866, s * .5
    f.curve([(cx, cy), (cx + a, cy + b), (cx, cy + 2 * b), (cx - a, cy + b)], fill=top)
    f.curve([(cx - a, cy + b), (cx, cy + 2 * b), (cx, cy + 2 * b + s), (cx - a, cy + b + s)], fill=left)
    f.curve([(cx + a, cy + b), (cx, cy + 2 * b), (cx, cy + 2 * b + s), (cx + a, cy + b + s)], fill=right)


for level in range(2, -1, -1):                                 # a 3 x 3 x 3 array with one slice pulled out
    for i in range(3):
        for j in range(3):
            shift = .75 if j == 2 else 0
            x, y = 8.95 + (i - j) * .36 - shift * .8, .42 + (i + j) * .21 + level * .43 + shift * .46
            tone = ('#E3C684', '#9A7C3E', '#C4A257') if j == 2 else ('#F1F1F1', '#8C8C8C', '#BDBDBD')
            cube(x + .55, y, .33, *tone)
f.line(.52, .465, 10.5, .465, colour=GREY, weight=1.2)
logo = mpimg.imread(ROOT / 'figs' / 'se_01.png')[1509:1840, 5622:6412, :3].copy()
below = logo[230:]                                            # the art of Session 1 shows behind the last line
below[below.min(axis=2) < .6] = (.149, .149, .149)
f.picture(logo, 10.3, 2.55, 1.4)
f.ax.images[-1].set_zorder(6)
f.save(ROOT / 'figs' / 'se_00.png')
