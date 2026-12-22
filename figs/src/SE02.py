"""Diagrams for Session 2. Run this file to rebuild figs/SE02/*.png."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import numpy as np  # noqa: E402

from figures import BLUE, GREEN, GREY, MID, ORANGE, WHITE, Figure  # noqa: E402


def naca0012(n=60):
    """Outline of the NACA 0012 section with unit chord: upper side from nose to tail, then back."""
    x = .5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    t = .6 * (.2969 * np.sqrt(x) - .126 * x - .3516 * x**2 + .2843 * x**3 - .1036 * x**4)
    return np.concatenate([x, x[::-1]]), np.concatenate([t, -t[::-1]])


def airfoil(x, y, chord, angle):
    """Points of the section with its nose at (x, y), pitched up by ``angle`` degrees (y grows downwards)."""
    px, py = naca0012()
    a = math.radians(angle)
    return [(x + chord * (u * math.cos(a) + v * math.sin(a)), y + chord * (u * math.sin(a) - v * math.cos(a)))
            for u, v in zip(px, py)]


# ---------------------------------------------------------------- 1. the experiment
f = Figure('SE02', 'airfoil_setup', 5.0)
nose, tail, angle, chord = (3.2, 2.35), None, 12, 4.4
tail = (nose[0] + chord * math.cos(math.radians(angle)), nose[1] + chord * math.sin(math.radians(angle)))
for k in range(4):
    f.line(.5, 1.35 + k * .55, 1.7, 1.35 + k * .55, arrow=True)
f.text(.5, .6, 2.6, '**Flow speed**\nm/s', 14, gap=0)
f.curve(airfoil(*nose, chord, angle), fill=BLUE)
f.line(nose[0], nose[1], nose[0] + 4.9, nose[1], dash=True, weight=1.4)
f.text(6.6, 1.35, 2.6, '**Angle of attack**\ndegrees', 14, gap=0)
f.curve([(nose[0] + 3.5 * math.cos(t), nose[1] + 3.5 * math.sin(t)) for t in np.linspace(0, math.radians(angle) * .8, 20)],
        weight=2.4)
f.line(7.2, 1.9, 6.75, 2.55, arrow=True, weight=1.4)
dx, dy = -.75 * math.sin(math.radians(angle)), .75 * math.cos(math.radians(angle))
f.line(nose[0] + dx, nose[1] + dy, tail[0] + dx, tail[1] + dy, weight=1.4)
for px, py in (nose, tail):
    f.line(px + .85 * dx, py + .85 * dy, px + 1.15 * dx, py + 1.15 * dy, weight=1.4)
f.text(3.2, 3.75, 3.0, '**Chord length**\nm', 14, gap=0)
layer = airfoil(*nose, chord, angle)[25:60]                      # the upper side, from 40% chord to the tail
f.curve([(px + .06 * k / 34, py - .05 - .2 * k / 34) for k, (px, py) in enumerate(layer)], colour=MID, weight=2.4)
f.text(2.55, .6, 3.6, '**Boundary-layer thickness**\nm', 14, gap=0)
f.line(4.35, 1.15, 5.2, 2.28, arrow=True, weight=1.4)
for r in (.35, .65, .95):
    f.curve([(tail[0] + r * math.cos(t), tail[1] + r * math.sin(t)) for t in np.linspace(-.95, .75, 20)], colour=ORANGE, weight=2.6)
f.text(7.3, 4.25, 2.4, '**Frequency**\nHz', 14, gap=0)
f.line(8.75, 3.27, 9.45, 3.27, arrow=True, colour=ORANGE, weight=2.6)
f.box(9.6, 2.65, 2.0, 1.25, '**OUTPUT**\nnoise level\ndB', size=14, fill=ORANGE, line=False, colour=WHITE)
f.text(9.6, 2.2, 2.0, 'microphone', 13, align='center')
f.save()

# ---------------------------------------------------------------- 2. split, then scale
f = Figure('SE02', 'split_scale', 4.6)
f.text(.5, .25, 11, '**1  SPLIT**  1,503 rows, in random order', 14)
x = .5
for name, share, rows, colour in (('TRAIN', .64, 961, BLUE), ('VALIDATION', .16, 241, MID), ('TEST', .20, 301, ORANGE)):
    w = 11 * share
    f.box(x, .7, w, .85, f'**{name}**\n{rows} rows', size=13, fill=colour, line=GREY, colour=WHITE)
    x += w
f.text(.5, 1.95, 6, '**2  FIT THE SCALER**  on training rows only', 14)
f.line(1.9, 1.6, 1.9, 1.92, weight=1.4)
f.box(.5, 2.45, 3.4, .95, 'mean and standard deviation of 961 rows', size=13)
f.line(4.0, 2.92, 5.1, 2.92, arrow=True)
f.text(5.2, 1.95, 6.3, '**3  TRANSFORM**  all three sets', 14, align='right')
for i, (name, colour) in enumerate((('TRAIN', BLUE), ('VALIDATION', MID), ('TEST', ORANGE))):
    f.box(5.2 + i * 2.15, 2.45, 2.0, .95, f'scaled\n{name}', size=13, line=colour, weight=3)
f.text(.5, 3.85, 11, 'The validation and test rows never influence the mean or the standard deviation.', 14)
f.save()

# ---------------------------------------------------------------- 3. one neuron
f = Figure('SE02', 'neuron', 4.6)
names = ['frequency', 'angle', 'chord', 'velocity', 'thickness']
for i, name in enumerate(names):
    y = .3 + i * .72
    f.box(.5, y, 1.9, .52, name, size=13)
    wy = y + .26 + (2 - i) * .2                                 # height of the weight, a third of the way to the sum
    f.line(2.45, y + .26, 3.0, wy, weight=1.6)
    f.box(3.05, wy - .2, .62, .4, f'w{"₁₂₃₄₅"[i]}', size=13, bold=True)
    f.line(3.72, wy, 5.05, 2.0 + (i - 2) * .16, arrow=True, weight=1.6)
f.box(5.1, 1.5, 1.0, 1.0, 'Σ', size=24, fill=BLUE, oval=True)
f.box(5.1, .3, 1.0, .52, 'bias b', size=12)
f.line(5.6, .87, 5.6, 1.45, arrow=True, weight=1.6)
f.line(6.15, 2.0, 7.05, 2.0, arrow=True)
f.box(7.1, 1.45, 1.7, 1.1, '', weight=1.5)
f.curve([(7.35, 2.25), (7.95, 2.25), (8.55, 1.7)], colour=ORANGE, weight=3)
f.line(8.85, 2.0, 9.65, 2.0, arrow=True)
f.box(9.7, 1.5, 1.8, 1.0, 'ŷ\nnoise level', size=14, fill=BLUE)
f.text(4.55, 2.65, 2.1, '**weighted sum**', 13, align='center')
f.text(6.75, 2.65, 2.4, '**activation σ**\nnone, for now', 13, align='center', gap=0)
f.text(.5, 4.05, 11, 'ŷ = w₁·frequency + w₂·angle + w₃·chord + w₄·velocity + w₅·thickness + b', 14, align='center')
f.save()

# ---------------------------------------------------------------- 4. the five steps (code hidden: it is Exercise 3)
f = Figure('SE02', 'training_loop', 4.5)
f.cycle(3.55, 2.25, 1.65, ['RESET', 'PREDICT', 'LOSS', 'GRADIENTS', 'UPDATE'], centre='every batch')
f.text(7.3, .55, 4.4, '**1** Clear the old gradients\n**2** Run the batch through the model\n**3** Compare with the measurements\n'
       '**4** Go backwards through the model\n**5** Move every weight a little', 15, gap=.7)
f.save()

# ---------------------------------------------------------------- 5. why an activation is needed
f = Figure('SE02', 'collapse', 5.0)


def mini_axes(x, y, points, colour):
    f.line(x, y + 1.3, x + 2.0, y + 1.3, weight=1.2)
    f.line(x, y, x, y + 1.3, weight=1.2)
    f.curve([(x + 2.0 * u, y + 1.3 * (1 - v)) for u, v in points], colour=colour, weight=3.2)


f.text(.5, .3, 8, '**NO ACTIVATION**', 14)
f.box(.5, .85, 1.9, .9, 'LINEAR', size=14)
f.line(2.45, 1.3, 2.95, 1.3, arrow=True)
f.box(3.0, .85, 1.9, .9, 'LINEAR', size=14)
f.text(4.95, .85, .7, '=', 24, align='center', h=.9)
f.box(5.7, .85, 2.4, .9, 'ONE LINEAR', size=14, fill=BLUE)
f.line(8.2, 1.3, 9.0, 1.3, arrow=True)
mini_axes(9.3, .5, [(.05, .15), (.95, .85)], BLUE)
f.line(.5, 2.45, 11.5, 2.45, weight=1)
f.text(.5, 2.7, 8, '**WITH AN ACTIVATION**', 14)
f.box(.5, 3.25, 1.9, .9, 'LINEAR', size=14)
f.line(2.45, 3.7, 2.95, 3.7, arrow=True)
f.box(3.0, 3.25, 1.9, .9, 'RELU', size=14, fill=ORANGE, line=False, bold=True)
f.line(4.95, 3.7, 5.65, 3.7, arrow=True)
f.box(5.7, 3.25, 2.4, .9, 'LINEAR', size=14)
f.line(8.2, 3.7, 9.0, 3.7, arrow=True)
mini_axes(9.3, 2.95, [(.05, .1), (.25, .3), (.42, .82), (.55, .95), (.72, .6), (.95, .15)], ORANGE)
f.text(.5, 4.45, 8.2, 'Each neuron adds one bend. Many neurons can follow a curve.', 14)
f.save()

# ---------------------------------------------------------------- 6. activation functions
f = Figure('SE02', 'activations', 3.3)
z = np.linspace(-3, 3, 121)
phi = np.array([.5 * (1 + math.erf(v / math.sqrt(2))) for v in z])
for i, (name, values) in enumerate((('ReLU', np.maximum(0, z)), ('GELU', z * phi), ('Tanh', np.tanh(z)))):
    ax = f.axes(.85 + i * 3.85, .65, 2.9, 1.95, 'input z', '')
    ax.axhline(0, color=BLUE, linewidth=.8, alpha=.5)
    ax.axvline(0, color=BLUE, linewidth=.8, alpha=.5)
    ax.plot(z, values, color=ORANGE, linewidth=3)
    ax.set_ylim(-1.3, 3.1)
    ax.set_yticks([-1, 0, 1, 2, 3])
    f.text(.85 + i * 3.85, .18, 2.9, name, 16, bold=True, align='center')
f.save()

# ---------------------------------------------------------------- 7. the network
f = Figure('SE02', 'mlp', 5.3)
columns = [(1.4, 5, 'INPUT', '5 numbers'), (4.6, 7, 'HIDDEN LAYER 1', '64 neurons + ReLU'),
           (7.8, 7, 'HIDDEN LAYER 2', '64 neurons + ReLU'), (10.7, 1, 'OUTPUT', '1 number')]
nodes = []
for cx, n, head, words in columns:
    f.text(cx - 1.4, .2, 2.8, f'**{head}**', 13, align='center')
    f.text(cx - 1.4, 4.75, 2.8, words, 13, align='center')
    ys = [2.65 + (i - (n - 1) / 2) * .56 for i in range(n)]
    nodes.append([(cx, y, n == 7 and i == 5) for i, y in enumerate(ys)])
for left, right in zip(nodes, nodes[1:]):
    for ax, ay, gap_a in left:
        for bx, by, gap_b in right:
            if not gap_a and not gap_b:
                f.line(ax + .2, ay, bx - .2, by, weight=.6, colour=MID)
for k, layer in enumerate(nodes):
    for cx, cy, gap in layer:
        if gap:
            for j in (-1, 0, 1):
                f.box(cx - .03, cy + j * .13 - .03, .06, .06, fill=BLUE, line=False, oval=True)
        else:
            f.box(cx - .2, cy - .2, .4, .4, fill={0: GREY, 3: ORANGE}.get(k, BLUE), oval=True)
f.save()

# ---------------------------------------------------------------- 8. random split against grouped split
f = Figure('SE02', 'grouped_split', 4.9)
rng = np.random.default_rng(3)
for x, head, words, test in (
        (.5, 'RANDOM SPLIT', 'Test points sit between training points of the **same run**.', lambda r, c, m=rng.random((7, 12)): m[r, c] < .2),
        (6.6, 'GROUPED SPLIT', 'Test runs are **completely new** to the model.', lambda r, c: r in (2, 5))):
    f.text(x, .2, 4.9, head, 15, bold=True)
    for r in range(7):
        f.text(x, .7 + r * .4, .95, f'run {r + 1}', 12, h=.34)
    f.grid(x + .95, .7, 7, 12, .325, height=.4, fills=lambda r, c, t=test: ORANGE if t(r, c) else BLUE, weight=.8)
    for r in range(8):
        f.line(x + .95, .7 + r * .4, x + .95 + 12 * .325, .7 + r * .4, colour=GREY, weight=2)
    for c in range(13):
        f.line(x + .95 + c * .325, .7, x + .95 + c * .325, 3.5, colour=GREY, weight=2)
    f.text(x + .95, 3.55, 3.9, 'frequency →', 12, align='center')
    f.text(x, 3.95, 4.9, words, 13)
f.box(4.35, 4.58, .25, .2, fill=BLUE, line=False)
f.text(4.7, 4.52, 1.2, 'train', 13)
f.box(6.35, 4.58, .25, .2, fill=ORANGE, line=False)
f.text(6.7, 4.52, 1.2, 'test', 13)
f.save()

# ---------------------------------------------------------------- 9. logits
f = Figure('SE02', 'logits', 3.6)
f.box(.5, 1.1, 1.7, 1.0, 'NETWORK', size=14, fill=BLUE)
f.line(2.25, 1.6, 2.95, 1.6, arrow=True)
f.box(3.0, 1.1, 1.7, 1.0, '**logit**\nany number', size=13)
f.line(4.75, 1.6, 5.45, 1.6, arrow=True)
ax = f.axes(6.3, .35, 3.0, 2.3, 'logit', 'probability')
z = np.linspace(-6, 6, 100)
ax.plot(z, 1 / (1 + np.exp(-z)), color=ORANGE, linewidth=3)
ax.axhline(.5, color=BLUE, linestyle='--', linewidth=1.2)
ax.set_yticks([0, .5, 1])
f.text(9.6, .6, 2.2, '**loud**\nabove 0.5', 14, gap=0)
f.text(9.6, 1.75, 2.2, '**quiet**\nbelow 0.5', 14, gap=0)
f.text(.5, 2.5, 4.6, 'The loss, BCEWithLogitsLoss, takes the logit and applies the sigmoid itself.', 13)
f.save()
