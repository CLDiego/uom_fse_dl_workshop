"""Diagrams for Session 3. Run this file to rebuild figs/SE03/*.png."""


import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import numpy as np  # noqa: E402

import utils  # noqa: E402
from figures import BLUE, MID, ORANGE, WHITE, Figure  # noqa: E402

LIGHT = '#B4C1E6'                                             # pale blue, for areas behind text
wave, sr = utils.data.load_heart_sample('normal')
wave = wave / np.abs(wave).max()


def waveform(f, x, y, w, h, start=0.0, seconds=3.0, n=300, **style):
    """Draw part of the heart sound, keeping the peaks."""
    part = wave[int(start * sr):int((start + seconds) * sr)]
    pts = []
    for i, c in enumerate(part[:len(part) // n * n].reshape(n, -1)):
        px = x + w * i / (n - 1)
        pts += [(px, y + h / 2 - h / 2 * c.max()), (px, y + h / 2 - h / 2 * c.min())]
    f.curve(pts, **{'weight': 1.1, **style})


def bell(centre, width, height, xs):
    return height * np.exp(-.5 * ((xs - centre) / width) ** 2)


def bottleneck(f, x, y, h, w=2.6):
    """The hourglass shape of an autoencoder."""
    for a, b in ((0, 1), (1, 0)):
        x0 = x + a * w / 2
        left, right = (h / 2, h * .16) if a == 0 else (h * .16, h / 2)
        f.curve([(x0, y + h / 2 - left), (x0 + w / 2, y + h / 2 - right), (x0 + w / 2, y + h / 2 + right),
                 (x0, y + h / 2 + left)], fill=BLUE)


# ---------------------------------------------------------------- 1. the idea
f = Figure('SE03', 'anomaly_idea', 4.4)
for x, head in ((.5, 'INPUT'), (4.0, 'NETWORK'), (7.3, 'OUTPUT'), (10.0, 'ERROR')):
    f.text(x, .25, 2.6, head, 13, bold=True)
t = np.linspace(0, 1, 160)
beat = sum(bell(c, .012, a, t) * np.sin(2 * np.pi * 34 * (t - c) + 1.2) for c, a in ((.12, 1), (.27, .7), (.62, 1), (.77, .7)))
murmur = sum(bell(c, .045, .55, t) for c in (.2, .7)) * np.sin(2 * np.pi * 47 * t) * np.cos(2 * np.pi * 13 * t)
for i, (name, signal, error) in enumerate((('normal', beat, .35), ('abnormal', beat + murmur, 1.5))):
    y = .75 + i * 1.8
    f.line(3.25, y + .65, 3.9, y + .65, arrow=True)
    f.line(6.65, y + .65, 7.25, y + .65, arrow=True)
    bottleneck(f, 4.0, y, 1.3)
    f.curve([(.5 + 2.6 * a, y + .6 - .55 * b) for a, b in zip(t, signal)], weight=1.6, colour=ORANGE if i else None)
    f.curve([(7.35 + 2.2 * a, y + .6 - .55 * b) for a, b in zip(t, beat * .95)], weight=1.6)
    f.text(.5, y + 1.15, 2.6, name, 14, align='center')
    f.text(7.35, y + 1.15, 2.2, 'a normal beat', 14, align='center')
    f.box(10.0, y + .4, error, .5, fill=ORANGE if i else BLUE, line=False)
    f.text(10.0, y + 1.15, 1.9, 'large: alarm' if i else 'small', 14)
f.save()

# ---------------------------------------------------------------- 2. audio to features
f = Figure('SE03', 'audio_to_features', 6.1)
f.text(.5, .2, 11, '**ONE RECORDING**  15 seconds, 60,000 samples', 14)
waveform(f, .5, .55, 11, 1.1, seconds=15, n=500)
second = 11 / 15
for i in range(9):
    f.box(.5 + i * 1.5 * second, 1.85 + (i % 2) * .4, 3 * second - .05, .34, f'segment {i + 1}', size=12,
          fill=ORANGE if i == 0 else (BLUE if i % 2 == 0 else MID), line=False, colour=WHITE)
f.text(.5, 2.75, 11, '**NINE SEGMENTS**  3 seconds each. Neighbours share half of their audio', 14)
import librosa  # noqa: E402
mfcc = librosa.feature.mfcc(y=wave[:3 * sr], sr=sr, n_mfcc=13)
mfcc = (mfcc - mfcc.mean(axis=1, keepdims=True)) / mfcc.std(axis=1, keepdims=True)
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
TINT = LinearSegmentedColormap.from_list('workshop', [WHITE, LIGHT, MID, BLUE])
f.text(.5, 3.45, 5.2, '**13 × 24 TABLE** (MFCCs)', 14)
f.picture(mfcc, .5, 3.85, 4.8, 1.55, cmap=TINT, interpolation='nearest', vmin=-2, vmax=2)
f.box(.5, 3.85, 4.8, 1.55, line=ORANGE, weight=2.5)
f.text(.5, 5.5, 4.8, '24 time frames', 13, align='center')
f.line(5.5, 4.62, 6.7, 4.62, arrow=True, weight=2.5)
f.text(5.4, 4.15, 1.4, 'flatten', 12, align='center')
f.text(6.9, 3.45, 4.6, '**ONE ROW** of 312 numbers', 14)
row = mfcc.flatten()[None, :48]
f.picture(row, 6.9, 4.42, 4.6, .4, cmap=TINT, interpolation='nearest', vmin=-2, vmax=2)
f.box(6.9, 4.42, 4.6, .4, line=ORANGE, weight=2.5)
f.text(6.9, 5.0, 4.6, 'one input of the network', 13, align='center')
f.save()

# ---------------------------------------------------------------- 3. split by recording
f = Figure('SE03', 'split_by_recording', 4.6)
for k, (head, by_recording) in enumerate((('SPLIT BY SEGMENT', False), ('SPLIT BY RECORDING', True))):
    x = .5 + k * 5.9
    f.text(x, .2, 5.2, head, 15, bold=True)
    for r in range(3):
        y = .8 + r * .98
        f.text(x, y + .05, .5, 'ABC'[r], 15, bold=True, h=.62)
        for i in range(9):
            val = (r == 1) if by_recording else (r, i) in ((0, 2), (0, 5), (1, 0), (1, 4), (1, 6), (2, 1), (2, 3), (2, 7))
            f.box(x + .5 + i * .47, y + (i % 2) * .36, .9, .31, fill=ORANGE if val else BLUE, line=False)
    f.text(x, 3.75, 5.4, 'Every recording is on **one side only**.' if by_recording
           else 'Orange segments **share audio** with blue ones.', 14)
f.box(.5, 4.2, .3, .2, fill=BLUE, line=False)
f.text(.9, 4.13, 2, 'training', 13)
f.box(2.5, 4.2, .3, .2, fill=ORANGE, line=False)
f.text(2.9, 4.13, 2, 'validation', 13)
f.save()

# ---------------------------------------------------------------- 4. autoencoder
f = Figure('SE03', 'autoencoder', 4.6)
sizes, heights = (312, 128, 64, 8, 64, 128, 312), (2.9, 1.9, 1.2, .45, 1.2, 1.9, 2.9)
xs = [.9 + i * 1.62 for i in range(7)]
for i in range(6):
    a, b = heights[i] / 2, heights[i + 1] / 2
    f.curve([(xs[i] + .5, 2.2 - a), (xs[i + 1], 2.2 - b), (xs[i + 1], 2.2 + b), (xs[i] + .5, 2.2 + a)], fill=LIGHT)
for i, (n, h) in enumerate(zip(sizes, heights)):
    f.box(xs[i], 2.2 - h / 2, .5, h, fill=ORANGE if i == 3 else BLUE, line=False)
    f.text(xs[i] - .4, 2.2 + h / 2 + .08, 1.3, str(n), 15, bold=True, align='center')
f.text(1.6, .2, 4, 'ENCODER', 15, bold=True, align='center')
f.text(6.6, .2, 4, 'DECODER', 15, bold=True, align='center')
f.text(4.7, 1.35, 2.7, 'bottleneck', 14, align='center')
f.text(.2, 4.12, 1.9, 'input x', 14, align='center')
f.text(9.85, 4.12, 2.0, 'output x̂', 14, align='center')
f.line(2.2, 4.27, 4.4, 4.27, dash=True)
f.line(7.7, 4.27, 9.8, 4.27, dash=True)
f.box(4.5, 4.05, 3.1, .42, 'loss: how different?', size=13, fill=f.bg)
f.save()

# ---------------------------------------------------------------- 5. train and validate
f = Figure('SE03', 'train_and_validate', 4.9)
f.text(.5, .2, 6, 'EVERY BATCH  model.train()', 14, bold=True)
f.cycle(3.45, 2.75, 1.5, ['LOSS', 'RESET', 'GRADIENTS', 'STEP'], w=2.0, h=.65, centre='6 batches\nper epoch')
f.line(6.7, 2.75, 7.6, 2.75, arrow=True, weight=2.5)
f.text(7.8, .2, 4, 'AFTER EACH EPOCH  model.eval()', 14, bold=True)
f.box(7.8, 1.35, 3.6, .75, 'validation batches', size=14)
f.line(9.6, 2.15, 9.6, 2.5, arrow=True)
f.box(7.8, 2.55, 3.6, .75, 'LOSS', size=14, fill=BLUE, bold=True)
f.line(9.6, 3.35, 9.6, 3.7, arrow=True)
f.box(7.8, 3.75, 3.6, .75, 'no gradients, no step', size=14)
f.save()

# ---------------------------------------------------------------- 6. reading curves
f = Figure('SE03', 'reading_curves', 3.9)
e = np.linspace(0, 1, 80)
shapes = (('UNDERFITTING', .95 - .22 * (1 - np.exp(-3 * e)), .98 - .2 * (1 - np.exp(-3 * e))),
          ('GOOD FIT', .14 + .8 * np.exp(-6 * e), .22 + .75 * np.exp(-5.5 * e)),
          ('OVERFITTING', .03 + .9 * np.exp(-4.5 * e), .3 + .65 * np.exp(-9 * e) + .28 * e ** 1.6))
for i, (name, train, val) in enumerate(shapes):
    x = .8 + i * 3.8
    f.text(x, .2, 3.0, name, 15, bold=True)
    f.line(x, .75, x, 2.85)
    f.line(x, 2.85, x + 3.0, 2.85)
    f.curve([(x + 3 * a, 2.85 - 2 * b) for a, b in zip(e, train)], weight=3)
    f.curve([(x + 3 * a, 2.85 - 2 * b) for a, b in zip(e, val)], weight=3, colour=ORANGE)
    f.text(x, 2.92, 3.0, 'epoch', 12, align='right')
f.text(.1, .75, .7, 'loss', 12)
f.line(.8, 3.55, 1.3, 3.55, weight=4)
f.text(1.45, 3.4, 2.5, 'training', 14)
f.line(3.4, 3.55, 3.9, 3.55, weight=4, colour=ORANGE)
f.text(4.05, 3.4, 2.5, 'validation', 14)
f.save()

# ---------------------------------------------------------------- 7. upgrade ladder
f = Figure('SE03', 'upgrade_ladder', 5.9)
f.text(.5, .2, 5, 'YOUR LOOP', 14, bold=True)
f.text(6.6, .2, 5, 'UPGRADES', 14, bold=True)
rows = [('forward and loss', '', 1), ('zero_grad()', '', 1), ('backward()', '', 1), ('', 'CLIP the gradients', 1),
        ('step()', 'ADAMW as the optimiser', 1), ('validation loss', '', 0), ('', 'SCHEDULE the learning rate', 0),
        ('', 'CHECKPOINT the best model', 0), ('', 'STOP EARLY', 0)]
for i, (base, new, inner) in enumerate(rows):
    y = .65 + i * .56
    if base:
        f.box(1.3, y, 4.2, .46, base, size=14, fill=BLUE)
    if new:
        f.box(6.6, y, 4.9, .46, new, size=14, fill=ORANGE, line=False, bold=True)
        f.line(6.55, y + .23, 5.6 if base else 3.45, y + .23, arrow=bool(base), colour=ORANGE, weight=2)
        if not base:
            f.box(3.3, y + .13, .2, .2, fill=ORANGE, line=False, oval=True)
for top, bottom, label in ((.65, .65 + 5 * .56 - .1, 'each batch'), (.65 + 5 * .56, .65 + 9 * .56 - .1, 'each epoch')):
    f.line(1.1, top, 1.1, bottom, weight=2.5)
    f.text(.1, top, .95, label.replace(' ', '\n'), 12, align='center', gap=0, h=bottom - top)
f.save()

# ---------------------------------------------------------------- 8. early stopping
f = Figure('SE03', 'early_stopping', 4.0)
x0, y0, w, h = 1.0, 3.3, 7.2, 2.8
rng = np.random.default_rng(3)
epochs = np.arange(71)
val = .40 + .55 * np.exp(-epochs / 11) + .0016 * np.clip(epochs - 48, 0, None) + rng.normal(0, .004, 71)
val[50] = val.min() - .006
px, py = (lambda k: x0 + w * k / 78), (lambda v: y0 - h * (v - .35) / .62)
f.line(x0, y0, x0, y0 - h)
f.line(x0, y0, x0 + w, y0)
f.box(px(50), y0 - h, px(70) - px(50), h, fill=LIGHT, line=False)
f.curve([(px(k), py(v)) for k, v in zip(epochs, val)], weight=2.8)
f.box(px(50) - .13, py(val[50]) - .13, .26, .26, fill=ORANGE, line=False, oval=True)
f.line(px(70), y0, px(70), y0 - h, dash=True)
f.text(px(50), y0 - h + .1, px(70) - px(50), '20 epochs', 13, align='center')
f.text(x0 + w - 1.2, y0 + .1, 1.2, 'epoch', 13, align='right')
f.text(.0, .5, .85, 'val.\nloss', 13, align='right', gap=0)
f.text(8.6, .5, 3.1, '**Best epoch** (orange): save the model.', 14)
f.text(8.6, 1.5, 3.1, '**Shaded:** 20 epochs without improvement.', 14)
f.text(8.6, 2.5, 3.1, '**Stop** (dashed line), then load the best model.', 14)
f.save()

# ---------------------------------------------------------------- 9. threshold
f = Figure('SE03', 'threshold', 4.7)
xs, base = np.linspace(0, 1, 200), 3.3
to_x = lambda v: .8 + 10.4 * v                                # noqa: E731
ok, bad, cut = bell(.27, .085, 2.3, xs), bell(.60, .15, 1.7, xs), .42
f.curve([(to_x(0), base), *((to_x(a), base - b) for a, b in zip(xs, ok)), (to_x(1), base)], fill=LIGHT)
f.curve([(to_x(cut), base), *((to_x(a), base - b) for a, b in zip(xs, ok) if a >= cut), (to_x(1), base)], fill=ORANGE)
f.curve([(to_x(a), base - b) for a, b in zip(xs, ok)], weight=3)
f.curve([(to_x(a), base - b) for a, b in zip(xs, bad)], weight=3, colour=ORANGE)
f.line(to_x(0), base, to_x(1), base)
f.line(to_x(cut), base + .1, to_x(cut), .5, dash=True, weight=2.5)
f.text(to_x(cut) + .15, .42, 3.5, 'threshold', 15, bold=True)
f.text(to_x(.24) - 1.9, .5, 1.9, 'normal', 15, bold=True)
f.text(to_x(.72), 1.6, 2.4, 'abnormal', 15, bold=True, colour=ORANGE)
f.text(to_x(1) - 3.6, base + .08, 3.6, 'reconstruction error', 13, align='right')
for x, head, body in ((.5, 'NO ALARM', 'normal: **correct**\nabnormal: **missed**'), (6.0, 'ALARM', 'normal: **false alarm**\nabnormal: **correct**')):
    f.text(x, 3.72, 1.6, head, 14, bold=True)
    f.text(x + 1.6, 3.72, 4, body, 14, gap=.1)
f.save()

# ---------------------------------------------------------------- 10. MFCC steps (take-home)
f = Figure('SE03', 'mfcc_steps', 2.7)
f.flow(.5, .4, 11, ['SHORT\nWINDOWS', 'POWER\nSPECTRUM', 'MEL\nFILTERS', 'LOG AND\nCOSINE\nTRANSFORM'], h=1.15, active=(3,))
bw = (11 - 1.5) / 4
for i, words in enumerate(('512 ms each, every 128 ms', 'how strong is each frequency?', 'narrow bands at low frequencies', 'keep 13 numbers per window')):
    f.text(.5 + i * (bw + .5), 1.7, bw, words, 13, align='center')
f.save()

# ---------------------------------------------------------------- 11. loss functions (take-home)
f = Figure('SE03', 'loss_functions', 4.0)
ax = f.axes(1.1, .3, 6.2, 2.9, 'error', 'loss')
e = np.linspace(-3, 3, 200)
ax.plot(e, e ** 2, color=BLUE, linewidth=2.8)
ax.plot(e, np.abs(e), color=MID, linewidth=2.8)
ax.plot(e, np.where(np.abs(e) < 1, .5 * e ** 2, np.abs(e) - .5), color=ORANGE, linewidth=2.8)
ax.set_ylim(0, 5)
ax.set_xlim(-3, 3)
y = .45
for colour, words in ((BLUE, '**MSE** punishes large errors most.'), (MID, '**MAE** treats all errors in proportion.'),
                      (ORANGE, '**Huber** is smooth near zero and linear far away.')):
    f.line(7.6, y + .17, 8.0, y + .17, colour=colour, weight=4)
    y = f.text(8.2, y, 3.5, words, 14) + .3
f.save()
