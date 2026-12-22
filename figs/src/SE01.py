"""Diagrams for Session 1. Run this file to rebuild figs/SE01/*.png."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import torch  # noqa: E402

import utils  # noqa: E402
from figures import BLUE, MID, ORANGE, WHITE, Figure  # noqa: E402

STEEL = ROOT / 'slides' / 'src' / 'assets' / 'steel_strip.png'
wave_np, sr = utils.data.load_heart_sample('normal')
wave = torch.from_numpy(wave_np)
wave = wave / wave.abs().max()
rms = wave.unfold(0, 200, 100).pow(2).mean(dim=1).sqrt()


def waveform(f, x, y, w, h, start=0.0, seconds=3.0, n=300, **style):
    """Draw part of the heart sound, keeping the peaks."""
    part = wave[int(start * sr):int((start + seconds) * sr)]
    pts = []
    for i, c in enumerate(part[:len(part) // n * n].reshape(n, -1)):
        px = x + w * i / (n - 1)
        pts += [(px, y + h / 2 - h / 2 * c.max().item()), (px, y + h / 2 - h / 2 * c.min().item())]
    f.curve(pts, **{'weight': 1.2, **style})


# ---------------------------------------------------------------- 1. everything is a tensor
f = Figure('SE01', 'data_to_tensors', 4.3)
for i, (head, shape, words) in enumerate([('IMAGE', '(200, 200)', 'height, width'), ('SIGNAL', '(60000,)', 'samples'),
                                          ('TABLE', '(10000, 30)', 'events, features')]):
    x = .5 + i * 3.9
    f.text(x, .35, 3.2, head, 16, bold=True)
    f.text(x, 2.95, 3.4, shape, 24)
    f.text(x, 3.55, 3.4, words, 15)
f.picture(STEEL, .5, .85, 1.9)
waveform(f, 4.4, .85, 3.2, 1.9)
f.grid(8.3, .85, 6, 10, .32, height=.317, fills=lambda r, c: BLUE if r == 0 else None)
f.save()

# ---------------------------------------------------------------- 2. slicing
f = Figure('SE01', 'crop', 4.6)
f.text(.9, .25, 3.6, 'img  (200, 200)', 14, align='center')
f.picture(STEEL, .9, .65, 3.6)
f.box(.9 + .36, .65 + .72, 2.88, 2.16, line=ORANGE, weight=3.5)
f.text(4.65, 2.1, 1.6, 'rows\n40 to 159', 13, gap=0)
f.text(.9, 4.27, 3.6, 'columns 20 to 179', 13, align='center')
f.line(6.0, 2.45, 7.2, 2.45, arrow=True, weight=2.5)
f.text(7.5, .95, 3.6, 'crop  (120, 160)', 14, align='center')
image = utils.plotting.plots.plt.imread(STEEL)
f.picture(image[160:640, 80:720], 7.5, 1.35, 3.6)
f.box(7.5, 1.35, 3.6, 2.7, line=ORANGE, weight=3.5)
f.save()

# ---------------------------------------------------------------- 3. shapes
f = Figure('SE01', 'shape_ladder', 4.1)
for i, (shape, words) in enumerate([('(200, 200)', 'a flat sheet:\nheight, width'), ('(1, 200, 200)', 'the sheet has a depth:\n1 channel'),
                                    ('(1, 1, 200, 200)', 'a frame around it:\na batch of 1 image')]):
    x, y, side, deep = .95 + i * 4.15, .75, 1.75, .26
    f.picture(STEEL, x, y, side)
    f.box(x, y, side, side)
    if i:
        top, right = y - deep * .7, x + side
        f.curve([(x, y), (x + deep, top), (right + deep, top), (right, y)], colour=f.fg, weight=1.5, fill=MID)
        f.curve([(right, y), (right + deep, top), (right + deep, top + side), (right, y + side)], colour=f.fg, weight=1.5, fill=MID)
        f.line(x - 1.85, 1.6, x - .4, 1.6, arrow=True)
        f.text(x - 2.0, 1.15, 1.6, 'unsqueeze(0)', 12, align='center')
    if i == 2:
        f.box(x - .22, .3, side + .7, 2.42, line=ORANGE, weight=3.5)
    f.text(x - .65, 2.85, 3.05, shape, 16, align='center')
    f.text(x - .65, 3.25, 3.05, words, 13, align='center')
f.save()

# ---------------------------------------------------------------- 4. unfold
f = Figure('SE01', 'unfold', 5.7)
beat = rms[:200].argmax().item() * 100 / sr - .12
waveform(f, .5, .15, 11, 1.4, start=beat, seconds=.3)
fw = 11 / 6                                                   # 50 ms on a 300 ms axis
for i in range(4):
    f.box(.5 + i * fw / 2, 1.7 + i * .3, fw, .27, f'frame {i}', size=12, fill=f.fg if i % 2 == 0 else MID, line=False, colour=WHITE)
f.text(6.0, 1.75, 5.6, '**Frame:** 200 samples, 50 ms\n**Step:** 100 samples, half a frame', 14)
f.grid(.5, 3.3, 5, 12, .4, height=.34)
f.text(.5, 5.12, 4.8, 'frames  (599, 200)', 14, align='center')
f.line(5.5, 4.15, 7.4, 4.15, arrow=True, weight=2.5)
f.text(5.4, 3.35, 2.1, 'one value\nper row', 13, align='center', gap=0)
for r in range(5):
    f.box(7.65, 3.3 + r * .34, .4, .34, fill=BLUE, line=f.bg)
f.text(6.75, 5.12, 2.2, 'rms  (599,)', 14, align='center')
f.text(9.1, 3.35, 2.6, '**The dimension you name disappears.**', 14)
f.save()

# ---------------------------------------------------------------- 5. autograd
f = Figure('SE01', 'autograd', 2.9)
for i, (value, words) in enumerate([('v = 10', 'speed'), ('v² = 100', 'square'), ('F = 27.6 N', '× ½ ρ C_D A')]):
    x = .5 + i * 4.1
    f.text(x, .3, 2.8, words, 14, align='center')
    f.box(x, .7, 2.8, 1.0, value, size=18, fill=f.fg if i == 2 else None)
for i, back in enumerate(('× 2v', '× ½ρC_D A')):
    x = .5 + i * 4.1 + 2.8
    f.line(x + .08, .98, x + 1.22, .98, arrow=True, weight=2.2)
    f.line(x + 1.22, 1.42, x + .08, 1.42, arrow=True, weight=2.2, colour=ORANGE)
    f.text(x - .2, 1.75, 1.7, back, 12, align='center')
f.text(.5, 1.85, 2.8, 'v.grad = ?', 16, bold=True, align='center')
f.text(.5, 2.4, 11, '**Forward** (blue): compute the drag.  **Backward** (orange): multiply the derivatives.', 13)
f.save()

# ---------------------------------------------------------------- 6. the training loop
f = Figure('SE01', 'training_loop', 4.5)
f.cycle(3.55, 2.25, 1.65, ['PREDICT', 'ERROR', 'GRADIENT', 'STEP', 'RESET'], centre='200 times')
f.text(7.3, .55, 4.4, '**1** Drag at every wind speed\n**2** Mean squared error\n**3** loss.backward()\n**4** Move against the gradient\n**5** Set the gradient to zero', 15, gap=.7)
f.save()

# ---------------------------------------------------------------- 7. learning rate
torch.manual_seed(42)
v = torch.linspace(5, 25, 20)
force = .5 * 1.225 * v ** 2 * .82 * .5 * (1 + .05 * torch.randn(20))
f = Figure('SE01', 'learning_rate', 4.2)
ax = f.axes(1.1, .3, 6.2, 3.1, 'step', 'estimate of C_D')
for lr, name, colour in ((1e-6, '1e-6', MID), (1e-5, '1e-5', BLUE), (2e-4, '2e-4', ORANGE)):
    c, out = .1, []
    for _ in range(21):
        out.append(c)
        if abs(c) > 2:                                        # it has left the chart
            break
        c -= lr * (2 * (.5 * 1.225 * v ** 2 * c * .5 - force) * .5 * 1.225 * v ** 2 * .5).mean().item()
    ax.plot(out, color=colour, linewidth=2.5)
ax.set_ylim(0, 1.2)
ax.set_xlim(0, 20)
ax.set_xticks(range(0, 21, 5))
y = .45
for colour, words in ((MID, '**1e-6** is too small: the right direction, but slow.'),
                      (BLUE, '**1e-5** works: close to 0.82 in about 20 steps.'),
                      (ORANGE, '**2e-4** is too large: each step overshoots by more than the last.')):
    f.line(7.6, y + .17, 8.0, y + .17, colour=colour, weight=4)
    y = f.text(8.2, y, 3.5, words, 14) + .3
f.save()

# ---------------------------------------------------------------- 8. Dataset and DataLoader
f = Figure('SE01', 'dataset_dataloader', 3.4)
f.text(.5, .25, 2.6, 'TRAINING TABLE', 13, bold=True)
picked = {(r, c): ORANGE for r in (1, 3, 6) for c in range(6)}
f.grid(.5, .65, 7, 6, .36, height=.27, fills=picked)
f.text(.5, 2.7, 2.6, '(8000, 30)', 14)
f.line(2.8, 1.6, 3.5, 1.6, arrow=True)
f.box(3.6, .85, 2.3, 1.5, '**Dataset**\nhow many?\ngive me i', size=14)
f.line(6.0, 1.6, 6.7, 1.6, arrow=True)
f.box(6.8, .85, 2.3, 1.5, '**DataLoader**\nshuffle, batch', size=14)
f.line(9.2, 1.6, 9.9, 1.6, arrow=True)
f.text(10.0, .8, 1.8, 'ONE BATCH', 13, bold=True)
f.grid(10.0, 1.2, 3, 6, .27, fills=lambda r, c: ORANGE)
f.text(10.0, 2.15, 1.9, '(256, 30)', 14)
f.text(3.6, 2.7, 6, 'The same pattern works for a CSV or a folder of images.', 13)
f.save()

# ---------------------------------------------------------------- 9. devices
f = Figure('SE01', 'devices', 2.6)
for x, head in ((.5, 'CPU'), (6.9, 'GPU')):
    f.box(x, .3, 4.6, 2.0)
    f.text(x + .2, .42, 1.5, head, 16, bold=True)
f.box(3.4, .85, 1.3, .95, 'a', size=20, fill=f.fg)
f.box(7.3, .95, 1.3, .95, 'a', size=20, line=ORANGE, weight=3)
f.box(9.4, .95, 1.3, .95, 'b', size=20, fill=f.fg)
f.line(4.8, 1.4, 7.2, 1.4, arrow=True, colour=ORANGE, weight=2.5)
f.text(5.15, .9, 1.7, 'a.to(device)', 12, align='center')
f.save()
