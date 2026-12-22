"""Diagrams for Session 5. Run this file to rebuild figs/SE05/*.png."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from figures import BLUE, MID, ORANGE, WHITE, Figure  # noqa: E402

ASSETS = ROOT / 'slides' / 'src' / 'assets'
INCLUSION = ASSETS / 'neu_inclusion.png'


def pixels(name, size=None, rotate=0, flip=False):
    """A steel image as an array, stretched to the full brightness range."""
    img = Image.open(ASSETS / f'neu_{name}.png')
    img = img.transpose(Image.FLIP_LEFT_RIGHT) if flip else img
    img = img.rotate(rotate) if rotate else img
    a = np.asarray(img.resize((size, size)) if size else img, dtype=float)
    return (a - a.min()) / (a.max() - a.min())


# ---------------------------------------------------------------- 1. dense against convolution
f = Figure('SE05', 'dense_vs_conv', 4.7)
small = pixels('strip_band', 8)
for x, head in ((.5, 'DENSE LAYER'), (6.6, 'CONVOLUTION')):
    f.text(x, .25, 5, head, 16, bold=True)
    f.picture(small, x, .85, 2.4, interpolation='nearest')
    f.grid(x, .85, 8, 8, .3, weight=.6)
for r in range(8):
    for y in (1.25, 2.05, 2.85):
        f.line(2.95, 1.0 + r * .3, 4.45, y, weight=.6)
for y in (1.25, 2.05, 2.85):
    f.box(4.5, y - .2, .4, .4, fill=BLUE, oval=True)
f.box(6.6 + .9, .85 + .6, .9, .9, line=ORANGE, weight=4)
f.grid(10.0, 1.15, 6, 6, .3, weight=.6, fills={(2, 3): ORANGE})
for y1, y2 in ((1.45, 1.75), (2.35, 2.05)):
    f.line(8.4, y1, 10.9, y2, colour=ORANGE, weight=1.8)
f.text(.5, 3.45, 5.2, 'Every pixel has its own weight\nfor every output.', 14, gap=0)
f.text(6.6, 3.45, 5.2, 'Nine weights, used again at\nevery position.', 14, gap=0)
f.text(.5, 4.1, 5.4, '128 × 128 × 16 = **262,144**', 16)
f.text(6.6, 4.1, 5.2, '3 × 3 × 16 = **144**', 16)
f.save()

# ---------------------------------------------------------------- 2. one step of a convolution
f = Figure('SE05', 'convolution_step', 3.6)
patch = [[2, 2, 9], [1, 2, 9], [2, 3, 8]]
sobel = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
c = .72
for x, head, values, fill in ((.6, 'PIXELS', patch, None), (3.75, 'KERNEL', sobel, BLUE),
                              (6.9, 'PRODUCTS', [[p * k for p, k in zip(a, b)] for a, b in zip(patch, sobel)], None)):
    f.text(x, .3, 3 * c, head, 14, bold=True, align='center')
    for r in range(3):
        for k in range(3):
            f.box(x + k * c, .75 + r * c, c, c, str(values[r][k]), size=16, fill=fill, line=WHITE if fill else None)
f.text(2.8, .75, .9, '×', 26, align='center', h=3 * c)
f.text(5.95, .75, .9, '=', 26, align='center', h=3 * c)
f.line(9.15, .75 + 1.5 * c, 10.0, .75 + 1.5 * c, arrow=True, weight=2.5)
f.text(9.1, 1.3, .9, 'sum', 13, align='center')
f.box(10.15, .75 + c, 1.1, c, '29', size=20, fill=ORANGE, line=False, bold=True)
f.text(.6, 3.1, 11, 'Dark on the left, bright on the right: a vertical edge gives a large number.', 14)
f.save()

# ---------------------------------------------------------------- 3. kernel, stride, padding
f = Figure('SE05', 'sliding_window', 4.75)
for i, (head, pad, stride, out) in enumerate((('PADDING 0, STRIDE 1', 0, 1, 4), ('PADDING 1, STRIDE 1', 1, 1, 6),
                                              ('PADDING 1, STRIDE 2', 1, 2, 3))):
    x, c = .55 + i * 3.95, .26
    left, top = x + .3, 1.05 + .3
    f.text(x, .3, 3.6, head, 14, bold=True)
    if pad:                                                       # the added border
        for r in range(8):
            for k in range(8):
                if r in (0, 7) or k in (0, 7):
                    f.box(left + (k - 1) * c, top + (r - 1) * c, c, c, fill=WHITE, weight=.5)
    f.grid(left, top, 6, 6, c, weight=.9, fills=lambda r, k: MID)
    x0, y0 = left - pad * c, top - pad * c
    f.box(x0, y0, 3 * c, 3 * c, line=ORANGE, weight=3.5)
    f.box(x0 + stride * c, y0 - .05, 3 * c, 3 * c + .1, line=BLUE, weight=2)
    f.line(x + 1.08, 3.05, x + 1.08, 3.4, arrow=True)
    cell = .17
    f.grid(x + 1.08 - out * cell / 2, 3.5, out, out, cell, weight=.9, fills={(0, 0): ORANGE, (0, 1): BLUE})
    f.text(x + 1.95, 3.5, 1.8, f'{out} × {out}', 17, bold=True)
    f.text(x + 1.95, 3.85, 1.9, ('smaller', 'same size', 'half')[i], 13)
    f.text(x + 2.3, 1.95, 1.4, 'input\n6 × 6', 13, gap=0)
f.save()

# ---------------------------------------------------------------- 4. the image pipeline
f = Figure('SE05', 'pipeline', 4.0)
steps = [('FILE', '200 × 200', pixels('inclusion')), ('RESIZE', '128 × 128', pixels('inclusion', 128)),
         ('FLIP, ROTATE', 'new every time', pixels('inclusion', 128, rotate=12, flip=True)),
         ('TENSOR', '0 to 1', None), ('NORMALISE', 'mean 0, std 1', None)]
for i, (head, words, image) in enumerate(steps):
    x = .4 + i * 2.32
    f.text(x - .15, .3, 2.2, head, 13, bold=True, align='center')
    if image is not None:
        f.picture(image, x, .75, 1.9, vmin=0, vmax=1)
    else:
        values = [['.38', '.36', '.41'], ['.35', '.12', '.40'], ['.37', '.10', '.39']] if i == 3 else \
                 [['-0.6', '-0.7', '-0.5'], ['-0.8', '-1.9', '-0.5'], ['-0.7', '-2.0', '-0.6']]
        for r in range(3):
            for k in range(3):
                f.box(x + k * .633, .75 + r * .633, .633, .633, values[r][k], size=12)
    f.text(x - .15, 2.75, 2.2, words, 13, align='center')
    if i:
        f.line(x - .38, 1.7, x - .05, 1.7, arrow=True)
f.box(.4 + 2 * 2.32, .75, 1.9, 1.9, line=ORANGE, weight=3.5)
f.text(.4, 3.35, 11.2, '**Orange: training images only.** Validation and test images skip this step.', 14)
f.save()


# ---------------------------------------------------------------- 5. shapes through a network
def track(f, y, stages, heights, widths, gap, x=.5, labels=(), hot=()):
    """Blocks whose height follows the image size and whose width follows the channels."""
    for i, (shape, h, w) in enumerate(zip(stages, heights, widths)):
        f.box(x, y - h / 2, w, h, fill=ORANGE if i in hot else (BLUE if i else None))
        mid = x + w / 2
        f.text(mid - 1.1, y + max(heights) / 2 + .15, 2.2, shape, 13, align='center', bold=True, gap=0)
        if i < len(labels) and labels[i]:
            f.text(mid + w / 2 + gap / 2 - 1.0, y - max(heights) / 2 - .75, 2.0, labels[i], 12, align='center', gap=0, h=.6)
        if i + 1 < len(stages):
            f.line(x + w + .08, y, x + w + gap - .08, y, arrow=True)
        x += w + gap


f = Figure('SE05', 'cnn_shapes', 4.2)
f.picture(pixels('strip_band'), .5, .95, 2.1)
track(f, 2.0, ['1×128×128', '16×64×64', '16×32×32', '16,384', '32', '6'], [2.1, 1.35, .85, 2.1, .9, .5],
      [2.1, .55, .55, .16, .16, .16], 1.45, labels=['conv, ReLU\npool', 'conv, ReLU\npool', 'flatten', 'linear\nReLU', 'linear'])
f.text(.5, 3.75, 11, 'Size halves twice: 128, 64, 32. The last six numbers are one score per defect.', 13)
f.save()

# ---------------------------------------------------------------- 6. two routes from 128 to 256 channels
f = Figure('SE05', 'depthwise_separable', 5.2)


def stack(x, y, n, colours, w=.62, h=1.0, d=.13):
    for k in reversed(range(n)):
        f.box(x + k * d, y - k * d, w, h, fill=colours[k % len(colours)], line=WHITE, weight=1.2)


f.text(.5, .25, 8, 'STANDARD CONVOLUTION: BOTH JOBS AT ONCE', 14, bold=True)
stack(.6, 1.15, 4, [BLUE])
f.line(1.9, 1.5, 7.4, 1.5, arrow=True, weight=2.2)
f.text(1.9, .95, 5.5, '256 filters of 3 × 3 × 128', 13, align='center')
stack(7.6, 1.15, 6, [BLUE])
f.text(9.4, 1.0, 2.4, '294,912', 20, bold=True)
f.text(9.4, 1.42, 2.4, 'weights', 13)
f.line(.5, 2.55, 11.5, 2.55, weight=.8)
f.text(.5, 2.7, 9, 'DEPTHWISE, THEN POINTWISE', 14, bold=True)
stack(.6, 3.65, 4, [BLUE])
f.line(1.9, 4.0, 3.75, 4.0, arrow=True, weight=2.2, colour=ORANGE)
f.text(1.6, 3.1, 2.3, 'one 3 × 3\nper channel', 13, align='center', gap=0)
stack(4.0, 3.65, 4, [MID])
f.line(5.3, 4.0, 7.4, 4.0, arrow=True, weight=2.2, colour=ORANGE)
f.text(5.2, 3.1, 2.3, '1 × 1, mixes\nchannels', 13, align='center', gap=0)
stack(7.6, 3.65, 6, [BLUE])
f.text(9.4, 3.5, 2.4, '33,920', 20, bold=True, colour=ORANGE)
f.text(9.4, 3.92, 2.4, 'weights', 13)
f.text(1.6, 4.35, 2.4, '1,152', 13, align='center')
f.text(5.15, 4.35, 2.4, '32,768', 13, align='center')
f.text(.45, 4.75, 1.8, '128 channels', 13)
f.text(7.4, 4.75, 2.4, '256 channels', 13)
f.save()

# ---------------------------------------------------------------- 7. the MobileNet
f = Figure('SE05', 'mobilenet_shapes', 4.2)
track(f, 1.95, ['1×128²', '32×64²', '64×64²', '128×32²', '128×32²', '256×16²', '256×16²', '256', '6'],
      [2.0, 1.4, 1.4, .95, .95, .6, .6, 1.2, .45], [.14, .26, .36, .5, .5, .75, .75, .14, .14], .93,
      labels=['conv\nstride 2', 'block', 'block\nstride 2', 'block', 'block\nstride 2', 'block', 'average\npool', 'linear'])
f.text(.5, 3.65, 11, '64² means 64 × 64 pixels. Each **block** is a depthwise-separable convolution.', 13)
f.save()

# ---------------------------------------------------------------- 8. the OneCycle schedule
f = Figure('SE05', 'one_cycle', 3.5)
optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=3e-3)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, epochs=25, steps_per_epoch=40)
rates = []
for _ in range(1000):
    rates.append(scheduler.get_last_lr()[0] * 1000)
    optimizer.step()
    scheduler.step()
ax = f.axes(1.2, .3, 6.0, 2.4, 'epoch', 'rate × 1000')
ax.plot([i / 40 for i in range(1000)], rates, color=BLUE, linewidth=3)
ax.set_xlim(0, 25)
ax.set_ylim(0, 3.3)
ax.axvline(7.5, color=ORANGE, linestyle='--', linewidth=1.8)
f.text(7.7, .4, 4.0, '**Up:** 30% of the training. Large steps explore.\n**Down:** 70% of the training. Small steps settle.\n**A step after every batch**, not after every epoch.', 14, gap=.8)
f.save()

# ---------------------------------------------------------------- 9. split by specimen
f = Figure('SE05', 'split_by_specimen', 4.3)
random_split = [(0, 0, 1, 0), (0, 1, 0, 0), (0, 0, 0, 1), (1, 0, 0, 0)]
group_split = [(0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (1, 1, 1, 1)]
for x, head, split, verdict in ((.5, 'RANDOM TILES', random_split, 'Every strip is in both sets.'),
                                (6.5, 'BY SPECIMEN', group_split, 'The test strip is new.')):
    f.text(x, .25, 5, head, 15, bold=True)
    for r in range(4):
        f.text(x, .8 + r * .62, 1.2, f'strip {"ABCD"[r]}', 13, h=.52)
        for k in range(4):
            f.box(x + 1.25 + k * .9, .8 + r * .62, .86, .52, 'test' if split[r][k] else 'train', size=12,
                  fill=ORANGE if split[r][k] else BLUE, line=False, colour=WHITE)
    f.text(x, 3.45, 5, verdict, 15)
f.text(.5, 3.85, 11, 'With random tiles, the network can pass the test by recognising the strip.', 13)
f.save()

# ---------------------------------------------------------------- 10. a new head for a pretrained network
f = Figure('SE05', 'swap_head', 3.9)
f.text(.5, .25, 7, 'PRETRAINED ON 1.2 MILLION PHOTOS: KEEP', 13, bold=True)
for i, words in enumerate(('edges', 'textures', 'parts', 'objects')):
    f.box(.5 + i * 1.65, .75, 1.35, 1.3, words, size=13, fill=BLUE, line=False)
    if i:
        f.line(.5 + i * 1.65 - .27, 1.4, .5 + i * 1.65 - .03, 1.4, arrow=True)
f.text(.5, 2.15, 6.3, '11.2 million weights, small learning rate', 13)
f.line(6.85, 1.4, 7.25, 1.4, arrow=True)
f.text(7.2, 2.15, 1.3, '512\nfeatures', 13, align='center', gap=0)
f.box(7.65, .75, .4, 1.3, fill=MID, line=False)
f.line(8.15, 1.25, 8.85, 1.05, arrow=True, dash=True)
f.line(8.15, 1.55, 8.85, 2.5, arrow=True, colour=ORANGE, weight=2.5)
f.text(8.95, .25, 2.5, 'REMOVE', 13, bold=True)
f.box(8.95, .6, 2.5, .9, '1,000 photo\nclasses', size=13)
f.text(8.95, 1.8, 2.5, 'ADD', 13, bold=True)
f.box(8.95, 2.1, 2.5, .95, '6 steel\ndefects', size=14, fill=ORANGE, line=False, bold=True)
f.text(.5, 3.3, 11, 'The new head starts from random weights: 512 × 6 + 6 = 3,078 parameters.', 13)
f.save()

# ---------------------------------------------------------------- 11. near-copies in the NEU data
f = Figure('SE05', 'near_copies', 4.0)
for i, words in enumerate(('patches', 'scratches', 'inclusion')):
    x = .5 + i * 3.85
    for k, side in enumerate(('test', 'train')):
        f.text(x + k * 1.7, .3, 1.6, side, 14, bold=True, align='center', colour=ORANGE if side == 'test' else None)
        f.picture(pixels(f'pair{i + 1}_{side}'), x + k * 1.7, .7, 1.6)
        f.box(x + k * 1.7, .7, 1.6, 1.6, line=ORANGE if side == 'test' else BLUE, weight=3)
    f.text(x, 2.4, 3.3, words, 14, align='center')
f.text(.5, 3.0, 11, 'Left of each pair: a test image. Right: a training image of the same piece of steel. Such pairs have neighbouring file numbers.', 14)
f.save()

# ---------------------------------------------------------------- 12. Grad-CAM (maps of the MobileNet for one test image)
f = Figure('SE05', 'grad_cam', 3.9)
maps = np.asarray(Image.open(ASSETS / 'neu_cam_maps.png'), dtype=float) / 255
result = np.asarray(Image.open(ASSETS / 'neu_cam_patches.png'), dtype=float) / 255
for i in range(3):
    x = .5 + i * 2.0
    f.picture(maps[:, i * 16:(i + 1) * 16], x, .95, 1.4, vmin=0, vmax=1)
    f.box(x, .95, 1.4, 1.4)
    f.text(x - .2, .3, 1.8, f'map {i + 1}\n× weight', 13, align='center', gap=0)
    f.text(x + 1.4, .95, .6, '+', 22, align='center', h=1.4)
f.text(6.45, .95, .6, '…', 22, align='center', h=1.4)
f.line(7.05, 1.65, 7.7, 1.65, arrow=True, weight=2.2)
f.picture(result[:300], 7.85, .75, 1.8)
f.picture(result[300:], 9.75, .75, 1.8)
f.text(7.85, .3, 1.8, 'image', 13, align='center')
f.text(9.75, .3, 1.8, 'heatmap', 13, align='center')
f.text(.5, 2.8, 11, 'The **weight** of a map is its mean gradient: how much does the class score rise when this map gets stronger? Only positive evidence is kept.', 14)
f.save()
