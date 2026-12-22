"""Diagrams for Session 6. Run this file to rebuild figs/SE06/*.png.

The crack photo and its mask are test image 11215-7 of DeepCrack (Liu et al., 2019),
for non-commercial research and education.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools')]

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from figures import BLUE, GREY, MID, MUTED, ORANGE, WHITE, Figure  # noqa: E402

ASSETS = ROOT / 'slides' / 'src' / 'assets'
PHOTO = np.asarray(Image.open(ASSETS / 'se06_crack.jpg').convert('RGB'))
MASK = np.asarray(Image.open(ASSETS / 'se06_crack_mask.png').convert('L')) > 127
YELLOW = '#F0E442'


def rgb(colour):
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)


def paint(regions, base=WHITE):
    """An image with each ``(mask, colour)`` region filled."""
    out = np.tile(rgb(base), (*MASK.shape, 1))
    for region, colour in regions:
        out[region] = rgb(colour)
    return out


def outlined(photo, mask):
    """The photo with the mask drawn on top in orange."""
    out = photo.copy()
    out[mask] = rgb(ORANGE)
    return out


def example_prediction():
    """A made-up prediction: misses the thin right branch and raises one false alarm."""
    pred = MASK.copy()
    h, w = MASK.shape
    pred[int(.45 * h):, int(.6 * w):] = False
    yy, xx = np.mgrid[:h, :w]
    stain = ((xx - .28 * w) / 62) ** 2 + ((yy - .82 * h) / 24) ** 2 + .25 * np.sin(xx / 9) * np.cos(yy / 7) < 1
    return pred | stain


# ---------------------------------------------------------------- 1. transfer learning
f = Figure('SE06', 'transfer_learning', 5.3)
layers = ['EDGES', 'TEXTURES', 'PARTS', 'OBJECTS']
for y, source, out in ((.75, '1.2 MILLION\nPHOTOS', '1,000\nCLASSES'), (3.45, 'YOUR 300\nPHOTOS', 'CRACK\nMASK')):
    top = y < 2
    f.box(.4, y, 1.9, 1.1, source, size=14)
    f.line(2.35, y + .55, 2.85, y + .55, arrow=True)
    for i, name in enumerate(layers):
        f.box(2.95 + i * 1.32, y, 1.24, 1.1, name, fill=BLUE, size=13)
    f.line(8.2, y + .55, 8.55, y + .55, arrow=True)
    f.box(8.62, y, 1.35, 1.1, 'CLASSIFIER' if top else 'NEW\nDECODER', size=13 if not top else 12, line=None if top else ORANGE,
          weight=1.5 if top else 3)
    f.line(10.02, y + .55, 10.35, y + .55, arrow=True)
    f.box(10.42, y, 1.2, 1.1, out, size=13)
f.text(2.95, .25, 5.3, 'TRAINED ONCE, BY SOMEONE ELSE', 13, bold=True, align='center')
f.line(5.5, 1.95, 5.5, 3.35, arrow=True, colour=ORANGE, weight=3)
f.text(5.75, 2.4, 4, '**Copy the weights**', 15, h=.5)
f.text(2.95, 4.72, 5.3, 'edges and textures are the same everywhere', 13, align='center')
f.text(8.4, 4.72, 1.8, 'only this is new', 12, align='center')
f.save()

# ---------------------------------------------------------------- 2. paired augmentation
f = Figure('SE06', 'paired_augmentation', 3.9)
flipped = PHOTO[:, ::-1]
for i, (photo, mask, head, words) in enumerate([
        (PHOTO, MASK, 'ORIGINAL', 'photo with its mask in orange'),
        (flipped, MASK[:, ::-1], 'BOTH FLIPPED', 'the mask follows the crack'),
        (flipped, MASK, 'ONLY THE PHOTO FLIPPED', 'the mask marks intact concrete')]):
    x = .4 + i * 3.85
    f.text(x, .25, 3.5, head, 14, bold=True)
    f.picture(outlined(photo, mask), x, .65, 3.5)
    f.text(x, 3.25, 3.6, words, 13)
f.save()

# ---------------------------------------------------------------- 3. U-Net
f = Figure('SE06', 'unet', 6.6)
channels = ['32', '64', '128', '256', '512']


def block(x, y, h, label, **style):
    f.box(x, y, .42, h, **style)
    f.text(x - .3, y - .3, 1.02, label, 12, align='center')


tops = [.7, 2.05, 3.2, 4.15, 4.95]
heights = [1.15, .9, .7, .55, .4]
left = [1.9 + i * .95 for i in range(4)]
right = [12 - 1.9 - .42 - i * .95 for i in range(4)]
f.picture(PHOTO, .25, .87, 1.1)
f.text(.2, 1.7, 1.2, 'photo', 12, align='center')
f.line(1.4, 1.275, 1.85, 1.275, arrow=True)
f.picture(paint([(MASK, BLUE)]), 10.65, .87, 1.1)
f.text(10.6, 1.7, 1.2, 'logits', 12, align='center')
f.line(10.15, 1.275, 10.6, 1.275, arrow=True)
for i in range(4):
    y, h = tops[i], heights[i]
    hot = i == 3
    block(left[i], y, h, channels[i], fill=BLUE)
    block(right[i], y, h, channels[i], fill=ORANGE if hot else MID, line=False if hot else None)
    f.line(left[i] + .5, y + h / 2, right[i] - .06, y + h / 2, arrow=True, dash=True,
           colour=ORANGE if hot else BLUE, weight=2.6 if hot else 1.6)
    nx = left[i + 1] if i < 3 else 5.79
    below = tops[i + 1] + heights[i + 1] / 2
    f.line(left[i] + .21, y + h + .04, nx - .05, below, arrow=True)
    px = right[i + 1] + .42 if i < 3 else 6.21
    f.line(px + .05, below, right[i] + .21, y + h + .06, arrow=True, colour=ORANGE if hot else BLUE,
           weight=2.6 if hot else 1.8)
f.box(5.79, tops[4], .42, heights[4], fill=BLUE)
f.text(5.5, 5.4, 1, '512', 12, align='center')
f.text(4.0, .9, 4, 'skip connections', 13, align='center')
f.text(.3, 3.6, 2.9, '**ENCODER**\nhalves the size,\nlearns what', 14, gap=0)
f.text(9.1, 3.6, 2.8, '**DECODER**\ndoubles the size,\nfinds where', 14, gap=0)
f.text(.3, 5.95, 11.4, 'Numbers are channels.  **Orange:** one decoder step, which you write in Exercise 2.', 13, align='center')
f.save()

# ---------------------------------------------------------------- 4. one decoder step
f = Figure('SE06', 'decoder_step', 3.7)


def stack(x, y, size, n, fill, step=.11):
    """A feature map drawn as ``n`` overlapping sheets."""
    for k in range(n):
        f.box(x + k * step, y + (n - 1 - k) * step, size, size, fill=fill, line=GREY, weight=1)


stack(.5, 1.45, .7, 6, BLUE)
f.text(.2, .75, 1.9, 'deep', 15, bold=True, align='center')
f.line(1.95, 2.05, 3.05, 2.05, arrow=True)
f.text(1.85, 1.25, 1.35, 'ConvTrans-\npose2d', 12, align='center', gap=0)
stack(3.2, 1.35, 1.25, 3, MID)
f.text(3.1, 2.95, 1.7, 'twice the size', 12, align='center')
f.line(4.85, 2.05, 5.75, 2.05, arrow=True)
f.text(4.72, 1.6, 1.15, 'cat', 13, align='center')
stack(5.9, 1.05, 1.25, 3, ORANGE)
stack(6.55, 1.55, 1.25, 3, MID)
f.text(5.6, .5, 1.9, 'skip', 15, bold=True, align='center', colour=ORANGE)
f.text(6.1, 3.2, 1.9, 'joined', 13, align='center')
f.line(8.2, 2.05, 9.5, 2.05, arrow=True)
f.text(8.15, 1.6, 1.35, 'DoubleConv', 12, align='center')
stack(9.7, 1.35, 1.25, 3, BLUE)
f.text(9.4, 2.95, 2.0, 'new features', 12, align='center')
f.save()

# ---------------------------------------------------------------- 5. Dice and IoU
pred = example_prediction()
found, missed, false_alarm = MASK & pred, MASK & ~pred, pred & ~MASK
f = Figure('SE06', 'dice_iou', 5.0)
for i, (head, image) in enumerate([('TRUE CRACK  T', paint([(MASK, BLUE)])), ('PREDICTION  P', paint([(pred, BLUE)])),
                                   ('ON TOP OF EACH OTHER', paint([(found, BLUE), (missed, ORANGE), (false_alarm, YELLOW)]))]):
    x = .4 + i * 3.85
    f.text(x, .25, 3.5, head, 14, bold=True)
    f.picture(image, x, .65, 3.5)
    f.box(x, .65, 3.5, 3.5 * 384 / 544, weight=1)


def key(x, y, colour, words):
    f.box(x, y + .05, .32, .22, fill=colour, weight=1)
    f.text(x + .45, y, 2, words, 14)


for x, colour, words in ((.4, BLUE, 'found'), (2.1, ORANGE, 'missed'), (3.9, YELLOW, 'false alarm')):
    key(x, 3.4, colour, words)


def ratio(x, y, name, top, bottom):
    f.text(x, y, 1.2, name, 17, bold=True, h=.7)
    for row, parts in ((y - .02, top), (y + .42, bottom)):
        width = sum(.5 if part.startswith('#') else .125 * len(part) + .1 for part in parts)
        cx = x + 2.3 - width / 2
        for part in parts:
            if part.startswith('#'):
                f.box(cx, row, .42, .26, fill=part, weight=1)
                cx += .5
            else:
                f.text(cx, row - .04, 1, part, 15)
                cx += .125 * len(part) + .1
    f.line(x + 1.1, y + .33, x + 3.5, y + .33, weight=1.8)


ratio(.4, 4.0, 'Dice =', ['2 ×', BLUE], ['2 ×', BLUE, '+', ORANGE, '+', YELLOW])
ratio(5.4, 4.0, 'IoU  =', [BLUE], [BLUE, '+', ORANGE, '+', YELLOW])
f.text(9.4, 3.95, 2.4, '1 is perfect,\n0 is no overlap', 13, gap=0)
f.save()

# ---------------------------------------------------------------- 6. two phases
f = Figure('SE06', 'two_phase', 4.0)
for i, (head, enc, dec, enc_fill, words) in enumerate([
        ('PHASE 1: FROZEN', 'frozen', 'lr 1e-3', None, '5 epochs. The decoder learns to use the features.'),
        ('PHASE 2: FINE-TUNE', 'lr 1e-4', 'lr 1e-3', BLUE, '25 epochs. The encoder adapts, in small steps.')]):
    x = .4 + i * 5.95
    f.text(x, .3, 5.2, head, 15, bold=True)
    f.box(x, .85, 2.4, 1.7, f'ENCODER\npretrained\n\n**{enc}**', fill=enc_fill, size=14, line=MUTED if enc_fill is None else None,
          colour=MUTED if enc_fill is None else None)
    f.line(x + 2.45, 1.7, x + 2.8, 1.7, arrow=True)
    f.box(x + 2.85, .85, 2.4, 1.7, f'DECODER\nnew\n\n**{dec}**', fill=ORANGE, line=False, size=14)
    f.text(x, 2.8, 5.2, words, 14)
f.line(5.8, .3, 5.8, 3.6, weight=1)
f.save()

# ---------------------------------------------------------------- 7. tiles
f = Figure('SE06', 'tiling', 3.9)
w, h = 4.6, 4.6 * 384 / 544
f.picture(PHOTO, .4, .3, w, h)
t = h * .62
for r, ty in enumerate((0, h - t)):
    for c, tx in enumerate((0, (w - t) / 2, w - t)):
        hot = (r, c) == (0, 1)
        if not hot:
            f.box(.4 + tx, .3 + ty, t, t, line=WHITE, weight=1.8)
f.box(.4 + (w - t) / 2, .3, t, t, line=ORANGE, weight=4)
f.line(5.15, 1.4, 5.85, 1.4, arrow=True, colour=ORANGE, weight=2.5)
f.box(5.95, .85, 1.7, 1.1, 'U-NET', fill=BLUE, size=15)
f.line(7.72, 1.4, 8.3, 1.4, arrow=True)
f.picture(paint([(MASK, BLUE)]), 8.4, .3, 3.2)
f.box(8.4, .3, 3.2, 3.2 * 384 / 544, weight=1)
f.text(5.95, 2.75, 5.7, '**One tile at a time**, at full resolution.\nWhere tiles overlap, take the average.', 14)
f.save()
