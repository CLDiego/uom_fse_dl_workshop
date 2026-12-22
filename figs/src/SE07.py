"""Diagrams for Session 7. Run this file to rebuild figs/SE07/*.png."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from figures import BLUE, GREY, MID, ORANGE, WHITE, Figure  # noqa: E402

ASSETS = ROOT / 'slides' / 'src' / 'assets'
steel = np.asarray(Image.open(ASSETS / 'se07_patches.png').convert('L').resize((224, 224)))

WORDS = ['rust', 'corrosion', 'crack', 'fracture', 'cloud', 'sky']
EMB = np.array([[2.0, .2, 0, .1], [1.8, .4, 0, 0], [.3, 2.0, 0, .1], [.2, 1.7, .1, 0], [0, 0, 2.0, .5], [.1, 0, 1.8, .8]])
scores = EMB @ EMB.T / 2
WEIGHTS = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)


def padlock(f, x, y, s, colour):
    """A padlock, ``s`` inches wide."""
    t = np.linspace(np.pi, 2 * np.pi, 30)
    f.curve([(x + .2 * s, y + .75 * s)] + [(x + s / 2 + .3 * s * np.cos(a), y + .4 * s + .33 * s * np.sin(a)) for a in t]
            + [(x + .8 * s, y + .75 * s)], colour=colour, weight=4)
    f.box(x, y + .65 * s, s, .75 * s, fill=colour, line=False)


# ---------------------------------------------------------------- 1. convolution against attention
f = Figure('SE07', 'look_everywhere', 4.5)
cell, top = .4, .85
for x, head in ((.6, 'CONVOLUTION'), (6.6, 'ATTENTION')):
    f.text(x, .3, 5, head, 16, bold=True)
f.grid(.6, top, 7, 7, cell, fills=lambda r, c: ORANGE if (r, c) == (3, 3) else (MID if abs(r - 3) < 2 and abs(c - 3) < 2 else None))
f.grid(6.6, top, 7, 7, cell, fills=lambda r, c: ORANGE if (r, c) == (3, 3) else MID)
cx, cy = 6.6 + 3.5 * cell, top + 3.5 * cell
for r in range(7):
    for c in range(7):
        if (r, c) != (3, 3) and (r in (0, 6) or c in (0, 6)):
            x, y = 6.6 + (c + .5) * cell - cx, top + (r + .5) * cell - cy
            f.line(cx + .25 * x, cy + .25 * y, cx + x, cy + y, colour=WHITE, weight=1.1)
f.text(3.6, 1.35, 2.6, 'Sees its **neighbours**.\nThe weights are the **same everywhere**.', 14)
f.text(9.6, 1.35, 2.2, 'Sees **every patch**.\nThe weights **depend on the data**.', 14)
f.text(.6, 3.95, 11, 'Orange: the output we compute.  Blue: what it can look at.', 13)
f.save()

# ---------------------------------------------------------------- 2. query, key, value
f = Figure('SE07', 'query_key_value', 5.0)
f.text(.5, .3, 2.4, 'QUERY', 15, bold=True)
f.text(4.7, .3, 2, 'KEYS', 15, bold=True)
f.text(7.0, .3, 2, 'WEIGHTS', 15, bold=True)
f.text(9.3, .3, 2.4, 'OUTPUT', 15, bold=True)
f.box(.5, 2.15, 2.0, .9, 'crack', fill=ORANGE, line=False, size=17, colour=WHITE, bold=True)
f.text(.5, 3.2, 2.5, 'What am I looking for?', 13)
for i, word in enumerate(WORDS):
    y, weight = .75 + i * .62, WEIGHTS[2, i]
    f.line(2.6, 2.6, 4.6, y + .22, colour=ORANGE, weight=1 + 20 * weight)
    f.box(4.7, y, 1.9, .45, word, size=14)
    f.box(7.0, y + .06, 2.6 * weight, .33, fill=BLUE, line=False)
    f.text(7.1 + 2.6 * weight, y, .8, f'{weight:.2f}', 13, h=.45)
f.box(9.3, 2.0, 2.2, 1.2, 'mostly crack and fracture', fill=BLUE, size=14)
f.line(8.75, 2.6, 9.2, 2.6, arrow=True)
f.text(4.7, 4.5, 7, 'Output: the **values** of all words, averaged with these weights.', 13)
f.save()

# ---------------------------------------------------------------- 3. the steps as tables
f = Figure('SE07', 'attention_steps', 3.7)
rng = np.random.default_rng(3)
table = rng.random((4, 4)) ** 2 + 1.2 * np.eye(4)[[1, 1, 3, 2]]
soft = np.exp(2.5 * table) / np.exp(2.5 * table).sum(1, keepdims=True)


def shade(a):
    """Colours between the background and blue."""
    lo, hi = np.array([218, 218, 218]), np.array([22, 55, 148])
    return lambda r, c: '#%02x%02x%02x' % tuple((lo + (hi - lo) * a[r, c]).astype(int))


f.text(.5, .3, 3.2, '1  COMPARE', 15, bold=True)
f.grid(.5, 1.0, 4, 3, .32, fills=lambda r, c: ORANGE if r == 0 else None)
f.text(1.5, 1.0, .5, '@', 18, align='center', h=1.28)
f.grid(2.05, 1.0, 3, 4, .32)
f.text(.5, 2.4, 1.0, 'Q', 14, align='center')
f.text(1.95, 2.4, 1.5, 'K, turned', 14, align='center')
f.line(3.55, 1.64, 4.15, 1.64, arrow=True)
f.text(4.3, .3, 2.5, 'SCORES', 15, bold=True)
f.grid(4.3, 1.0, 4, 4, .32, fills=shade(table / table.max()))
f.text(4.3, 2.4, 2.0, 'any number', 13)
f.line(5.75, 1.64, 6.75, 1.64, arrow=True)
f.text(5.6, 1.15, 1.3, '**2** softmax', 12, align='center')
f.text(6.9, .3, 2.5, 'WEIGHTS', 15, bold=True)
f.grid(6.9, 1.0, 4, 4, .32, fills=shade(soft))
f.box(6.9, 1.0, 1.28, .32, line=ORANGE, weight=3)
f.text(6.9, 2.4, 2.2, 'rows sum to 1', 13)
f.text(8.3, 1.0, .5, '@', 18, align='center', h=1.28)
f.grid(8.85, 1.0, 4, 3, .32)
f.text(8.85, 2.4, 1.0, 'V', 14, align='center')
f.line(9.95, 1.64, 10.4, 1.64, arrow=True)
f.text(10.0, .3, 1.8, '3  AVERAGE', 15, bold=True, align='right')
f.grid(10.55, 1.0, 4, 3, .32, fills=lambda r, c: ORANGE if r == 0 else None)
f.text(10.3, 2.4, 1.45, 'output', 14, align='center')
f.text(.5, 3.05, 11, 'Orange: one query, its row of weights, and its output. All queries run at once.', 13)
f.save()

# ---------------------------------------------------------------- 4. image to tokens
f = Figure('SE07', 'image_to_tokens', 4.6)
f.text(.5, .25, 2.6, 'IMAGE', 15, bold=True)
f.picture(steel, .5, .65, 2.5)
f.text(.5, 3.2, 2.6, '224 × 224', 13)
f.line(3.15, 1.9, 3.75, 1.9, arrow=True)
f.text(3.9, .25, 4, '14 × 14 PATCHES', 15, bold=True)
step = 2.75 / 14
for r in range(14):
    for c in range(14):
        f.picture(steel[r * 16:r * 16 + 16, c * 16:c * 16 + 16], 3.9 + c * step, .65 + r * step, step * .85, vmin=0, vmax=255)
f.box(3.9 - .015, .65 - .015, step * .85 + .03, step * .85 + .03, line=ORANGE, weight=3)
f.line(6.8, 1.9, 7.4, 1.9, arrow=True)
f.text(7.55, .25, 4, 'ONE TOKEN', 15, bold=True)
f.picture(steel[:16, :16], 7.55, .8, 1.0, vmin=0, vmax=255)
f.box(7.55, .8, 1.0, 1.0, line=ORANGE, weight=3)
f.text(7.55, 1.9, 1.3, '16 × 16', 13)
f.line(8.7, 1.3, 9.1, 1.3, arrow=True)
f.picture(steel[:4, :16].reshape(1, 64)[:, :16], 9.25, 1.12, 2.3, .36, vmin=0, vmax=255)
f.box(9.25, 1.12, 2.3, .36, line=ORANGE, weight=3)
f.text(9.25, 1.9, 2.4, 'flat: 256 numbers', 13)
f.text(7.55, 2.55, 4, 'Every patch becomes a row of the token table, **(196, 256)**.', 13)
f.box(.5, 3.75, 1.0, .5, 'CLS', fill=BLUE, size=14, bold=True)
for i in range(14):
    f.picture(steel[96:112, i * 16:i * 16 + 16], 1.65 + i * .57, 3.75, .5, vmin=0, vmax=255)
f.text(9.7, 3.75, 2.2, '… 197 tokens', 14, h=.5)
f.save()

# ---------------------------------------------------------------- 5. the Vision Transformer
f = Figure('SE07', 'vision_transformer', 5.4)
f.picture(steel, .5, .55, 1.3)
for k in range(1, 4):
    f.line(.5 + k * .325, .55, .5 + k * .325, 1.85, colour=GREY, weight=2.5)
    f.line(.5, .55 + k * .325, 1.8, .55 + k * .325, colour=GREY, weight=2.5)
labels = [('196 PATCHES', 'cut'), ('PROJECT', '+ position\n+ CLS token'), ('12 BLOCKS', 'attention\n+ MLP'),
          ('CLS TOKEN', 'the summary'), ('HEAD', 'one score\nper class')]
for i, (head, words) in enumerate(labels):
    x = 2.3 + i * 1.9
    f.line(x - .42, 1.2, x - .06, 1.2, arrow=True)
    f.box(x, .75, 1.45, .9, head, fill=BLUE if i == 2 else None, size=13, bold=True)
    f.text(x, 1.75, 1.45, words, 12, align='center', gap=0)
f.line(6.1, 2.35, 1.0, 2.85, dash=True, weight=1.2)
f.line(7.55, 2.35, 11.0, 2.85, dash=True, weight=1.2)
f.box(.5, 2.85, 11.0, 2.2)
f.text(.7, 2.95, 4, 'ONE BLOCK', 13, bold=True)
y = 4.25
f.line(.8, y, 2.0, y, arrow=True)
for x, words, plus in ((2.1, '**ATTENTION**\ntokens talk', 5.05), (6.6, '**MLP**\neach alone', 9.55)):
    f.box(x, y - .45, 2.2, .9, words, size=14, fill=BLUE if x < 3 else None)
    f.line(x + 2.25, y, plus - .05, y, arrow=True)
    f.box(plus, y - .2, .4, .4, '+', oval=True, size=16)
    f.curve([(x - .5, y), (x - .5, y - .85), (plus + .2, y - .85), (plus + .2, y - .22)], colour=ORANGE, weight=2.5)
    f.text(x + .2, y - 1.15, 2.6, 'skip path', 12, ORANGE)
f.line(5.5, y, 6.5, y, arrow=True)
f.line(10.0, y, 11.2, y, arrow=True)
f.save()

# ---------------------------------------------------------------- 6. ViT against ResNet
f = Figure('SE07', 'vit_vs_resnet', 4.3)
eurosat = Image.open(ASSETS / 'se07_eurosat.png')
tiles = np.asarray(Image.alpha_composite(Image.new('RGBA', eurosat.size, GREY), eurosat).convert('RGB'))
f.text(.5, .3, 5, 'EUROSAT: 10 LAND-COVER CLASSES', 14, bold=True)
h = f.picture(tiles, .5, .75, 4.8)
f.text(.5, .75 + h + .15, 5, 'annual crop, forest, herbaceous, highway, industrial, pasture, permanent crop, residential, river, sea or lake', 12)
f.text(6.0, .3, 5.6, 'TEST ACCURACY, 100 IMAGES PER CLASS', 14, bold=True)
for i, (name, words, acc) in enumerate([('ViT-Tiny', '5.5 M parameters', .933), ('ResNet-18', '11.2 M parameters', .940)]):
    y = .85 + i * 1.35
    f.text(6.0, y, 5.5, f'**{name}**  {words}', 14)
    f.box(6.0, y + .38, 4.4, .5, line=BLUE, weight=1.2)
    f.box(6.0, y + .38, 4.4 * acc, .5, fill=BLUE if i else MID, line=False)
    f.text(10.55, y + .38, 1.3, f'{acc:.1%}', 16, bold=True, h=.5)
f.text(6.0, 3.55, 5.5, 'A gap of 0.7 points, from one run: a **draw**.', 14)
f.save()

# ---------------------------------------------------------------- 7. frozen features
f = Figure('SE07', 'frozen_features', 3.6)
f.text(.5, .3, 2, 'IMAGE', 15, bold=True)
f.picture(steel, .5, .75, 1.8)
f.line(2.45, 1.65, 3.05, 1.65, arrow=True)
f.box(3.2, .75, 2.9, 1.8, fill=BLUE)
f.text(3.4, .9, 1.7, 'DINOv2', 17, GREY, bold=True)
f.text(3.4, 1.35, 1.6, '22 M numbers, **frozen**', 13, GREY)
padlock(f, 5.2, 1.05, .62, GREY)
f.line(6.2, 1.65, 6.8, 1.65, arrow=True)
f.text(6.55, .3, 1.7, 'FEATURES', 15, bold=True)
for i in range(9):
    f.box(7.0, .75 + i * .2, .5, .2, fill=BLUE if i in (0, 3, 4, 7) else MID if i in (1, 6) else None, weight=1)
f.text(6.55, 2.65, 1.6, '384 numbers', 13)
f.line(7.7, 1.65, 8.3, 1.65, arrow=True)
f.box(8.45, 1.1, 1.7, 1.1, 'linear\nclassifier', line=ORANGE, weight=3.5, size=14)
f.text(8.45, 2.65, 2.0, 'the only part we train', 13, ORANGE, bold=True)
f.line(10.25, 1.65, 10.7, 1.65, arrow=True)
f.text(10.75, 1.45, 1.15, 'patches', 14, bold=True)
f.text(.5, 3.05, 5, 'Each image goes through DINOv2 **once**.', 13)
f.save()

# ---------------------------------------------------------------- 8. attention maps
f = Figure('SE07', 'attention_maps', 5.3)
strip = Image.open(ASSETS / 'se07_attention.png')
strip = np.asarray(Image.alpha_composite(Image.new('RGBA', strip.size, GREY), strip).convert('RGB'))
for i, name in enumerate(('crazing', 'inclusion', 'patches', 'pitted surface', 'scratches')):
    f.text(.5 + i * 2.24, .3, 2.1, name, 14, bold=True, align='center')
h = f.picture(strip, .5, .7, 11)
f.save()

# ---------------------------------------------------------------- 9. memory bank
f = Figure('SE07', 'memory_bank', 4.6)
nuts = Image.open(ASSETS / 'se07_nuts.png').convert('RGB')
rng = np.random.default_rng(7)
f.text(.5, .3, 3.2, 'NORMAL PARTS', 15, bold=True)
f.picture(np.asarray(nuts.crop((0, 0, 300, 300))), .5, .75, 2.2)
f.text(.5, 3.05, 2.6, 'Every patch becomes one point.', 13)
f.line(2.85, 1.85, 3.45, 1.85, arrow=True)
f.text(3.7, .3, 5, 'MEMORY BANK', 15, bold=True)
f.box(3.7, .75, 7.8, 3.0)
pts = np.concatenate([rng.normal((5.0, 1.75), (.42, .32), (40, 2)), rng.normal((6.4, 2.75), (.45, .28), (40, 2))])
for x, y in pts:
    f.box(x - .06, y - .06, .12, .12, fill=BLUE, line=False, oval=True)
for x, y in ((6.2, 1.75), (9.6, 3.25)):
    near = pts[((pts - (x, y)) ** 2).sum(1).argmin()]
    f.line(x, y, *near, colour=ORANGE, weight=2.5)
    f.box(x - .11, y - .11, .22, .22, fill=ORANGE, line=WHITE, oval=True)
f.text(6.5, 1.45, 3.6, 'near a normal patch:\n**fine**', 14, gap=0)
f.text(9.9, 2.85, 1.6, 'far away:\n**defect**', 14, gap=0)
f.text(3.7, 3.9, 8, 'Score of a patch: the **distance** to its nearest normal patch (orange line).', 13)
f.save()

# ---------------------------------------------------------------- 10. which approach
f = Figure('SE07', 'choose_approach', 4.7)
f.box(3.6, .3, 4.8, .75, 'How many labels per class?', fill=BLUE, size=16, bold=True)
for i, (labels, method, words) in enumerate([
        ('none, only\nnormal samples', 'MEMORY BANK', 'frozen features, nearest neighbour'),
        ('fewer than 50', 'FROZEN MODEL', 'DINOv2 and a linear classifier'),
        ('50 to 5,000', 'PRETRAINED CNN', 'fine-tune ResNet or U-Net'),
        ('more than 5,000', 'TRANSFORMER', 'fine-tune a ViT')]):
    x = .4 + i * 2.85
    f.line(6, 1.05, x + 1.32, 1.6, arrow=True)
    f.text(x, 1.7, 2.65, labels, 13, align='center', gap=0, h=.6)
    f.box(x, 2.45, 2.65, 1.45, line=ORANGE if i < 2 else BLUE, weight=3.5 if i < 2 else 1.5)
    f.text(x + .1, 2.6, 2.45, method, 14, bold=True, align='center')
    f.text(x + .1, 3.0, 2.45, words, 13, align='center')
f.text(.4, 4.15, 11.2, 'Orange: no network to train, so start here. Then see if the next step beats it.', 13)
f.save()

# ---------------------------------------------------------------- 11. DINOv2 against ResNet features (take-home)
f = Figure('SE07', 'dinov2_vs_resnet', 4.2)
ax = f.axes(1.2, .3, 6.4, 3.1, 'labelled images per class', 'test accuracy [%]')
shots = [1, 3, 5, 10, 20]
ax.plot(shots, [85, 94, 96, 97.5, 99], color=ORANGE, linewidth=3, marker='o', markersize=8)
ax.plot(shots, [75, 89, 93, 95, 98], color=BLUE, linewidth=3, marker='s', markersize=8)
ax.set_xscale('log')
ax.set_xticks(shots, [str(s) for s in shots])
ax.minorticks_off()
ax.set_ylim(70, 101)
for y, colour, words in ((.7, ORANGE, '**DINOv2**\n142 million images, no labels'), (2.0, BLUE, '**ResNet-18**\n1.3 million images, with labels')):
    f.line(8.0, y + .15, 8.4, y + .15, colour=colour, weight=5)
    f.text(8.6, y, 3.1, words, 14)
f.save()
