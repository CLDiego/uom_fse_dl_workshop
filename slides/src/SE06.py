"""Session 6: transfer learning for segmentation. Run this file to rebuild slides/SE06.pptx.

``assets/se06_results.json`` and ``assets/se06_errors_*.png`` come from a run with the settings of the notebook.
"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools')]

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from deck import CENTER, MID, ORANGE, OVAL, WHITE, Deck  # noqa: E402

ASSETS = Path(__file__).parent / 'assets'
CRACK = ASSETS / 'se06_crack.jpg'
SOURCE = 'Photo and mask: DeepCrack, Liu et al., Neurocomputing 2019. Non-commercial research and education only.'
RESULTS = json.loads((ASSETS / 'se06_results.json').read_text())
RATIO = 384 / 544                                             # height / width of the crack photo
FOUND, MISSED, ALARM = '0072B2', 'D55E00', 'F0E442'           # Okabe-Ito colours, as in the notebook
d = Deck('SE06')

# ------------------------------------------------------------------ masks, drawn from the real one
TMP = Path(tempfile.mkdtemp())
PHOTO = np.asarray(Image.open(CRACK).convert('RGB'))
MASK = np.asarray(Image.open(ASSETS / 'se06_crack_mask.png').convert('L')) > 127


def paint(name, regions, base=None):
    """Write an image with each ``(mask, colour)`` region filled, and return its path."""
    out = np.full((*MASK.shape, 3), 255, np.uint8) if base is None else base.copy()
    for region, colour in regions:
        out[region] = [int(colour[i:i + 2], 16) for i in (0, 2, 4)]
    path = TMP / f'{name}.png'
    Image.fromarray(out).save(path)
    return path


yy, xx = np.mgrid[:384, :544]
stain = ((xx - 152) / 62) ** 2 + ((yy - 315) / 24) ** 2 + .25 * np.sin(xx / 9) * np.cos(yy / 7) < 1
PRED = MASK.copy()
PRED[172:, 326:] = False                                      # a made-up prediction that loses the thin right branch
PRED |= stain                                                 # and mistakes a stain for a crack
mask_png = paint('mask', [(MASK, '163794')])


def framed(s, path, x, y, w, alt, colour=None, weight=1.5):
    s.picture(path, x, y, w=w, alt=alt)
    s.box(x, y, w, w * RATIO, line=colour, weight=weight)


# ------------------------------------------------------------------ opening
s = d.slide('Session title', 'SESSION 06', details='FSE DL WORKSHOP      BY DR CORONA-LOPEZ',
            subtitle='TRANSFER LEARNING\nFOR SEGMENTATION',
            faculty='FACULTY OF SCIENCE AND ENGINEERING      UNIVERSITY OF MANCHESTER', notes='''
[00:00] Welcome back. In session 5 we asked what is in an image. Now we ask where, pixel by pixel.

Everyone should have the SE06 notebook open in Colab with a GPU, and the setup cells run. If the runtime type is not GPU, change it now: this session trains two networks.
''')
s.picture(paint('title', [(MASK, 'EE4C2C')], PHOTO), 12.4, 3.4, w=8.5, alt='Photo of cracked concrete with the crack marked in orange')

P = 'INTRODUCTION'
s = d.grey('FIND THE CRACK, PIXEL BY PIXEL', P, '''
[00:30] The task: a photo goes in, and a mask comes out, with a yes or no for every pixel. From a mask you can measure length, width and area. A class label cannot give you that.

Here is the plan. We prepare pairs of photos and masks. We build a U-Net and train it from scratch. Then we borrow an encoder that someone else trained, and compare the two fairly.

As before: TYPE cells we write together, RUN cells are ready-made. If you fall behind, sections 4 to 7 start with a catch-up cell. It restores everything you need to continue.
''')
framed(s, CRACK, 1.11, 3.0, 5.6, 'Photo of cracked concrete')
s.line(6.95, 4.98, 7.95, 4.98, arrow=True, weight=3)
framed(s, mask_png, 8.2, 3.0, 5.6, 'The crack mask: crack pixels in blue on white')
s.text(14.6, 3.0, 6.3, 4, '**In:** a photo.\n**Out:** crack or no crack, for every pixel.\nFrom the mask you can **measure** length, width and area.', size=24, gap=18)
s.flow(1.11, 7.8, 19.8, ['PAIRS\nphoto + mask', 'U-NET\ndown and up', 'DICE\na fair score', 'BORROW\na trained encoder', 'COMPARE\nand look at errors'], h=1.6, size=19)
s.source(SOURCE)

s = d.blue('BORROW WHAT OTHERS HAVE LEARNED', P, '''
[02:00] Transfer learning in one picture. The top row was trained once, by someone else, on 1.2 million photos. The first layers learned edges and textures. Later layers learned parts and objects.

Edges and textures are the same in a photo of a cat and a photo of concrete. So we copy those layers, throw away the classifier, and put our own decoder on top. Only that part starts from zero.

You saw this at the start of session 1: a network that had never seen steel still separated the defects.
''')
for y, source, last, out in ((3.6, '1.2 MILLION\nPHOTOS', 'CLASSIFIER', '1,000\nCLASSES'), (7.6, 'YOUR 300\nPHOTOS', 'NEW\nDECODER', 'CRACK\nMASK')):
    new = y > 5
    s.box(1.11, y, 3.0, 1.7, source, size=19)
    s.line(4.17, y + .85, 4.95, y + .85, arrow=True)
    for i, name in enumerate(('EDGES', 'TEXTURES', 'PARTS', 'OBJECTS')):
        s.box(5.0 + i * 2.35, y, 2.25, 1.7, name, fill=s.fg, size=18)
    s.line(14.4, y + .85, 14.95, y + .85, arrow=True)
    s.box(15.0, y, 2.6, 1.7, last, size=18, fill=ORANGE if new else None, line=False if new else None, colour=WHITE if new else None, bold=new)
    s.line(17.66, y + .85, 18.24, y + .85, arrow=True)
    s.box(18.3, y, 2.6, 1.7, out, size=18)
s.text(5.0, 2.95, 9.3, .5, 'TRAINED ONCE, BY SOMEONE ELSE', size=17, bold=True, align=CENTER)
s.line(9.65, 5.4, 9.65, 7.5, arrow=True, colour=ORANGE, weight=4)
s.text(10.0, 6.15, 6, .6, '**Copy the weights**', size=23)
s.text(5.0, 9.55, 9.3, .5, 'Edges and textures are the same everywhere.', size=19, align=CENTER)
s.text(14.6, 9.55, 3.4, .5, 'Only this is new.', size=19, align=CENTER)

s = d.grey('FEW LABELS? THEN BORROW', P, '''
[03:45] When does it help, and how do you do it? Two questions. How many labelled images do you have? And how close are they to everyday photos?

Most of your projects are probably in the orange box: a few hundred labels, from an instrument that produces images unlike holiday photos. The recipe there is two phases: freeze first, then fine-tune gently. That is what we do today.

With a lot of data, start from pretrained weights anyway. It usually trains faster. The numbers are a rough guide, not a rule.

Borrowing also saves GPU time, and it reduces overfitting, because most of the network starts from something sensible.
''')
s.text(5.6, 2.95, 7.4, .5, 'LIKE EVERYDAY PHOTOS', size=18, bold=True, align=CENTER)
s.text(13.5, 2.95, 7.4, .5, 'DIFFERENT: CRACKS, SEM, MEDICAL', size=18, bold=True, align=CENTER)
for r, (head, words, cells) in enumerate([
        ('FEW LABELS', 'under 1,000', [('FREEZE', 'Keep the encoder as it is. Train only the new layers.'),
                                       ('TWO PHASES', 'Freeze first. Then fine-tune the encoder with a small learning rate.')]),
        ('MANY LABELS', 'over 10,000', [('FINE-TUNE', 'Train everything, starting from the pretrained weights.'),
                                        ('FINE-TUNE', 'The same, or use weights pretrained in your own field.')])]):
    y = 3.7 + r * 3.05
    s.text(1.11, y + .8, 4.2, .5, head, size=20, bold=True)
    s.text(1.11, y + 1.35, 4.2, .5, words, size=19)
    for c, (name, body) in enumerate(cells):
        x = 5.6 + c * 7.9
        hot = (r, c) == (0, 1)
        s.box(x, y, 7.4, 2.7, fill=ORANGE if hot else None, line=False if hot else None)
        s.text(x + .35, y + .35, 6.7, .5, name, size=22, bold=True, colour=WHITE if hot else None)
        s.text(x + .35, y + 1.05, 6.7, 1.5, body, size=20, colour=WHITE if hot else None)
s.text(5.6, 9.85, 15.3, .5, '**Today:** 300 labelled photos of concrete, asphalt and stone.', size=20)

s = d.blue('300 PHOTOS, 300 HAND-DRAWN MASKS', P, '''
[05:30] Run section 2 of the notebook. It downloads DeepCrack: 300 photos for training and 237 for testing, each with a mask that somebody drew by hand.

Look at the percentages above the masks. Cracks cover about 3 percent of the training pixels. Remember that number, we need it in half an hour.

If you work with biomedical images, the take-home part switches the whole notebook to skin lesions with one line.

Licence: DeepCrack is for non-commercial research and education.
''')
s.pill('RUN · SECTION 2')
framed(s, CRACK, 1.11, 3.0, 7.4, 'Photo of cracked concrete')
framed(s, mask_png, 8.85, 3.0, 7.4, 'The crack mask: crack pixels in blue on white')
s.text(1.11, 8.4, 7.4, .5, 'image  (3, 384, 544)', size=19, align=CENTER)
s.text(8.85, 8.4, 7.4, .5, 'mask  (1, 384, 544)', size=19, align=CENTER)
s.text(16.8, 2.8, 4.1, 1.6, '3%', size=80)
s.text(16.8, 4.75, 4.1, 2.0, 'of the training pixels are crack.', size=22)
s.text(16.8, 6.6, 4.1, 2.0, '**300** to train\n**237** to test', size=22)
s.text(1.11, 9.25, 19.8, .6, 'Hard cases: hairline cracks, shadows, stains and joints.', size=22)
s.source(SOURCE)

# ------------------------------------------------------------------ part 1: pairs
P = 'PART I · PAIRS'
s = d.grey('IF THE PHOTO MOVES, SO DOES THE MASK', P, '''
[08:00] We have only 300 photos, so we use augmentation: random crops, flips and brightness changes.

In session 5 the label was a word. A flipped scratch is still a scratch. Here the label is a picture. If I flip the photo and forget the mask, the picture on the right happens: the mask marks intact concrete. There is no error message. The network just learns something wrong.

So the rule is: changes in geometry go to both. Changes in colour go to the photo only.
''')
s.live('fig-masks', 'FLIP PHOTO AND MASK')
flip = PHOTO[:, ::-1]
for i, (path, head, words) in enumerate([
        (paint('a', [(MASK, 'EE4C2C')], PHOTO), 'ORIGINAL', 'Photo, with its mask in orange.'),
        (paint('b', [(MASK[:, ::-1], 'EE4C2C')], flip), 'BOTH FLIPPED', 'The mask still follows the crack.'),
        (paint('c', [(MASK, 'EE4C2C')], flip), 'ONLY THE PHOTO FLIPPED', 'The mask marks intact concrete. **No error message.**')]):
    x = 1.11 + i * 6.75
    s.text(x, 2.9, 6.3, .5, head, size=19, bold=True)
    s.picture(path, x, 3.5, w=6.3, alt=f'Cracked concrete with the mask in orange: {head.lower()}')
    s.text(x, 8.1, 6.3, .9, words, size=20)
s.text(1.11, 9.4, 19.8, .6, '**Geometry** (crop, flip, rotate): photo and mask.     **Colour** (brightness, normalise): photo only.', size=21)
s.source(SOURCE)

s = d.blue('ONE TRANSFORM FOR BOTH', P, '''
[10:00] Run the short cell that labels the two tensors: one is an Image, the other is a Mask. Then exercise 1. Type with me.

Step 1: a random crop of between 40 and 100 percent of the photo, resized to 256 by 256. Step 2: two flips. Step 3: small changes in brightness and contrast. The last two lines are already there.

Step 4 is the important one: we pass the photo and the mask to one call. Version 2 of the transforms knows which tensor is the mask. It crops and flips both in the same way, and leaves the mask alone when the colours change.

[switch to the notebook, run the check cell, and look at the red outlines. Then run the loader cell]

We normalise with the ImageNet statistics, because the encoder we borrow later was trained with them. 15 percent of the training photos are held out for validation. [move on at minute 18]
''')
s.pill('TYPE ALONG · EXERCISE 1')
bottom = s.code(1, 1.11, 3.0, 13.2, skip=('print(',))
s.text(14.9, 3.1, 6.0, 6, '**1 to 3:** new versions of every photo, in every epoch.\n**4:** one call for the pair, so both get the same crop and flips.\n**Normalize** uses the ImageNet statistics, because the borrowed encoder expects them.', size=22, gap=20)
s.text(1.11, bottom + .5, 13.2, 1.2, 'Before you train on your own data, **draw the mask on top** of a few augmented images.', size=22)

# ------------------------------------------------------------------ part 2: U-Net
P = 'PART II · U-NET'
s = d.grey('DOWN FOR WHAT, UP FOR WHERE', P, '''
[18:00] The U-Net. Down the left side, the encoder halves the resolution four times. It learns what is in the image, but it loses the detail. Up the right side, the decoder doubles the resolution back.

The dashed arrows are the idea that made U-Net famous. A crack can be two pixels wide. At the bottom of the U, that detail is gone. The skip connections carry it across from the encoder.

The last layer gives one logit per pixel. The sigmoid is inside the loss, as in session 3.

[run the cell with the encoder blocks]

The orange part is one decoder step. That is what you write next.
''')
s.live('fig-unet', 'CLICK THROUGH THE U-NET')
tops, heights = [3.2, 5.05, 6.6, 7.9, 9.0], [1.6, 1.25, 1.0, .8, .6]
left = [4.3 + i * 1.75 for i in range(4)]
right = [17.0 - i * 1.75 for i in range(4)]
names = ['32', '64', '128', '256', '512']
s.picture(CRACK, 1.11, 3.35, w=2.1, alt='Photo of cracked concrete')
s.text(1.11, 4.95, 2.1, .4, 'photo', size=16, align=CENTER)
s.line(3.3, 4.0, 4.2, 4.0, arrow=True)
s.picture(mask_png, 18.8, 3.35, w=2.1, alt='Predicted crack mask')
s.text(18.8, 4.95, 2.1, .4, 'logits', size=16, align=CENTER)
s.line(17.8, 4.0, 18.7, 4.0, arrow=True)
for i in range(4):
    y, h, hot = tops[i], heights[i], i == 3
    s.box(left[i], y, .7, h, fill=s.fg)
    s.box(right[i], y, .7, h, fill=ORANGE if hot else MID, line=False)
    for x in (left[i], right[i]):
        s.text(x - .4, y - .4, 1.5, .35, names[i], size=15, align=CENTER)
    style = dict(colour=ORANGE, weight=3) if hot else dict(weight=1.75)
    s.line(left[i] + .8, y + h / 2, right[i] - .1, y + h / 2, arrow=True, dash=True, **style)
    below = tops[i + 1] + heights[i + 1] / 2
    nxt_l, nxt_r = (left[i + 1], right[i + 1] + .7) if i < 3 else (10.65, 11.35)
    s.line(left[i] + .35, y + h + .06, nxt_l - .06, below, arrow=True)
    s.line(nxt_r + .06, below, right[i] + .35, y + h + .08, arrow=True, **style)
s.box(10.65, tops[4], .7, heights[4], fill=s.fg)
s.text(10.25, 9.68, 1.5, .35, '512', size=15, align=CENTER)
s.text(8.5, 3.5, 5, .4, 'skip connections', size=17, align=CENTER)
s.text(1.11, 7.2, 5.3, 2, '**ENCODER**\nHalves the size four times.\nLearns **what**.', size=20)
s.text(15.9, 7.2, 5.2, 2, '**DECODER**\nDoubles the size back.\nFinds **where**.', size=20)

s = d.blue('ONE DECODER STEP, FOUR LINES', P, '''
[21:30] Exercise 2. The two inputs, deep and skip, are random numbers with the right shapes. That is a good way to test a layer. We print the shape after every line.

Step 1: a transposed convolution, 512 channels in, 256 out. Kernel size 2 and stride 2 double the height and the width. Step 2: apply it. 16 by 16 becomes 32 by 32.

Step 3. Before you type: how many channels will there be? [wait for answers] cat joins along a dimension that already exists. 256 plus 256 is 512. Step 4: a double convolution mixes the two and goes back to 256.

[switch to the notebook, then run the check cell]

The next two cells wrap these steps in a class and stack four of them on the encoder. Read forward together with the diagram: down the left, up the right. If the shapes ever differ by one pixel, cat fails. Our image sides divide by 32, so that does not happen here. The take-home part shows the fix. [move on at minute 32]
''')
s.pill('TYPE ALONG · EXERCISE 2')
bottom = s.code(2, 1.11, 2.9, 11.6)


def sheets(x, y, size, n, fill, step=.16):
    for k in range(n):
        s.box(x + k * step, y + (n - 1 - k) * step, size, size, fill=fill, line=s.bg, weight=1)


sheets(13.4, 3.6, .8, 5, s.fg)
s.text(13.1, 5.15, 2.1, .4, 'deep', size=17, align=CENTER)
s.line(15.4, 4.3, 16.5, 4.3, arrow=True, weight=2)
s.text(15.3, 3.75, 1.3, .4, 'up', size=17, align=CENTER)
sheets(16.8, 3.3, 1.5, 3, MID)
s.text(18.9, 3.9, 2.0, .9, 'twice\nthe size', size=17, gap=0)
s.line(17.7, 5.35, 17.7, 6.0, arrow=True, weight=2)
s.text(17.95, 5.45, 1.5, .4, 'cat', size=17)
sheets(15.1, 6.15, 1.5, 3, ORANGE)
sheets(17.0, 6.15, 1.5, 3, MID)
s.text(14.0, 6.85, 1.0, .4, 'skip', size=17)
s.line(17.0, 8.15, 17.0, 8.75, arrow=True, weight=2)
s.text(17.25, 8.25, 3, .4, 'DoubleConv', size=17)
sheets(16.1, 8.85, 1.1, 3, s.fg)
s.text(1.11, bottom + .4, 11.6, 1, '**cat** joins along a dimension that exists. **stack**, from session 1, makes a new one.', size=20)

# ------------------------------------------------------------------ part 3: score
P = 'PART III · SCORE'
d.question('"A model answers no crack for every pixel of every photo. How accurate is it?"', P, '''
[32:00] Decide. Give me a percentage.

[wait for answers, then run the first cell of section 5]
''')

s = d.grey('96% ACCURATE, AND USELESS', P, '''
[33:00] 96 percent. The test photos have about 4 percent crack pixels, so saying no everywhere is right 96 percent of the time. And it never finds a crack.

This is the class imbalance problem. You meet it in fault detection, in rare diseases, in most inspection data. Whenever one class is rare, do not report accuracy.
''')
s.pill('RUN · SECTION 5')
framed(s, mask_png, 1.11, 3.6, 7.0, 'The true crack mask')
framed(s, paint('empty', []), 8.6, 3.6, 7.0, 'An empty prediction: all white')
s.text(1.11, 2.95, 7.0, .5, 'THE TRUTH', size=18, bold=True)
s.text(8.6, 2.95, 7.0, .5, 'THE PREDICTION', size=18, bold=True)
s.text(16.3, 3.3, 4.8, 1.6, '96%', size=80)
s.text(16.3, 5.0, 4.6, .5, 'accuracy', size=22)
s.text(16.3, 6.0, 4.8, 1.6, '0', size=80)
s.text(16.3, 7.7, 4.6, .5, 'cracks found', size=22)
s.text(1.11, 9.2, 19.8, .6, 'When one class is rare, **accuracy measures the background**.', size=24)
s.source(SOURCE)

s = d.blue('SCORE THE OVERLAP INSTEAD', P, '''
[34:00] So we compare the predicted crack with the true crack, and ignore the background that both agree on.

Blue is found. Vermilion is missed. Yellow is a false alarm. We use the same colours in the notebook, chosen so that colour-blind readers can tell them apart.

Dice is two times blue, over two times blue plus vermilion plus yellow. IoU leaves out the twos. Both are 1 for a perfect match and 0 for no overlap. IoU always gives the lower number, so say which one you report.
''')
s.live('fig-dice', 'SCORE A CRACK')
found, missed, alarm = MASK & PRED, MASK & ~PRED, PRED & ~MASK
for i, (path, head) in enumerate([(mask_png, 'TRUE CRACK'), (paint('pred', [(PRED, '163794')]), 'PREDICTION'),
                                  (paint('overlap', [(found, FOUND), (missed, MISSED), (alarm, ALARM)]), 'ON TOP OF EACH OTHER')]):
    x = 1.11 + i * 6.75
    s.text(x, 2.9, 6.3, .5, head, size=19, bold=True)
    framed(s, path, x, 3.5, 6.3, f'{head.capitalize()}, drawn as a crack mask')


def swatches(parts, cx, y):
    """Colour swatches and symbols in a row, centred on ``cx``."""
    widths = [.75 if len(p) == 6 else .22 * len(p) + .15 for p in parts]
    x = cx - sum(widths) / 2
    for p, w in zip(parts, widths):
        if len(p) == 6:
            s.box(x, y, .62, .4, fill=p, weight=1)
        else:
            s.text(x, y - .02, w + .3, .45, p, size=22)
        x += w


for x, name, top, low in ((1.11, 'Dice =', ['2 ×', FOUND], ['2 ×', FOUND, '+', MISSED, '+', ALARM]),
                          (8.0, 'IoU =', [FOUND], [FOUND, '+', MISSED, '+', ALARM])):
    s.text(x, 8.85, 2.2, .6, name, size=26, bold=True, anchor='middle')
    swatches(top, x + 4.2, 8.55)
    s.line(x + 2.2, 9.15, x + 6.2, 9.15, weight=2)
    swatches(low, x + 4.2, 9.35)
for i, (colour, words) in enumerate(((FOUND, 'found'), (MISSED, 'missed'), (ALARM, 'false alarm'))):
    s.box(15.6, 8.4 + i * .55, .62, .4, fill=colour, weight=1)
    s.text(16.45, 8.38 + i * .55, 4, .45, words, size=20)
s.source('An example prediction, drawn by hand. ' + SOURCE)

s = d.grey('A LOSS THAT LOOKS AT THE CRACK', P, '''
[35:30] Exercise 3 turns Dice into a loss. A loss must change smoothly when the weights change. Crack or no crack jumps, so we use the probabilities instead. That is why it is called soft Dice.

Step 1: sigmoid turns logits into probabilities, and flatten makes one long row per image. Step 2: probability times truth keeps only the pixels that are really crack. Step 3: the total of both. Step 4: the Dice formula. smooth avoids a division by zero when a crop has no crack. Step 5: one minus Dice, because training makes the loss small.

[switch to the notebook, then run the check cell]

We add half cross-entropy, which gives every pixel a stable gradient.

[40:00] IMPORTANT: run the cell that trains the U-Net from scratch now, and check that everyone has started it. Then come back to the slides while it runs.
''')
s.pill('TYPE ALONG · EXERCISE 3')
bottom = s.code(3, 1.11, 3.0, 12.6)
s.text(14.3, 3.1, 6.6, 6, '**Soft:** probabilities instead of yes or no, so the loss changes smoothly.\n**smooth** avoids 0 / 0 when a crop has no crack.\nWe train with **half cross-entropy, half Dice**.', size=23, gap=20)
s.box(1.11, bottom + .55, 19.8, 1.2, '**Now start the baseline:** 30 epochs, from random weights. We come back while it trains.', size=22, fill=ORANGE, line=False, colour=WHITE)

# ------------------------------------------------------------------ part 4: borrow
P = 'PART IV · BORROW'
d.question('"300 photos. Train from scratch, or borrow?"', P, '''
[41:30] Your network is training from random weights right now. Before we look: will a borrowed encoder be better? By a lot, or by a little? And where will you see the difference first: in the first epochs, or in the last?

Write down a guess for the final Dice of both. We check at minute 58.
''', text='Guess the final Dice of both models, between 0 and 1.')

s = d.blue('RESNET-18 ALREADY FITS THE U', P, '''
[43:00] Which encoder? ResNet-18, from session 5. It halves the resolution stage by stage, and that is exactly what a U-Net encoder does. We remove its classifier, and take the output of every stage as a skip connection.

In the notebook this network is utils.models.ResNetUNet. The decoder uses the same Up layers as yours. The encoder has 11.2 million parameters that already know something. The decoder has 3.1 million that know nothing yet.

You can swap in another encoder. The take-home part does it with an EfficientNet, and the library segmentation_models_pytorch offers hundreds.
''')
stages = [('STEM', '1/2', '64'), ('LAYER 1', '1/4', '64'), ('LAYER 2', '1/8', '128'), ('LAYER 3', '1/16', '256'), ('LAYER 4', '1/32', '512')]
s.text(1.11, 3.0, 12, .5, 'ENCODER: RESNET-18, PRETRAINED ON IMAGENET', size=18, bold=True)
s.text(1.11, 9.15, 12, .5, 'DECODER: NEW, THE SAME UP LAYERS AS YOURS', size=18, bold=True)
for i, (name, scale, channels) in enumerate(stages):
    x = 1.11 + i * 2.65
    s.box(x, 3.6, 2.2, 1.5, f'**{name}**\n{scale} size\n{channels} ch', fill=s.fg, size=16)
    if i:
        s.line(x - .42, 4.35, x - .04, 4.35, arrow=True, weight=2)
    if i < 4:
        s.box(x, 7.7, 2.2, 1.2, 'UP', fill=ORANGE, line=False, size=18, colour=WHITE, bold=True)
        s.line(x + 1.1, 5.18, x + 1.1, 7.62, arrow=True, dash=True, weight=2)
        s.line(x + 2.61 if i < 3 else 12.81, 8.3, x + 2.24, 8.3, arrow=True, weight=2)
s.line(12.81, 5.18, 12.81, 8.3, weight=2)
s.text(1.11, 9.75, 12.8, .5, 'One more upsampling brings the mask to full size.', size=19)
s.text(5.2, 6.1, 2.0, .4, 'skips', size=17, align=CENTER)
s.text(15.2, 2.9, 5.7, 1.4, '11.2 M', size=56)
s.text(15.2, 4.3, 5.7, .9, 'parameters that already know edges and textures', size=20)
s.text(15.2, 6.0, 5.7, 1.4, '3.1 M', size=56)
s.text(15.2, 7.4, 5.7, .9, 'parameters that start from random numbers', size=20)

s = d.grey('TWO PHASES, TWO LEARNING RATES', P, '''
[45:00] The danger is at the start. The decoder is random, so its first errors are large. If they flow into the encoder, they damage exactly what we wanted to keep.

Phase 1: freeze the encoder and train the decoder for 5 epochs. Phase 2: unfreeze, and train everything for 25 epochs. The encoder takes steps ten times smaller than the decoder.

5 plus 25 is 30, the same as the baseline. That matters. If one model trains longer than the other, you are not comparing the encoders.
''')
s.live('fig-fine-tuning', 'COMPARE LEARNING RATES')
for i, (head, enc, body) in enumerate([
        ('PHASE 1 · 5 EPOCHS', 'FROZEN', 'The random decoder learns to use the features. It cannot damage them.'),
        ('PHASE 2 · 25 EPOCHS', 'lr = 1e-4', 'Everything learns. The encoder takes steps **ten times smaller**.')]):
    x = 1.11 + i * 10.3
    s.text(x, 3.0, 9.5, .5, head, size=22, bold=True)
    s.box(x, 3.9, 4.3, 3.0, f'**ENCODER**\npretrained\n\n**{enc}**', size=21, fill=s.fg if i else None, line=None if i else MID, colour=None if i else MID)
    s.line(x + 4.36, 5.4, x + 5.14, 5.4, arrow=True, weight=2.5)
    s.box(x + 5.2, 3.9, 4.3, 3.0, '**DECODER**\nnew\n\n**lr = 1e-3**', size=21, fill=ORANGE, line=False, colour=WHITE)
    s.text(x, 7.3, 9.3, 1.4, body, size=22)
s.line(11.01, 3.0, 11.01, 8.6, weight=1)
s.text(1.11, 9.3, 19.8, .6, '**A fair comparison:** 5 + 25 = 30 epochs, the same as the baseline.', size=23)

s = d.blue('PHASE 1: FREEZE THE ENCODER', P, '''
[46:30] First check your baseline: it should be finished, or close. Note the best validation Dice.

Exercise 4. Type with me. Step 1: a loop over the encoder parameters, and requires_grad = False. No gradient, no change. Step 2: the optimiser gets the decoder parameters only. Step 3: count what will learn. Do this in your own projects. It is the easiest way to see whether freezing worked.

[switch to the notebook, run the check cell, then start phase 1]

[51:00] While it trains: a trap. Freezing stops the weights. It does not stop batch normalisation. In training mode, those layers update their running mean and variance in every forward pass, even when they are frozen. After a few epochs, the borrowed features no longer fit.

The fix is to keep the frozen layers in eval mode. ResNetUNet does it for you. In your own code you must do it yourself. The take-home part shows the effect in five lines.
''')
s.pill('TYPE ALONG · EXERCISE 4')
bottom = s.code(4, 1.11, 2.9, 19.8, skip=('print(', 'f"{', 'set_seed'), size=22)
s.box(1.11, bottom + .45, 19.8, 2.3, line=ORANGE, weight=3)
s.text(1.6, bottom + .75, 9.0, 2.4, '**FROZEN LAYERS CAN STILL CHANGE**\nrequires_grad = False stops the weights. **Batch norm** still updates its running mean and variance.', size=20)
s.text(11.4, bottom + .75, 9.1, 2.4, '**THE FIX**\nKeep the frozen layers in eval mode. ResNetUNet does this for you. In your own code: encoder.eval().', size=20)

s = d.grey('PHASE 2: UNFREEZE, IN SMALL STEPS', P, '''
[53:00] Exercise 5. Step 1: the same loop, with True. Steps 2 and 3: an optimiser can take a list of parameter groups. Each group is a dictionary with its own learning rate. Step 4: the schedule from session 3, over the 25 epochs that are left.

[switch to the notebook, run the check cell, then start phase 2]

It trains for about as long as the baseline. While it runs, ask: which photos do you expect to be hard? Shadows, joints, hairline cracks. Collect two or three guesses. We check them with the error maps.
''')
s.pill('TYPE ALONG · EXERCISE 5')
bottom = s.code(5, 1.11, 3.0, 19.8, size=24)
s.text(1.11, bottom + .5, 9.4, 1.8, '**A new optimiser.** The old one knows only the decoder.', size=22)
s.text(11.4, bottom + .5, 9.5, 1.8, '**Parameter groups:** one dictionary for each learning rate.', size=22)

# ------------------------------------------------------------------ part 5: compare
P = 'PART V · COMPARE'
s = d.blue('A HEAD START, NOT ALWAYS A BETTER SCORE', P, f'''
[58:00] Run the cell that draws both curves. Compare with your guesses.

Look at the left side first. The pretrained model is ahead from the start: after 5 epochs, with a frozen encoder, it reaches a Dice of {RESULTS["pretrained"][4]:.2f}, and the U-Net from scratch {RESULTS["scratch"][4]:.2f}. At the end the gap is smaller.

The final comparison uses the test photos, which neither model has seen. Run the test cell in section 7. Who has a higher score for the pretrained encoder? Who has a tie, or the opposite? [show of hands]

We ran the whole notebook twice. On a CPU, the pretrained encoder won, {RESULTS["test"]["pretrained"]["dice"]:.3f} against {RESULTS["test"]["scratch"]["dice"]:.3f}. On a T4, like yours, both reached {RESULTS["test_gpu"]["scratch"]["dice"]:.3f}. The same network moved by about 0.02 between runs, so a gap of 0.03 in one run is weak evidence. For a paper, repeat it with several seeds and report the spread.

What held both times: the pretrained network had the higher validation Dice at every epoch. So borrowing gives you a head start. If you have little time or a small GPU, that matters.

How many labels do you need? We also trained on 32 photos instead of 255. The Dice fell by only about 0.03. Take-home part J has the code. Cracks are easy to see, so your images may need more.
''')
s.live('fig-gain', 'COMPARE EPOCH BY EPOCH')
s.pill('RUN · SECTIONS 6 AND 7')
s.line_chart(1.11, 2.8, 12.4, 7.4, {'from scratch': [(i + 1, v) for i, v in enumerate(RESULTS['scratch'])],
                                   'pretrained encoder': [(i + 1, v) for i, v in enumerate(RESULTS['pretrained'])]},
             'epoch', 'validation Dice', y_range=(0, 1, .2), x_range=(0, 30, 5), colours=[s.fg, ORANGE],
             alt='Validation Dice over 30 epochs. The pretrained encoder is ahead of the U-Net from scratch in the first epochs.')
s.text(14.4, 3.0, 6.5, .5, 'DICE ON 237 TEST PHOTOS', size=18, bold=True)
for k, (run, words) in enumerate((('test', 'RUN 1 · CPU'), ('test_gpu', 'RUN 2 · COLAB T4'))):
    y = 3.9 + k * 2.6
    s.text(14.4, y, 6.5, .5, words, size=16)
    for x, key, name in ((14.4, 'scratch', 'from scratch'), (17.8, 'pretrained', 'pretrained')):
        s.text(x, y + .45, 3.3, 1, f'{RESULTS[run][key]["dice"]:.2f}', size=48)
        s.text(x, y + 1.45, 3.3, .5, name, size=20)
s.text(14.4, 9.0, 6.5, 1.4, 'Ahead at every epoch, both times. **One run is not proof.**', size=20)

s = d.grey('WHERE DOES IT FAIL?', P, '''
[61:00] One number hides what goes wrong. Exercise 6 sorts every pixel into three groups, with boolean masks from session 1. The ampersand means and. The tilde means not.

Found: predicted and real. Missed: real, but not predicted. False alarm: predicted, but not real.

[switch to the notebook, run the check cell, then the cell that predicts all test photos, then the error maps]

The recall and precision above the maps use all 237 test photos. The maps show four of them.

On the right is one test photo, chosen because the difference is easy to see. On most photos it is smaller: in this run the pretrained model was better on 153 of the 237. In our run on a T4, the network from scratch looked better on the photos we showed. Find the misses and the false alarms on your own screen, and compare them with your guesses. The thin edges along wide cracks are often a matter of taste: two people would draw them differently.
''')
s.pill('TYPE ALONG · EXERCISE 6')
bottom = s.code(6, 1.11, 3.0, 9.8)
for i, (colour, words) in enumerate(((FOUND, 'found'), (MISSED, 'missed'), (ALARM, 'false alarm'))):
    s.box(1.11 + i * 3.2, bottom + .6, .62, .4, fill=colour, weight=1)
    s.text(1.95 + i * 3.2, bottom + .58, 3, .45, words, size=20)
s.text(1.11, bottom + 1.5, 9.8, 1.5, '**&** means and, **~** means not. In your own field, the errors tell you **what to label next**.', size=21)
for i, (name, head) in enumerate((('photo', 'TEST PHOTO'), ('unet', 'FROM SCRATCH'), ('resunet', 'PRETRAINED ENCODER'))):
    y = 2.95 + i * 2.5
    s.picture(ASSETS / f'se06_errors_{name}.png', 11.6, y, h=2.35, alt=f'{head.capitalize()}: found, missed and false-alarm pixels in colour' if i else 'Cracked test photo')
    s.text(15.2, y, 5.7, 2.35, f'**{head}**' + (f'\nDice {RESULTS["example"][name]:.2f}' if i else ''), size=20, anchor='middle')
s.source(SOURCE)

s = d.blue('THE THRESHOLD IS YOUR DECISION', P, '''
[66:00] The network gives a probability. You decide where crack begins. In the error-map cell, set THRESHOLD to 0.1 and run it. Then 0.9. Predict first: what happens to the misses, and what happens to the false alarms?

A low threshold finds more of the crack, and raises more false alarms. A high threshold does the opposite. Neither is correct. It depends on what an error costs. For a bridge inspection, a missed crack is worse than a second look at a stain.

One rule: choose the threshold on the validation set, then use it once on the test set. Take-home part B has the code.
''')
s.live('fig-dice', 'MOVE THE THRESHOLD')
s.pill('CHANGE ME · THRESHOLD')
s.line(2.6, 4.3, 19.4, 4.3, weight=3)
for x, value in ((2.6, '0.1'), (11.0, '0.5'), (19.4, '0.9')):
    s.box(x - .2, 4.1, .4, .4, fill=ORANGE if value == '0.5' else s.fg, line=False, shape=OVAL)
    s.text(x - 1, 3.2, 2, .6, value, size=28, align=CENTER)
s.card(1.11, 5.3, 9.5, 3.3, 'LOW: MORE ALARMS', 'Fewer missed cracks, more false alarms.\n**High recall.** For safety inspections and screening.', size=22)
s.card(11.4, 5.3, 9.5, 3.3, 'HIGH: FEWER ALARMS', 'Fewer false alarms, more missed cracks.\n**High precision.** For automatic counts and measurements.', size=22)
s.text(1.11, 9.3, 19.8, .6, 'Choose it on the **validation** set. Then use it **once** on the test set.', size=24)

s = d.grey('DO NOT SHRINK LARGE IMAGES', P, '''
[71:00] One warning before you try this on your own images. We resized photos of 544 pixels to 352, and that is fine. Your inspection photo or SEM image may be 4,000 pixels wide. Shrink it to 256 and a hairline crack is gone before the network sees it.

So keep the resolution. Train on random crops. For prediction, slide a window over the image, let the tiles overlap, and average where they do. On our own small photos tiles do not help: resizing scored 0.85 and tiles 0.82 on 40 test photos. So compare both on your validation set. The overlap matters because the network sees less context at the edge of a tile.

Take-home part A has this in 15 lines. The libraries MONAI and SAHI do it too.
''')
w, t = 8.6, 8.6 * RATIO * .62
h = w * RATIO
s.picture(CRACK, 1.11, 3.1, w=w, alt='Photo of cracked concrete covered by overlapping tiles')
for r, ty in enumerate((0, h - t)):
    for c, tx in enumerate((0, (w - t) / 2, w - t)):
        if (r, c) != (0, 1):
            s.box(1.11 + tx, 3.1 + ty, t, t, line=WHITE, weight=2)
s.box(1.11 + (w - t) / 2, 3.1, t, t, line=ORANGE, weight=5)
s.line(9.95, 5.0, 11.0, 5.0, arrow=True, weight=3, colour=ORANGE)
s.box(11.1, 4.2, 2.6, 1.6, 'U-NET', fill=s.fg, size=22)
s.line(13.8, 5.0, 14.85, 5.0, arrow=True, weight=3)
framed(s, mask_png, 15.0, 3.1, 5.9, 'Crack mask put together from the tiles')
s.text(11.1, 7.6, 9.8, 2.2, '**Train** on random crops.\n**Predict** tile by tile, at full resolution.\n**Average** where tiles overlap.', size=23, gap=10)
s.text(1.11, 9.5, 9.4, .6, 'Resized to 256 pixels, a hairline crack disappears.', size=20)
s.source(SOURCE)

s = d.blue('TAKE THIS HOME', 'CLOSE', '''
[73:00] To sum up. The mask moves with the image. The skips bring back the detail. Dice scores the crack, not the background. And a borrowed encoder gives you a head start: freeze it, then fine-tune it gently.

The take-home part has a test with only 32 labels, tiled prediction, choosing the threshold, an EfficientNet encoder, skin lesions, and a template for your own images.

After the break: attention and foundation models. They were pretrained on far more images, and need even fewer labels.

Any questions? [finish by minute 75]
''')
s.text(1.11, 3.0, 10.8, .5, 'TODAY YOU', size=20, bold=True)
s.text(1.11, 3.75, 10.8, 5, '- **Moved** a photo and its mask together\n- **Built** a U-Net with skip connections\n- **Scored** the overlap, with Dice and IoU\n- **Froze** a pretrained encoder, then fine-tuned it\n- **Compared** two models fairly, and looked at their errors', size=24, gap=18)
s.text(13.2, 3.0, 7.7, .5, 'IN THE TAKE-HOME PART', size=20, bold=True)
s.text(13.2, 3.75, 7.7, 5, '- Training on 32 labels\n- Tiles for large images\n- Choosing the threshold\n- An EfficientNet encoder\n- Skin lesions instead of cracks\n- A template for your own images', size=23, gap=18)
s.line(1.11, 8.8, 20.91, 8.8, weight=1)
s.text(1.11, 9.15, 19.8, .8, '**Next, session 7:** attention and foundation models. More pretraining, even fewer labels.', size=22)

d.save()
