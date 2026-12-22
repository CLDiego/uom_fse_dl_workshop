"""Session 5: CNNs for engineering images. Run this file to rebuild slides/SE05.pptx."""

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from deck import CENTER, DARK, MID, ORANGE, OVAL, WHITE, Deck  # noqa: E402

ASSETS = Path(__file__).parent / 'assets'
BAND = ASSETS / 'neu_strip_band.png'
TMP = Path(tempfile.mkdtemp())
d = Deck('SE05')

# ------------------------------------------------------------------ measured results (December 2026, CPU, 270 test images)
# First CNN, seeds 42, 1, 2: 86.7%, 87.0%, 92.2% (mean 88.6%). MobileNet: 100% with each seed.
# MobileNet with blocks of 15 neighbouring files kept together, three splits: 98.5%, 98.5%, 99.3% (mean 98.8%).
# ResNet-18, pretrained, 5 epochs: 100% with each seed, and 100% on each of the three block splits. The confusion matrix is the first CNN with seed 42.
CONFUSION = [[45, 0, 0, 0, 0, 0], [0, 35, 0, 4, 0, 6], [0, 0, 45, 0, 0, 0], [0, 0, 2, 27, 1, 15], [0, 0, 0, 0, 42, 3], [0, 4, 1, 0, 0, 40]]
NAMES = ['crazing', 'inclusion', 'patches', 'pitted', 'rolled-in', 'scratches']


def stretched(array, name):
    """Save a 2-D array as a grayscale picture, stretched to the full brightness range."""
    a = np.asarray(array, dtype=float)
    a = (a - a.min()) / (a.max() - a.min()) * 255
    path = TMP / f'{name}.png'
    Image.fromarray(a.astype(np.uint8)).save(path)
    return path


def steel(name):
    return stretched(Image.open(ASSETS / f'neu_{name}.png'), name)


def grid(s, x, y, rows, cols, cell, fills=None, line=None, weight=.75):
    for r in range(rows):
        for c in range(cols):
            s.box(x + c * cell, y + r * cell, cell, cell, fill=(fills or {}).get((r, c)), weight=weight, line=line)


def track(s, x, y, stages, heights, widths, gap, labels, hot=()):
    """Blocks through a network. The height follows the image size, the width the channels."""
    for i, (shape, h, w) in enumerate(zip(stages, heights, widths)):
        s.box(x, y - h / 2, w, h, fill=ORANGE if i in hot else (s.fg if i else None), line=False if i in hot else None)
        mid = x + w / 2
        s.text(mid - 1.5, y + max(heights) / 2 + .25, 3.0, .5, shape, size=17, align=CENTER, bold=True)
        if i < len(labels):
            s.text(mid + w / 2 + gap / 2 - 1.3, y - max(heights) / 2 - 1.0, 2.6, .8, labels[i], size=15, align=CENTER,
                   gap=0, anchor='bottom')
            s.line(x + w + .1, y, x + w + gap - .1, y, arrow=True, weight=2)
        x += w + gap


# ------------------------------------------------------------------ opening
s = d.slide('Session title', 'SESSION 05', details='FSE DL WORKSHOP      BY DR CORONA-LOPEZ',
            subtitle='CNNS FOR\nENGINEERING IMAGES',
            faculty='FACULTY OF SCIENCE AND ENGINEERING      UNIVERSITY OF MANCHESTER', notes='''
[00:00] Welcome to day two. In this session you write a network that recognises defects on steel, you make it smaller and better, and you compare it with a network that was trained on more than a million photos.

Everyone should have the SE05 notebook open in Colab, with a GPU, and the setup cells run. Run the first cell of section 1 now, because it downloads the images.
''')
for i, name in enumerate(('crazing', 'inclusion', 'patches', 'pitted', 'rolled', 'lines')):
    s.picture(steel(name), 11.9 + (i % 3) * 3.15, 3.0 + (i // 3) * 3.15, w=3.0, alt=f'Steel surface with the defect type {NAMES[i]}')

s = d.grey('SIX DEFECTS, 1,800 PICTURES', 'INTRODUCTION', '''
[00:45] This is the NEU surface-defect database: 1,800 photos of hot-rolled steel, 300 for each of six defects. We train on 1,260 images, tune on 270 and test on 270 that the network never sees. Each set has the same share of every class.

Why is this hard? Look at the pictures. Two scratches can look very different from each other, and a pitted surface can look like a rolled-in one.

The plan for the 75 minutes is at the bottom. As last week: TYPE means we write it together, RUN means predict first, then run. If you fall behind, each section has a catch-up cell.
''')
for i, name in enumerate(('crazing', 'inclusion', 'patches', 'pitted', 'rolled', 'lines')):
    x = 1.11 + i * 3.36
    s.picture(steel(name), x, 2.9, w=3.0, alt=f'Steel surface with the defect type {NAMES[i]}')
    s.text(x, 6.0, 3.0, .4, NAMES[i], size=17, align=CENTER)
s.flow(1.11, 7.2, 19.8, ['FILTERS\non a scratch', 'PIPELINE\nand augmentation', 'FIRST CNN\nlayer by layer', 'MOBILENET\nsmaller, better',
                         'RESNET-18\npretrained'], h=1.5, size=18)
s.text(1.11, 9.2, 19.8, .8, '**1,260** training images, **270** for validation, **270** for testing. Every class has the same share in each set.', size=21)
s.source('Data: NEU surface defect database, Northeastern University.')

d.question('"Which two defects will the network confuse?"', 'INTRODUCTION', '''
[02:00] Look at the six pictures in the notebook. Which two would you mix up yourself? Write your answer down, or tell your neighbour.

[give the room 30 seconds]

Do not give the answer now. We come back to it in section 5, with the confusion matrix.
''', text='Crazing, inclusion, patches, pitted surface, rolled-in scale or scratches?')

s = d.grey('1,820 TIMES FEWER WEIGHTS', 'INTRODUCTION', '''
[03:00] Why not use the network from session 2? Because it connects every pixel to every output. Our images have 128 by 128 pixels. For 16 outputs that is 262,144 weights. Flattening also throws away which pixels are neighbours.

A convolution uses small filters. Each one has nine weights and slides over the whole image. Sixteen of them need 144 weights.

Two ideas to remember. Local: each output looks at a small neighbourhood. Shared: the same nine weights are used everywhere, so a scratch is a scratch wherever it appears.
''')
small = np.asarray(Image.open(BAND).resize((8, 8)), dtype=float)
for x, head in ((1.11, 'DENSE LAYER'), (11.6, 'CONVOLUTION')):
    s.text(x, 2.85, 8, .5, head, size=20, bold=True)
    s.picture(stretched(np.kron(small, np.ones((40, 40))), 'small'), x, 3.55, w=3.84, alt='A scratch as a grid of 8 by 8 pixels')
    grid(s, x, 3.55, 8, 8, .48)
for r in range(8):
    for y in (4.2, 5.47, 6.74):
        s.line(5.0, 3.79 + r * .48, 7.35, y, weight=.75)
for y in (4.2, 5.47, 6.74):
    s.box(7.4, y - .3, .6, .6, fill=s.fg, shape=OVAL)
s.box(11.6 + 1.44, 3.55 + .96, 1.44, 1.44, line=ORANGE, weight=4)
grid(s, 17.6, 4.03, 6, 6, .48, fills={(2, 3): ORANGE})
s.line(14.48, 4.51, 19.04, 4.99, colour=ORANGE, weight=2)
s.line(14.48, 5.95, 19.04, 5.47, colour=ORANGE, weight=2)
s.text(1.11, 7.65, 9, .5, 'Every pixel has its own weight for every output.', size=20)
s.text(11.6, 7.65, 9.3, .5, 'Nine weights, used again at every position.', size=20)
s.text(1.11, 8.3, 9, 1.2, '262,144', size=60)
s.text(11.6, 8.3, 9, 1.2, '144', size=60)
s.text(1.11, 9.65, 9, .5, '128 × 128 × 16 weights', size=18)
s.text(11.6, 9.65, 9, .5, '3 × 3 × 16 weights', size=18)

# ------------------------------------------------------------------ part 1: filters
P = 'PART I'
d.divider('PART I:', 'FILTERS FIND PATTERNS', 'First we use a filter ourselves, on a real scratch. Then we prepare 1,800 images for training.', P, '''
[06:00] Part one. Go to section 2 of the notebook and run the cell that loads the scratch. It is one image with one channel, so its shape is 1, 1, 200, 200, as in session 1.
''').picture(steel('strip_band'), 15.0, 2.4, w=5.9, alt='Steel strip with a bright vertical scratch')

s = d.grey('NINE PRODUCTS, ONE SUM', P, '''
[06:30] One step of a convolution. Put the kernel on nine pixels, multiply each pair, add up. This kernel is called Sobel. It subtracts the left side from the right side, so a vertical edge gives a large number. Here 29. On a flat area it gives zero.

Exercise 1. Type with me. Step 1: three rows, and note the decimal points, because conv2d needs floats. Step 2: conv2d wants four dimensions: output channels, input channels, height, width. Step 3: slide it. Step 4: print the shapes.

[switch to the notebook, then run the check cell]
''')
s.pill('TYPE ALONG · EXERCISE 1')
patch, sobel = [[2, 2, 9], [1, 2, 9], [2, 3, 8]], [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
products = [[p * k for p, k in zip(a, b)] for a, b in zip(patch, sobel)]
for i, (head, values) in enumerate((('PIXELS', patch), ('KERNEL', sobel), ('PRODUCTS', products))):
    x = 1.11 + i * 4.2
    s.text(x, 2.8, 2.7, .4, head, size=17, bold=True, align=CENTER)
    for r in range(3):
        for c in range(3):
            s.box(x + c * .9, 3.3 + r * .9, .9, .9, str(values[r][c]), size=20, fill=s.fg if i == 1 else None, line=WHITE if i == 1 else None)
    if i:
        s.text(x - 1.5, 3.3, 1.5, 2.7, '×=' [i - 1], size=40, align=CENTER, anchor='middle')
s.line(12.4, 4.65, 14.0, 4.65, arrow=True, weight=2.5)
s.text(12.3, 4.0, 1.7, .4, 'sum', size=17, align=CENTER)
s.box(14.2, 4.05, 1.8, 1.2, '29', size=32, fill=ORANGE, line=False, colour=WHITE, bold=True)
s.text(16.6, 3.5, 4.3, 2.5, 'Dark on the left, bright on the right: **a vertical edge**.', size=21)
s.code(1, 1.11, 6.6, 13.0)
s.text(14.8, 6.9, 6.1, 3.3, '**Float values:** write 1., not 1\n**Kernel shape:** output channels, input channels, height, width', size=21, gap=16)

s = d.blue('EACH KERNEL SEES SOMETHING ELSE', P, '''
[11:30] Before you run the next cell: this scratch goes from top to bottom. Which kernel shows it best? Which one hardly responds?

[run the cell]

The vertical-edge kernel lights up the scratch. The horizontal one stays almost black. The blur removes detail, and the last one sharpens.

There is a slot for your own kernel. Try it if you are ahead.

A CNN has many of these filters, and training chooses the numbers.
''')
s.live('fig-convolution', 'DRAW AND FILTER')
s.pill('RUN · SECTION 2')
x = torch.from_numpy(np.array(Image.open(BAND))).float()[None, None] / 255
shown = {'original': x[0, 0]}
peak = F.conv2d(x, torch.tensor(sobel, dtype=torch.float32)[None, None])[0, 0].abs().max()
for name, k in (('vertical edges', sobel), ('horizontal edges', [list(c) for c in zip(*sobel)]), ('blur', [[1 / 9] * 3] * 3)):
    shown[name] = F.conv2d(x, torch.tensor(k, dtype=torch.float32)[None, None])[0, 0].abs()
for i, (name, image) in enumerate(shown.items()):
    if 'edges' in name:                                     # the two edge pictures share one brightness scale
        path = TMP / f'{i}.png'
        Image.fromarray((image / peak * 500).clamp(0, 255).numpy().astype(np.uint8)).save(path)
    else:
        path = stretched(image, name)
    s.picture(path, 1.11 + i * 5.05, 3.4, w=4.65, alt=f'The scratch: {name}')
    s.text(1.11 + i * 5.05, 2.85, 4.65, .4, name, size=18, align=CENTER)
s.text(1.11, 8.6, 19.8, 1.6, 'The scratch runs from top to bottom, so the **vertical-edge** filter shows it best.\nA CNN has many filters, and **training chooses the numbers**.', size=23, gap=12)

s = d.grey('THREE SETTINGS SET THE SIZE', P, '''
[13:00] Three settings control the output size. The orange square is the first position of the kernel, the blue one the second.

Without padding the kernel cannot reach the border, so six becomes four. With one extra pixel around the border, six stays six. With stride 2 the kernel takes bigger steps, and six becomes three. The formula covers all cases.

Exercise 2. Type with me. Two slashes divide and round down.

[switch to the notebook, then run the check cell, which compares your function with real PyTorch layers]

Pooling also halves the size. It keeps the largest value in each two-by-two window. Move on at minute 18.
''')
s.live('fig-output-size', 'CHANGE THE SETTINGS')
s.pill('TYPE ALONG · EXERCISE 2')
c = .27
for i, (head, pad, stride, out) in enumerate((('padding 0\nstride 1', 0, 1, 4), ('padding 1\nstride 1', 1, 1, 6), ('padding 1\nstride 2', 1, 2, 3))):
    y = 2.95 + i * 2.55
    s.text(1.11, y + .75, 2.2, .9, head, size=17, gap=0)
    left, top = 3.75, y + .3
    if pad:
        s.box(left - c, top - c, 8 * c, 8 * c, fill=WHITE, weight=.75)
    s.box(left, top, 6 * c, 6 * c, fill=MID, line=False)
    grid(s, left - pad * c, top - pad * c, 6 + 2 * pad, 6 + 2 * pad, c, line=WHITE if not pad else None, weight=.5)
    x0, y0 = left - pad * c, top - pad * c
    s.box(x0 + stride * c, y0 - .05, 3 * c, 3 * c + .1, weight=2.5)
    s.box(x0, y0, 3 * c, 3 * c, line=ORANGE, weight=4)
    s.line(6.1, y + 1.2, 6.8, y + 1.2, arrow=True, weight=2)
    cell = .24
    grid(s, 7.0, y + 1.2 - out * cell / 2, out, out, cell, fills={(0, 0): ORANGE, (0, 1): s.fg})
    s.text(8.6, y + .85, 1.4, .7, f'{out} × {out}', size=20, bold=True, anchor='middle')
bottom = s.code(2, 10.3, 2.95, 10.6)
s.text(10.3, bottom + .45, 10.6, 2.2, '**Padding 1** with a 3 × 3 kernel keeps the size.\n**Stride 2** halves it. So does pooling, nn.MaxPool2d(2).\n**//** divides and rounds down.', size=21, gap=12)

# ------------------------------------------------------------------ part 1, continued: the image pipeline
s = d.blue('WOULD AN EXPERT KEEP THE LABEL?', P, '''
[18:00] Section 3: the image pipeline. The network sees each training image many times. Augmentation gives it a new version every time, so it cannot memorise the picture.

But the change must respect the physics. A flipped strip of steel is still the same defect. A digit 6 turned upside down is a 9. On a tissue image, a change of colour can change the diagnosis.

The test for your own data is this question: would an expert still give the image the same label?
''')
inclusion = Image.open(ASSETS / 'neu_inclusion.png')
versions = [('original', inclusion), ('flip', inclusion.transpose(Image.FLIP_LEFT_RIGHT)),
            ('flip and rotate', inclusion.transpose(Image.FLIP_TOP_BOTTOM).rotate(12)), ('rotate', inclusion.rotate(-9))]
for i, (name, image) in enumerate(versions):
    s.picture(stretched(image, f'aug{i}'), 1.11 + i * 5.05, 3.4, w=4.65, alt=f'Steel inclusion: {name}')
    s.text(1.11 + i * 5.05, 2.85, 4.65, .4, name, size=18, align=CENTER)
s.text(1.11, 8.6, 9.5, 1.6, '**Steel strip:** flipped or slightly rotated, it is still the same defect.', size=23)
s.text(11.3, 8.6, 9.6, 1.6, '**Not always:** a rotated 6 is a 9. A colour change can turn healthy tissue into diseased tissue.', size=23)

s = d.grey('FROM FILE TO BATCH', P, '''
[19:30] Exercise 3. Type with me.

The pipeline is a list of steps, and each image passes through all of them. Steps 1 to 3 are the augmentation: two flips and a rotation. Step 4 turns the pixel values into floats between 0 and 1. The last line normalises.

Mind the commas at the end of the lines: this is a list.

Step 5: ImageFolder reads the class from the folder name. Step 6: the DataLoader shuffles and builds batches, as in session 1.

[switch to the notebook, then run the check cell and the two Run cells]

The second Run cell keeps the decoded images in memory. On my test machine one epoch of loading dropped from 1.4 to 0.5 seconds. Validation and test images get no augmentation.
''')
s.pill('TYPE ALONG · EXERCISE 3')
for i, (head, words) in enumerate((('OPEN', 'grayscale, 128 × 128'), ('AUGMENT', 'training only'), ('TO TENSOR', 'float32, 0 to 1'), ('NORMALISE', 'mean 0, std 1'),
                                   ('BATCH', '(32, 1, 128, 128)'))):
    y = 2.95 + i * 1.47
    hot = i == 1
    s.box(1.11, y, 5.6, 1.0, f'**{head}**\n{words}', size=17, fill=ORANGE if hot else None, line=False if hot else None, colour=WHITE if hot else None)
    if i:
        s.line(3.91, y - .43, 3.91, y - .05, arrow=True, weight=2)
s.code(3, 7.5, 2.85, 13.4, size=19)

# ------------------------------------------------------------------ part 2: networks
P = 'PART II'
s = d.divider('PART II:', 'WRITE YOUR OWN CNN', 'Find patterns, shrink the image, repeat. Then turn what is left into six scores.', P, '''
[27:00] Part two: section 4 of the notebook. Now you write a complete CNN, and then a smaller and better one.
''')
for i, (h, w) in enumerate(((5.6, .5), (3.6, .9), (2.2, 1.3))):
    s.box(14.8 + (0, 1.6, 3.6)[i], 5.6 - h / 2, w, h, fill=ORANGE if i == 2 else s.fg, line=False)

s = d.grey('THE IMAGE SHRINKS, THE MEANING GROWS', P, '''
[27:30] This is the network. Convolution, ReLU, pooling: the image halves from 128 to 64, and we have 16 feature maps instead of one image. The same again: 32 by 32. Then flatten, two linear layers, and six numbers come out. One score per defect.

These scores are called logits. There is no softmax at the end, because the loss function contains it.

A question for you: which layer has the most weights? The convolutions or the linear layers?

[let people answer, do not confirm: the notebook prints the numbers]
''')
s.picture(steel('strip_band'), 1.11, 4.3, w=3.4, alt='Steel strip with a vertical scratch')
track(s, 1.11, 6.0, ['1 × 128 × 128', '16 × 64 × 64', '16 × 32 × 32', '16,384', '32', '6'], [3.4, 2.4, 1.5, 3.4, 1.5, .8],
      [3.4, .9, .9, .3, .3, .3], 2.7, ['conv, ReLU,\npool', 'conv, ReLU,\npool', 'flatten', 'linear,\nReLU', 'linear'])
s.text(1.11, 9.2, 19.8, .8, 'Which layer has the **most weights**?', size=28)

s = d.blue('FOLLOW THE SHAPE, LAYER BY LAYER', P, '''
[29:00] Exercise 4. Type with me. This is the longest one, so take your time.

Steps 1 and 2: one line per stage. Kernel 3 with padding 1 keeps the size, and the pooling halves it. Step 3: flatten. Step 4: the input size is 16 maps of 32 by 32. Step 5: six scores.

Step 6, in the loop: pass the batch through one layer at a time. The line below prints the shape and the number of parameters.

[switch to the notebook, then run the check cell]

[35:30] Look at the parameter column. The two convolutions need fewer than 2,500 parameters together. The first linear layer needs more than half a million.

Now run the training cell: ten epochs. Ask for a prediction first: guessing gives 17 per cent. When it is done, expect a test accuracy of roughly 87 to 92 per cent. That was the range over three seeds.
''')
s.live('fig-shape-walk', 'WALK THROUGH THE LAYERS')
s.pill('TYPE ALONG · EXERCISE 4')
bottom = s.code(4, 1.11, 2.85, 14.0, skip=('print(',))
s.text(15.7, 3.0, 5.2, .5, 'PARAMETERS', size=18, bold=True)
s.text(15.7, 3.6, 5.2, .5, 'both convolutions', size=18)
s.text(15.7, 4.0, 5.2, 1.0, '2,480', size=40)
s.text(15.7, 5.4, 5.2, .5, 'the first linear layer', size=18)
s.text(15.7, 5.8, 5.2, 1.0, '524,320', size=40, colour=ORANGE)
s.text(15.7, 7.3, 5.2, 2, 'Wrong size at step 4? **Print the shape** before the flatten.', size=20)
s.text(1.11, bottom + .4, 14.0, .6, 'No softmax at the end: **nn.CrossEntropyLoss** contains it.', size=21)

s = d.grey('TWO SMALL STEPS REPLACE A BIG ONE', P, '''
[39:00] Section 5. Our first network is large and not very accurate. MobileNet fixes both.

A standard convolution does two jobs at once. It looks for patterns in space, and it mixes the channels. From 128 to 256 channels that costs almost 295,000 weights.

MobileNet does one job after the other. Depthwise: one small filter per channel, which only looks in space. Pointwise: a one-by-one convolution, which only mixes channels. Together 34,000 weights: 8.7 times fewer, for the same shape at the output.

On a camera above a conveyor belt there is no big GPU, so this matters.
''')
s.live('fig-parameters', 'COUNT THE WEIGHTS')


def stack(x, y, n, colour, w=1.0, h=1.5):
    for k in reversed(range(n)):
        s.box(x + k * .2, y - k * .2, w, h, fill=colour, line=WHITE)


s.text(1.11, 2.75, 12, .5, 'STANDARD: BOTH JOBS AT ONCE', size=18, bold=True)
stack(1.2, 4.2, 4, s.fg)
s.line(3.3, 4.8, 13.2, 4.8, arrow=True, weight=2.5)
s.text(3.3, 4.0, 9.9, .5, '256 filters of 3 × 3 × 128', size=18, align=CENTER)
stack(13.5, 4.2, 6, s.fg)
s.text(16.6, 3.8, 4.3, 1.1, '294,912', size=42)
s.text(16.6, 4.95, 4.3, .5, 'weights', size=18)
s.line(1.11, 6.2, 20.91, 6.2, weight=1)
s.text(1.11, 6.5, 12, .5, 'DEPTHWISE, THEN POINTWISE', size=18, bold=True)
stack(1.2, 8.0, 4, s.fg)
s.line(3.3, 8.6, 6.8, 8.6, arrow=True, weight=2.5, colour=ORANGE)
s.text(3.1, 7.6, 3.9, .8, 'one 3 × 3\nper channel', size=17, align=CENTER, gap=0)
s.text(3.3, 8.8, 3.5, .5, '1,152', size=18, align=CENTER)
stack(7.1, 8.0, 4, MID)
s.line(9.2, 8.6, 13.2, 8.6, arrow=True, weight=2.5, colour=ORANGE)
s.text(9.2, 7.6, 4.0, .8, '1 × 1, mixes\nchannels', size=17, align=CENTER, gap=0)
s.text(9.2, 8.8, 4.0, .5, '32,768', size=18, align=CENTER)
stack(13.5, 8.0, 6, s.fg)
s.text(16.6, 7.6, 4.3, 1.1, '33,920', size=42, colour=ORANGE)
s.text(16.6, 8.75, 4.3, .9, 'weights, 8.7 times fewer', size=18)
s.text(1.0, 9.75, 3, .5, '128 channels', size=16)
s.text(13.3, 9.75, 3, .5, '256 channels', size=16)

s = d.blue('THE BLOCK THAT MAKES IT SMALL', P, '''
[40:30] Exercise 5. Type with me. c_in and c_out are the numbers of channels.

Step 1: depthwise. groups=c_in is the trick: each filter sees one channel only. Step 2: pointwise, kernel 1. bias=False, because the batch norm after it has its own shift. Steps 3 and 4: convolution, batch norm, ReLU, twice.

[switch to the notebook, then run the check cell]

[46:00] Run the cell that assembles the MobileNet. Then run the training cell and leave it running. We look inside while it trains.
''')
s.pill('TYPE ALONG · EXERCISE 5')
bottom = s.code(5, 1.11, 2.85, 19.8, size=20)
s.text(1.11, bottom + .35, 9.6, .6, '**groups=c_in:** each filter sees one channel.', size=21)
s.text(11.3, bottom + .35, 9.6, .6, '**bias=False:** the batch norm has its own shift.', size=21)

s = d.grey('WHILE IT TRAINS: LOOK INSIDE', P, '''
[47:00] Is everyone's training cell running? Good. Here is what is being trained.

One normal convolution, then five of your blocks. When the image gets smaller, the number of channels goes up. In the first network, half a million weights sat between the feature maps and the output. Here, average pooling turns each of the 256 maps into one number, its mean. The last layer needs 256 times 6 weights.

The whole network has 135,000 parameters, a quarter of the first one.
''')
s.pill('KEEP THE TRAINING CELL RUNNING')
track(s, 1.5, 5.5, ['1 × 128²', '32 × 64²', '64 × 64²', '128 × 32²', '128 × 32²', '256 × 16²', '256 × 16²', '256', '6'],
      [2.6, 1.9, 1.9, 1.35, 1.35, .95, .95, 1.6, .7], [.3, .5, .65, .9, .9, 1.3, 1.3, .25, .25], 1.6,
      ['conv,\nstride 2', 'block', 'block,\nstride 2', 'block', 'block,\nstride 2', 'block', 'average\npool', 'linear'], hot=(7,))
s.text(1.11, 8.2, 6, 1.2, '135,174', size=50)
s.text(1.11, 9.5, 6, .5, 'parameters, a quarter of the first CNN', size=18)
s.text(9.2, 8.3, 11.7, 1.8, '**Average pooling** turns each of the 256 maps into one number.\nIt replaces the linear layer with 524,320 parameters.', size=22, gap=12)

s = d.blue('UP FIRST, THEN DOWN', P, '''
[49:30] The learning rate during this training. OneCycle starts small, rises for the first 30 per cent, and then falls to almost zero. Large steps in the middle explore, small steps at the end settle.

It changes after every batch, not after every epoch. train_model does that for you.

In session 3 you used early stopping. Here we switch it off. The validation loss jumps around while the rate is high, and early stopping could end the run before the best part. We finish the cycle and keep the best epoch.

[check the room: has the training finished? If not, use the catch-up cell. Then run the comparison plot]
''')
optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=3e-3)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, epochs=25, steps_per_epoch=40)
rate = []
for step in range(1000):
    if step % 10 == 0:
        rate.append((step / 40, scheduler.get_last_lr()[0] * 1000))
    optimizer.step()
    scheduler.step()
s.line_chart(1.11, 2.8, 12.4, 7.3, {'learning rate': rate}, 'epoch', 'learning rate × 1000', y_range=(0, 3.5, 1), x_range=(0, 25, 5),
             colours=[ORANGE], alt='The learning rate rises to its maximum at epoch 7.5 and falls to almost zero at epoch 25')
s.text(14.3, 3.2, 6.6, 6, '**Up:** the first 30%. Large steps explore.\n**Down:** the other 70%. Small steps settle.\n**No early stopping here.** It could end the run while the rate is still high.\nWe finish the cycle and **keep the best epoch**.', size=23, gap=20)

s = d.grey('ACCURACY HIDES WHICH DEFECTS FAIL', P, '''
[52:00] Back to the question from the start: which two defects get confused? Look at your answer. Now run the evaluation cells.

This is the first CNN. In this run it mixed up pitted surfaces with scratches most often: 15 of the 45 pitted images were called scratches. In other runs it was scratches and inclusions. So scratches are the class to watch.

Read it row by row: each row is the true class. The diagonal is correct.

Then look at the per-class F1 score, and at the images the network is least sure about. Would you have labelled them correctly?

Your numbers will differ a little. Then look at the MobileNet: its score is the subject of the next slide.
''')
s.pill('RUN · SECTION 5')
cell = 1.03
s.text(3.5, 2.7, 6 * cell, .4, 'PREDICTED', size=15, bold=True, align=CENTER)
for r in range(6):
    s.text(1.11, 3.55 + r * cell, 2.2, cell, NAMES[r], size=15, anchor='middle')
    s.text(3.5 + r * cell - .2, 3.15, cell + .4, .35, NAMES[r], size=12, align=CENTER)
    for c in range(6):
        n = CONFUSION[r][c]
        wrong = r != c and n
        s.box(3.5 + c * cell, 3.55 + r * cell, cell, cell, str(n), size=19, fill=ORANGE if wrong else (s.fg if r == c else None),
              colour=WHITE if wrong else None, weight=.75)
s.text(3.5, 9.85, 9, .4, 'First CNN, one run, 270 test images', size=17)
s.text(11.0, 3.3, 9.9, 6, '**Pitted surface and scratches** got mixed up most in this run. In other runs: scratches and inclusions.\n**F1 score:** are the predicted scratches real, and were the real scratches found?\n**Look at the mistakes.** They show wrong labels, two defects in one image, or a class that needs more data.', size=23, gap=20)

s = d.blue('100%? LOOK FOR NEAR-COPIES', P, '''
[56:00] The MobileNet gets every test image right. In our tests that happened three times out of three. Are we done?

[let people answer]

A perfect score should make you suspicious. We split the images at random, so look at these pairs. On the left a test image, on the right a training image. It is the same piece of steel, shifted a little. Many images in this database are overlapping crops of one strip.

We compared all test images with all training images. Leaving out scratches, 51 of 225 test images overlap a training image. That is more than one in five. We left out scratches because the method also matches two unrelated straight lines.

This is data leakage. No error message tells you about it.
''')
s.pill('RUN · SECTION 5')
for i, words in enumerate(('patches', 'scratches', 'inclusion')):
    x = 1.11 + i * 6.8
    for k, side in enumerate(('test', 'train')):
        s.text(x + k * 3.05, 2.8, 2.95, .4, side, size=17, bold=True, align=CENTER)
        s.picture(steel(f'pair{i + 1}_{side}'), x + k * 3.05, 3.3, w=2.95, alt=f'A {side} image with {words}')
        s.box(x + k * 3.05, 3.3, 2.95, 2.95, line=ORANGE if side == 'test' else None, weight=3)
    s.text(x, 6.4, 6.0, .4, words, size=17, align=CENTER)
s.text(1.11, 7.5, 9.3, 2.5, '**The same piece of steel** is in training and in test. The network can recognise the strip instead of the defect.', size=23)
s.text(11.3, 7.5, 9.6, 2.5, '**More than one in five** test images overlaps a training image (scratches not counted).', size=23)

s = d.grey('SPLIT BY SPECIMEN, NOT BY IMAGE', P, '''
[58:00] The cure is simple. Keep all images of one specimen together.

On the left, tiles are split at random and every strip is in both sets. On the right, the test strip is completely new, as it will be in the factory.

The same holds for patients, for samples, and for frames of one video. In scikit-learn, StratifiedGroupKFold does it: you pass the specimen of each image as groups.

How much did it matter here? We trained the MobileNet again and kept neighbouring images together, with three different splits. It reached 98.5, 98.5 and 99.3 per cent instead of 100. The pretrained ResNet-18, which we meet later, stayed at 100 per cent on the same three splits. So the leak changed little this time, because these defects are easy. On harder data the gap can be large. You only know after you check. The take-home part repeats the experiment.

When you collect data, write down which specimen each image comes from. You cannot reconstruct it later.
''')
s.live('fig-split', 'COMPARE THE TWO SPLITS')
for x, head, split, verdict in ((1.11, 'RANDOM TILES', [(0, 0, 1, 0), (0, 1, 0, 0), (0, 0, 0, 1), (1, 0, 0, 0)], 'The network can pass the test by **recognising the strip**.'),
                                (11.6, 'BY SPECIMEN', [(0,) * 4, (0,) * 4, (0,) * 4, (1,) * 4], 'The test strip is **new**. The accuracy is honest.')):
    s.text(x, 2.85, 8, .5, head, size=20, bold=True)
    for r in range(4):
        s.text(x, 3.6 + r * 1.1, 1.9, .9, f'strip {"ABCD"[r]}', size=18, anchor='middle')
        for k in range(4):
            hot = split[r][k]
            s.box(x + 2.0 + k * 1.75, 3.6 + r * 1.1, 1.6, .9, 'test' if hot else 'train', size=16,
                  fill=ORANGE if hot else None, line=False if hot else None, colour=WHITE if hot else None)
    s.text(x, 8.25, 9.1, 1, verdict, size=22)
s.text(1.11, 9.35, 19.8, 1.0, 'The same rule holds for **patients**, **samples** and **video frames**. In scikit-learn: StratifiedGroupKFold.\nMobileNet on our steel images: **100%** with a random split, **98.8%** with neighbouring images kept together (mean of three runs).', size=20, gap=6)

# ------------------------------------------------------------------ part 3: pretrained
P = 'PART III'
s = d.divider('PART III:', 'START FROM A TRAINED NETWORK', 'Someone else has already trained on 1.2 million photos. We borrow what their network learned.', P, '''
[60:30] Part three: section 6 of the notebook. So far, both networks started from random weights. Can we do better with a network that has already seen a million photos?
''')
for i, name in enumerate(('edges', 'textures', 'parts', 'objects')):
    s.box(15.6, 7.6 - i * 1.55, 5.0, 1.15, name, size=20, fill=ORANGE if i == 3 else s.fg, line=False, colour=WHITE if i == 3 else None)
    if i:
        s.line(18.1, 7.55 - (i - 1) * 1.55, 18.1, 7.6 - i * 1.55 + 1.2, arrow=True, weight=2)

s = d.blue('KEEP THE BODY, SWAP THE HEAD', P, '''
[61:00] This is a ResNet-18 trained on 1.2 million everyday photos. Its first layers respond to edges and textures, and steel has those too.

Its last layer has 1,000 outputs for 1,000 photo classes. We replace it with a layer for our six defects.

Exercise 6. Type with me. Step 1 downloads the weights. Step 2: 512 features go into the old head. Step 3: the new head. Step 4: a small learning rate, a tenth of what the MobileNet used, so the pretrained weights change only a little.

[switch to the notebook, run the check cell, then the two Run cells. Five epochs]
''')
s.pill('TYPE ALONG · EXERCISE 6')
for i, words in enumerate(('edges', 'textures', 'parts', 'objects')):
    s.box(1.11 + i * 2.9, 3.4, 2.3, 1.7, words, size=18, fill=s.fg)
    s.line(1.11 + i * 2.9 + 2.35, 4.25, 1.11 + i * 2.9 + 2.85, 4.25, arrow=True, weight=2)
s.text(1.11, 2.8, 11, .4, 'KEEP: 11.2 MILLION PRETRAINED WEIGHTS', size=16, bold=True)
s.box(12.75, 3.4, .6, 1.7, fill=MID, line=False)
s.text(12.0, 5.25, 2.1, .8, '512\nfeatures', size=15, align=CENTER, gap=0)
s.line(13.5, 4.0, 15.6, 3.5, arrow=True, dash=True)
s.line(13.5, 4.5, 15.6, 5.05, arrow=True, weight=3, colour=ORANGE)
s.box(15.8, 2.85, 5.1, 1.2, '1,000 photo classes', size=17)
s.box(15.8, 4.5, 5.1, 1.2, '6 steel defects', size=19, fill=ORANGE, line=False, colour=WHITE, bold=True)
s.code(6, 1.11, 6.5, 12.2)
s.text(14.1, 6.8, 6.8, 3.2, '**Input:** 3 channels, normalised like ImageNet\n**Learning rate:** 10 times smaller than for the MobileNet\n**Session 6** goes further with this idea', size=21, gap=16)

s = d.grey('80 TIMES SMALLER, AND IT KEEPS UP', P, '''
[67:00] Before you run the table: rank the three networks by accuracy, then by size.

[run the cell]

The first CNN is in the middle for size and last for accuracy. Your MobileNet has a quarter of its parameters and is far better. The pretrained ResNet-18 also gets everything right, after only five epochs, but it is more than 80 times larger. On this test set there is no accuracy left to gain from the larger network.

Which one would you put into a camera above the production line?

The numbers are averages over three seeds. Yours will differ a little. And remember the near-copies: on a new strip, expect less.
''')
s.pill('RUN · SECTION 6')
X0, X1, Y0, Y1 = 2.6, 13.4, 9.2, 3.0                       # the chart area
lo, hi, a0, a1 = 4.7, 7.5, 80, 102


def point(params, acc):
    return X0 + (math.log10(params) - lo) / (hi - lo) * (X1 - X0), Y0 - (acc - a0) / (a1 - a0) * (Y0 - Y1)


s.line(X0, Y0, X1, Y0)
s.line(X0, Y0, X0, Y1)
for value, words in ((1e5, '100 thousand'), (1e6, '1 million'), (1e7, '10 million')):
    px, _ = point(value, 80)
    s.line(px, Y0, px, Y0 + .12)
    s.text(px - 1.4, Y0 + .2, 2.8, .4, words, size=15, align=CENTER)
for value in (80, 85, 90, 95, 100):
    _, py = point(1e5, value)
    s.line(X0 - .12, py, X0, py)
    s.text(X0 - 1.5, py - .2, 1.25, .4, f'{value}%', size=15, anchor='middle')
s.text(X0, Y0 + .65, X1 - X0, .4, 'parameters (log scale)', size=16, align=CENTER)
for name, params, acc, hot in (('first CNN', 526_998, 88.6, False), ('MobileNet', 135_174, 100, True), ('ResNet-18, pretrained', 11_179_590, 100, False)):
    px, py = point(params, acc)
    s.box(px - .2, py - .2, .4, .4, fill=ORANGE if hot else s.fg, line=False, shape=OVAL)
    s.text(px - 2.2, py + .3, 4.4, .9, f'**{name}**\n{acc:g}%', size=17, align=CENTER, gap=0)
s.text(14.6, 3.1, 6.3, 6, '**MobileNet:** 135 thousand parameters. It fits in a small camera.\n**ResNet-18:** 11.2 million parameters, but only five epochs of training.\nAccuracy is **not the only requirement**.', size=23, gap=22)
s.source('Test accuracy on 270 images. Mean of three runs for each network. Random split.')

s = d.blue('IS IT LOOKING AT THE DEFECT?', P, '''
[70:00] A reviewer will ask: did your network find the defect, or did it learn the lighting?

Grad-CAM answers with a picture. It marks the regions that raised the score of the predicted class. These examples are from the MobileNet. The notebook shows the ResNet-18 as well, with a much coarser map.

[run the Grad-CAM cell]

If the bright region is on the background or on a scale bar, the network may be right for the wrong reason. The map is coarse, so read it as a region, not as an outline. The code is in the take-home part.
''')
s.pill('RUN · SECTION 6')
for i, (name, words) in enumerate((('inclusion', 'inclusion'), ('patches', 'patches'), ('lines', 'scratches'))):
    s.picture(ASSETS / f'neu_cam_{name}.png', 1.11 + i * 4.75, 3.25, w=3.5, alt=f'A test image with {words} above its Grad-CAM heatmap')
    s.text(1.11 + i * 4.75, 2.8, 3.5, .4, words, size=16, align=CENTER)
s.text(15.2, 3.25, 5.7, 6.5, '**Grad-CAM** marks the regions that raised the score of the class.\n**Bright on the defect:** good.\n**Bright on the background** or a scale bar: right for the wrong reason.\nCheck it before you publish.', size=21, gap=18)

s = d.grey('TAKE THIS HOME', 'CLOSE', '''
[72:30] You have written two networks from scratch and adapted a third. For your own images, remember the three rules on this slide.

The take-home part has a template for your own images, Grad-CAM from scratch, a speed test for the GPU, and a satellite-image challenge.

After the break: session 6. From what is in the image to where it is. We find cracks, pixel by pixel.

Any questions? [finish by minute 75]
''')
s.text(1.11, 2.9, 10.8, .5, 'TODAY YOU', size=20, bold=True)
s.text(1.11, 3.55, 10.8, 5, '- **Found** a scratch with nine numbers\n- **Wrote** a CNN and followed its shapes\n- **Built** a MobileNet with 135,174 parameters\n- **Gave** a pretrained network a new head', size=24, gap=18)
s.text(13.2, 2.9, 7.7, .5, 'IN THE TAKE-HOME PART', size=20, bold=True)
s.text(13.2, 3.55, 7.7, 5, '- Template for your own images\n- Grad-CAM from scratch\n- Mixed precision and torch.compile\n- Satellite images: EuroSAT', size=22, gap=16)
s.text(1.11, 6.6, 19, .5, 'WITH YOUR OWN IMAGES', size=20, bold=True)
for i, words in enumerate(('Split by **specimen**', 'Report scores **per class**', 'Look at the **mistakes**')):
    s.box(1.11 + i * 6.75, 7.2, 6.3, 1.1, words, size=20, fill=s.fg)
s.line(1.11, 8.9, 20.91, 8.9, weight=1)
s.text(1.11, 9.25, 19.8, .8, '**Next, session 6:** from what is in an image to where it is. We find cracks, pixel by pixel.', size=22)

d.save()
