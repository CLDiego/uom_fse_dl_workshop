"""Session 7: attention, Vision Transformers and foundation models. Run this file to rebuild slides/SE07.pptx."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import torch  # noqa: E402

from deck import BLUE, CENTER, GREY, MID, ORANGE, OVAL, WHITE, Deck  # noqa: E402

ASSETS = Path(__file__).parent / 'assets'
STEEL = ASSETS / 'se07_patches.png'
NUT, NUTS = ASSETS / 'se07_nut_good.png', ASSETS / 'se07_nuts.png'
d = Deck('SE07')

WORDS = ['rust', 'corrosion', 'crack', 'fracture', 'cloud', 'sky']
EMB = torch.tensor([[2.0, .2, 0, .1], [1.8, .4, 0, 0], [.3, 2.0, 0, .1], [.2, 1.7, .1, 0], [0, 0, 2.0, .5], [.1, 0, 1.8, .8]])
WEIGHTS = (EMB @ EMB.T / 2).softmax(dim=-1)


def grid(s, x, y, rows, cols, cell, fill=lambda r, c: None):
    for r in range(rows):
        for c in range(cols):
            s.box(x + c * cell, y + r * cell, cell, cell, fill=fill(r, c), weight=.75)


def padlock(s, x, y, w, colour):
    """A padlock, ``w`` inches wide."""
    arc = [math.pi + math.pi * i / 24 for i in range(25)]
    s.curve([(x + .2 * w, y + .75 * w)] + [(x + w / 2 + .3 * w * math.cos(a), y + .4 * w + .33 * w * math.sin(a)) for a in arc]
            + [(x + .8 * w, y + .75 * w)], colour=colour, weight=6)
    s.box(x, y + .65 * w, w, .75 * w, fill=colour, line=False)


# ------------------------------------------------------------------ opening
s = d.slide('Session title', 'SESSION 07', details='FSE DL WORKSHOP      BY DR CORONA-LOPEZ',
            subtitle='ATTENTION AND\nFOUNDATION MODELS',
            faculty='FACULTY OF SCIENCE AND ENGINEERING      UNIVERSITY OF MANCHESTER', notes='''
[00:00] Welcome to the last taught session: attention, Vision Transformers and foundation models. These are the ideas behind today's AI systems.

By the end you will have classified steel defects from ten labelled images per class, and found defects in machine parts without training anything.

Everyone: open the SE07 notebook and run the two setup cells now. They start the downloads for the second half in the background.
''')
s.picture(ASSETS / 'se07_title.png', 11.9, 3.9, w=9.6, alt='Patches of an image linked to each other by curved lines')

s = d.grey('WRITE ATTENTION, THEN USE A GIANT', 'INTRODUCTION', '''
[01:00] The plan has two halves. First we write the mechanism ourselves: attention, and how an image becomes a sequence. Then we stop training. We take a model that somebody else trained on 142 million images and use it on two problems you may have: very few labels, and no labelled defects at all.

Same three modes as before. TYPE: we write it together. RUN: predict, then run. TAKE-HOME: for later.

If you fell behind today, do not worry: this session does not need your results from sessions 5 and 6.
''')
s.flow(1.11, 3.2, 19.8, ['ATTENTION\nfrom scratch', 'IMAGE\nas a sequence', 'FEW LABELS\n10 per class', 'NO LABELS\nonly normal parts', 'YOUR DATA\nwhich method?'], h=1.7, size=20, active=(2, 3))
for i, (head, body) in enumerate([
        ('TYPE', 'Six exercises. Numbered steps in the notebook, then a check cell.'),
        ('RUN', 'Ready-made code. Predict the output, run the cell, compare.'),
        ('TAKE-HOME', 'Fine-tuning a Vision Transformer, attention maps, Segment Anything.')]):
    s.card(1.11 + i * 6.75, 5.6, 6.3, 3.7, head, body, size=21)
s.text(1.11, 9.75, 19.8, .6, '**Now:** run the two setup cells. They start the downloads for parts III and IV.', size=21)

s = d.blue('A CONVOLUTION ONLY SEES ITS NEIGHBOURS', 'INTRODUCTION', '''
[02:30] Recall the convolution from session 5. A small window slides over the image, with the same weights everywhere. To connect two distant corners, you need many layers.

Attention is different. Every patch can look at every other patch, from the first layer on. And how much it looks is not a fixed weight: it is computed from the data.

The price: fewer built-in assumptions, so it needs more data, or pretraining. And every patch with every patch means the cost grows with the square of the number of patches.
''')
for x, head, body in ((1.11, 'CONVOLUTION', 'Sees its **neighbours**.\nThe weights are the **same everywhere**.\nLinks distant parts only after many layers.'),
                      (11.4, 'ATTENTION', 'Sees **every patch**.\nThe weights **depend on the data**.\nNeeds more data, or pretraining.')):
    s.text(x, 2.95, 8, .5, head, size=20, bold=True)
    far = x > 5
    grid(s, x, 3.7, 7, 7, .68, lambda r, c: ORANGE if (r, c) == (3, 3) else GREY if far or (abs(r - 3) < 2 and abs(c - 3) < 2) else None)
    s.text(x + 5.15, 3.9, 4.3, 4.6, body, size=21, gap=16)
    if far:
        cx, cy = x + 3.5 * .68, 3.7 + 3.5 * .68
        for r in range(7):
            for c in range(7):
                if r in (0, 6) or c in (0, 6):
                    dx, dy = (c - 3) * .68, (r - 3) * .68
                    s.line(cx + .25 * dx, cy + .25 * dy, cx + dx, cy + dy, colour=BLUE, weight=1.25)
s.text(1.11, 9.1, 19.8, .6, '**Orange:** the output we compute.   **Grey:** what it can look at.', size=21)

# ------------------------------------------------------------------ part 1: attention
P = 'PART I'
s = d.divider('PART I:', 'ATTENTION FROM SCRATCH', 'One formula, four lines of code. It runs inside every large language model.', P, '''
[04:30] Part one: we write attention. Go to section 1 of the notebook. No download is needed for this part.
''')
nodes = [(17.7 + 2.6 * math.cos(2 * math.pi * k / 7), 5.6 + 2.6 * math.sin(2 * math.pi * k / 7)) for k in range(7)]
for i, a in enumerate(nodes):
    for b in nodes[i + 1:]:
        s.line(*a, *b, weight=1.25)
for k, (x, y) in enumerate(nodes):
    s.box(x - .36, y - .36, .72, .72, fill=ORANGE if k == 5 else GREY, line=False, shape=OVAL)

s = d.grey('A QUERY ASKS, KEYS ANSWER', P, '''
[05:00] Three words to learn: query, key, value. Think of a search. The query is what I am looking for. The key is what each item says it contains. The value is what I take home if I pick it.

Here the token is the word crack. Its query is compared with the key of every word. A good match gets a large weight: the thick lines. The weights add up to one.

The output is the average of all the values, with these weights. So the new vector for crack is mostly crack and fracture, with a little of everything else. The token now knows its context.
''')
for x, head in ((1.11, 'QUERY'), (8.2, 'KEYS'), (12.3, 'WEIGHTS'), (17.0, 'OUTPUT')):
    s.text(x, 2.85, 4.5, .5, head, size=20, bold=True)
for i, word in enumerate(WORDS):
    y, w = 3.6 + i * .97, WEIGHTS[2, i].item()
    s.line(4.75, 6.4, 8.1, y + .36, colour=ORANGE, weight=1 + 26 * w)
    s.box(8.2, y, 3.4, .72, word, size=19)
    s.box(12.3, y + .1, 5.0 * w, .52, fill=s.fg, line=False)
    s.text(12.5 + 5.0 * w, y, 1.4, .72, f'{w:.2f}', size=18, anchor='middle')
s.box(1.11, 5.75, 3.6, 1.3, 'crack', size=26, fill=ORANGE, line=False, colour=WHITE, bold=True)
s.text(1.11, 7.3, 4.6, 1, 'What am I looking for?', size=18)
s.line(15.6, 6.4, 16.8, 6.4, arrow=True, weight=2.5)
s.box(17.0, 5.6, 3.9, 1.6, 'mostly crack\nand fracture', size=20, fill=s.fg)
s.text(1.11, 9.65, 19.8, .6, 'The output is the average of the **values** of all words, with these weights. The weights sum to 1.', size=21)

s = d.blue('ATTENTION IS FOUR LINES', P, '''
[07:00] Exercise 1. Type with me.

Step 1: d is the length of each vector. Step 2: the matrix product compares every query with every key at once, which is the whole table of scores. We swap the last two dimensions of K so the shapes fit, and divide by the square root of d so that the scores do not grow with the vector length. Step 3: softmax over the last dimension. Every row sums to one. Step 4: weights times values. Step 5: call it.

Before you run it: seven tokens. What is the shape of the weights? [wait] Seven by seven: every token with every token.

[switch to the notebook, then run the check cell. It compares your function with PyTorch's own]
''')
s.pill('TYPE ALONG · EXERCISE 1')
bottom = s.code(1, 1.11, 2.9, 11.6, skip=('Q, K, V = torch', 'print('))
for i, (n, head, body) in enumerate([('2', 'COMPARE', 'every query with every key'), ('3', 'SOFTMAX', 'each row becomes weights that sum to 1'),
                                     ('4', 'AVERAGE', 'the values, with these weights')]):
    y = 3.0 + i * 1.75
    s.text(13.5, y - .15, 1.2, 1.2, n, size=50, colour=ORANGE)
    s.text(14.9, y, 6, .5, head, size=21, bold=True)
    s.text(14.9, y + .55, 6, 1, body, size=20)
s.text(1.11, bottom + .55, 11.6, .5, 'THE FORMULA', size=17, bold=True)
formula = s.text(1.11, bottom + 1.0, 19.8, .9, 'softmax( Q K**T** / √d ) V', size=36)
exponent = formula.text_frame.paragraphs[0].runs[1].font                # K to the power T, as a real superscript
exponent.bold = False
exponent._element.set('baseline', '30000')

d.question('"Six words: rust, corrosion, crack, fracture, cloud, sky. Which word will cloud attend to most, apart from itself?"', P, '''
[14:00] Each word is described by four hand-made numbers: how much it is about corrosion, cracks, the sky, and weather.

This time queries, keys and values are the same table. That is self-attention: the words look at each other.

[let people answer: most will say sky. Then run the cell]
''')

s = d.grey('RELATED WORDS FIND EACH OTHER', P, '''
[15:30] Read one row at a time. Rust attends to rust and corrosion. Crack to crack and fracture. Cloud to sky. Every row sums to one.

I wrote these embeddings by hand. In a real Transformer, queries, keys and values are learned projections of the tokens. The network discovers which relationships matter for the task.

Same mechanism, any kind of token: words, patches of an image, time steps of a sensor, atoms in a molecule.

[move on at minute 20]
''')
s.live('fig-attention', 'EXPLORE THE WEIGHTS')
s.pill('RUN · SECTION 1')
gx, gy, cw, ch = 4.0, 3.55, 1.45, 1.0
for i in range(6):
    s.text(1.11, gy + i * ch, 2.7, ch, WORDS[i], size=18, anchor='middle')
    s.text(gx + i * cw, 3.0, cw, .45, WORDS[i], size=13, align=CENTER)
    for j in range(6):
        w = WEIGHTS[i, j].item()
        s.box(gx + j * cw, gy + i * ch, cw, ch, f'{w:.2f}', size=17, weight=.75,
              fill=s.fg if w > .25 else None, bold=w > .25)
s.text(gx, gy + 6 * ch + .15, 8.7, .4, 'key: the word that is looked at', size=15, align=CENTER)
s.text(13.7, 3.5, 7.2, 5.5, '**One row, one query.** Every row sums to 1.\n**Rust** finds corrosion, **crack** finds fracture, **cloud** finds sky.\nHere the numbers are made by hand. In a Transformer, training finds them.\nA token can be a **word**, an image **patch** or a **time step**.', size=23, gap=20)

# ------------------------------------------------------------------ part 2: images
P = 'PART II'
s = d.divider('PART II:', 'AN IMAGE IS A SEQUENCE', 'Cut it into patches, and attention works on images too.', P, '''
[20:00] Part two. Attention needs a sequence of tokens, and an image is a grid of pixels. What should a token be?

One token per pixel? A 224 by 224 image has 50,000 pixels, so the attention table would have 2.5 billion entries. Too many. So we use patches.
''')
tile = 5.6 / 6
for r in range(6):
    for c in range(6):
        pic = s.picture(STEEL, 15.0 + c * tile * 1.04, 2.5 + r * tile * 1.04, w=tile, alt='Patch of a steel image')
        pic.crop_left, pic.crop_right, pic.crop_top, pic.crop_bottom = c / 6, 1 - (c + 1) / 6, r / 6, 1 - (r + 1) / 6
        pic.width = pic.height = int(tile * 914400)

s = d.grey('UNFOLD CUTS THE PATCHES', P, '''
[21:00] Exercise 2. You know unfold from session 1: it cut the heart sound into frames. Here we use it twice.

Step 1: cut along the height, dimension 1. Size and step are both 16, so the pieces do not overlap. Step 2: cut along the width, dimension 2. Step 3: flatten every patch into one row. Step 4: print the shapes.

224 divided by 16 is 14. So we get 14 times 14, 196 patches, and each is a row of 256 numbers.

[switch to the notebook, run the check cell, then the cell after it]

That cell puts the patches through your own attention function. The table of weights is 196 by 196: every patch looks at every patch. A real Vision Transformer adds one more token in front, called CLS. It collects a summary of the whole image.
''')
s.live('fig-patches', 'CHANGE THE PATCH SIZE')
s.pill('TYPE ALONG · EXERCISE 2')
s.picture(STEEL, 1.11, 3.35, w=4.6, alt='Steel image with dark patches, cut into a grid')
for k in range(1, 14):
    s.line(1.11 + k * 4.6 / 14, 3.35, 1.11 + k * 4.6 / 14, 7.95, colour=GREY, weight=1.5)
    s.line(1.11, 3.35 + k * 4.6 / 14, 5.71, 3.35 + k * 4.6 / 14, colour=GREY, weight=1.5)
s.box(1.11, 3.35, 4.6 / 14, 4.6 / 14, line=ORANGE, weight=3.5)
s.text(1.11, 2.85, 5, .4, '224 × 224 pixels', size=16)
s.text(5.95, 3.5, 2.6, 4, '**14 × 14**\npatches\n\n**16 × 16**\npixels each', size=18, gap=2)
bottom = s.code(2, 8.9, 2.95, 12.0)
s.text(8.9, bottom + .45, 12.0, 2, '**unfold** cut the heart sound into frames in session 1. Use it twice, for rows and columns.\nOne patch, one token: a row of **256 numbers**.', size=22, gap=14)
s.box(1.11, 9.1, 1.5, .85, 'CLS', size=18, fill=s.fg, bold=True)
for i in range(14):
    pic = s.picture(STEEL, 2.85 + i * 1.02, 9.1, w=.85, alt='Patch as a token')
    pic.crop_left, pic.crop_right, pic.crop_top, pic.crop_bottom = i / 14, 1 - (i + 1) / 14, 6 / 14, 1 - 7 / 14
    pic.width = pic.height = int(.85 * 914400)
s.text(17.4, 9.1, 3.5, .85, '… 197 tokens', size=19, anchor='middle')

s = d.blue('STACK TWELVE BLOCKS: A TRANSFORMER', P, '''
[28:00] Here is the whole Vision Transformer. Cut the patches. Project each one to a vector, add a position, because attention does not know where a patch came from, and add the CLS token. Then twelve identical blocks. At the end, take the CLS token and classify it.

One block has two steps. Attention: the tokens exchange information. Then a small network, an MLP, processes each token alone. The orange lines are skip paths, the same idea as in ResNet.

In practice there are several attentions in parallel, called heads. Each can look for something different. The details are in take-home part B.
''')
for i, (head, words) in enumerate([('196 PATCHES', 'cut'), ('PROJECT', '+ position, + CLS'), ('12 BLOCKS', 'attention + MLP'),
                                   ('CLS TOKEN', 'the summary'), ('HEAD', 'one score per class')]):
    x = 1.11 + i * 4.1
    s.box(x, 2.95, 3.4, 1.15, head, size=19, bold=True, fill=s.fg if i == 2 else None)
    s.text(x, 4.2, 3.4, .4, words, size=16, align=CENTER)
    if i:
        s.line(x - .64, 3.52, x - .06, 3.52, arrow=True, weight=2)
s.line(9.31, 4.75, 1.11, 5.3, dash=True)
s.line(12.71, 4.75, 20.91, 5.3, dash=True)
s.box(1.11, 5.3, 19.8, 3.95)
s.text(1.4, 5.5, 5, .5, 'ONE BLOCK', size=18, bold=True)
y = 7.95
s.line(1.6, y, 3.9, y, arrow=True, weight=2)
for x, words, plus, fill in ((4.0, '**ATTENTION**\ntokens talk to each other', 9.2, s.fg), (12.0, '**MLP**\neach token alone', 17.2, None)):
    s.box(x, y - .75, 4.4, 1.5, words, size=18, fill=fill)
    s.line(x + 4.45, y, plus - .05, y, arrow=True, weight=2)
    s.box(plus, y - .35, .7, .7, '+', size=22, shape=OVAL)
    s.curve([(x - .9, y), (x - .9, y - 1.25), (plus + .35, y - 1.25), (plus + .35, y - .4)], colour=ORANGE, weight=3)
    s.text(x + .3, y - 1.75, 4, .4, 'skip path', size=16)
s.line(9.95, y, 11.9, y, arrow=True, weight=2)
s.line(17.95, y, 20.3, y, arrow=True, weight=2)
s.text(1.11, 9.6, 19.8, .6, 'The table of weights grows with the **square** of the number of patches. Tile large images.', size=21)

s = d.grey('WITH LITTLE DATA, THE CNN KEEPS UP', P, '''
[31:00] Is it better than a CNN? We fine-tuned both on satellite images: ten land-cover classes, a hundred images per class, three epochs, the same budget.

93.3 against 94.0. That is a gap of four images out of 600. We repeated the run and got 92.0 against 94.3. So the ResNet is at least as good here, and a few points can be chance.

With little data, pretraining does most of the work, and the architecture matters less. Transformers pull ahead with more data and bigger models. That is exactly where foundation models come from.

You can repeat this run in take-home part C. It takes about three minutes on a GPU.

[move on at minute 35]
''')
s.picture(ASSETS / 'se07_eurosat.png', 1.11, 3.45, w=9.4, alt='Ten satellite tiles, one per EuroSAT land-cover class')
s.text(1.11, 2.85, 9.4, .5, 'EUROSAT: 10 LAND-COVER CLASSES', size=17, bold=True)
s.text(1.11, 7.4, 9.4, 1, '100 training images per class, three epochs, same budget for both', size=18)
for i, (name, words, acc) in enumerate([('ViT-Tiny', '5.5 M parameters', .933), ('ResNet-18', '11.2 M parameters', .940)]):
    y = 2.85 + i * 2.35
    s.text(11.7, y, 9.2, .5, f'**{name}**   {words}', size=20)
    s.box(11.7, y + .7, 6.6, .9)
    s.box(11.7, y + .7, 6.6 * acc, .9, fill=s.fg if i else MID, line=False)
    s.text(18.55, y + .6, 2.8, 1.1, f'{acc:.1%}', size=30, anchor='middle')
s.text(11.7, 7.65, 9.2, 2, '**0.7 points** is 4 images out of 600. A second run gave 92.0% and 94.3%.\n**Pretraining** does most of the work here.', size=23, gap=14)
s.source('Data: EuroSAT, Helber et al., 2019 (MIT licence). Test accuracy on 600 images, one random seed.')

# ------------------------------------------------------------------ part 3: few labels
P = 'PART III'
s = d.divider('PART III:', 'TEN LABELS PER CLASS', 'Labels are expensive. Let a foundation model do the seeing, and train almost nothing.', P, '''
[35:00] Part three. In session 5 we trained on 1,260 labelled images. In research you often have fifty, because every label needs an expert, or an experiment.

Run the first cell of section 3 now. It loads the model. While it loads, I will explain what it is.
''')
for r in range(6):
    for c in range(8):
        s.box(15.0 + c * .74, 3.2 + r * .74, .6, .6, fill=ORANGE if c == 0 else None, weight=1)
s.text(15.0, 7.8, 5.9, .5, 'orange: the images with a label', size=16)

s = d.blue('DINOv2 LEARNED WITHOUT ANY LABELS', P, '''
[35:45] A foundation model is trained once, at huge scale, and reused for many tasks.

DINOv2 is a Vision Transformer from Meta. It saw 142 million images and not one label. How can it learn? Take one image and make two different views: crop it, change the brightness. The model must give both views the same features. To do that, it has to describe what is in the image and ignore how it was photographed.

The result is a general describer of images. It has a successor, DINOv3, with its own licence and a login. DINOv2 has an open licence, so we use it today.
''')
s.box(1.11, 4.9, 2.6, 2.6, fill=GREY, line=False)
s.picture(STEEL, 1.21, 5.0, w=2.4, alt='A steel image')
s.text(1.11, 7.65, 2.8, .4, 'one image', size=17)
for y, crops, words in ((3.35, (.0, .45, .0, .45), 'view 1'), (6.75, (.4, .05, .4, .05), 'view 2')):
    s.line(3.85, 6.2, 4.95, y + 1.0, arrow=True, weight=2)
    pic = s.picture(STEEL, 5.05, y, w=2.0, alt='A crop of the same image')
    pic.crop_left, pic.crop_right, pic.crop_top, pic.crop_bottom = crops
    pic.width = pic.height = int(2.0 * 914400)
    s.text(5.05, y + 2.1, 2, .4, words, size=16, align=CENTER)
    s.line(7.2, y + 1.0, 8.0, y + 1.0, arrow=True, weight=2)
    s.box(8.1, y + .3, 2.5, 1.4, 'DINOv2', size=20, fill=s.fg, bold=True)
    s.line(10.7, y + 1.0, 11.5, y + 1.0, arrow=True, weight=2)
    for k in range(7):
        s.box(11.6, y + k * .29, .7, .29, fill=GREY if k in (0, 3, 4) else MID if k in (1, 6) else None, weight=1)
s.line(11.95, 5.5, 11.95, 6.65, weight=3, colour=ORANGE)
s.text(12.3, 5.75, 1.6, .7, 'same?', size=20, bold=True, anchor='middle')
s.text(14.6, 3.3, 6.3, 6, '**142 million** images, **no labels**.\nTwo views of one image must get the **same features**.\nSo the features describe **what** is there, not how it was photographed.\nTrained once, reused for many tasks: a **foundation model**.', size=22, gap=20)
s.source('DINOv2: Oquab et al., Meta AI, 2024 (Apache 2.0). Successor: DINOv3, 2025, under its own licence.')

s = d.grey('FREEZE IT AND READ THE FEATURES', P, '''
[38:00] We freeze the model. No gradient, no training. Every image goes in once, and 384 numbers come out.

Exercise 3. Type with me. Step 1: move the batch to the device and run the model. Step 2: collect the result, back on the CPU. Step 3: join all batches into one tensor. Steps 4 and 5: use the function on the training and the test images.

[switch to the notebook]

It takes a few seconds on a GPU, and one or two minutes on a CPU. While it runs: in session 6 you froze the encoder and trained a decoder. This is the same idea, taken to the end.

[run the check cell. If a download failed, run the catch-up cell]
''')
s.pill('TYPE ALONG · EXERCISE 3')
s.picture(STEEL, 1.11, 3.0, w=2.0, alt='A steel image')
s.text(1.11, 5.1, 2, .4, 'image', size=16, align=CENTER)
s.line(2.11, 5.6, 2.11, 6.1, arrow=True, weight=2)
s.box(1.11, 6.2, 5.4, 1.9, fill=s.fg)
s.text(1.4, 6.45, 3.6, 1.5, '**DINOv2**\n22 M parameters\nfrozen', size=18, colour=GREY, gap=2)
padlock(s, 5.1, 6.45, .95, GREY)
s.line(6.6, 7.15, 7.2, 7.15, arrow=True, weight=2)
for k in range(9):
    s.box(7.3, 6.05 + k * .24, .55, .24, fill=BLUE if k in (0, 3, 4, 7) else MID if k in (1, 6) else None, weight=1)
s.text(6.6, 8.35, 2, .4, '384 numbers', size=15, align=CENTER)
s.text(1.11, 9.0, 7.5, 1, 'Each image goes through **once**. After that, everything is fast.', size=19)
s.code(3, 9.0, 2.85, 11.9, skip=('print(',))

d.question('"Six defect types, ten labelled images of each. What accuracy do you expect on new images?"', P, '''
[45:00] Guessing gives 17 per cent. In session 5, with 1,260 labelled images, the networks reached well over 90. Now we have 60.

Hands up for 50 per cent. For 70. For 90.

[remember the majority answer, it is the hook for the result]
''')

s = d.grey('TRAIN ONE LINEAR LAYER', P, '''
[46:00] Exercise 4. A plain logistic regression from scikit-learn: one linear layer. On top of frozen features this is called a linear probe.

The first two lines are given: they pick ten labelled images of each class. Step 1: create the model. Step 2: fit it on those rows only. Step 3: score it on the test images. Step 4: print.

[switch to the notebook, run the check cell, then the cell with the curve]
''')
s.pill('TYPE ALONG · EXERCISE 4')
s.text(1.11, 2.85, 6, .4, '60 IMAGES, 384 NUMBERS EACH', size=16, bold=True)
grid(s, 1.11, 3.4, 6, 9, .5, lambda r, c: (BLUE, MID, None)[(r * 5 + c * 7 + r * c) % 3])
s.line(5.8, 4.9, 6.5, 4.9, arrow=True, weight=2)
s.box(1.11, 7.4, 4.5, 1.2, 'linear classifier', size=19, line=ORANGE, weight=4)
s.line(3.36, 6.5, 3.36, 7.3, arrow=True, weight=2)
s.text(1.11, 8.8, 6.6, .9, 'The only part that is trained: 384 weights per class.', size=18)
for i in range(6):
    s.box(6.6, 3.4 + i * .5, 1.0, .5, str(i), size=14, line=ORANGE)
s.text(6.4, 6.55, 1.5, .4, 'label', size=16, align=CENTER)
bottom = s.code(4, 8.5, 2.95, 12.4)
s.text(8.5, bottom + .5, 12.4, 2.4, '**fit** sees only the few labelled rows.\n**score** uses images that the classifier has never seen.\nThen change **SHOTS** to 1.', size=22, gap=14)

s = d.blue('SIXTY LABELS ARE ENOUGH', P, '''
[50:00] In our run: about 99 per cent with ten labels per class. Even with one single image per class, about 82. The exact number depends on which images are drawn. If someone asks about the overlapping steel images from Session 5: we checked. Keeping neighbouring files on one side of the split gives 98.2 per cent with ten labels, so the overlap hardly matters here.

The second line is the same experiment with a ResNet-18 trained on ImageNet. It is lower everywhere, but it is not bad either. You can run that comparison in take-home part E.

This experiment took you ten minutes. Do it with your own data before you train anything.
''')
s.live('fig-few-shot', 'CHANGE THE LABEL COUNT')
s.pill('RUN · SECTION 3')
s.text(1.11, 3.0, 9, 2, '~99%', size=110)
s.text(1.11, 5.3, 8.6, 1, 'of new images correct, after training on 60', size=24)
s.text(1.11, 6.9, 8.6, 3, '**One** image per class already gives about 82%.\nThe steepest gain is from the **first five** labels.\nIn session 5 we used **1,260** labelled images.', size=22, gap=14)
s.line_chart(10.9, 2.8, 10.0, 7.1, {'DINOv2': [(1, 82.2), (3, 94.4), (5, 96.8), (10, 98.6), (20, 99.6)],
                                    'ResNet-18': [(1, 73.0), (3, 88.0), (5, 93.6), (10, 95.6), (20, 97.4)]},
             'labelled images per class', 'test accuracy [%]', y_range=(70, 100, 10), x_range=(0, 20, 5), colours=[ORANGE, GREY],
             alt='Accuracy against labelled images per class. DINOv2 is above ResNet-18 at every point.')
s.source('Data: NEU surface defect database. 270 test images. Mean of three random choices of labelled images.')

s = d.grey('ATTENTION MAPS ARE A HINT, NOT A PROOF', P, '''
[51:00] What does the model look at? The attention weights are a table, so we can plot one row: how much the CLS token attends to every patch.

Look at the class patches: the dark areas light up, and nobody told the model what a defect is.

Now be critical. The other maps are hard to read. And several corners are bright, although there is nothing there. That is a known effect: Vision Transformers use some background patches as a scratchpad for global information.

So use these maps to get ideas and to spot problems. Do not put them in a paper as the explanation of a decision. The code is in take-home part D.

[move on at minute 52]
''')
for i, name in enumerate(('crazing', 'inclusion', 'patches', 'pitted surface', 'scratches')):
    s.text(1.11 + i * 2.67, 2.75, 2.5, .4, name, size=15, align=CENTER, bold=i == 2)
s.picture(ASSETS / 'se07_attention.png', 1.11, 3.25, w=13.2, alt='Five steel defects above their attention maps')
s.box(1.11 + 2 * 2.673 - .06, 3.19, 2.62, 5.42, line=ORANGE, weight=3.5)
s.text(1.11, 8.9, 13.2, 1, 'Bright: the CLS token attends strongly to this patch (last block, mean over the heads).', size=18)
s.text(15.0, 3.2, 5.9, 6, '**Patches:** the dark areas light up. Nobody told the model what a defect is.\n**Corners:** bright, but nothing is there. A known artefact.\nUse the maps to **get ideas** and **spot problems**, not to explain a decision.', size=22, gap=20)
s.source('Data: NEU surface defect database. Artefact: Darcet et al., Vision Transformers Need Registers, 2024.')

# ------------------------------------------------------------------ part 4: no labels
P = 'PART IV'
s = d.divider('PART IV:', 'DEFECTS WITHOUT TRAINING', 'You have hundreds of good parts and almost no broken ones. That is enough.', P, '''
[52:00] Part four: a very common situation in research and industry. You have many normal samples, and very few failures, and the next failure may look like nothing you have seen.

Run the first cell of section 4. The data is MVTec AD, the standard benchmark for industrial inspection. We use metal nuts: 220 good ones to learn from, 115 to inspect.
''')
s.picture(NUT, 15.0, 2.5, w=5.9, alt='A metal nut without defects')

s = d.grey('REMEMBER WHAT NORMAL LOOKS LIKE', P, '''
[53:30] In session 3 an autoencoder learned what normal heart sounds are, and flagged what did not fit. We do the same here, but DINOv2 has already done the learning.

One, remember: every patch of every good part goes into a memory bank. Two, compare: for a patch of a new part, find the nearest patch in the memory. Close means normal. Far away means: I have never seen this.

Exercise 5. Type with me. Step 1: the features of all patches of the good images. Step 2: one long list. 220 images times 256 patches is about 56,000 patches. Steps 3 and 4: keep 10,000 of them at random. That is enough, and much faster. Step 5: print.

[switch to the notebook, then run the check cell]
''')
s.pill('TYPE ALONG · EXERCISE 5')
s.picture(NUT, 1.11, 3.2, w=2.3, alt='A metal nut without defects')
s.text(1.11, 5.6, 2.4, .8, 'normal\nparts', size=16, align=CENTER, gap=0)
s.line(3.5, 4.35, 4.1, 4.35, arrow=True, weight=2)
s.text(4.2, 2.75, 5, .4, 'MEMORY BANK', size=16, bold=True)
s.box(4.2, 3.2, 5.0, 4.6)
torch.manual_seed(3)
pts = torch.cat([torch.randn(24, 2) * torch.tensor([.38, .36]) + torch.tensor([5.4, 4.3]),
                 torch.randn(24, 2) * torch.tensor([.36, .34]) + torch.tensor([6.6, 6.1])])
for x, y in pts.tolist():
    s.box(x - .08, y - .08, .16, .16, fill=s.fg, line=False, shape=OVAL)
for x, y in ((6.45, 4.75), (8.6, 7.3)):
    near = pts[((pts - torch.tensor([x, y])) ** 2).sum(1).argmin()].tolist()
    s.line(x, y, *near, colour=ORANGE, weight=3)
    s.box(x - .15, y - .15, .3, .3, fill=ORANGE, line=False, shape=OVAL)
s.text(6.85, 4.5, 2.2, .5, 'near: **fine**', size=16)
s.text(7.4, 5.55, 1.8, .9, 'far:\n**defect**', size=16, gap=0, align=CENTER)
s.text(1.11, 8.2, 8.3, 1.6, 'Every dot is one patch. The score of a new patch is its **distance to the nearest normal patch**.', size=20)
bottom = s.code(5, 9.9, 2.95, 11.0)
s.text(9.9, bottom + .5, 11.0, 2.5, '220 images × 256 patches = **56,320 patches**.\nA random **10,000** is enough, and much faster.\nThis is a simple version of PatchCore.', size=22, gap=14)
s.source('Data: MVTec AD, Bergmann et al., 2019 (CC BY-NC-SA 4.0). Method after PatchCore, Roth et al., 2022.')

s = d.blue('THE WORST PATCH DECIDES', P, '''
[59:00] Exercise 6. First a question. The distance table for one image has 256 rows, its patches, and 10,000 columns, the memory. We want one value per patch. Minimum over dim 0 or dim 1?

[let people answer] dim 1. The dimension you name disappears, as in session 1.

Type with me. Step 1: all distances. Step 2: the smallest one per patch. Step 3: collect. Step 4: stack. Step 5: the score of the image is its worst patch, so here we take the maximum. One bad patch is enough to reject a part.

[switch to the notebook, run the check cell, then the cell with the heat maps]

AUROC: pick a random broken part and a random good one. How often does the broken one score higher? 0.5 is guessing. In our run it was 0.99.
''')
s.pill('TYPE ALONG · EXERCISE 6')
bottom = s.code(6, 1.11, 2.9, 11.8, skip=('print(',))
s.text(13.7, 2.95, 7.2, .5, 'distances  (256, 10000)', size=18, bold=True)
torch.manual_seed(1)
low = torch.randint(0, 9, (6,)).tolist()
grid(s, 13.7, 3.6, 6, 9, .5, lambda r, c: ORANGE if low[r] == c else None)
s.text(13.7, 6.7, 4.6, .4, 'memory bank', size=15, align=CENTER)
s.line(18.35, 5.1, 19.2, 5.1, arrow=True, weight=2.5)
for r in range(6):
    s.box(19.35, 3.6 + r * .5, .5, .5, fill=ORANGE if r == 2 else GREY, weight=.75)
s.text(18.4, 6.7, 2.5, .8, 'nearest\n(256,)', size=15, align=CENTER, gap=0)
s.text(13.7, 7.65, 7.2, 2.6, '**min** over the memory: the nearest normal patch.\n**max** over the patches: one bad patch rejects the part.', size=20, gap=12)

s = d.grey('IT ALSO SHOWS WHERE THE DEFECT IS', P, '''
[65:00] The patch scores make a heat map. The white outline is the true defect, drawn by a person. The model never saw it.

Bent and colour are found precisely. The flipped nut lights up all over, which makes sense: every part of it is in the wrong place. The scratch gets the lowest score of the four defects. It is thin, and one patch covers 14 pixels.

An AUROC of 0.99, without one labelled defect and without training. You still have to choose a threshold: what costs more, a missed defect or a false alarm? Take-home part F does this.

[move on at minute 69]
''')
s.live('fig-anomalies', 'MOVE THE THRESHOLD')
s.pill('RUN · SECTION 4')
for i, (name, score) in enumerate((('good', 22.7), ('bent', 37.5), ('color', 44.4), ('flip', 36.1), ('scratch', 29.6))):
    x = 1.11 + i * 4.02
    s.text(x, 2.85, 3.7, .5, f'{name}  {score}', size=20, bold=True, align=CENTER)
s.picture(NUTS, 1.11, 3.45, w=19.8, alt='Five metal nuts with heat maps. The bright areas match the white outlines of the true defects.')
s.text(1.11, 7.95, 5.5, 1.5, '0.99', size=80)
s.text(6.2, 8.1, 14.7, 2, '**AUROC:** the chance that a broken part scores higher than a good one. 0.5 is guessing.\nNo labelled defect, no training. White outline: the true defect.', size=22, gap=12)
s.source('Data: MVTec AD, metal nut, 115 test images (CC BY-NC-SA 4.0). Numbers above the images: anomaly score.')

# ------------------------------------------------------------------ close
P = 'CLOSE'
s = d.blue('START FROM THE NUMBER OF LABELS', P, '''
[69:00] Which approach fits your data? Start with one question: how many labels do you have per class?

None, only normal samples: a memory bank. Fewer than about fifty: a frozen model and a linear classifier. From fifty to a few thousand: fine-tune a pretrained CNN or U-Net, as in sessions 5 and 6. More than that: a fine-tuned Transformer becomes worth it.

These are rules of thumb, not limits. My advice: whatever you have, start on the left. It takes ten minutes, and it gives you a baseline that everything else must beat.

Think about your own project. Which box are you in? [ask two or three people]
''')
s.live('fig-choose', 'FIND YOUR METHOD')
s.box(6.6, 2.95, 8.8, 1.2, 'How many labels per class?', size=26, fill=s.fg, bold=True)
for i, (labels, method, body) in enumerate([
        ('none, only normal samples', 'MEMORY BANK', 'Frozen features and the nearest neighbour.\n**Today, part IV**'),
        ('fewer than 50', 'FROZEN MODEL', 'DINOv2 and a linear classifier.\n**Today, part III**'),
        ('50 to 5,000', 'PRETRAINED CNN', 'Fine-tune a ResNet or a U-Net.\n**Sessions 5 and 6**'),
        ('more than 5,000', 'TRANSFORMER', 'Fine-tune a ViT with timm.\n**Take-home, part C**')]):
    x = 1.11 + i * 5.07
    s.line(11, 4.2, x + 2.3, 5.0, arrow=True, weight=2)
    s.text(x, 5.05, 4.6, .8, labels, size=18, align=CENTER, anchor='middle')
    s.box(x, 5.95, 4.6, 3.0, line=ORANGE if i < 2 else None, weight=4 if i < 2 else 1.25)
    s.text(x + .3, 6.2, 4.0, .5, method, size=20, bold=True)
    s.text(x + .3, 6.9, 4.0, 2, body, size=18, gap=10)
s.text(1.11, 9.5, 19.8, .7, '**Orange:** no network to train. Start here, then see if the next box beats it.', size=22)

s = d.grey('TAKE THIS HOME', P, '''
[72:30] You wrote attention, turned an image into a sequence, classified defects from sixty labels, and found defects with no labels at all.

Two newer models to know. DINOv3 is the successor of the model we used. Segment Anything outlines objects from a click, and its third version from a short text such as "crack". It is a fast way to label your own images, which then train a small U-Net. Check the licences of both.

Next is the wrap-up: using these methods in your research, and running them on CSF3.

Any questions? [finish by minute 75]
''')
s.text(1.11, 3.0, 9.4, .5, 'TODAY YOU', size=20, bold=True)
s.text(1.11, 3.75, 9.4, 5, '- **Wrote** attention in four lines\n- **Cut** an image into 196 tokens\n- **Classified** steel defects from 60 labels\n- **Found** broken parts without training', size=24, gap=22)
s.text(11.7, 3.0, 9.2, .5, 'NEWER MODELS TO KNOW', size=20, bold=True)
s.text(11.7, 3.75, 9.2, 4.6, '- **DINOv3:** the successor of DINOv2\n- **SAM 2:** outlines an object from a click\n- **SAM 3:** outlines all objects that match a text, such as "crack"\n- Check the **licence** before you publish', size=23, gap=18)
s.line(1.11, 8.6, 20.91, 8.6, weight=1)
s.text(1.11, 8.95, 19.8, 1.2, '**Before you train anything,** try a frozen model on your own images. The template is in take-home part A.', size=22)

d.save()
