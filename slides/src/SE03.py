"""Session 3: The modern training loop. Run this file to rebuild slides/SE03.pptx."""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import numpy as np  # noqa: E402

import utils  # noqa: E402
from deck import CENTER, MID, ORANGE, OVAL, WHITE, Deck  # noqa: E402

RESULTS = json.loads((Path(__file__).parent / 'assets' / 'se03_results.json').read_text(encoding='utf-8'))
RUN_NOTE = 'Data: HLS-CMDS, Torabi et al., 2025 (CC BY 4.0). Results of an earlier run of this notebook. Yours will be close, not identical.'
d = Deck('SE03')

wave, sr = utils.data.load_heart_sample('normal')
wave = wave / np.abs(wave).max()


# ------------------------------------------------------------------ drawings
def waveform(s, x, y, w, h, start=0.0, seconds=3.0, n=260, **style):
    """Draw part of the heart sound as a native line, keeping the peaks."""
    part = wave[int(start * sr):int((start + seconds) * sr)]
    pts = []
    for i, c in enumerate(part[:len(part) // n * n].reshape(n, -1)):
        px = x + w * i / (n - 1)
        pts += [(px, y + h / 2 - h / 2 * c.max()), (px, y + h / 2 - h / 2 * c.min())]
    s.curve(pts, **{'weight': 1.25, **style})


def autoencoder(s, x, y, w, h, bar=.42, size=16, labels=True):
    """Layers as bars, joined by bands. The bottleneck is orange."""
    sizes, rel = (312, 128, 64, 8, 64, 128, 312), (1, .66, .42, .16, .42, .66, 1)
    step = (w - bar) / 6
    for i in range(6):
        a, b, x0, x1 = rel[i] * h / 2, rel[i + 1] * h / 2, x + i * step + bar, x + (i + 1) * step
        s.curve([(x0, y + h / 2 - a), (x1, y + h / 2 - b), (x1, y + h / 2 + b), (x0, y + h / 2 + a)], closed=True, weight=1)
    for i, (n, r) in enumerate(zip(sizes, rel)):
        s.box(x + i * step, y + h / 2 - r * h / 2, bar, r * h, fill=ORANGE if i == 3 else s.fg, line=False)
        if labels:
            s.text(x + i * step - .4, y + h / 2 + r * h / 2 + .1, bar + .8, .4, str(n), size=size, align=CENTER)


def segments(s, x, y, w, is_val, h=.3):
    """Nine overlapping segments of one recording."""
    unit = w / 10
    for i in range(9):
        s.box(x + i * unit, y + (i % 2) * (h + .06), 2 * unit - .06, h, fill=ORANGE if is_val(i) else s.fg, line=False)


def bell(c, width, height, v):
    return height * math.exp(-.5 * ((v - c) / width) ** 2)


# ------------------------------------------------------------------ opening
s = d.slide('Session title', 'SESSION 03', details='FSE DL WORKSHOP      BY DR CORONA-LOPEZ',
            subtitle='THE MODERN\nTRAINING LOOP',
            faculty='FACULTY OF SCIENCE AND ENGINEERING      UNIVERSITY OF MANCHESTER', notes='''
[00:00] Welcome back. In session two you trained a network with five lines. Today you write the loop that real projects use, and you point it at a real problem: finding abnormal heart sounds.

Everyone should have the SE03 notebook open in Colab. Run the setup cells and the first cell of section 1 now: it fetches the recordings.
''')
waveform(s, 11.9, 3.4, 9.0, 4.6, seconds=3.2, n=360, weight=2)

s = d.grey('ONE LOOP, FIVE UPGRADES, ONE ALARM', 'INTRODUCTION', '''
[00:45] The plan. First the data, split without cheating. Then a network and a training loop, which you write by hand. Then five upgrades, one at a time. At the end we test the detector on new recordings, and we read the results like a reviewer.

Same three modes as before: TYPE, RUN and TAKE-HOME.

New today: these sections build on each other. If you fall behind, sections 3 to 6 start with a catch-up cell. Remove the hash, run it, and you have everything that came before.
''')
s.flow(1.11, 3.2, 19.8, ['DATA\nsplit by recording', 'MODEL\nautoencoder', 'LOOP\nwritten by hand', 'UPGRADES\none at a time', 'ALARM\ntested honestly'], h=1.7, size=20)
for i, (head, body) in enumerate([
        ('TYPE', 'We write this together. Numbered steps in the notebook, then a check cell.'),
        ('RUN', 'Ready-made code. Predict the output, run the cell, compare.'),
        ('FELL BEHIND?', 'Sections 3 to 6 start with a **catch-up cell**. It runs everything before them for you.')]):
    s.card(1.11 + i * 6.75, 5.6, 6.3, 3.7, head, body, size=21)
s.text(1.11, 9.75, 19.8, .6, 'Extra depth is in the **take-home** part at the end of the notebook. Not today.', size=21)

s = d.blue('LEARN NORMAL, FLAG THE REST', 'INTRODUCTION', '''
[02:00] The recordings come from a digital stethoscope on a clinical training manikin. Some hearts are normal. Others have murmurs, extra sounds or an irregular rhythm.

In a clinic, normal recordings are easy to collect. Abnormal ones are rare, and every condition sounds different. So we do not train a classifier. We train a network to rebuild normal sounds, and only normal sounds.

When a murmur goes in, the network does not know how to rebuild it. The output looks like a normal beat, and the difference between input and output is large. That difference is our alarm.

The same idea works for bearings, pumps or any machine that is healthy most of the time.
''')
t = np.linspace(0, 1, 130)
beat = sum(np.exp(-.5 * ((t - c) / .013) ** 2) * a * np.sin(2 * np.pi * 34 * (t - c) + 1.2)
           for c, a in ((.12, 1), (.27, .7), (.62, 1), (.77, .7)))
murmur = sum(.55 * np.exp(-.5 * ((t - c) / .045) ** 2) for c in (.2, .7)) * np.sin(2 * np.pi * 47 * t) * np.cos(2 * np.pi * 13 * t)
for x, head in ((1.11, 'INPUT'), (7.4, 'NETWORK'), (13.0, 'OUTPUT'), (18.0, 'ERROR')):
    s.text(x, 2.9, 4, .4, head, size=18, bold=True)
for i, (name, signal, error) in enumerate((('a normal heart', beat, .6), ('a heart with a murmur', beat + murmur, 2.9))):
    y = 3.5 + i * 3.1
    s.curve([(1.11 + 4.6 * a, y + 1.1 - b) for a, b in zip(t, signal)], colour=ORANGE if i else None, weight=2)
    s.line(5.9, y + 1.1, 7.2, y + 1.1, arrow=True, weight=2)
    autoencoder(s, 7.4, y + .1, 4.0, 2.0, bar=.25, labels=False)
    s.line(11.6, y + 1.1, 12.9, y + 1.1, arrow=True, weight=2)
    s.curve([(13.0 + 4.2 * a, y + 1.1 - .95 * b) for a, b in zip(t, beat)], weight=2)
    s.box(18.0, y + .7, error, .8, fill=ORANGE if i else s.fg, line=False)
    s.text(1.11, y + 2.25, 4.6, .4, name, size=18, align=CENTER)
    s.text(13.0, y + 2.25, 4.2, .4, 'a normal beat', size=18, align=CENTER)
    s.text(18.0, y + 2.25, 3.0, .4, 'large: alarm' if i else 'small', size=18)
s.text(1.11, 9.75, 19.8, .5, 'Training needs **no abnormal examples** and no labels.', size=22)

s = d.grey('A RECORDING BECOMES NINE ROWS', 'INTRODUCTION', '''
[04:30] [run the listening cell. Headphones on, or play it once for the room]

You hear the difference. In the spectrogram, the murmur fills the gap between the two heart sounds with higher frequencies.

[06:30] Now the features. A 15-second recording has 60,000 samples, too many for a small network. We cut it into segments of 3 seconds. Neighbours overlap by half, so we get nine. Remember that overlap: it matters in two minutes.

Each segment becomes a table of 13 by 24 numbers, called MFCCs. They describe the shape of the spectrum over time. Flattened, that is one row of 312 numbers. How MFCCs are computed is in the take-home part.

[run the feature cell: 13 normal recordings give 117 segments. The test set has 50 recordings]
''')
s.pill('RUN · SECTION 1')
s.text(1.11, 2.75, 19.8, .4, '**ONE RECORDING**  15 seconds, 60,000 samples', size=18)
waveform(s, 1.11, 3.2, 19.8, 1.7, seconds=15, n=420)
for i in range(9):
    s.box(1.11 + i * 1.98, 5.15 + (i % 2) * .5, 3.96 - .06, .42, f'segment {i + 1}', size=13, line=False,
          fill=ORANGE if i == 0 else (s.fg if i % 2 == 0 else MID), colour=WHITE)
s.text(1.11, 6.3, 19.8, .4, '**NINE SEGMENTS**  3 seconds each. Neighbours share half of their audio', size=18)
import librosa  # noqa: E402
mfcc = librosa.feature.mfcc(y=wave[:3 * sr], sr=sr, n_mfcc=13)
strong = np.abs((mfcc - mfcc.mean(axis=1, keepdims=True)) / mfcc.std(axis=1, keepdims=True)) > .9
cell = .31
for r in range(8):                                            # part of the table, large enough to see
    for c in range(24):
        s.box(1.11 + c * cell, 7.25 + r * .26, cell, .26, fill=s.fg if strong[r, c] else None, weight=.5)
s.text(1.11, 9.5, 24 * cell, .5, '13 × 24 table (MFCCs)', size=18, align=CENTER)
s.line(8.9, 8.3, 10.9, 8.3, arrow=True, weight=2.5)
s.text(8.8, 7.65, 2.2, .4, 'flatten', size=17, align=CENTER)
for c in range(30):
    s.box(11.3 + c * .32, 8.05, .32, .5, fill=s.fg if strong[c // 24, c % 24] else None, weight=.5)
s.text(11.3, 9.5, 9.6, .5, '**312 numbers:** one input of the network', size=18, align=CENTER)

# ------------------------------------------------------------------ part 1: data
P = 'PART I'
s = d.divider('PART I:', 'SPLIT WITHOUT CHEATING', 'Neighbouring segments share half of their audio. What goes wrong if we pick the validation segments at random?', P, '''
[10:00] Part one. We need validation data: normal segments that the network never trains on.

The obvious idea is to shuffle all 117 segments and take 27. What goes wrong? Talk to your neighbour for 30 seconds.

[collect one or two answers]
''')
for r in range(4):
    segments(s, 14.6, 2.6 + r * 1.5, 6.3, lambda i, r=r: (i * 5 + r * 3) % 4 == 0, h=.42)

s = d.grey('SPLIT BY RECORDING, NOT BY SEGMENT', P, '''
[11:30] Segment 3 and segment 4 share 1.5 seconds of audio. If one is in training and the other in validation, the network has already seen half of the "new" data. This is data leakage. The validation loss looks good, and it means nothing.

So we move whole recordings. The same rule holds for patients, machines, sites or days: split by the thing that makes samples similar.

Exercise 1. Type with me. Step 1: np.isin gives True for every segment that comes from a validation recording. Step 2: the tilde means "not". Step 3: fit the scaler on the training set only, because the mean of the validation data is also information. Step 4: all three sets use the same scaler.

[switch to the notebook, run the check cell and the DataLoader cell. Move on at minute 18]
''')
s.live('fig-split', 'COMPARE THE TWO SPLITS')
s.pill('TYPE ALONG · EXERCISE 1')
for k, (head, words) in enumerate((('BY SEGMENT', 'Leaks: orange and blue **share audio**.'), ('BY RECORDING', 'Clean: a recording is on **one side**.'))):
    y = 2.9 + k * 3.7
    s.text(1.11, y, 6, .4, head, size=18, bold=True)
    for r in range(3):
        segments(s, 1.11, y + .55 + r * .82, 6.4, (lambda i, r=r: r == 1) if k else (lambda i, r=r: (i * 5 + r * 3) % 4 == 0))
    s.text(1.11, y + 3.0, 6.6, .4, words, size=17)
s.box(1.11, 10.2, .3, .25, fill=s.fg, line=False)
s.text(1.55, 10.13, 2, .4, 'training', size=15)
s.box(3.8, 10.2, .3, .25, fill=ORANGE, line=False)
s.text(4.24, 10.13, 2.2, .4, 'validation', size=15)
bottom = s.code(1, 8.2, 2.9, 12.7, skip=('print(',))
s.text(8.2, bottom + .4, 12.7, 2.4, '**Split by what makes samples similar:** patient, machine, site or day.\n**The scaler is part of the model.** It learns from the training set only.', size=22, gap=14)

# ------------------------------------------------------------------ part 2: model and loop
P = 'PART II'
s = d.divider('PART II:', 'A MODEL AND A LOOP', 'Squeeze 312 numbers into 8, rebuild them, and repeat until the output matches the input.', P, '''
[18:00] Part two: the network, and the loop that trains it. Go to section 3. If you are behind, use the catch-up cell there.
''')
autoencoder(s, 14.6, 3.2, 6.3, 5.0, size=14)

s = d.grey('THE BOTTLENECK FORCES A SUMMARY', P, '''
[18:45] An autoencoder is two networks back to back. The encoder squeezes 312 numbers into 8. The decoder rebuilds 312 numbers from those 8.

Eight numbers cannot store every detail. The network has to learn what normal heartbeats have in common. That is all it can rebuild.

Exercise 2. The first layer is there. You add 128 to 64, the bottleneck, and the way back. The decoder mirrors the encoder.

Why does the last layer have no ReLU? Our scaled features can be negative, and a ReLU can only give zero or more.

[switch to the notebook, then run the check cell. Move on at minute 28]
''')
s.pill('TYPE ALONG · EXERCISE 2')
s.text(1.11, 2.95, 3.6, .4, 'ENCODER', size=17, bold=True, align=CENTER)
s.text(5.1, 2.95, 3.6, .4, 'DECODER', size=17, bold=True, align=CENTER)
autoencoder(s, 1.4, 3.6, 7.0, 4.0)
s.text(1.11, 8.5, 7.7, 1.9, '**No labels:** the target is the input.\n**No ReLU at the end:** the features can be negative.', size=20, gap=12)
s.code(2, 9.3, 2.85, 11.6, size=20, skip=('print(', 'model = '))

s = d.blue('FOUR STEPS FOR EVERY BATCH', P, '''
[28:00] Now the loop. For every batch: compute the loss, reset the gradients, compute new gradients, step. You know these from session 1. New today: we do it batch by batch, and one pass over all batches is one epoch.

Exercise 3. Step 1 puts the model in training mode. Dropout and batch normalisation behave differently in training. This network has neither, but next week's networks do. Step 2: the loss compares the output with the input, xb and xb. There are no labels.

The order of reset, backward and step matters. If you forget the reset, the gradients pile up without an error message.

[switch to the notebook. There is one check cell for exercises 3 and 4]
''')
s.pill('TYPE ALONG · EXERCISE 3')
cx, cy = 4.65, 6.2
pos = [(cx, cy - 2.4), (cx + 2.3, cy), (cx, cy + 2.4), (cx - 2.3, cy)]
for k, label in enumerate(('LOSS', 'RESET', 'GRADIENTS', 'STEP')):
    (ax, ay), (bx, by) = pos[k], pos[(k + 1) % 4]
    s.line(ax + (bx - ax) * .28, ay + (by - ay) * .28, ax + (bx - ax) * .72, ay + (by - ay) * .72, arrow=True, weight=2)
for k, label in enumerate(('LOSS', 'RESET', 'GRADIENTS', 'STEP')):
    x, y = pos[k]
    s.box(x - 1.2, y - .42, 2.4, .84, label, size=17, fill=s.fg, bold=True)
s.text(cx - 1.0, cy - .4, 2.0, .9, '6 batches\nper epoch', size=16, align=CENTER, gap=0)
s.code(3, 8.7, 2.9, 12.2, size=22)
s.text(1.11, 9.95, 19.8, .5, '**One epoch** is one pass over the training data.', size=22)

s = d.grey('VALIDATION MEASURES, IT NEVER TRAINS', P, '''
[33:00] Exercise 4: the same loop without the learning. Three differences.

Step 1: inference_mode turns off gradient tracking. Written above the function, it covers everything inside. It is faster and needs less memory. Step 2: eval mode. Step 3: add up the losses. We multiply by the batch size, because the last batch can be smaller.

There is no backward and no step here. If you ever see them in a validation loop, you have found a bug.

[switch to the notebook, run the check cell, then start the 100 epochs]
''')
s.pill('TYPE ALONG · EXERCISE 4')
for i, (what, train, val) in enumerate([('', 'TRAINING', 'VALIDATION'), ('mode', 'model.train()', 'model.eval()'), ('gradients', 'yes', 'no'),
                                        ('weights change', 'yes', 'no'), ('data', 'shuffled', 'same order')]):
    y = 3.1 + i * 1.05
    s.text(1.11, y, 2.7, .9, what, size=17, anchor='middle')
    for x, value, col in ((3.9, train, 0), (6.7, val, 1)):
        s.box(x, y, 2.7, .9, value, size=16, fill=s.fg if i == 0 else None, bold=i == 0)
bottom = s.code(4, 10.1, 2.95, 10.8)
s.text(10.1, bottom + .5, 10.8, 1.4, 'No **backward()**, no **step()**.\nIf you see them in a validation loop, you have found a bug.', size=22, gap=12)

s = d.blue('TEN RECORDINGS ARE EASY TO MEMORISE', P, '''
[37:00] Before you look at your plot: will both losses end at the same value?

[let people answer, then run]

The training loss keeps falling, to about 0.05. The validation loss stops at about 0.4, after roughly 40 epochs. From then on, the network learns details of these ten recordings, not of normal hearts. This is overfitting.

The opposite is underfitting: both losses stay high. Then you need a larger network or more epochs. Always look at both curves before you change anything.

The remedy here is more data, or stopping earlier. That brings us to the upgrades.

[move on at minute 42]
''')
s.pill('RUN · SECTION 4')
s.line_chart(1.11, 2.8, 12.4, 7.3, {'training': list(enumerate(RESULTS['train_loss'], 1)), 'validation': list(enumerate(RESULTS['val_loss'], 1))},
             'epoch', 'loss', y_range=(0, 1, .2), x_range=(0, 100, 20), colours=[s.fg, ORANGE],
             alt='Training loss falls to 0.05 over 100 epochs. Validation loss levels off at 0.4 after about 40 epochs.')
s.text(14.3, 3.2, 6.6, 6, '**Both high:** underfitting. Larger network, more epochs.\n**Both fall, then level off:** good.\n**Only training falls:** overfitting. More data, or stop earlier.\nLook at **both curves** before you change anything.', size=23, gap=22)
s.source(RUN_NOTE)

# ------------------------------------------------------------------ part 3: upgrades
P = 'PART III'
s = d.grey('FIVE UPGRADES, A FEW LINES EACH', P, '''
[42:00] Part three. Your loop is correct. These five upgrades make it robust, and you will find them in most current research code.

On the left is the loop you wrote. On the right are the additions. Three concern the update: AdamW, a schedule for the learning rate, and clipping. Two concern the run: save the best model, and stop when nothing improves.

We add them one at a time. Go to section 5. The catch-up cell is there if you need it.
''')
s.live('fig-upgrades', 'ADD THE UPGRADES')
s.text(3.3, 2.75, 7, .4, 'YOUR LOOP', size=18, bold=True)
s.text(12.3, 2.75, 8, .4, 'UPGRADES', size=18, bold=True)
rows = [('forward and loss', ''), ('zero_grad()', ''), ('backward()', ''), ('', 'CLIP the gradients'), ('step()', 'ADAMW as the optimiser'),
        ('validation loss', ''), ('', 'SCHEDULE the learning rate'), ('', 'CHECKPOINT the best model'), ('', 'STOP EARLY')]
for i, (base, new) in enumerate(rows):
    y = 3.35 + i * .77
    if base:
        s.box(3.3, y, 7.0, .63, base, size=18, fill=s.fg)
    if new:
        s.box(12.3, y, 8.6, .63, new, size=18, fill=ORANGE, line=False, bold=True, colour=WHITE)
        s.line(12.25, y + .315, 10.4 if base else 6.9, y + .315, arrow=bool(base), colour=ORANGE, weight=2.5)
        if not base:
            s.box(6.68, y + .205, .22, .22, fill=ORANGE, line=False, shape=OVAL)
for a, b, label in ((0, 5, 'each\nbatch'), (5, 9, 'each\nepoch')):
    s.line(3.0, 3.35 + a * .77, 3.0, 3.35 + b * .77 - .14, weight=3)
    s.text(1.11, 3.35 + a * .77, 1.7, (b - a) * .77 - .14, label, size=18, align=CENTER, anchor='middle', gap=0)

s = d.blue('START SLOW, SPEED UP, SLOW DOWN', P, '''
[43:30] Exercise 5: the optimiser and the learning rate.

AdamW is Adam with weight decay: at every step it pulls the weights a little towards zero, which discourages memorising. It is the usual default today.

The schedule changes the step size during training. At the start the weights are random and gradients are unreliable, so we take small steps for five epochs. Then large steps. At the end, small steps again, to settle. The curve is half a cosine wave.

Steps 1 and 2 build the two parts, step 3 joins them: change over at epoch 5.

[switch to the notebook, then run the check cell, which plots the schedule]
''')
s.live('fig-learning-rate', 'SHAPE THE SCHEDULE')
s.pill('TYPE ALONG · EXERCISE 5')
rate = [(e, .001 * (.1 + .9 * e / 5) if e < 5 else .0005 * (1 + math.cos(math.pi * (e - 5) / 145))) for e in range(151)]
s.line_chart(1.11, 2.8, 6.3, 6.6, {'learning rate': [(e, v * 1000) for e, v in rate]}, 'epoch', 'learning rate (× 0.001)',
             y_range=(0, 1, .2), x_range=(0, 150, 50), colours=[ORANGE],
             alt='The learning rate rises for five epochs and then falls to zero along a cosine curve')
bottom = s.code(5, 7.8, 2.9, 13.1, skip=('model = ',))
s.text(7.8, bottom + .45, 13.1, 2.2, '**AdamW** pulls the weights towards zero at every step.\n**Warm-up** protects the random start. **Decay** lets it settle.', size=22, gap=14)
s.text(1.11, 9.7, 6.3, .5, 'warm-up, then cosine decay', size=18, align=CENTER)

s = d.grey('CLIP BETWEEN BACKWARD AND STEP', P, '''
[48:00] Exercise 6. One unusual batch can give a huge gradient, and one huge step can ruin hours of training. Clipping sets a speed limit: if the gradient is longer than the limit, it is shortened. The direction stays the same.

It is one line, and its place matters. After backward, because the gradients must exist. Before step, because step uses them.

You type the last three lines of the loop again, with the clip in the middle.

[switch to the notebook, then run the check cell]
''')
s.pill('TYPE ALONG · EXERCISE 6')
ox, oy = 2.6, 8.6
arc = [(ox + 2.6 * math.cos(a / 40 * math.pi / 2), oy - 2.6 * math.sin(a / 40 * math.pi / 2)) for a in range(41)]
s.curve(arc, weight=2)
s.line(ox, oy, ox + 4.6, oy - 4.6, arrow=True, weight=3, dash=True)
s.line(ox, oy, ox + 1.84, oy - 1.84, arrow=True, weight=6, colour=ORANGE)
s.text(4.6, 3.3, 3.9, .5, 'huge gradient', size=17)
s.text(4.9, 7.1, 2.8, .5, 'clipped', size=17, bold=True)
s.text(1.3, 5.45, 2.2, .5, 'limit', size=17)
s.text(1.11, 9.4, 7.3, .8, 'Same direction, **shorter step**.', size=21)
bottom = s.code(6, 8.7, 2.9, 12.2, size=21)
s.text(8.7, bottom + .3, 12.2, .9, '**After backward()**, when the gradients exist. **Before step()**, which uses them.', size=20)

s = d.blue('KEEP THE BEST MODEL, NOT THE LAST', P, '''
[51:00] Exercise 7: early stopping and checkpoints. This function is the full training run. It calls the two functions you wrote.

Step 1 moves the schedule. Step 2: when the validation loss is the lowest so far, remember it and reset the counter. Step 3: save the state to disk. The state holds the weights, the optimiser and the epoch, so you can continue after a crash. Step 4: otherwise, count one more epoch without improvement. After 20, stop.

[switch to the notebook. The check cell trains once with every upgrade]
''')
s.live('fig-early-stopping', 'CHANGE THE PATIENCE')
s.pill('TYPE ALONG · EXERCISE 7')
val = [.40 + .55 * math.exp(-e / 11) + .0016 * max(0, e - 48) + .004 * math.sin(e * 2.3) for e in range(71)]
val[50] = min(val) - .008
px, py = (lambda e: 1.5 + 6.0 * e / 75), (lambda v: 7.9 - 4.7 * (v - .35) / .62)
s.box(px(50), 3.2, px(70) - px(50), 4.7, fill=MID, line=False)
s.line(1.5, 3.1, 1.5, 7.9)
s.line(1.5, 7.9, 7.6, 7.9)
s.curve([(px(e), py(v)) for e, v in enumerate(val)], weight=3)
s.line(px(70), 3.1, px(70), 7.9, dash=True, weight=2)
s.box(px(50) - .15, py(val[50]) - .15, .3, .3, fill=ORANGE, line=False, shape=OVAL)
s.text(px(50), 3.35, px(70) - px(50), .8, '20\nepochs', size=15, align=CENTER, gap=0, colour=WHITE)
s.text(1.75, 3.1, 3.0, .4, 'validation loss', size=15)
s.text(5.6, 8.0, 2.0, .4, 'epoch', size=15)
s.text(1.11, 8.7, 6.8, 1.6, '**Orange:** save the model.\n**Dashed line:** stop, and load the saved model.', size=20, gap=10)
s.code(7, 8.3, 2.75, 12.6, size=16, skip=('history[', '    history = '))

s = d.grey('SMALL DATA, SMALL DIFFERENCES', P, '''
[55:30] Which upgrade helped most? The next cell trains four times, with the same starting weights and the same batches. Predict: how much lower is the validation loss with all upgrades?

[run the comparison: well under a minute]

All four end at about 0.40. That is not a mistake. With ten recordings, the data sets the limit, not the optimiser. For large networks and long runs these upgrades matter much more, and they cost you nothing.

Two lessons. Compare on the validation set, never on the test set. And one run per setting is weak evidence: the take-home part repeats it with five seeds.

[run the cell that loads the best model]

[57:00] If you have a GPU, run the mixed-precision cell. It does most of the calculation with 16-bit numbers. On a large network that saves time and memory. If we are late, skip it.
''')
s.pill('RUN · SECTION 5')
for i, name in enumerate(('Adam', '+ weight decay', '+ schedule', '+ clipping')):
    y = 3.1 + i * 1.25
    s.text(1.11, y, 3.9, .9, name, size=20, anchor='middle')
    s.box(5.1, y + .1, 5.2, .7, fill=s.fg, line=False)
s.text(10.7, 3.1, 1.8, 4.65, '≈ 0.40\neach', size=24, bold=True, anchor='middle')
s.text(1.11, 8.4, 11.2, 1.5, 'Best validation loss of four strategies: same starting weights, same batches.', size=19)
s.text(13.3, 3.1, 7.6, 6.5, '**The data sets the limit** here, not the optimiser.\nThe upgrades pay off on **large networks and long runs**.\nCompare on the **validation set**, never on the test set.\n**With a GPU:** run the mixed-precision cell. 16-bit numbers save time and memory.', size=23, gap=22)
s.source(RUN_NOTE)

# ------------------------------------------------------------------ part 4: alarm
P = 'PART IV'
s = d.divider('PART IV:', 'RAISE THE ALARM', 'The network has never seen an abnormal heart. Now it does.', P, '''
[58:30] Part four. Go to section 6 and run the first cell. It shows the input, the reconstruction and the error for a normal segment and for a murmur. Dark means a small error.
''')
wave = utils.data.load_heart_sample('atrial_fibrillation')[0]   # an irregular rhythm
wave = wave / np.abs(wave).max()
waveform(s, 14.6, 4.0, 6.3, 4.4, seconds=4, colour=ORANGE)

s = d.grey('NORMAL DATA SETS THE THRESHOLD', P, '''
[60:00] Every segment gets one number: the reconstruction error. Where do we draw the line?

We cannot use abnormal sounds to decide, because in practice we do not have them. So we use the normal validation segments, and choose the value that 95 percent of them stay below. By design, about 5 percent of normal segments cause a false alarm.

There are four outcomes. Left of the line, a normal heart is correct and an abnormal one is missed. Right of the line, a normal heart is a false alarm and an abnormal one is caught.

Exercise 8. Step 1: dim=1 averages over the 312 features, so one error per segment is left. Remember session 1: the dimension you name disappears.

[switch to the notebook, then run the check cell. Stop before the results cell]
''')
s.pill('TYPE ALONG · EXERCISE 8')
fx, base = (lambda v: 1.11 + 8.0 * v), 7.0
xs = [i / 100 for i in range(101)]
s.curve([(fx(.43), base), *((fx(v), base - bell(.27, .085, 3.4, v)) for v in xs if v >= .43), (fx(1), base)], colour=ORANGE, fill=ORANGE, closed=True, weight=.5)
s.curve([(fx(v), base - bell(.27, .085, 3.4, v)) for v in xs], weight=3)
s.curve([(fx(v), base - bell(.62, .15, 2.5, v)) for v in xs], weight=3, colour=ORANGE)
s.line(fx(0), base, fx(1), base)
s.line(fx(.43), 3.0, fx(.43), base + .15, dash=True, weight=2.5)
s.text(fx(.45), 2.9, 3.5, .4, 'threshold', size=17, bold=True)
s.text(1.11, 3.1, 2.2, .4, 'normal', size=17, bold=True)
s.text(fx(.76), 4.6, 2.2, .4, 'abnormal', size=17, bold=True)
s.text(1.11, 7.2, 8.0, .4, 'reconstruction error', size=15, align=CENTER)
for x, head, body in ((1.11, 'NO ALARM', 'normal: **correct**\nabnormal: **missed**'), (5.3, 'ALARM', 'normal: **false alarm**\nabnormal: **caught**')):
    s.box(x, 7.95, 3.9, 1.95)
    s.text(x + .2, 8.1, 3.6, .4, head, size=16, bold=True)
    s.text(x + .2, 8.65, 3.6, 1.1, body, size=16, gap=4)
bottom = s.code(8, 9.7, 2.9, 11.2, skip=('print(',))
s.text(9.7, bottom + .4, 11.2, 1, '**One error per segment:** average over the features, dim=1.', size=20)

d.question('"We designed for 5% false alarms. What will we get on normal hearts from a new collection?"', P, '''
[65:00] Decide before you run the cell. Hands up: less than 5 percent? About 5 percent? Much more?

The test recordings come from a different collection: heart sounds recorded on their own. The training sounds were recorded for mixing with lung sounds.

[now run the results cell]
''')

s = d.grey('ONE NORMAL HEART SOUND IN THREE FLAGGED', P, '''
[66:00] In our run, the detector caught about 86 percent of the abnormal segments, without ever seeing one in training. That is impressive.

But 35 percent of the normal segments also raised an alarm. We designed for 5. Why? Two reasons. Domain shift: the new recordings are different from the training ones. And small numbers: the threshold comes from three recordings.

Now think about a clinic where 5 percent of hearts are abnormal. With these rates, only about one alarm in nine is correct.

Precision here is high only because four out of five test segments are abnormal. Always ask how common the condition is.

[run the PCA cell]

[68:30] PCA is a classical method, also with 8 numbers per segment. Compare the two rows. If the simple method is as good, use the simple method. And read the column per recording: nine segments of one recording are not nine independent tests.
''')
s.live('fig-alarm', 'MOVE THE THRESHOLD')
s.pill('RUN · SECTION 6')
hist = RESULTS['histogram']
x0, base, bw, unit = 1.6, 9.0, .27, .17
for k, (name, colour) in enumerate((('abnormal', ORANGE), ('normal', s.fg))):
    for i, n in enumerate(hist[name]):
        if n:
            s.box(x0 + i * bw, base - n * unit, bw * (1 if k == 0 else .62), n * unit, fill=colour, line=False)
s.line(x0, base, x0 + 40 * bw, base)
xt = x0 + hist['threshold'] / hist['bin_width'] * bw
s.line(xt, 3.1, xt, base, dash=True, weight=2.5)
s.text(xt + .15, 2.95, 3, .4, 'threshold', size=17, bold=True)
for v in range(5):
    s.text(x0 + v / hist['bin_width'] * bw - .5, base + .08, 1, .4, str(v), size=15, align=CENTER)
s.text(x0, base + .5, 40 * bw, .4, 'reconstruction error of the test segments', size=15, align=CENTER)
for i, (colour, name) in enumerate(((s.fg, 'normal'), (ORANGE, 'abnormal'))):
    s.box(9.0, 3.6 + i * .55, .35, .3, fill=colour, line=False)
    s.text(9.5, 3.55 + i * .55, 3, .4, name, size=17)
for i, (number, words) in enumerate((('86%', 'of abnormal segments caught, with no abnormal training data'),
                                     ('35%', 'false alarms on normal segments. We designed for 5%'),
                                     ('11%', 'of alarms would be correct if 5% of hearts were abnormal'))):
    y = 2.9 + i * 2.3
    s.text(13.4, y, 3.2, 1.3, number, size=54)
    s.text(15.9, y + .1, 5.0, 1.7, words, size=19)
s.source(RUN_NOTE)

s = d.blue('READ YOUR RESULTS LIKE A REVIEWER', P, '''
[70:00] [run the last cell] The average hides a lot. Late systolic murmurs and the third heart sound are caught every time. Mid systolic murmurs only a third of the time, no more often than normal sounds. Always report results per class.

Four questions that a good reviewer asks, and that you can ask about any paper. How was the data split? What does a simple baseline give? What happens on data from somewhere else? How many independent samples are there?

And this is a manikin dataset. It is a starting point, not a clinical tool.
''')
s.pill('RUN · SECTION 6')
types = sorted(RESULTS['flagged_by_type'].items(), key=lambda kv: -kv[1])
s.text(1.11, 2.75, 11, .4, 'FRACTION OF SEGMENTS THAT RAISE AN ALARM', size=17, bold=True)
for i, (name, v) in enumerate(types):
    y = 3.4 + i * .65
    s.text(1.11, y, 4.8, .5, name, size=16, anchor='middle')
    s.box(6.0, y, 4.8 * v, .47, fill=s.fg if name == 'Normal' else ORANGE, line=False)
    s.text(6.15 + 4.8 * v, y, 1.2, .5, f'{v:.0%}', size=16, anchor='middle')
s.text(13.2, 2.75, 7.7, .4, 'FOUR QUESTIONS', size=17, bold=True)
s.text(13.2, 3.4, 7.7, 6.5, '- **Split:** by recording, or by segment?\n- **Baseline:** is it better than PCA?\n- **New data:** does it work on another collection?\n- **Sample size:** how many independent recordings?', size=23, gap=24)
s.source(RUN_NOTE)

# ------------------------------------------------------------------ close
P = 'CLOSE'
s = d.grey('TAKE THIS HOME', P, '''
[72:30] You have written a complete training loop, with everything that current research code uses. From next week we call it with one function, utils.ml.train_model. Now you know what is inside.

The take-home part shows how much a leaking split changes the result, and has a template for your own data.

After the break: AI-assisted coding. An assistant has written a training script with six bugs. After today, you can find them.

Any questions? [finish by minute 75]
''')
s.text(1.11, 3.0, 10.8, .5, 'TODAY YOU', size=20, bold=True)
s.text(1.11, 3.75, 10.8, 5, '- **Split** by recording, and scaled without leaking\n- **Wrote** a training and a validation loop\n- **Added** five upgrades, one at a time\n- **Tested** an alarm, and questioned the result', size=25, gap=22)
s.text(13.2, 3.0, 7.7, .5, 'IN THE TAKE-HOME PART', size=20, bold=True)
s.text(13.2, 3.75, 7.7, 5, '- The packaged loop, for your own data\n- What leakage does to the loss\n- The full GPU training step\n- Four checks when training breaks\n- MFCCs, loss functions, weight initialisation', size=22, gap=14)
s.line(1.11, 8.6, 20.91, 8.6, weight=1)
s.text(1.11, 8.95, 19.8, .8, '**Next, session 4, after the break:** AI-assisted coding. Find the bugs in a training script.', size=22)

d.save()
