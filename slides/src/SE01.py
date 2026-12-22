"""Session 1: PyTorch through real data. Run this file to rebuild slides/SE01.pptx."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import torch  # noqa: E402

import utils  # noqa: E402
from deck import MONO, CENTER, DARK, MID, ORANGE, OVAL, ROUNDED, WHITE, Deck  # noqa: E402

ASSETS = Path(__file__).parent / 'assets'
STEEL = ASSETS / 'steel_strip.png'
d = Deck('SE01')

# ------------------------------------------------------------------ data for the native charts and drawings
wave_np, sr = utils.data.load_heart_sample('normal')
wave = torch.from_numpy(wave_np)
wave = wave / wave.abs().max()
rms = wave.unfold(0, 200, 100).pow(2).mean(dim=1).sqrt()


def waveform(s, x, y, w, h, start=0.0, seconds=3.0, n=260, **style):
    """Draw part of the heart sound as a native line, keeping the peaks."""
    part = wave[int(start * sr):int((start + seconds) * sr)]
    chunks = part[:len(part) // n * n].reshape(n, -1)
    pts = []
    for i, c in enumerate(chunks):
        px = x + w * i / (n - 1)
        pts += [(px, y + h / 2 - h / 2 * c.max().item()), (px, y + h / 2 - h / 2 * c.min().item())]
    s.curve(pts, **{'weight': 1.25, **style})


def grid(s, x, y, rows, cols, cell, fill=None, **kw):
    for r in range(rows):
        for c in range(cols):
            s.box(x + c * cell, y + r * cell, cell, cell, fill=fill, weight=.75, **kw)


# ------------------------------------------------------------------ opening
s = d.slide('Session title', 'SESSION 01', details='FSE DL WORKSHOP      BY DR CORONA-LOPEZ',
            subtitle='PYTORCH THROUGH\nREAL DATA',
            faculty='FACULTY OF SCIENCE AND ENGINEERING      UNIVERSITY OF MANCHESTER', notes='''
[00:00] Welcome to session one. By the end of the hour you will have measured a heart rate, learned a drag coefficient from noisy data, and built the data pipeline that every later session uses.

Everyone should have the SE01 notebook open in Colab, with the setup cells run.
''')
s.picture(ASSETS / 'tensors_title.png', 11.9, 3.9, w=9.6, alt='Blocks of numbers stacked into a three-dimensional tensor')

s = d.grey('ONE HOUR, FOUR DATASETS, ONE OBJECT', 'INTRODUCTION', '''
[00:30] Here is the hour. An image, a signal, a physical model and a table. In PyTorch all four become the same object, a tensor. At the end we move it to a GPU.

We work in three modes. When you see TYPE ALONG, I type and you type with me: the notebook gives you numbered steps. RUN cells are ready-made: predict the output first, then run. Take-home cells are below the line at the end of the notebook. We do not run those today.

If you fall behind, open the solution under the exercise, or jump to the section we are on. The sections do not depend on each other.
''')
s.flow(1.11, 3.2, 19.8, ['IMAGE\nsteel defect', 'SIGNAL\nheart sound', 'MODEL\naerodynamic drag', 'TABLE\nparticle collisions', 'GPU\nmove it all'], h=1.7, size=20)
for i, (head, body) in enumerate([
        ('TYPE', 'We write this together, line by line. Numbered steps in the notebook, then a check cell.'),
        ('RUN', 'Ready-made code. Predict the output, run the cell, compare.'),
        ('TAKE-HOME', 'Extra depth at the end of the notebook. Not today.')]):
    s.card(1.11 + i * 6.75, 5.6, 6.3, 3.7, head, body, size=21)
s.text(1.11, 9.75, 19.8, .6, '**Fell behind?** Open the solution under the exercise, or jump to the section we are on.', size=21)

s = d.blue('MODELS THAT LEARN THE RULES', 'INTRODUCTION', '''
[01:15] One picture of what deep learning is. In classical programming you write the rules, and the computer turns data into answers. In machine learning you supply data and answers, and training finds the rules. Deep learning does this with many layers of simple functions.

Why PyTorch? It runs like normal Python, so you can print and debug anything. It computes derivatives for you. It runs on GPUs. And it is the framework you will meet in most research code.
''')
for y, head, inputs, middle, out in ((3.1, 'CLASSICAL PROGRAMMING', ('RULES', 'DATA'), 'PROGRAM', 'ANSWERS'),
                                     (6.35, 'MACHINE LEARNING', ('ANSWERS', 'DATA'), 'TRAINING', 'RULES')):
    s.text(1.11, y, 11, .4, head, size=18, bold=True)
    for k, label in enumerate(inputs):
        s.box(1.11, y + .6 + k * 1.05, 3.0, .85, label, size=18)
        s.line(4.17, y + 1.02 + k * 1.05, 4.95, y + 1.55, arrow=True)
    s.box(5.0, y + 1.0, 3.2, 1.1, middle, size=18, fill=s.fg)
    s.line(8.26, y + 1.55, 9.14, y + 1.55, arrow=True)
    s.box(9.2, y + 1.1, 3.0, .9, out, size=18)
s.text(13.6, 3.1, 7.3, .4, 'WHY PYTORCH', size=20, bold=True)
s.text(13.6, 3.8, 7.3, 5, '- **Runs like Python:** print and debug anything\n- **Autograd:** exact derivatives, for free\n- **GPUs:** the same code, many times faster\n- **Research code:** most new papers and models use it', size=24, gap=20)

s = d.grey('THIS NETWORK HAS NEVER SEEN STEEL', 'INTRODUCTION', '''
[02:00] Section 1 of the notebook. Before I run it: this network was trained on everyday photos, cats, cars and mugs. We show it 60 images of steel defects, ten of each type. Will it separate them?

[run the cell]

Each point is one image. Nobody told the network about steel, and most defect types still form groups. It is not perfect: crazing and rolled-in scale overlap on this map. This is why transfer learning works, and we use it on day 2. You will be able to write this cell yourself by the end of day 2.
''')
s.pill('RUN · SECTION 1')
s.flow(1.11, 3.1, 9.2, ['60 STEEL\nIMAGES', 'RESNET-18', '512\nFEATURES', '2-D MAP'], h=1.3, size=15, gap=.45)
s.text(1.11, 5.0, 9.2, 4.5, 'Trained on everyday photos. **No steel, no defects.**\nWe drop its last layer and look at the 512 numbers it computes for each image.\nMost defect types **form their own group**.\nBy the end of day 2, every line of this cell will make sense.', size=23, gap=16)
s.box(11.2, 2.95, 9.7, 7.0, fill=WHITE, line=False)
s.picture(ASSETS / 'neu_pca.png', 11.4, 3.1, w=9.3, alt='Scatter plot of 60 steel-defect images. Most defect types form groups; crazing and rolled-in scale overlap.')
s.source('Data: NEU surface defect database, Northeastern University.')

s = d.blue('EVERY DATASET BECOMES A TENSOR', 'INTRODUCTION', '''
[03:15] A tensor is a grid of numbers with any number of dimensions. The shape tells you what the data is.

An image is height by width. A signal is one long row. A table is events by features. Once your data is a tensor, the same tools work on all of them. When you bring your own data, the first question is always: what is its shape?
''')
for i, (head, shape, words) in enumerate([('IMAGE', '(200, 200)', 'height, width'), ('SIGNAL', '(60000,)', 'samples'),
                                          ('TABLE', '(10000, 30)', 'events, features')]):
    x = 1.11 + i * 6.9
    s.text(x, 3.0, 6, .5, head, size=20, bold=True)
    s.text(x, 7.55, 6, .9, shape, size=38)
    s.text(x, 8.5, 6, .5, words, size=20)
s.picture(STEEL, 1.11, 3.75, h=3.3, alt='Grayscale image of a scratched steel strip')
waveform(s, 8.01, 3.9, 5.6, 3.0)
grid(s, 14.91, 3.75, 6, 11, .53)
s.box(14.91, 3.75, .53 * 11, .53, fill=s.fg, weight=.75)
s.text(1.11, 9.45, 19.8, .6, 'With your own data, ask first: **what is its shape?**', size=22)

# ------------------------------------------------------------------ part 1: image
P = 'PART I'
d.divider('PART I:', 'AN IMAGE IS A TENSOR', 'Crop it, normalise it, and give it the shape that a network expects.', P, '''
[04:00] Part one: an image. Go to section 2 of the notebook and run the first cell. It loads one photo of a scratched steel strip as a tensor of 200 by 200 numbers, between 0 and 255.
''').picture(STEEL, 15.0, 2.4, w=5.9, alt='Grayscale image of a scratched steel strip')

s = d.grey('SLICING IS CROPPING', P, '''
[05:30] Exercise 1. Type with me.

Step 1: rows first, then columns. The end of a slice is not included, so 40 to 160 gives rows 40 to 159, which is 120 rows.

Step 2: one line. The mean is a single number, and PyTorch subtracts it from all 40,000 pixels. That is broadcasting. Networks train much better on normalised inputs.

Step 3: print the shapes. Make this a habit: most errors in deep learning are shape errors.

[switch to the notebook, then run the check cell]
''')
s.pill('TYPE ALONG · EXERCISE 1')
side = 5.6
s.picture(STEEL, 1.6, 3.35, w=side, alt='Scratched steel strip with the crop marked')
s.box(1.6 + side * .1, 3.35 + side * .2, side * .8, side * .6, line=ORANGE, weight=3.5)
s.text(1.6, 2.85, side, .4, 'img  (200, 200)', size=16, align=CENTER)
s.text(1.6, 9.1, side, .4, 'columns 20 to 179', size=15, align=CENTER)
s.text(7.4, 5.6, 1.7, 1.2, 'rows\n40 to 159', size=15, gap=0)
bottom = s.code(1, 9.6, 3.0, 11.3)
s.text(9.6, bottom + .5, 11.3, 3, '**Rows first, then columns.** The end of a slice is not included.\n**Broadcasting:** one number is subtracted from 40,000 pixels.\n**Print the shape** after every step.', size=24, gap=16)

d.question('"A batch of 32 grayscale images, each 200 × 200 pixels. What is its shape?"', P, '''
[10:30] Decide before I move on. Write it down, or tell your neighbour.

[give the room 30 seconds]

Most people say 32, 200, 200. That is close, but one dimension is missing: the channels. A colour image has three, a grayscale image has one. The answer is 32, 1, 200, 200. The next slide shows why.
''')

s = d.grey('NETWORKS EXPECT FOUR DIMENSIONS', P, '''
[11:30] The answer is (32, 1, 200, 200): batch, channels, height, width.

Our image has only two dimensions. unsqueeze adds a dimension of size one. We use it twice: once for the channel, once for the batch. No pixel changes, only the shape.

Exercise 2. Steps 1 and 2 climb the ladder. Step 3 stacks the image and its mirror image into a batch of two. Step 4 adds the channel dimension, this time in position 1, because position 0 is already the batch.

[switch to the notebook, then run the check cell. Move on at minute 19]
''')
s.live('fig-shapes', 'BUILD A BATCH')
s.pill('TYPE ALONG · EXERCISE 2')
for i, (shape, words) in enumerate([('(200, 200)', 'height, width'), ('(1, 200, 200)', '+ channel'),
                                    ('(1, 1, 200, 200)', '+ batch')]):
    y = 7.3 - i * 2.0
    s.box(1.11, y, 5.2, 1.3, shape, size=22, fill=s.fg if i == 2 else None)
    s.text(6.6, y, 2.4, 1.3, words, size=17, anchor='middle')
    if i:
        s.line(3.71, y + 1.97, 3.71, y + 1.35, arrow=True)
        s.text(3.95, y + 1.45, 3.5, .4, 'unsqueeze(0)', size=15)
s.text(1.11, 9.1, 8.0, 1, '**Batch, channels, height, width.**\nThe pixels stay the same. Only the shape changes.', size=19, gap=6)
bottom = s.code(2, 9.6, 3.0, 11.3)
s.text(9.6, bottom + .5, 11.3, 1.8, '**unsqueeze** adds a dimension of size 1.\n**stack** joins tensors along a new dimension.', size=23, gap=14)

# ------------------------------------------------------------------ part 2: signal
P = 'PART II'
s = d.divider('PART II:', 'A SIGNAL IS A TENSOR', 'Fifteen seconds of a heart, recorded with a digital stethoscope. What is the heart rate?', P, '''
[19:00] Part two: a signal. Run the first cell of section 3 and listen. You hear lub, dub, lub, dub.

This recording is 60,000 numbers in one row. Can we measure the heart rate with tensor operations only?

The recording comes from a clinical training manikin, not from a patient.
''')
waveform(s, 14.6, 4.0, 6.3, 4.4, seconds=2.5)

s = d.grey('UNFOLD TURNS A SIGNAL INTO A TABLE', P, '''
[21:00] The raw signal wiggles too fast to count beats. We want its loudness over time, so we cut it into short frames.

unfold slides a window along the signal. Each window becomes one row. With 50 millisecond frames and half a frame between them, 60,000 samples become 599 rows of 200 samples.

Now a question for the next step: we want one loudness value per frame, so one value per row. Do we average over dim 0 or dim 1?

[let people answer]

dim 1: we average along the samples, and the rows survive. The dimension you name is the one that disappears.
''')
beat = rms[:200].argmax().item() * 100 / sr - .12              # start just before a loud beat
waveform(s, 1.11, 2.75, 19.8, 2.2, seconds=.3, start=beat, n=300)
fw = 19.8 / 6                                                 # 50 ms on a 300 ms axis
for i in range(4):
    x = 1.11 + i * fw / 2
    s.box(x, 5.2 + i * .42, fw, .34, f'frame {i}', size=12, fill=s.fg if i % 2 == 0 else MID, line=False, colour=WHITE)
s.line(1.11 + fw / 2, 5.05, 1.11 + fw / 2, 7.0, dash=True)
s.text(9.8, 5.35, 10, 1.4, '**Frame:** 200 samples, 50 ms\n**Step:** 100 samples, so neighbours overlap by half', size=21, gap=8)
for r in range(5):
    for c in range(12):
        s.box(1.11 + c * .55, 7.35 + r * .48, .55, .48, weight=.75)
s.text(1.11, 9.85, 6.6, .4, 'frames  (599, 200)', size=17, align=CENTER)
s.line(8.0, 8.55, 9.9, 8.55, arrow=True, weight=2.5)
s.text(7.75, 7.55, 2.5, .8, 'mean over\ndim=1', size=15, align=CENTER, gap=0)
for r in range(5):
    s.box(10.2, 7.35 + r * .48, .55, .48, fill=s.fg, weight=.75)
s.text(9.3, 9.85, 2.4, .4, 'rms  (599,)', size=17, align=CENTER)
s.text(12.6, 7.6, 8.3, 2, '**The dimension you name disappears.**\nAverage over the samples (dim=1), and one value per frame is left.', size=23)

s = d.blue('ONE LOUDNESS VALUE PER FRAME', P, '''
[23:00] Exercise 3. Type with me.

Step 1: sr is samples per second, so 50 milliseconds is 0.05 times sr. int, because we need a whole number. Step 2: two slashes divide and round down. Step 3: unfold, along dimension 0. Step 4: square, mean over dim 1, square root. That is the root mean square, the standard measure of loudness.

[switch to the notebook, run the check cell, then run the heart-rate cell]

[28:30] The chart shows the first six seconds. The tallest peaks are heartbeats, with smaller ones for the second heart sound. The Fourier transform finds the strongest frequency: 1.2 beats per second, 72 beats per minute.
''')
s.live('fig-heart-rate', 'MEASURE A HEART RATE')
s.pill('TYPE ALONG · EXERCISE 3')
bottom = s.code(3, 1.11, 3.0, 10.7)
s.text(1.11, bottom + .5, 5.0, 1.5, '72', size=96)
s.text(3.9, bottom + 1.0, 7.4, 1.4, 'beats per minute, from the strongest frequency of this curve (1.2 Hz)', size=22)
s.line_chart(12.2, 2.9, 8.7, 6.9, {'loudness': [(i / 40, v.item()) for i, v in enumerate(rms[:240])]},
             'time [s]', 'loudness (RMS)', x_range=(0, 6, 1), alt='Loudness of the heart sound over six seconds, with a peak at each heartbeat')
s.source('Data: HLS-CMDS, Torabi et al., 2025 (CC BY 4.0). Recorded on a clinical manikin.')

# ------------------------------------------------------------------ part 3: autograd
P = 'PART III'
s = d.divider('PART III:', 'DERIVATIVES FOR FREE', 'Training a network means asking one question millions of times: which way is downhill?', P, '''
[31:00] Part three is the most important part of today. Autograd computes derivatives of any calculation you write. That is what makes training possible.

We start with physics you know: the drag on a cyclist.
''')
xs = [i / 40 for i in range(41)]
s.curve([(14.6 + 6.3 * t, 3.2 + 5.2 * (1 - (2 * t - 1.1) ** 2 / 1.25)) for t in xs], weight=3)
t0 = .12
px, py = 14.6 + 6.3 * t0, 3.2 + 5.2 * (1 - (2 * t0 - 1.1) ** 2 / 1.25)
for t1 in (.12, .24, .36, .46):
    qx, qy = 14.6 + 6.3 * t1, 3.2 + 5.2 * (1 - (2 * t1 - 1.1) ** 2 / 1.25)
    s.box(qx - .16, qy - .16, .32, .32, fill=ORANGE, line=False, shape=OVAL)

d.question('"A cyclist rides at 10 m/s. One more metre per second costs how much extra drag: 0.5, 5 or 50 newtons?"', P, '''
[31:45] Decide. Hands up for 0.5. For 5. For 50.

[do not give the answer yet: the notebook will]

You could differentiate the drag formula by hand. For a network with a million parameters you could not. So we let PyTorch do it.
''')

s = d.grey('AUTOGRAD RECORDS, THEN WALKS BACK', P, '''
[32:30] When a tensor has requires_grad=True, PyTorch records every operation on it. This picture is the record: speed, squared, times a constant, gives drag.

Calling backward walks the same path in the other direction and multiplies the derivatives together. That is the chain rule. The result is stored on the input, in v.grad.

Exercise 4. Type with me.

[switch to the notebook, then run the check cell]

[36:00] 5.51 newtons for each extra metre per second. The answer was 5, and it matches the derivative by hand: rho times v times C_D times A.
''')
s.live('fig-autograd', 'FOLLOW THE SLOPE')
s.pill('TYPE ALONG · EXERCISE 4')
labels = [('v = 10', 'speed'), ('v² = 100', 'square'), ('F = 27.6 N', '× ½ ρ C_D A')]
for i, (a, b) in enumerate(labels):
    x = 1.11 + i * 7.4
    s.box(x, 3.6, 5.0, 1.5, a, size=26, fill=s.fg if i == 2 else None)
    s.text(x, 3.05, 5.0, .4, b, size=16, align=CENTER, font=MONO)
for i, back in enumerate(('× 2v = 20', '× 0.276')):
    x = 1.11 + i * 7.4 + 5.0
    s.line(x + .1, 4.05, x + 2.3, 4.05, arrow=True, weight=2.5)
    s.line(x + 2.3, 4.7, x + .1, 4.7, arrow=True, weight=2.5, colour=ORANGE)
    s.text(x - .3, 4.85, 3.0, .4, back, size=15, align=CENTER)
s.text(1.11, 5.35, 5.0, .5, 'v.grad = 5.51', size=22, bold=True, align=CENTER)
s.text(8.51, 5.35, 12.4, .5, 'Forward: compute the drag.  Backward: multiply the derivatives.', size=19)
s.code(4, 1.11, 6.3, 11.3, size=23)
s.text(13.0, 6.5, 7.9, 3.2, '**requires_grad** starts the recording.\n**backward()** walks back through it.\n**v.grad** holds the answer.', size=24, gap=20)

s = d.blue('FIVE STEPS THAT TRAIN EVERYTHING', P, '''
[37:00] Now we turn the problem around. We have 20 noisy wind-tunnel measurements and we do not know the drag coefficient. We start from a bad guess, 0.1, and let the gradient improve it.

Five steps. Predict. Measure the error. Compute the gradient. Step downhill. Reset the gradient. Remember this loop: it trains the networks in sessions 2, 3, 5 and 6.

Exercise 5. Type with me. The code around the steps is already there.

Two details. torch.no_grad, because the update itself must not be recorded. And zero_, because PyTorch adds new gradients to the old ones. If you forget the reset, the steps go wrong and there is no error message.

[switch to the notebook, then run the check cell. The estimate is close to 0.82, not equal, because the data is noisy]
''')
s.pill('TYPE ALONG · EXERCISE 5')
cx, cy, R = 4.7, 6.3, 2.4
steps = ['PREDICT', 'ERROR', 'GRADIENT', 'STEP', 'RESET']
pos = [(cx + 1.05 * R * math.sin(2 * math.pi * k / 5), cy - R * math.cos(2 * math.pi * k / 5)) for k in range(5)]
for k in range(5):
    (ax, ay), (bx, by) = pos[k], pos[(k + 1) % 5]
    L = math.hypot(bx - ax, by - ay)
    # leave room for the boxes at both ends of the arrow
    trim = .36 if k in (0, 4) else (.44 if k == 2 else .24)
    s.line(ax + (bx - ax) * trim, ay + (by - ay) * trim, bx - (bx - ax) * trim, by - (by - ay) * trim, arrow=True, weight=2)
for k, (x, y) in enumerate(pos):
    s.box(x - 1.15, y - .42, 2.3, .84, f'{k + 1} {steps[k]}', size=16, fill=s.fg, bold=True)
s.text(cx - 1.2, cy - .25, 2.4, .6, '200 times', size=17, align=CENTER)
s.code(5, 8.7, 2.85, 12.2, size=21, skip=('print(', 'plot_fit'))
s.text(1.11, 10.0, 19, .5, 'Forget step 5 and the gradients pile up, **with no error message**.', size=22)

rho, A = 1.225, .5
torch.manual_seed(42)
v = torch.linspace(5, 25, 20)
F = .5 * rho * v ** 2 * .82 * A * (1 + .05 * torch.randn(20))


def fit(lr, n=21):
    c, out = .1, []
    for i in range(n):
        out.append((i, c))
        if abs(c) > 3:
            break
        c -= lr * (2 * (.5 * rho * v ** 2 * c * A - F) * .5 * rho * v ** 2 * A).mean().item()
    return out


s = d.grey('THE LEARNING RATE SETS THE STEP SIZE', P, '''
[42:00] Change the learning rate in the cell and run it again. Predict what will happen first.

One in a million: the right direction, but it crawls. One in a hundred thousand: it settles near 0.82 within about 20 steps. Two in ten thousand: every step overshoots by more than the last one, and the estimate explodes.

This is the first setting to check when your own training goes wrong. Session 3 shows how to change it during training.

[move on at minute 45]
''')
s.live('fig-gradient-descent', 'CHANGE THE LEARNING RATE')
s.pill('CHANGE ME · EXERCISE 5')
s.line_chart(1.11, 2.8, 12.6, 7.4, {'1e-6: too small': fit(1e-6), '1e-5: good': fit(1e-5), '2e-4: too large': fit(2e-4)},
             'step', 'estimate of C_D', y_range=(0, 1.2, .2), x_range=(0, 20, 5), colours=[MID, s.fg, ORANGE],
             alt='Three runs of gradient descent. The small rate is slow, the middle one settles at 0.82 and the large one leaves the chart.')
s.text(14.5, 3.3, 6.4, 6, '**Too small:** the right direction, but slow.\n**Good:** close to the true value, 0.82, in about 20 steps.\n**Too large:** each step overshoots by more than the last. The estimate explodes.\nWhen your training fails, **check this number first**.', size=23, gap=20)

# ------------------------------------------------------------------ part 4: table
P = 'PART IV'
s = d.divider('PART IV:', 'A TABLE IS A TENSOR', 'Ten thousand particle collisions, 30 measurements each, and gaps in seven rows out of ten.', P, '''
[45:00] Part four: a table. Run the first cell of section 5. It loads 10,000 simulated collisions from the ATLAS detector at CERN.

Look at the output. More than 7,000 rows contain the number -999. That is not a measurement. It means missing. Real research files are full of these codes, and a network would treat -999 as a real value.

We fill the gaps with the median. But notice the order: split first, then compute the medians from the training rows only. Otherwise information about the test rows leaks into training.
''')
grid(s, 15.2, 2.5, 13, 9, .6)
for r, c in ((0, 3), (1, 6), (2, 3), (4, 1), (4, 6), (5, 3), (7, 6), (8, 3), (8, 7), (10, 1), (11, 6), (12, 3)):
    s.box(15.2 + c * .6, 2.5 + r * .6, .6, .6, fill=ORANGE, weight=.75)

s = d.grey('DATASET ANSWERS, DATALOADER BATCHES', P, '''
[47:30] A Dataset answers two questions: how many samples, and give me sample i. A DataLoader asks those questions for you, in random order, and packs the answers into batches.

Exercise 6. Type with me. Step 1 copies the line above it with a different column. Steps 2 and 3 are the two answers. Steps 4 and 5 create the loader and take one batch.

8,000 events in batches of 256 gives 32 batches. The last one is smaller.

Only the loading code changes for your own data. The template in the take-home section shows a version for files on disk.

[switch to the notebook, then run the check cell. Move on at minute 55]
''')
s.live('fig-batches', 'CHANGE THE BATCH SIZE')
s.pill('TYPE ALONG · EXERCISE 6')
s.text(1.11, 2.75, 5, .4, 'TRAINING TABLE', size=15, bold=True)
grid(s, 1.11, 3.25, 7, 6, .42)
for r in (1, 3, 6):
    s.box(1.11, 3.25 + r * .42, .42 * 6, .42, fill=ORANGE, weight=.75)
s.line(3.75, 4.7, 4.55, 4.7, arrow=True, weight=2)
s.box(4.6, 3.55, 2.9, 2.3, '**Dataset**\nhow many?\ngive me i', size=16)
s.line(6.05, 5.95, 6.05, 6.65, arrow=True, weight=2)
s.box(4.6, 6.7, 2.9, 1.7, '**DataLoader**\nshuffle, batch', size=16)
s.line(4.5, 7.55, 3.75, 7.55, arrow=True, weight=2)
for r in range(3):
    s.box(1.11, 6.92 + r * .42, .42 * 6, .42, fill=ORANGE, weight=.75)
s.text(1.11, 8.35, 3.4, .8, '**one batch**\n(256, 30)', size=16, gap=0)
s.text(1.11, 9.5, 6.6, .8, 'Same pattern for a CSV, a folder of images or simulation files.', size=18)
s.code(6, 7.9, 2.85, 13.0, skip=('print(',))

# ------------------------------------------------------------------ close
P = 'CLOSE'
s = d.blue('SAME DEVICE, OR AN ERROR', P, '''
[55:00] Last topic: the GPU. One line moves a tensor: .to(device). One rule prevents most errors: everything in an operation must be on the same device.

Run the cell in section 6. It makes the mistake on purpose, so you recognise the message when you see it. The fix is to move both tensors.

Is a GPU always faster? No. Copying takes time, so small tables often run just as fast on a CPU. The take-home part has a timing cell.
''')
s.pill('RUN · SECTION 6')
for x, head, inside in ((1.11, 'CPU', 'a'), (12.61, 'GPU', 'b')):
    s.box(x, 3.0, 8.3, 3.6)
    s.text(x + .35, 3.25, 4, .5, head, size=22, bold=True)
    s.box(x + 5.2, 3.9, 2.3, 1.7, inside, size=30, fill=s.fg)
s.box(13.5, 3.9, 2.3, 1.7, 'a', size=30, line=ORANGE, weight=3)
s.line(8.75, 4.75, 13.4, 4.75, arrow=True, weight=3, colour=ORANGE)
s.text(9.45, 4.0, 3.1, .5, 'a.to(device)', size=17, align=CENTER)
s.panel([('', 'a + b               # RuntimeError: Expected all tensors to be on the same device'),
         ('', 'a.to(device) + b    # works')], 1.11, 7.2, 19.8, size=20, title='SE01 · section 6', name='panel')

s = d.grey('THREE CHECKS WHEN IT BREAKS', P, '''
[57:00] Something will break this afternoon. When it does, check these three properties before anything else. Print them for both tensors in the line that failed.

Shape: is the batch dimension there? Dtype: NumPy gives float64, and networks want float32. Device: is one tensor still on the CPU?
''')
for i, (head, code, body) in enumerate([
        ('WHAT SHAPE IS IT?', 'x.shape', 'Networks expect (batch, channels, height, width). Is one missing?'),
        ('WHAT TYPE IS IT?', 'x.dtype', 'NumPy gives float64. Networks want float32: use x.float().'),
        ('WHERE IS IT?', 'x.device', 'Everything in one operation must be on the same device.')]):
    y = 3.1 + i * 2.35
    s.text(1.11, y - .1, 1.6, 1.6, str(i + 1), size=66)
    s.text(3.1, y + .05, 11.5, .5, head, size=24, bold=True)
    s.text(3.1, y + .75, 11.6, 1.4, body, size=22)
    s.box(15.2, y + .1, 5.7, 1.1, code, size=24, fill=DARK, line=False, colour='F2F0F7', shape=ROUNDED)

s = d.blue('TAKE THIS HOME', P, '''
[58:30] You have written the core of deep learning: a model, an error, a gradient and a step. In session 2 the model becomes a neural network, and the data is real noise from an aircraft wing section.

Everything we skipped is in the take-home part of the notebook, including a Dataset template for your own files.

Any questions? [finish by minute 60]
''')
s.text(1.11, 3.0, 10.8, .5, 'TODAY YOU', size=20, bold=True)
s.text(1.11, 3.75, 10.8, 5, '- **Cropped and batched** a steel image\n- **Measured** a heart rate: 72 beats per minute\n- **Learned** a drag coefficient from noisy data\n- **Built** the data pipeline that every session uses', size=25, gap=22)
s.text(13.2, 3.0, 7.7, .5, 'IN THE TAKE-HOME PART', size=20, bold=True)
s.text(13.2, 3.75, 7.7, 5, '- Dataset template for your own files\n- Matrix multiplication and broadcasting rules\n- An irregular heartbeat\n- When a GPU is worth it', size=23, gap=18)
s.line(1.11, 8.6, 20.91, 8.6, weight=1)
s.text(1.11, 8.95, 19.8, .8, '**Next, session 2:** the model becomes a neural network, and predicts the noise of an aircraft wing section.', size=22)

d.save()
