"""Session 2: neural networks on airfoil noise. Run this file to rebuild slides/SE02.pptx (about 30 seconds).

The charts and scores come from running the solution notebook, so slides and notebook show the same numbers.
"""

import contextlib
import io
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from pptx.enum.chart import XL_MARKER_STYLE  # noqa: E402

from deck import CENTER, MID, ORANGE, OVAL, WHITE, Deck  # noqa: E402


def run_notebook():
    """Run the live cells of the solution notebook and return its variables."""
    nb = json.loads(next((ROOT / 'solutions').glob('SE02_SL_*.ipynb')).read_text(encoding='utf-8'))
    space, show = {}, go.Figure.show
    go.Figure.show = lambda *args, **kwargs: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for cell in nb['cells']:
                src = ''.join(cell['source'])
                if cell['cell_type'] == 'code' and not src.startswith(('# ⚙️', '# 🏠')):
                    exec(compile(src, 'SE02', 'exec'), space)
    finally:
        go.Figure.show = show
    return space


nb = run_notebook()
df, r2, predict_db = nb['df'], nb['r2'], nb['predict_db']
linear, mlp, y_test = nb['linear'], nb['mlp'], nb['y_test']
R2_LINEAR, R2_MLP = r2(y_test, predict_db(linear, nb['X_test'])), r2(y_test, nb['pred_mlp'])
NEW_RUNS = [[row[k] for row in nb['scores']] for k in ('MLP', 'Boosted trees')]
VALIDATION = {name: (int(row['parameters']), row['validation R²']) for name, row in nb['table'].items()}
print(f'Test R²: linear {R2_LINEAR:.3f}, MLP {R2_MLP:.3f}, RMSE {nb["rmse_db"]:.2f} dB')
print('Unseen runs, MLP and trees:', np.round(NEW_RUNS, 2).tolist())
print('Validation R²:', VALIDATION)
# The slides and notes state these results in words. Stop if the notebook no longer agrees.
assert .54 < R2_LINEAR < .57 and .94 < R2_MLP < .96 and all(.82 < np.mean(v) < .88 for v in NEW_RUNS)

runs = df[(df.chord_m == .3048) & (df.angle_deg == 0)].sort_values('frequency_hz')
example = runs[runs.velocity_ms == 39.6]          # as in utils.plotting.plot_spectrum_fit
freq = np.logspace(math.log10(200), 4.3, 90)
grid_db = np.column_stack([freq] + [np.full_like(freq, example[c].iloc[0]) for c in nb['inputs'][1:]])
measured = [(math.log10(f), v) for f, v in zip(example.frequency_hz, example.spl_db)]


def predicted(model):
    return [(math.log10(f), v) for f, v in zip(freq, predict_db(model, grid_db)[:, 0].tolist())]


def spectrum_chart(s, x, y, w, h, series, colours, alt, legend=None):
    """Spectrum with a logarithmic frequency axis, drawn on log10 values and labelled in Hz."""
    chart = s.line_chart(x, y, w, h, series, 'frequency [Hz], log scale', 'noise level [dB]', y_range=(105, 140, 5), x_range=(2, 5, 1),
                         colours=colours, alt=alt, legend=legend)
    chart.category_axis.tick_labels.number_format = '[<2.5]"100";[<3.5]"1,000";"10,000"'
    chart.category_axis.tick_labels.number_format_is_linked = False
    chart.category_axis.maximum_scale = 4.4
    for line in chart.plots[0].series:                              # measurements are points, models are lines
        if line.name == 'measured':
            line.format.line.fill.background()
            line.marker.style, line.marker.size = XL_MARKER_STYLE.CIRCLE, 11
            line.marker.format.fill.solid()
            line.marker.format.fill.fore_color.theme_color = s.fg
    return chart


def naca0012(x, y, chord, angle, n=40):
    u = .5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    t = .6 * (.2969 * np.sqrt(u) - .126 * u - .3516 * u**2 + .2843 * u**3 - .1036 * u**4)
    a = math.radians(angle)
    return [(x + chord * (p * math.cos(a) + q * math.sin(a)), y + chord * (p * math.sin(a) - q * math.cos(a)))
            for p, q in zip(np.concatenate([u, u[::-1]]), np.concatenate([t, -t[::-1]]))]


def waves(s, x, y, radii, colour=ORANGE, weight=3):
    for r in radii:
        s.curve([(x + r * math.cos(t), y + r * math.sin(t)) for t in np.linspace(-.95, .75, 16)], colour=colour, weight=weight)


d = Deck('SE02')

# ------------------------------------------------------------------ opening
s = d.slide('Session title', 'SESSION 02', details='FSE DL WORKSHOP      BY DR CORONA-LOPEZ',
            subtitle='NEURAL NETWORKS\nON AIRFOIL NOISE',
            faculty='FACULTY OF SCIENCE AND ENGINEERING      UNIVERSITY OF MANCHESTER', notes='''
[00:00] Welcome to session two. In session one you learned a single number, a drag coefficient, with gradient descent. Today the same loop trains a neural network, on noise that NASA measured in a wind tunnel.

By the end of the hour you will have trained one neuron, seen it fail, built a network that succeeds, and checked whether you can trust it.

Everyone should have the SE02 notebook open in Colab, with the setup cells run.
''')
s.curve(naca0012(12.2, 5.2, 6.4, 10), closed=True, fill=s.fg)
waves(s, 12.2 + 6.4 * math.cos(math.radians(10)) + .1, 5.2 + 6.4 * math.sin(math.radians(10)), (.5, .95, 1.4, 1.85), weight=4)

s = d.grey('FIVE NUMBERS IN, ONE NOISE LEVEL OUT', 'THE DATA', '''
[00:45] Section 1 of the notebook. Run the first cell while I explain the experiment.

Air flows over a section of a wing. At the trailing edge it makes noise. This is a real design limit for aircraft, wind turbines and fans.

NASA changed four conditions: the flow speed, the angle of attack, the size of the airfoil, and with them the thickness of the boundary layer, the slow layer of air next to the surface. For each condition they measured the noise at many frequencies. That makes five inputs and one output, the sound pressure level in decibels.

1,503 rows, and no missing values. Remember that each wind-tunnel run gives many rows, one per frequency. This matters at minute 45.
''')
s.pill('RUN · SECTION 1')
for k in range(4):
    s.line(1.11, 4.7 + k * .85, 3.1, 4.7 + k * .85, arrow=True, weight=2.5)
s.text(1.11, 3.3, 4, 1, '**Flow speed**\nm/s', size=20, gap=0)
nx, ny, chord, a = 5.4, 5.6, 7.2, math.radians(12)
tx, ty = nx + chord * math.cos(a), ny + chord * math.sin(a)
outline = naca0012(nx, ny, chord, 12)
s.curve(outline, closed=True, fill=s.fg)
s.curve([(px + .1 * k / 23, py - .08 - .33 * k / 23) for k, (px, py) in enumerate(outline[16:40])], colour=MID, weight=3)
s.line(nx, ny, nx + 7.9, ny, dash=True)
s.curve([(nx + 5.7 * math.cos(t), ny + 5.7 * math.sin(t)) for t in np.linspace(0, a * .8, 12)], weight=3)
s.text(4.9, 3.0, 4.6, 1, '**Boundary-layer thickness**\nm', size=20, gap=0)
s.line(7.6, 4.1, 8.8, 5.45, arrow=True)
s.text(11.0, 3.7, 4, 1, '**Angle of attack**\ndegrees', size=20, gap=0)
s.line(11.9, 4.75, 11.25, 5.95, arrow=True)
ox, oy = -1.2 * math.sin(a), 1.2 * math.cos(a)
s.line(nx + ox, ny + oy, tx + ox, ty + oy)
for px, py in ((nx, ny), (tx, ty)):
    s.line(px + .85 * ox, py + .85 * oy, px + 1.15 * ox, py + 1.15 * oy)
s.text(6.4, 8.1, 4, 1, '**Chord length**\nm', size=20, gap=0)
waves(s, tx, ty, (.55, 1.0, 1.45))
s.text(12.2, 8.7, 3, 1, '**Frequency**\nHz', size=20, gap=0)
s.line(14.35, ty, 15.6, ty, arrow=True, colour=ORANGE, weight=3)
s.box(15.8, ty - 1.1, 5.1, 2.2, '**OUTPUT**\nsound pressure level, dB', size=20, fill=ORANGE, line=False, colour=WHITE)
s.source('Data: Airfoil Self-Noise, Brooks, Pope and Marcolini, NASA, 1989 (UCI Machine Learning Repository, CC BY 4.0).')

s = d.blue('EVERY SPECTRUM HAS A HUMP', 'THE DATA', '''
[02:30] Run the next cell. This is one airfoil at zero angle, at four flow speeds.

Each curve rises, peaks and falls. When the flow speeds up, the noise moves to higher frequencies: at 5,000 hertz the fastest flow is the loudest, by about 6 decibels. Remember the hump: it is the reason we need a neural network.
''')
s.pill('RUN · SECTION 1')
speeds = {f'{v:g} m/s': [(math.log10(f), y) for f, y in zip(run.frequency_hz, run.spl_db)] for v, run in runs.groupby('velocity_ms')}
speeds['31.7 m/s'].append(speeds['31.7 m/s'][-1])     # LibreOffice hides a first series that is shorter than the next
spectrum_chart(s, 1.11, 2.8, 13.2, 7.4, speeds, ['8FA6E8', 'FFFFFF', 'F7B267', ORANGE],
               'Measured noise against frequency at four flow speeds. Every curve rises, peaks and falls.')
s.text(15.0, 3.6, 5.9, 5, '**One airfoil, four flow speeds.**\nThe noise rises, peaks and falls.\nFaster flow moves the noise to **higher frequencies**.\nThe frequency axis is logarithmic: 200 to 20,000 Hz.', size=23, gap=20)

d.question('"Can a straight line follow one of these curves?"', 'THE DATA', '''
[03:30] Decide. Hands up for yes. Hands up for no.

[give the room 20 seconds]

Keep your answer. In 25 minutes we test it with a trained model.
''')

s = d.grey('SPLIT FIRST, THEN SCALE', 'THE DATA', '''
[04:15] Before any model, we split the data. 64 percent trains the model. 16 percent, the validation set, compares models. 20 percent is the test set, which we use once, at the end.

Then we scale. Frequency goes up to 20,000 and thickness is a few millimetres. Without scaling, frequency would drown everything else. We subtract the mean and divide by the standard deviation.

The order matters. The scaler learns its mean and standard deviation from the training rows only. If it sees the test rows, information leaks into training and your results look too good. This is one of the most common mistakes in published papers, and you will meet it again in session 4.

[run the split cell. Move on at minute 8]
''')
s.pill('RUN · SECTION 1')
s.text(1.11, 2.85, 19, .5, '**1  SPLIT**   1,503 rows, in random order', size=20)
x = 1.11
for name, share, n, colour in (('TRAIN', .64, 961, s.fg), ('VALIDATION', .16, 241, MID), ('TEST', .2, 301, ORANGE)):
    s.box(x, 3.5, 19.8 * share, 1.4, f'**{name}**\n{n} rows', size=19, fill=colour, line=s.bg, colour=WHITE)
    x += 19.8 * share
s.line(3.6, 5.0, 3.6, 5.75, arrow=True)
s.text(1.11, 5.9, 8.8, .5, '**2  FIT THE SCALER**   training rows only', size=20)
s.box(1.11, 6.6, 6.6, 1.5, 'mean and standard deviation\nof 961 rows', size=19)
s.line(7.9, 7.35, 9.7, 7.35, arrow=True, weight=2.5)
s.text(9.9, 5.9, 11, .5, '**3  TRANSFORM**   all three sets', size=20)
for i, (name, colour) in enumerate((('TRAIN', s.fg), ('VALIDATION', MID), ('TEST', ORANGE))):
    s.box(9.9 + i * 3.75, 6.6, 3.5, 1.5, f'scaled\n{name}', size=18, line=colour, weight=4)
s.text(1.11, 8.9, 19.8, 1, 'Scale first and the test set **leaks into training**. The results look better than they are.', size=23)

# ------------------------------------------------------------------ part 1: one neuron
P = 'PART I'
s = d.divider('PART I:', 'ONE NEURON', 'Five weights and a bias. You train it by hand, then with the recipe that PyTorch users write every day.', P, '''
[08:00] Part one: a single neuron. Go to section 2 of the notebook.
''')
for i in range(5):
    y = 3.0 + i * 1.1
    s.box(14.6, y, .55, .55, shape=OVAL, weight=2)
    s.line(15.2, y + .275, 18.0, 5.47, weight=1.5)
s.box(18.0, 4.77, 1.4, 1.4, 'Σ', size=40, fill=s.fg, shape=OVAL)
s.line(19.5, 5.47, 20.9, 5.47, arrow=True, weight=2.5, colour=ORANGE)

s = d.blue('A NEURON IS A WEIGHTED SUM', P, '''
[08:30] A neuron multiplies each input by a weight, adds the results, and adds a bias. An activation function can follow. For now there is none, so this neuron is linear regression.

For all 961 training rows at once, this is one matrix multiplication: 961 by 5, times 5 by 1, gives 961 by 1. One prediction per row.

Before we type, predict: all weights start at zero, and we scaled the target to mean zero and standard deviation one. What is the first loss?

[let people answer]

Exercise 1. Type with me. Step 1, the at sign is matrix multiplication. Step 2, square the errors and take the mean. Step 3, print.

[switch to the notebook, then run the check cell]

The loss is 1. The model predicts zero, which is the mean, so all the variance is still unexplained.
''')
s.pill('TYPE ALONG · EXERCISE 1')
for i, name in enumerate(['frequency', 'angle', 'chord', 'velocity', 'thickness']):
    y = 3.0 + i * 1.0
    wy = y + .35 + (2 - i) * .3
    s.box(1.11, y, 2.5, .7, name, size=16)
    s.line(3.65, y + .35, 4.25, wy)
    s.box(4.3, wy - .28, .85, .56, f'w{"₁₂₃₄₅"[i]}', size=16, bold=True)
    s.line(5.2, wy, 6.6, 5.35 + (i - 2) * .22, arrow=True)
s.box(6.65, 4.65, 1.4, 1.4, 'Σ', size=34, fill=s.fg, shape=OVAL)
s.box(6.6, 3.0, 1.5, .7, 'bias b', size=16)
s.line(7.35, 3.75, 7.35, 4.6, arrow=True)
s.line(8.1, 5.35, 8.75, 5.35, arrow=True)
s.box(8.8, 4.85, 1.0, 1.0, 'ŷ', size=26, fill=ORANGE, line=False, colour=WHITE)
s.text(1.11, 8.6, 8.8, 1.5, '**(961, 5) @ (5, 1) → (961, 1)**\nOne prediction per row.', size=22, gap=8)
bottom = s.code(1, 10.4, 3.0, 10.5)
s.text(10.4, bottom + .5, 10.5, 2.5, '**@** is matrix multiplication.\n**Mean squared error** turns 961 mistakes into one number.', size=23, gap=16)

s = d.grey('GRADIENT DESCENT FINDS THE WEIGHTS', P, '''
[13:00] Exercise 2. This is the loop from session 1. The only difference is that we now have five weights and a bias, where we had one drag coefficient.

Type with me. Steps 1 and 2 are the two lines you just wrote. Step 3 computes all six gradients with one call. Steps 4 and 5 move the weights downhill. The reset is already there.

[switch to the notebook, then run the check cell. If a check fails, run Exercise 1 again first, to reset the weights]

The loss falls to 0.46 and stops. The check compares our weights with the exact least-squares solution: they agree. So 0.46 is the best that any linear model can do on this training set. The problem is not the training. It is the model.

Try a learning rate of 0.8 if you are ahead.

[move on at minute 20]
''')
s.live('fig-neuron', 'FIT THE LINE YOURSELF')
s.pill('TYPE ALONG · EXERCISE 2')
s.code(2, 1.11, 2.85, 12.0, skip=('print(',))
s.text(13.9, 3.0, 7.0, 1.6, '1.00 → 0.46', size=48)
s.text(13.9, 4.6, 7.0, 5, 'training loss, in 200 steps\n**One call to backward()** gives all six gradients.\nThe weights match the **exact least-squares solution**.\nSo 0.46 is the best a linear model can do.', size=22, gap=18)

s = d.blue('FIVE STEPS TRAIN EVERY MODEL', P, '''
[20:00] Section 3. This is the most important slide of the session.

We do not want to write the update of every weight by hand. PyTorch gives us three objects: a model, a loss function and an optimizer. The loop is the same as before, with the reset moved to the front.

Exercise 3. Reset, predict, loss, gradients, update. Say them with me. You will type these five lines again in session 3, and they train every network on day 2.

[switch to the notebook. Type with the room, then run the check cell]

The check trains a one-weight model for two steps. If the weight is 1.25, the reset is missing. If it is 0, backward or step is missing.

If you have time: delete the five lines and type them again from memory.
''')
s.live('fig-training-steps', 'STEP THROUGH THE LOOP')
s.pill('TYPE ALONG · EXERCISE 3')
cx, cy, R = 4.7, 6.2, 2.5
steps = ['RESET', 'PREDICT', 'LOSS', 'GRADIENTS', 'UPDATE']
pos = [(cx + 1.05 * R * math.sin(2 * math.pi * k / 5), cy - R * math.cos(2 * math.pi * k / 5)) for k in range(5)]
bw, bh = 2.5, .84


def leave(p, q):
    """Where the line p -> q leaves the box around p."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    t = min((bw / 2 + .1) / abs(dx) if dx else 9, (bh / 2 + .1) / abs(dy) if dy else 9)
    return p[0] + dx * t, p[1] + dy * t


for k in range(5):
    p, q = pos[k], pos[(k + 1) % 5]
    s.line(*leave(p, q), *leave(q, p), arrow=True, weight=2)
for k, (x, y) in enumerate(pos):
    s.box(x - bw / 2, y - bh / 2, bw, bh, f'{k + 1} {steps[k]}', size=16, fill=s.fg, bold=True)
s.text(cx - 1.4, cy - .2, 2.8, .6, 'every batch', size=17, align=CENTER)
bottom = s.code(3, 9.2, 2.85, 11.7)
s.text(9.2, bottom + .5, 11.7, 2.5, '**The loop never changes.** Swap the model, the loss or the data, and keep these five lines.', size=23)

s = d.grey('A SINGLE NEURON HITS A WALL', P, '''
[27:00] Run the next two cells. fit repeats your five steps for 100 passes through the data, with an optimizer called AdamW. Session 3 explains it.

Who said that a straight line cannot follow the hump? Here is the answer. The line looks bent only because the axis is logarithmic. In frequency it is straight.

The model is trained as well as it can be. It still cannot rise, peak and fall. On the validation set it explains less than half of the variation.

The physics is turbulence and vortex shedding. It is not linear, so the model must not be linear either.

[move on at minute 30]
''')
s.pill('RUN · SECTION 3')
spectrum_chart(s, 1.11, 2.8, 13.0, 7.5, {'one neuron': predicted(linear), 'measured': measured}, [ORANGE, s.fg],
               'Measured spectrum with a peak, and the prediction of a single neuron, which only falls.')
s.text(14.8, 3.4, 6.1, 6, 'The neuron is **trained as well as it can be**.\nIt still cannot rise, peak and fall.\nIt looks bent because the axis is logarithmic. In frequency it is **a straight line**.\n**The physics is not linear.** The model must not be linear either.', size=23, gap=20)

# ------------------------------------------------------------------ part 2: a network
P = 'PART II'
s = d.divider('PART II:', 'A NETWORK', 'Many neurons, with something between the layers that lets them bend.', P, '''
[30:00] Part two: a neural network. Go to section 4. First, one question. If one linear layer is not enough, what about two?
''')
for i, n in enumerate((4, 6, 6, 1)):
    for j in range(n):
        y = 5.9 + (j - (n - 1) / 2) * 1.0
        if i:
            for k in range((4, 6, 6, 1)[i - 1]):
                s.line(14.6 + (i - 1) * 1.95 + .3, 5.9 + (k - ((4, 6, 6, 1)[i - 1] - 1) / 2) * 1.0, 14.6 + i * 1.95 - .3, y, weight=.5)
for i, n in enumerate((4, 6, 6, 1)):
    for j in range(n):
        s.box(14.6 + i * 1.95 - .3, 5.6 + (j - (n - 1) / 2) * 1.0, .6, .6, shape=OVAL, fill=ORANGE if i == 3 else s.fg if i else None,
              line=False if i else None, weight=2)

s = d.blue('LINEAR PLUS LINEAR IS STILL LINEAR', P, '''
[30:30] Two linear layers in a row multiply two matrices. The product is one matrix. So the two layers collapse into one, and we are back at the wall.

The fix is a non-linear function between the layers, called the activation. The simplest is ReLU: negative values become zero, positive values stay. Each neuron now adds a bend, and with many neurons the output can follow any curve.

GELU is a smooth version that you will meet in transformers. Tanh is useful when you need smooth derivatives. The table is in the notebook.

After the training cell there is a test of this claim: a network with a hidden layer but no activation. It scores exactly like the single neuron.
''')
s.text(1.11, 2.9, 8, .5, 'NO ACTIVATION', size=20, bold=True)
s.text(1.11, 6.7, 8, .5, 'WITH AN ACTIVATION', size=20, bold=True)


def mini(x, y, pts, colour):
    s.line(x, y, x, y + 2.3)
    s.line(x, y + 2.3, x + 3.9, y + 2.3)
    s.curve([(x + 3.9 * u, y + 2.3 * (1 - v)) for u, v in pts], colour=colour, weight=4)


for y in (3.7, 7.5):
    s.box(1.11, y, 3.4, 1.5, 'LINEAR', size=20)
s.line(4.6, 4.45, 5.4, 4.45, arrow=True)
s.box(5.5, 3.7, 3.4, 1.5, 'LINEAR', size=20)
s.text(8.9, 3.7, 1.3, 1.5, '=', size=36, align=CENTER, anchor='middle')
s.box(10.2, 3.7, 4.2, 1.5, 'ONE LINEAR', size=20, fill=s.fg)
s.line(14.6, 4.45, 15.9, 4.45, arrow=True)
mini(17.0, 3.0, [(.05, .15), (.95, .85)], s.fg)
s.line(1.11, 6.2, 20.91, 6.2, weight=1)
s.line(4.6, 8.25, 5.4, 8.25, arrow=True)
s.box(5.5, 7.5, 3.4, 1.5, 'RELU', size=20, fill=ORANGE, line=False, bold=True, colour=WHITE)
s.line(9.0, 8.25, 10.1, 8.25, arrow=True)
s.box(10.2, 7.5, 4.2, 1.5, 'LINEAR', size=20)
s.line(14.6, 8.25, 15.9, 8.25, arrow=True)
mini(17.0, 6.9, [(.05, .1), (.25, .3), (.42, .82), (.55, .95), (.72, .6), (.95, .15)], ORANGE)
s.text(1.11, 9.6, 19.8, .6, '**ReLU(z) = max(0, z).** Each neuron adds one bend. Many neurons can follow a curve.', size=22)

s = d.grey('A NETWORK IS A CLASS', P, '''
[33:00] Our network: five inputs, two hidden layers of 64 neurons with a ReLU after each, and one output. No activation after the last layer, because a noise level can be any number.

In PyTorch, a network is a class with two methods. init creates the layers. forward says how the data flows through them.

Exercise 4. Type with me. In steps 1 to 3, the output size of each layer is the input size of the next. In steps 4 and 5, read from the inside out: layer first, then the activation. Step 6 returns the output layer without an activation.

[switch to the notebook, then run the check cell]

4,609 parameters, against 6 for the neuron.

If you fell behind, open the catch-up block below the check. It has exercises 3 and 4 in one piece.

Then run the training cell. Exactly the same five steps.

For a simple chain of layers there is a short form, nn.Sequential. We use it for the experiments. The class is what you will see in papers and in every later session.

[move on at minute 40]
''')
s.live('fig-network', 'TRAIN A SMALL NETWORK')
s.pill('TYPE ALONG · EXERCISE 4')
layers = [(1.65, 4, None), (4.05, 5, s.fg), (6.45, 5, s.fg), (8.45, 1, ORANGE)]
for (x1, n1, _), (x2, n2, _) in zip(layers, layers[1:]):
    for i in range(n1):
        for j in range(n2):
            s.line(x1 + .24, 5.7 + (i - (n1 - 1) / 2) * .9, x2 - .24, 5.7 + (j - (n2 - 1) / 2) * .9, weight=.5)
for x, n, fill in layers:
    for i in range(n):
        s.box(x - .24, 5.46 + (i - (n - 1) / 2) * .9, .48, .48, fill=fill, shape=OVAL)
for x, words in ((1.65, 'INPUT\n5'), (4.05, 'HIDDEN 1\n64 + ReLU'), (6.45, 'HIDDEN 2\n64 + ReLU'), (8.45, 'OUTPUT\n1')):
    s.text(x - 1.1, 8.3, 2.2, .9, words, size=15, align=CENTER, gap=0)
s.text(1.11, 9.4, 8.4, .8, '**4,609 parameters**, against 6 for one neuron.', size=20)
s.code(4, 10.0, 2.85, 10.9, skip=('set_seed', 'mlp = ', 'print('))

# ------------------------------------------------------------------ part 3: trust
P = 'PART III'
s = d.blue('TEST ONCE, IN REAL UNITS', P, '''
[40:00] The loss curves and the spectrum say that the network works. Now section 5: the test set, for the first and only time.

Exercise 5. Type with me. Step 1: evaluation mode. It changes nothing in this network, but it matters for dropout and batch normalisation, so make it a habit. Step 2: predict. Step 3: the network works in scaled units, and we want decibels, so we undo the scaling. Step 4: the root mean squared error, the typical size of a mistake.

[switch to the notebook, then run the check cell and the plots]

About 1.6 decibels, against 4.7 for the linear model. An error in decibels means something to an engineer. A scaled loss does not.
''')
s.pill('TYPE ALONG · EXERCISE 5')
s.code(5, 1.11, 2.9, 12.6, skip=('print(',))
s.text(14.6, 2.9, 6.3, .5, 'TYPICAL ERROR', size=18, bold=True)
for y, value, words in ((3.5, 4.7, 'one neuron'), (5.6, nb['rmse_db'], 'your network')):
    s.text(14.6, y, 6.3, 1.2, f'{value:.1f} dB', size=54)
    s.text(14.6, y + 1.2, 6.3, .5, words, size=20)
s.text(1.11, 8.3, 19.8, 1.6, '**eval()** switches layers such as dropout to prediction mode.\n**inference_mode()** turns off gradient tracking: faster, and less memory.', size=22, gap=12)

s = d.grey(f'FROM {R2_LINEAR:.2f} TO {R2_MLP:.2f}', P, '''
[44:00] R squared on the test set: the single neuron explains about half of the variation. The network explains about 95 percent. Same data, same five steps. Two hidden layers and a ReLU.

Be honest about this number. It comes from one random seed. With five other seeds I get between 0.90 and 0.94, and your notebook may differ a little too. Take-home part B repeats the training with several seeds. In a paper, report the mean and the spread.

And there is a bigger question.
''')
s.text(1.11, 3.0, 7.4, 2.2, f'{R2_LINEAR:.2f}', size=120, colour=MID)
s.text(1.11, 5.3, 7, .5, 'one neuron', size=22)
s.text(1.11, 6.1, 7.4, 2.2, f'{R2_MLP:.2f}', size=120)
s.text(1.11, 8.4, 7, .5, 'two hidden layers', size=22)
s.text(1.11, 9.3, 7.4, 1, 'Test R², one random seed. Five other seeds give 0.90 to 0.94.', size=17)
spectrum_chart(s, 8.9, 2.8, 12.0, 7.5, {'one neuron': predicted(linear), 'network': predicted(mlp), 'measured': measured}, [MID, ORANGE, s.fg],
               'Measured spectrum with the predictions of the single neuron and of the network. The network follows the peak.')

d.question('"The test rows come from the same wind-tunnel runs as the training rows. Is that a fair test?"', P, '''
[45:00] Discuss with your neighbour for one minute.

[collect two or three answers]

Think of one run: twenty rows, the same airfoil, speed and angle, at twenty frequencies. With a random split, most of those rows are in training and a few are in the test set. To predict a test row, the model only has to fill the gap between its neighbours.
''')

s = d.blue('NEW RUNS ARE A HARDER TEST', P, '''
[46:30] Start the cell now. It takes up to a minute, and I explain while it runs.

On the left, a random split: orange test points inside every run. On the right, a grouped split: whole runs are held out. The 1,503 rows come from only 106 runs. The cell splits them into five groups and tests on each group in turn.

It also trains a second kind of model: boosted decision trees. They are the standard for small tables. They train in under a second and need no scaling.

[look at the result]

Two lessons. First, on new runs R squared falls to about 0.85 on average, and to about 0.7 for the hardest group. Second, the trees do about as well as our network. For a small table, always try them first.

So which number is true, 0.95 or 0.85? Both. The first says that the model fills gaps in runs you measured. The second says how well it predicts a run you did not measure. Report the one that matches your use.

What is the independent unit in your data? A run, a specimen, a patient, a site?

[move on at minute 51]
''')
s.live('fig-split', 'COMPARE THE TWO SPLITS')
s.pill('RUN · SECTION 5')
rng = np.random.default_rng(3)
mask = rng.random((7, 12)) < .2
for x, head, test in ((1.11, 'RANDOM SPLIT', lambda r, c: mask[r, c]), (8.0, 'GROUPED SPLIT', lambda r, c: r in (2, 5))):
    s.text(x, 2.9, 6, .5, head, size=19, bold=True)
    for r in range(7):
        for c in range(12):
            s.box(x + c * .5, 3.6 + r * .6, .5, .6, fill=ORANGE if test(r, c) else s.fg, line=s.bg, weight=2)
    s.text(x, 7.95, 6, .4, 'row = one run   column = frequency', size=14)
s.box(1.11, 9.0, .35, .35, fill=s.fg, line=False)
s.text(1.6, 8.98, 2, .4, 'train', size=17)
s.box(3.6, 9.0, .35, .35, fill=ORANGE, line=False)
s.text(4.1, 8.98, 2, .4, 'test', size=17)
s.text(15.0, 2.9, 5.9, .5, 'R² ON UNSEEN RUNS', size=19, bold=True)
for y, name, values in ((3.6, 'network', NEW_RUNS[0]), (6.0, 'boosted trees', NEW_RUNS[1])):
    s.text(15.0, y, 5.9, 1.1, f'{np.mean(values):.2f}', size=54)
    s.text(15.0, y + 1.2, 5.9, .8, f'**{name}**\n{min(values):.2f} to {max(values):.2f} over five groups', size=17, gap=0)
s.text(8.0, 8.75, 12.9, 1.4, '**Ask of your own data:** what is the independent unit? A run, a specimen, a patient, a site?', size=21)

s = d.grey('CHANGE ONE THING, THEN COMPARE', P, '''
[51:00] Your turn. Section 6. One dictionary defines the networks: neurons per layer, number of hidden layers, activation. Run it as it is, then change one entry and run it again. Work in pairs for five minutes.

Things to try: a wider network, Tanh, a single layer. Then change the seed.

[walk around the room]

[56:00] What did you find? Eight neurons are too few. The other three are close. And when you change the seed, the order can change. So do not name a winner from one run.

Note that we compare on the validation set, not on the test set. If you choose the model with the best test score, the test set is no longer independent.
''')
s.pill('CHANGE ME · SECTION 6')
s.panel([('', 'experiments = {')] + [('', line) for line in (
    '    "8 x 1, ReLU": (8, 1, nn.ReLU),', '    "64 x 2, ReLU": (64, 2, nn.ReLU),',
    '    "64 x 2, GELU": (64, 2, nn.GELU),', '    "64 x 4, ReLU": (64, 4, nn.ReLU),')] + [('', '}')],
        1.11, 2.9, 10.3, size=21, title='SE02 · section 6', name='panel')
s.text(1.11, 7.2, 10.3, 3, '**Neurons per layer, hidden layers, activation.**\nChange one entry and run again.\nThen change **the seed**: does the ranking survive?', size=22, gap=14)
s.text(12.2, 2.9, 8.7, .5, 'VALIDATION R²', size=19, bold=True)
for i, (name, (n, value)) in enumerate(VALIDATION.items()):
    y = 3.7 + i * 1.5
    s.text(12.2, y, 6, .4, f'{name}   {n:,} parameters', size=16)
    s.box(12.2, y + .45, 7.4 * value, .6, fill=s.fg if i else MID, line=False)
    s.text(12.4 + 7.4 * value, y + .45, 1.5, .6, f'{value:.2f}', size=20, anchor='middle')
s.text(12.2, 9.75, 8.7, .5, 'One seed. Another seed can move a score by 0.1.', size=16)

# ------------------------------------------------------------------ close
P = 'CLOSE'
s = d.blue('YES OR NO? OUTPUT A LOGIT', P, '''
[57:00] One idea to take into day 2. Many engineering questions are yes or no: will this design exceed the noise limit?

The network stays the same. The last layer gives any real number, called a logit. The sigmoid turns it into a probability between zero and one.

Do not put a sigmoid at the end of your network. BCEWithLogitsLoss applies it for you, inside the loss, and that is numerically safer. Session 5 does the same with six types of steel defect.

Take-home part D trains this classifier on the airfoil data.
''')
s.flow(1.11, 3.6, 10.4, ['NETWORK', 'LOGIT\nany number', 'SIGMOID', 'PROBABILITY\n0 to 1'], h=1.6, size=16, active=(1,), gap=.5)
s.text(1.11, 6.1, 10.4, 4, '**The target** is 0 or 1: quiet or loud.\n**The loss** is nn.BCEWithLogitsLoss. It applies the sigmoid itself.\n**Do not** add a sigmoid to the end of the network.', size=23, gap=18)
z = np.linspace(-6, 6, 61)
s.line_chart(12.4, 2.9, 8.5, 7.0, {'sigmoid': [(float(v), 1 / (1 + math.exp(-v))) for v in z]}, 'logit', 'probability of "loud"',
             x_range=(-6, 6, 3), y_range=(0, 1, .5), colours=[ORANGE], alt='The sigmoid curve rises from 0 to 1 and passes 0.5 at logit 0').category_axis.crosses_at = -6

s = d.grey('TAKE THIS HOME', P, '''
[58:30] You trained a neuron by hand, wrote the five steps, built a network as a class, and tested it honestly. The last one is the skill that most papers need.

The take-home part has a template for your own table, two more engineering datasets, the response surface that shows what the network learned, and the loud-or-quiet classifier.

After the break, session 3 takes your five steps and makes them robust: early stopping, learning-rate schedules and mixed precision, on heart sounds.

Any questions? [finish by minute 60, then a 15-minute break]
''')
s.text(1.11, 3.0, 10.8, .5, 'TODAY YOU', size=20, bold=True)
s.text(1.11, 3.75, 10.8, 5, '- **Trained** a neuron by hand\n- **Wrote** the five steps: reset, predict, loss, gradients, update\n- **Built** a network as a class\n- **Tested** it on wind-tunnel runs it had never seen', size=24, gap=22)
s.text(13.2, 3.0, 7.7, .5, 'IN THE TAKE-HOME PART', size=20, bold=True)
s.text(13.2, 3.75, 7.7, 5, '- Template for your own table\n- Mean and spread over seeds\n- What the network learned\n- Loud or quiet: a classifier', size=23, gap=18)
s.line(1.11, 8.6, 20.91, 8.6, weight=1)
s.text(1.11, 8.95, 19.8, .8, '**Next, session 3:** the same five steps, made robust, find abnormal heart sounds.', size=22)

d.save()
