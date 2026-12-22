"""Diagrams for Session 4. Run this file to rebuild figs/SE04/*.png.

``python figs/src/SE04.py --measure`` first repeats the bug experiment (about a minute) and
stores the scores in ``slides/src/assets/se04_bug_effects.json``, which the slides use too.
"""

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

from figures import BLUE, GREEN, GREY, MID, ORANGE, RED, WHITE, Figure  # noqa: E402

SCORES = ROOT / 'slides' / 'src' / 'assets' / 'se04_bug_effects.json'
#: Bug -> (exercise in the notebook, text that its broken lines contain in the solution).
BUGS = {'none': (), 'scaler': (2, 'StandardScaler'), 'shape': (2, 'spl_db'), 'zero_grad': (3, 'zero_grad'),
        'order': (3, 'backward', 'step()'), 'eval': (4, 'model.eval'), 'test_set': (4, 'pick_lr')}


def measure(splits=5):
    """Put each bug back on its own and record the test R² that the script reports, for five random splits."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    import utils
    df = utils.data.load_airfoil()
    cells = json.loads(next((ROOT / 'solutions').glob('SE04_SL_*.ipynb')).read_text(encoding='utf-8'))['cells']
    exercise = {n: next(c for c in cells if ''.join(c['source']).startswith(f'# Exercise {n} ')) for n in (2, 3, 4)}
    scores = {}
    for bug, rule in BUGS.items():
        source = []
        for n, cell in exercise.items():
            lines = ''.join(cell['source']).split('\n')
            broken = {f['line']: f['blank'] for f in cell['metadata']['workshop']['fills']
                      if rule and rule[0] == n and any(key in f['line'] for key in rule[1:])}
            lines = [broken.get(line, line) for line in lines]
            source.append('\n'.join(lines))
        scores[bug] = []
        for seed in range(splits):
            space = dict(torch=torch, nn=nn, F=F, train_test_split=train_test_split, StandardScaler=StandardScaler)
            exec('\n'.join(source).replace('manual_seed(0)', f'manual_seed({seed})').replace('seed=0', f'seed={seed}'), space)
            scores[bug].append(round(space['run_experiment'](df)[1], 4))
        print(bug, scores[bug])
    SCORES.write_text(json.dumps(scores, indent=1) + '\n')


if '--measure' in sys.argv:
    warnings.filterwarnings('ignore')
    measure()

# ---------------------------------------------------------------- 1. may I paste this?
f = Figure('SE04', 'may_i_paste', 5.9)
rows = [('Is it a password, key or token?', 'NEVER', 'in any tool', RED),
        ('Is it covered by an ethics approval, a contract or export control?', 'STOP AND ASK', 'Information Governance Office', ORANGE),
        ('Is it unpublished research, or restricted in another way?', 'APPROVED TOOLS ONLY', 'Copilot, Copilot Chat, NebulaONE', BLUE),
        ('Public data, invented examples, general questions', 'ANY TOOL', 'you still check the answer', GREEN)]
for i, (question, answer, detail, colour) in enumerate(rows):
    y = .35 + i * 1.4
    last = i == len(rows) - 1
    f.box(.5, y, 5.6, .95, question, size=14)
    f.line(6.15, y + .475, 7.35, y + .475, arrow=True)
    if not last:
        f.text(6.2, y + .12, 1.0, 'YES', 13, bold=True, align='center')
        f.line(3.3, y + .98, 3.3, y + 1.37, arrow=True)
        f.text(3.45, y + 1.0, 1, 'NO', 13, bold=True)
    f.box(7.4, y, 4.1, .95, fill=colour, line=False)
    f.text(7.5, y + .14, 3.9, answer, 15, WHITE, 'center', bold=True)
    f.text(7.5, y + .5, 3.9, detail, 13, WHITE, 'center')
f.save()

# ---------------------------------------------------------------- 2. specify, generate, verify
f = Figure('SE04', 'specify_generate_verify', 3.6)
for i, (head, body) in enumerate([('SPECIFY', 'types, shapes,\nbehaviour'), ('GENERATE', 'assistant\nor you'),
                                  ('CHECK', 'run it against\nthe specification'), ('READ', 'can you explain\nevery line?')]):
    x = .5 + i * 2.95
    f.box(x, .5, 2.15, 1.45, fill=BLUE if i == 2 else None)
    colour = GREY if i == 2 else BLUE
    f.text(x + .05, .66, 2.05, head, 16, colour, 'center', bold=True)
    f.text(x + .05, 1.08, 2.05, body, 13, colour, 'center', gap=0)
    if i:
        f.line(x - .75, 1.22, x - .05, 1.22, arrow=True, weight=2.2)
f.text(8.55, .8, .8, 'PASS', 13, bold=True, align='center')
f.curve([(7.47, 1.98), (7.47, 2.6), (4.52, 2.6)], colour=ORANGE, weight=2.4)
f.line(4.52, 2.6, 4.52, 2.0, arrow=True, colour=ORANGE, weight=2.4)
f.text(4.5, 2.75, 3.0, '**FAIL:** send back the error', 13, align='center')
f.save()

# ---------------------------------------------------------------- 3. where the bugs hide (no answers)
f = Figure('SE04', 'where_bugs_hide', 3.5)
for i, (part, head, steps) in enumerate([('PART 1', 'PREPARE', 'load, split, scale,\nmake tensors'),
                                         ('PART 2', 'TRAIN', 'forward, loss,\ngradients, update'),
                                         ('PART 3', 'CHOOSE AND REPORT', 'predict, pick the\nlearning rate, score')]):
    x = .5 + i * 3.95
    f.text(x, .25, 3.1, f'{part} · EXERCISE {i + 2}', 13, align='center')
    f.box(x, .65, 3.1, 1.6)
    f.text(x + .1, .85, 2.9, head, 16, align='center', bold=True)
    f.text(x + .1, 1.3, 2.9, steps, 13, align='center', gap=0)
    if i:
        f.line(x - .8, 1.45, x - .05, 1.45, arrow=True, weight=2.2)
    for k in range(2):
        f.box(x + .92 + k * .72, 2.42, .54, .54, '?', fill=ORANGE, line=False, oval=True, size=16, colour=WHITE, bold=True)
f.save()

# ---------------------------------------------------------------- 4. broadcasting
f = Figure('SE04', 'broadcasting', 4.7)
c = .5
f.text(.5, .25, 4.9, 'target (4, 1): **4 errors**', 15, align='center')
f.text(6.2, .25, 5.4, 'target (4,): **16 errors**', 15, align='center')
f.text(1.75, 1.35, .6, '−', 22, align='center', h=2)
f.grid(2.5, 1.35, 4, 1, c, fills=lambda r, k: MID)
f.text(3.15, 1.35, .6, '=', 22, align='center', h=2)
f.grid(3.9, 1.35, 4, 1, c, fills=lambda r, k: ORANGE)
for x in (1.1, 6.5):
    for k in range(4):
        f.box(x, 1.35 + k * c, c, c, fill=BLUE, line=GREY)
f.text(7.05, 1.35, .5, '−', 22, align='center', h=2)
f.grid(7.65, 2.1, 1, 4, .35, height=c, fills=lambda r, k: MID)
f.text(9.1, 1.35, .5, '=', 22, align='center', h=2)
f.grid(9.65, 1.35, 4, 4, c, fills=lambda r, k: ORANGE)
for x, w, label in ((.6, 1.5, 'prediction'), (2.0, 1.5, 'target'), (3.4, 1.5, 'errors'), (6.0, 1.5, 'prediction'),
                    (7.6, 1.5, 'target'), (9.65, 2.0, 'errors')):
    f.text(x, 3.5, w, label, 12, align='center')
f.text(.5, 4.0, 4.9, 'each prediction with **its own** target', 13, align='center')
f.text(5.9, 4.0, 5.9, 'each prediction with **every** target', 13, align='center')
f.save()

# ---------------------------------------------------------------- 5. what each bug does to the score
scores = json.loads(SCORES.read_text())
mean = {k: sum(v) / len(v) for k, v in scores.items()}
bars = [('correct code', 'none'), ('1 scaler sees all data', 'scaler'), ('6 chosen on test set', 'test_set'),
        ('5 no model.eval()', 'eval'), ('3 no zero_grad()', 'zero_grad'), ('4 step before backward', 'order'),
        ('2 target shape (N,)', 'shape')]
f = Figure('SE04', 'bug_effects', 4.9)
f.text(.5, .2, 11, '**Test R² reported by the script,** mean of five random splits', 14)
zero, unit = 5.0, 5.0
for i, (label, key) in enumerate(bars):
    y, v = .75 + i * .52, mean[key]
    f.text(.3, y, 4.0, label, 13, align='right', h=.38, bold=not i)
    if v < -1:
        f.box(4.5, y, .5, .38, fill=ORANGE, line=False)
        f.text(5.15, y, 5, f'{v:.0f}'.replace('-', '−') + ' (off the chart)', 13, h=.38, bold=True)
        continue
    left = zero + min(v, 0) * unit
    f.box(left, y, max(abs(v) * unit, .03), .38, fill=BLUE if v > .5 else ORANGE, line=False)
    f.text(zero + max(v, 0) * unit + .15, y, 1, f'{v:.2f}'.replace('-0.00', '0.00').replace('-', '−'), 13, h=.38, bold=True)
f.line(zero, .7, zero, 4.45, weight=1.5)
f.text(zero - .5, 4.45, 1, '0', 12, align='center')
f.text(zero + unit - .5, 4.45, 1, '1', 12, align='center')
f.save()

# ---------------------------------------------------------------- 6. weak and strong tests
f = Figure('SE04', 'weak_and_strong_tests', 3.5)
for j, head in enumerate(['correct function', 'broken: always zero']):
    f.text(4.6 + j * 3.6, .25, 3.3, head, 14, align='center', bold=True)
for i, (head, body, results) in enumerate([('SHAPE TEST', 'four values, none negative', ('passes', 'passes')),
                                           ('VALUE TEST', 'wrong by 3, so the error is 9', ('passes', 'fails'))]):
    y = .75 + i * 1.3
    f.text(.5, y + .15, 4.0, head, 15, bold=True)
    f.text(.5, y + .55, 4.0, body, 13)
    for j, result in enumerate(results):
        good = (result == 'passes') == (j == 0)
        f.box(4.6 + j * 3.6, y, 3.3, 1.05, result + ('' if good else '\nbug missed') + ('\nbug caught' if result == 'fails' else ''),
              fill=BLUE if good else ORANGE, line=False, size=15, colour=WHITE, bold=True)
f.save()

# ---------------------------------------------------------------- 7. autonomy ladder
f = Figure('SE04', 'autonomy', 4.6)
for i, (head, does, you) in enumerate([('INLINE', 'suggests the next lines', 'read it'), ('CHAT', 'answers and explains', 'check it'),
                                       ('EDIT', 'proposes changes to files', 'review every change'),
                                       ('AGENT', 'edits files and runs commands', 'tests, and approve each command')]):
    x, h = .5 + i * 2.8, 1.3 + i * .62
    top = 3.5 - h
    f.box(x, top, 2.6, h, fill=BLUE if i == 3 else None)
    colour = GREY if i == 3 else BLUE
    f.text(x + .15, top + .15, 2.3, head, 16, colour, bold=True)
    f.text(x + .15, top + .55, 2.35, does, 13, colour, gap=0)
    f.text(x, 3.65, 2.6, f'**You:** {you}', 13)
f.save()
