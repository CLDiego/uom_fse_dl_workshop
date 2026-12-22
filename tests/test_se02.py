"""Tests for Session 2: neural networks on airfoil noise."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

import utils

ROOT = Path(__file__).resolve().parents[1]
CELLS = json.loads(next((ROOT / 'solutions').glob('SE02_SL_*.ipynb')).read_text(encoding='utf-8'))['cells']
SOURCES = [(c['cell_type'], ''.join(c['source'])) for c in CELLS]


def _live_code():
    for kind, src in SOURCES:
        if kind == 'markdown' and '🏠 Take-home: more depth' in src:
            return
        if kind == 'code' and not src.startswith('# ⚙️'):
            yield src


def test_airfoil_plots():
    df = utils.data.load_airfoil()
    assert len(utils.plotting.plot_spectra(df).data) == 4
    fig = utils.plotting.plot_spectrum_fit(df, {'Constant': lambda X: np.full((len(X), 1), 125.0)})
    assert [t.name for t in fig.data] == ['Measured', 'Constant'] and len(fig.data[0].x) == 19
    assert 'mean +1.0 dB' in utils.plotting.plot_residuals([200, 400], [0, 2]).layout.title.text


def test_catch_up_block_matches_exercises_and_is_enough_to_continue(monkeypatch, capsys):
    """Someone who skips Exercises 1 to 4 can paste the block and run the next cells."""
    import plotly.graph_objects as go
    monkeypatch.setattr(go.Figure, 'show', lambda *a, **k: None)
    block = next(re.search(r'```python\n(.*?)```', src, re.S)[1] for kind, src in SOURCES if '⏩ <b>Fell behind' in src)
    solutions = '\n'.join(src for src in _live_code() if re.match(r'# Exercise [34] ', src))
    for line in filter(str.strip, block.split('\n')):
        assert line in solutions, f'catch-up line is not in Exercise 3 or 4: {line!r}'
    code, space = list(_live_code()), {}
    split = next(i for i, src in enumerate(code) if 'train_test_split(X, y' in src)
    for src in code[:split + 1]:
        exec(src, space)
    exec(block, space)
    for start in ('# ▶️ Run: a fit function', '# ▶️ Run: does the linear', '# ▶️ Run: train the network', '# Exercise 5 '):
        exec(next(src for src in code if src.startswith(start)), space)
    assert .5 < space['rmse_db'] < 3.5


@pytest.mark.parametrize('broken, weight', [('optimizer.zero_grad()', 1.25), ('loss.backward()', 0), ('optimizer.step()', 0)])
def test_recipe_check_finds_a_missing_step(broken, weight, capsys):
    code = list(_live_code())
    exercise = next(src for src in code if src.startswith('# Exercise 3 '))
    check = code[code.index(exercise) + 1]
    import torch
    space = {'torch': torch, 'nn': torch.nn, 'utils': utils}
    exec(exercise.replace(broken, 'pass'), space)
    exec(check, space)
    assert space['toy'].weight.item() == pytest.approx(weight)
    assert '✅' not in capsys.readouterr().out
