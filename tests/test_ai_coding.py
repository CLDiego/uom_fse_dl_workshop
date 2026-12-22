"""Tests for the SE04 verification helpers and the SE07 dataset helpers."""

import textwrap

import pandas as pd
import pytest
import torch

import utils
from utils.ai_coding import check_dataset, check_training_code, run_tests

FIXED = '''
import torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def prepare_data(df, seed=0):
    X, y = df.iloc[:, :5].values, df[["spl_db"]].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    scaler = StandardScaler().fit(X_train)
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    return t(scaler.transform(X_train)), t(y_train), t(scaler.transform(X_test)), t(y_test), scaler

def make_model():
    return nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

def train(model, X, y, epochs=50, lr=3e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
    return model

def predict(model, X):
    model.eval()
    with torch.inference_mode():
        return model(X)

def pick_lr(X_fit, y_fit, X_val, y_val, epochs=5):
    return 3e-3

def run_experiment(df, epochs=50):
    X_tr, y_tr, X_te, y_te, scaler = prepare_data(df)
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, random_state=0)
    lr = pick_lr(X_fit, y_fit, X_val, y_val)
    model = train(make_model(), X_tr, y_tr, epochs=epochs, lr=lr)
    return {"model": model, "X_test": X_te, "y_test": y_te}
'''

BUGGY = (FIXED
         .replace('scaler = StandardScaler().fit(X_train)', 'scaler = StandardScaler().fit(X)')
         .replace('df[["spl_db"]].values', 'df["spl_db"].values')
         .replace('        optimizer.zero_grad()\n', '')
         .replace('        loss.backward()\n        optimizer.step()', '        optimizer.step()\n        loss.backward()')
         .replace('    model.eval()\n', '')
         .replace('lr = pick_lr(X_fit, y_fit, X_val, y_val)', 'lr = pick_lr(X_tr, y_tr, X_te, y_te)'))


@pytest.fixture(scope='module')
def airfoil():
    return utils.data.load_airfoil()


def _namespace(code):
    ns = {}
    exec(textwrap.dedent(code), ns)
    return ns


def test_fixed_script_passes(airfoil, capsys):
    assert check_training_code(_namespace(FIXED), airfoil)
    assert '6/6 bugs fixed' in capsys.readouterr().out


def test_every_planted_bug_is_detected(airfoil, capsys):
    assert BUGGY != FIXED
    assert not check_training_code(_namespace(BUGGY), airfoil)
    out = capsys.readouterr().out
    assert out.count('❌') == 6 and '0/6 bugs fixed' in out


@pytest.mark.parametrize('n', range(6))
def test_each_bug_detected_on_its_own(airfoil, capsys, n):
    swaps = [
        ('scaler = StandardScaler().fit(X_train)', 'scaler = StandardScaler().fit(X)'),
        ('df[["spl_db"]].values', 'df["spl_db"].values'),
        ('        optimizer.zero_grad()\n', ''),
        ('        loss.backward()\n        optimizer.step()', '        optimizer.step()\n        loss.backward()'),
        ('    model.eval()\n', ''),
        ('lr = pick_lr(X_fit, y_fit, X_val, y_val)', 'lr = pick_lr(X_tr, y_tr, X_te, y_te)'),
    ]
    code = FIXED.replace(*swaps[n])
    assert not check_training_code(_namespace(code), airfoil)
    out = capsys.readouterr().out
    assert out.count('❌') == 1 and f'❌ {n + 1}.' in out


def test_check_dataset(airfoil, capsys):
    class Good(torch.utils.data.Dataset):
        def __init__(self, df):
            self.df = df
        def __len__(self):
            return len(self.df)
        def __getitem__(self, i):
            row = self.df.iloc[i]
            return (torch.tensor(row.iloc[:5].values, dtype=torch.float32),
                    torch.tensor([row['spl_db']], dtype=torch.float32))

    class WrongShape(Good):
        def __getitem__(self, i):
            x, y = super().__getitem__(i)
            return x.double(), y[0]

    assert check_dataset(Good, airfoil)
    assert not check_dataset(WrongShape, airfoil)


def test_run_tests(capsys):
    def test_ok():
        assert 1 + 1 == 2

    def test_bad():
        assert 1 + 1 == 3

    def test_crash():
        raise ValueError('boom')

    assert run_tests({'test_ok': test_ok, 'test_bad': test_bad, 'test_crash': test_crash, 'helper': len}) == (1, 2)
    out = capsys.readouterr().out
    assert '✅ test_ok' in out and '❌ test_bad' in out and '💥 test_crash' in out


def test_mvtec_files_layout(tmp_path):
    from PIL import Image
    import numpy as np
    root = tmp_path / 'metal_nut'
    for rel in ['train/good/000.png', 'test/good/000.png', 'test/scratch/000.png']:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(root / rel)
    (root / 'ground_truth' / 'scratch').mkdir(parents=True)
    Image.fromarray(np.zeros((8, 8), np.uint8)).save(root / 'ground_truth' / 'scratch' / '000_mask.png')
    files = utils.data.mvtec_files(root)
    assert len(files['train']) == 1
    assert {(d, m is not None) for _, m, d in files['test']} == {('good', False), ('scratch', True)}
    assert utils.data.get_mvtec('metal_nut', tmp_path) == root            # existing folder: no download
    with pytest.raises(ValueError):
        utils.data.get_mvtec('spaceship', tmp_path)


def _exercise_cell(path, number):
    import json
    from pathlib import Path
    nb = json.loads((Path(utils.find_project_root()) / path).read_text())
    return next(''.join(c['source']) for c in nb['cells']
                if c['cell_type'] == 'code' and ''.join(c['source']).startswith(f'# Exercise {number} '))


SE04_PRELUDE = '''
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
'''


def _se04_script(path):
    return SE04_PRELUDE + '\n\n'.join(_exercise_cell(path, n) for n in (2, 3, 4))


def test_se04_code_along_has_all_six_bugs_and_solution_fixes_them(airfoil, capsys):
    buggy = _namespace(_se04_script('SE04_CA_AI_Assisted_Coding.ipynb'))
    for bugs in ((1, 2), (3, 4), (5, 6)):                      # two bugs in each part
        assert not check_training_code(buggy, airfoil, bugs)
        assert '0/2 bugs fixed' in capsys.readouterr().out
    fixed = _namespace(_se04_script('solutions/SE04_SL_AI_Assisted_Coding.ipynb'))
    assert check_training_code(fixed, airfoil)
    assert '6/6 bugs fixed' in capsys.readouterr().out
    assert fixed['run_experiment'](airfoil)[1] > .9


def test_checks_need_only_their_own_part(airfoil):
    prepare = _namespace(SE04_PRELUDE + _exercise_cell('solutions/SE04_SL_AI_Assisted_Coding.ipynb', 2))
    assert check_training_code(prepare, airfoil, bugs=(1, 2))
    assert not check_training_code(prepare, airfoil, bugs=(3, 4))


def test_se04_tool_guidance_agrees_everywhere():
    """The notebook, the slides and the cheat sheet list the same tools and the same date."""
    import json
    from pathlib import Path
    pptx = pytest.importorskip('pptx')
    root = Path(utils.find_project_root())
    notebook = '\n'.join(''.join(c['source']) for c in json.loads(
        (root / 'solutions/SE04_SL_AI_Assisted_Coding.ipynb').read_text(encoding='utf-8'))['cells'])
    slides = '\n'.join(sh.text_frame.text for s in pptx.Presentation(root / 'slides/SE04.pptx').slides
                       for sh in s.shapes if sh.has_text_frame)
    sheet = (root / 'docs/ai_coding_cheatsheet.md').read_text(encoding='utf-8')
    for text in (notebook, slides, sheet):
        text = text.replace('’', "'")
        for phrase in ('Microsoft 365 Copilot', 'Copilot Chat', 'NebulaONE', 'GitHub Copilot', "Colab's AI features",
                       'Coding agents', '22 December 2026'):
            assert phrase in text


def test_se04_slides_show_the_buggy_code_of_the_notebook():
    pptx = pytest.importorskip('pptx')
    from pathlib import Path
    panels = 0
    for slide in pptx.Presentation(Path(utils.find_project_root()) / 'slides/SE04.pptx').slides:
        for shape in slide.shapes:
            if shape.name.startswith('buggy SE04'):
                panels += 1
                cell = _exercise_cell('SE04_CA_AI_Assisted_Coding.ipynb', shape.name.split()[-1])
                assert all(line.strip() in cell for line in shape.text_frame.text.split('\n'))
    assert panels == 4


def test_zero_grad_outside_loop_is_caught(airfoil, capsys):
    outside = FIXED.replace(
        '    model.train()\n    for epoch in range(epochs):\n        optimizer.zero_grad()\n',
        '    model.train()\n    optimizer.zero_grad()\n    for epoch in range(epochs):\n',
    )
    assert not check_training_code(_namespace(outside), airfoil)
    out = capsys.readouterr().out
    assert '❌ 3.' in out
