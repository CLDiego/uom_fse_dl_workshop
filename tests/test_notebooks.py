"""Tests for the notebook build tool, utils.check and the Day 1 data loaders."""

import importlib.util
import json
import wave
from pathlib import Path

import numpy as np
import pytest

import utils

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('build_notebooks', ROOT / 'tools' / 'build_notebooks.py')
build_notebooks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_notebooks)


def _nb(cells, managed=True):
    meta = {'workshop': {'build_ca': True}} if managed else {}
    return {'cells': cells, 'metadata': meta, 'nbformat': 4, 'nbformat_minor': 5}


def _code(src):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': 3, 'outputs': [{'output_type': 'stream'}],
            'source': src}


def test_fill_markers_and_solution_reveal(tmp_path, monkeypatch):
    sl = tmp_path / 'solutions' / 'SE09_SL_Demo.ipynb'
    sl.parent.mkdir()
    sl.write_text(json.dumps(_nb([
        {'cell_type': 'markdown', 'metadata': {}, 'source': 'See solutions/SE09_SL_Demo.ipynb'},
        _code('# Exercise 1: add\n    y = x + 1  # @fill y = x + ___\nz = 2  # @fill\n'),
        _code('# @sl-only\nassert y == 2\n'),
        _code('print(y)\n'),
    ])))
    monkeypatch.setattr(build_notebooks, 'ROOT', tmp_path)
    ca_path, ca, blanks = build_notebooks.build(sl)

    assert ca_path == tmp_path / 'SE09_CA_Demo.ipynb'
    sources = [''.join(c['source']) for c in ca['cells']]
    assert 'SE09_CA_Demo.ipynb' in sources[0]
    assert '    y = x + ___' in sources[1] and '\n___' in sources[1]
    assert blanks == 2
    assert sources[2].startswith('<details>') and 'y = x + 1' in sources[2] and '@fill' not in sources[2]
    assert 'utils.show_solution("SE09", 1' in sources[2]
    assert not any('@sl-only' in s for s in sources)          # solution-only cell dropped
    assert all(c.get('outputs') == [] for c in ca['cells'] if c['cell_type'] == 'code')


def test_strip_markers_in_show_solution():
    from utils.helpers import strip_markers
    assert strip_markers('loss.backward()  # @fill ___') == 'loss.backward()'


def test_code_along_notebooks_are_in_sync():
    assert build_notebooks.main(['--check']) == 0


def test_check_helper(capsys):
    assert utils.check(True, 'fine') is True
    assert utils.check(lambda: undefined_name > 0, hint='define it') is False  # noqa: F821
    out = capsys.readouterr().out
    assert '✅ fine' in out and '💡 Hint: define it' in out and 'NameError' in out


def test_load_airfoil():
    df = utils.data.load_airfoil()
    assert df.shape == (1503, 6)
    assert list(df.columns) == utils.data.AIRFOIL_COLUMNS
    assert df['spl_db'].between(100, 145).all()


def test_load_heart_sample():
    audio, sr = utils.data.load_heart_sample('normal')
    assert sr == 4000 and audio.dtype == np.float32 and len(audio) == 15 * sr
    with pytest.raises(ValueError):
        utils.data.load_heart_sample('unknown')


def _write_wav(path, seconds, sr=4000, freq=50.0):
    t = np.arange(int(seconds * sr)) / sr
    data = (0.3 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(data.tobytes())


def test_load_hls_cmds_on_synthetic_data(tmp_path):
    pytest.importorskip('librosa')
    (tmp_path / 'Mix').mkdir()
    (tmp_path / 'HS').mkdir()
    mix_rows, hs_rows = [], []
    for i in range(5):
        _write_wav(tmp_path / 'Mix' / f'H{i:04d}.wav', 6)
        mix_rows.append({'Heart Sound Type': 'Normal', 'Heart Sound ID': f'H{i:04d}'})
    for i, kind in enumerate(['Normal', 'S3', 'Normal']):
        _write_wav(tmp_path / 'HS' / f'X_{i}.wav', 6, freq=50 if kind == 'Normal' else 120)
        hs_rows.append({'Heart Sound Type': kind, 'Heart Sound ID': f'X_{i}'})
    import pandas as pd
    pd.DataFrame(mix_rows).to_csv(tmp_path / 'Mix.csv', index=False)
    pd.DataFrame(hs_rows).to_csv(tmp_path / 'HS.csv', index=False)

    data = utils.data.load_hls_cmds(tmp_path, verbose=False)
    # 6 s recordings, 3 s segments with 50% overlap -> 3 segments per recording
    assert len(data['X_train']) + len(data['X_val']) == 5 * 3
    assert len(data['X_val']) == 3                           # one whole recording, never split
    assert data['X_test'].shape[0] == 9 and data['y_test'].sum() == 3
    assert data['X_train'].shape[1] == data['n_mfcc'] * data['n_frames']


spec_sb = importlib.util.spec_from_file_location('set_branch', ROOT / 'tools' / 'set_branch.py')
set_branch = importlib.util.module_from_spec(spec_sb)
spec_sb.loader.exec_module(set_branch)


def test_set_branch_rewrites_setup_cell_and_badges(tmp_path):
    nb = _nb([
        {'cell_type': 'markdown', 'metadata': {},
         'source': '[![Open In Colab](x)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/'
                   'blob/dev-v2/SE09_CA_Demo.ipynb)'},
        _code('REPO_BRANCH = "dev-v2"  # branch\ntry:\n    pass\nexcept Exception:\n    REPO_BRANCH = "main"\n'),
    ])
    path = tmp_path / 'SE09_SL_Demo.ipynb'
    path.write_text(json.dumps(nb))
    assert set_branch.notebook_branches(path) == {'dev-v2'}
    assert set_branch.rewrite_notebook(path, 'main')
    assert set_branch.notebook_branches(path) == {'main'}
    text = path.read_text()
    assert 'REPO_BRANCH = \\"main\\"  # branch' in text and '/blob/main/SE09_CA_Demo.ipynb' in text
    assert set_branch._rewrite_text('![](https://github.com/CLDiego/uom_fse_dl_workshop/raw/dev-v2/figs/a.png)',
                                    'main') == '![](https://github.com/CLDiego/uom_fse_dl_workshop/raw/main/figs/a.png)'
    assert not set_branch.rewrite_notebook(path, 'main')       # idempotent
    set_branch.rewrite_notebook(path, 'dev-v3')
    assert '    REPO_BRANCH = \\"main\\"' in path.read_text()       # fallback line never rewritten


def test_repository_notebooks_and_manifests_are_consistent():
    branches = set()
    for path in set_branch._notebooks(ROOT):
        branches |= set_branch.notebook_branches(path)
    assert len(branches) == 1, f'notebooks point at several branches: {branches}'
    assert set_branch.main([branches.pop(), '--check']) == 0


def test_manifest_lists_every_helper_file():
    listed = set((ROOT / 'colab_files.txt').read_text().split())
    for path in (ROOT / 'utils').rglob('*.py'):
        if '__pycache__' not in path.parts:
            assert path.relative_to(ROOT).as_posix() in listed
    urls = (ROOT / 'colab_utils.txt').read_text().split()
    assert len(urls) == len(listed) and all(u.endswith(tuple(listed)) for u in urls)


def test_fills_from_cell_metadata_keep_solutions_clean(tmp_path, monkeypatch):
    cell = _code('# Exercise 2: grads\nloss.backward()  # backprop\nstep()\n')
    cell['metadata'] = {'workshop': {'fills': [{'line': 'loss.backward()  # backprop', 'blank': '___              # backprop'}]}}
    hidden = _code('assert ok\n')
    hidden['metadata'] = {'workshop': {'sl_only': True}}
    sl = tmp_path / 'solutions' / 'SE09_SL_Meta.ipynb'
    sl.parent.mkdir()
    sl.write_text(json.dumps(_nb([cell, hidden])))
    monkeypatch.setattr(build_notebooks, 'ROOT', tmp_path)
    _, ca, blanks = build_notebooks.build(sl)
    sources = [''.join(c['source']) for c in ca['cells']]
    assert blanks == 1 and '___              # backprop' in sources[0]
    assert 'loss.backward()  # backprop' in sources[1]                 # solution reveal is the clean code
    assert len(ca['cells']) == 2                                        # sl_only cell dropped
    assert 'workshop' not in ca['cells'][0]['metadata']                 # no authoring metadata in CA


def test_solution_notebooks_contain_no_authoring_markers():
    for path in (ROOT / 'solutions').glob('SE*_SL_*.ipynb'):
        assert '@fill' not in path.read_text() and '@sl-only' not in path.read_text(), path.name
