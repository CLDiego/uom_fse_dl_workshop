"""Tests for Session 3: heart-sound data, catch-up helper and the notebook's GPU-only code."""

import functools
import http.server
import json
import threading
import zipfile
from pathlib import Path

import numpy as np
import pytest

import utils
from utils import rejoin as rejoin_module
from utils.data import hls

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads(next((ROOT / 'solutions').glob('SE03_SL_*.ipynb')).read_text(encoding='utf-8'))
CODE = [''.join(c['source']) for c in NOTEBOOK['cells'] if c['cell_type'] == 'code']


@pytest.fixture(scope='module')
def sounds(tmp_path_factory):
    """Artificial recordings of 6 s, three segments each."""
    return hls.simulate_heart_sounds(tmp_path_factory.mktemp('hls') / 'HLS-CMDS', seconds=6)


def test_simulated_sounds_have_the_layout_of_the_dataset(sounds):
    assert hls._is_complete(sounds)
    pytest.importorskip('librosa')
    normal, test = utils.data.load_heart_features(sounds)
    assert normal['X'].shape == (13 * 3, 312) and len(set(normal['recording'])) == 13
    assert test['X'].shape == (50 * 3, 312) and (test['y'] == 0).sum() == 9 * 3
    assert set(test['type'][test['y'] == 0]) == {'Normal'}
    assert np.isfinite(normal['X']).all() and np.isfinite(test['X']).all()


def test_classroom_copy_is_used_first(sounds, tmp_path, monkeypatch):
    archive = hls.make_classroom_copy(sounds, tmp_path / 'copy.zip')
    from utils.data import loaders
    monkeypatch.setattr(loaders, '_read_bytes', lambda path: archive.read_bytes())
    monkeypatch.setattr(hls, '_fetch_uci', lambda folder: pytest.fail('the UCI site is not needed'))
    folder = hls.get_heart_sounds(dest_path=tmp_path / 'data')
    assert hls._is_complete(folder) and (folder / 'LICENCE.txt').exists()
    assert (folder / 'HS' / 'F_N_RC.wav').read_bytes() == (sounds / 'HS' / 'F_N_RC.wav').read_bytes()


def _no_copy(path):
    raise OSError('not available')


def test_uci_download_is_the_second_choice(sounds, tmp_path, monkeypatch):
    """The UCI archive holds an archive that holds one archive per collection."""
    served = tmp_path / 'served'
    served.mkdir()
    for part in ('HS', 'Mix'):
        with zipfile.ZipFile(tmp_path / f'{part}.zip', 'w') as z:
            for wav in (sounds / part).glob('*.wav'):
                z.write(wav, f'{part}/{wav.name}')
                z.writestr(f'__MACOSX/{part}/._{wav.name}', b'not a recording')
    with zipfile.ZipFile(tmp_path / 'LS.zip', 'w') as z:                  # lung sounds can have the same file names
        z.writestr('LS/F_N_RC.wav', b'a lung sound')
    with zipfile.ZipFile(tmp_path / 'HLS-CMDS.zip', 'w') as z:
        for name in ('HS.zip', 'LS.zip', 'Mix.zip'):
            z.write(tmp_path / name, name)
        for name in ('HS.csv', 'Mix.csv'):
            z.write(sounds / name, name)
    with zipfile.ZipFile(served / 'outer.zip', 'w') as z:
        z.write(tmp_path / 'HLS-CMDS.zip', 'HLS-CMDS.zip')

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=served)
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    from utils.data import loaders
    monkeypatch.setattr(loaders, '_read_bytes', _no_copy)
    monkeypatch.setenv('NO_PROXY', '127.0.0.1')
    url = f'http://127.0.0.1:{server.server_port}/outer.zip'
    monkeypatch.setattr(hls.json, 'loads', lambda text: {'HLS-CMDS': {'url': url}})
    try:
        folder = hls.get_heart_sounds(dest_path=tmp_path / 'data')
    finally:
        server.shutdown()
    assert folder == tmp_path / 'data' / 'HLS-CMDS' and hls._is_complete(folder)
    assert (folder / 'HS' / 'F_N_RC.wav').read_bytes() == (sounds / 'HS' / 'F_N_RC.wav').read_bytes()


def test_artificial_sounds_are_the_last_resort(tmp_path, monkeypatch, capsys):
    from utils.data import loaders
    monkeypatch.setattr(loaders, '_read_bytes', _no_copy)
    monkeypatch.setattr(hls, '_fetch_uci', _no_copy)
    folder = hls.get_heart_sounds(dest_path=tmp_path)
    assert 'simulated' in folder.name and 'ARTIFICIAL' in capsys.readouterr().out
    with pytest.raises(ValueError):
        hls.get_heart_sounds(source='internet')


def test_rejoin_finds_the_cells_before_each_section():
    counts = [len(rejoin_module.cells_before(NOTEBOOK, n)) for n in range(2, 8)]
    assert counts == sorted(set(counts))                                  # every section adds cells
    before_model = '\n'.join(rejoin_module.cells_before(NOTEBOOK, 3))
    assert 'Exercise 1 ' in before_model and 'Exercise 2 ' not in before_model
    assert 'REPO_BRANCH' not in before_model                              # setup is not repeated
    with pytest.raises(ValueError):
        rejoin_module.cells_before(NOTEBOOK, 99)


@pytest.mark.filterwarnings('ignore')
def test_mixed_precision_cell_runs_when_forced_on_a_cpu():
    """The cell needs a GPU for its timing. Its code path is checked here with a tiny network."""
    import time

    import torch
    import torch.nn as nn
    scope = {'torch': torch, 'nn': nn, 'time': time, 'device': torch.device('cpu'), 'loss_fn': nn.MSELoss()}
    exec(next(c for c in CODE if 'def time_training' in c), scope)
    for amp in (False, True):
        loss, seconds = scope['time_training'](amp, width=16, steps=3)
        assert np.isfinite(loss) and seconds > 0
