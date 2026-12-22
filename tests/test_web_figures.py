"""Tests for the interactive figures inside the notebooks."""

import html
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from utils.ml import train_model
from utils.plotting import web_figures

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def shown(monkeypatch):
    pages = []
    monkeypatch.setattr(web_figures, 'display', lambda output: pages.append(html.unescape(output.data)))
    return pages


def replay_data(page):
    return json.loads(re.search(r'const D = (\{.*?\}), \$ = id', page, re.S)[1])


def test_notebooks_only_use_website_figures_that_exist():
    used = 0
    for path in sorted((ROOT / 'solutions').glob('SE*_SL_*.ipynb')):
        text = '\n'.join(''.join(c['source']) for c in json.loads(path.read_text(encoding='utf-8'))['cells'])
        calls = re.findall(r'web_figure\("([\w-]+)", "([\w-]+)"\)', text)
        links = re.findall(r'github\.io/uom_fse_dl_workshop/sessions/([\w-]+)\.html#(fig-[\w-]+)', text)
        for page, figure in calls + links:
            used += 1
            assert f'id="{figure}"' in (ROOT / 'website' / 'sessions' / f'{page}.html').read_text(encoding='utf-8'), path.name
    assert used >= 16


def test_web_figure_shows_one_figure(shown, monkeypatch):
    monkeypatch.setattr(web_figures, 'WEBSITE', (ROOT / 'website').as_uri() + '/')
    web_figures.web_figure('cnn', 'fig-convolution')
    assert '<iframe' in shown[0] and '<base href=' in shown[0] and 'getElementById("fig-convolution")' in shown[0]
    with pytest.raises(ValueError):
        web_figures.web_figure('cnn', 'fig-unknown')


def test_web_figure_offers_a_link_without_a_connection(shown, monkeypatch):
    monkeypatch.setattr(web_figures, 'WEBSITE', (ROOT / 'nowhere').as_uri() + '/')
    web_figures.web_figure('cnn', 'fig-convolution')
    assert 'did not load' in shown[0] and 'cnn.html#fig-convolution' in shown[0]


def test_replay_fit_thins_out_steps_and_survives_divergence(shown):
    losses = [10.0 ** k for k in range(300)] + [float('inf'), float('nan')]
    web_figures.replay_fit([0, 1], [1, 2], [0, 1], [np.array([v, v]) for v in losses], losses, y_label='a </script> label')
    data = replay_data(shown[0])
    assert len(data['frames']) == len(data['steps']) == web_figures.MAX_FRAMES
    assert data['steps'][-1] == 301 and data['curves']['loss'][-1] is None and data['frames'][-1] == [None, None]
    assert shown[0].count('</script>') == 2                             # the label cannot end the script
    with pytest.raises(ValueError):
        web_figures.replay_fit([0], [0], [0], [[0], [0]], [1.0])


def test_replay_images_and_classes(shown):
    web_figures.replay_images({'photo': torch.randn(3, 300, 400)}, {'prediction': torch.rand(4, 20, 30)}, [1, 2, 3, 4])
    data = replay_data(shown[0])
    assert len(data['frames']) == 4 and data['frames'][0][0].startswith('data:image/png;base64,')
    web_figures.replay_classes(torch.rand(2, 8, 8), ['a', 'b'], [torch.tensor([[0., 0], [0, 100]])], [1.0])
    assert replay_data(shown[1])['frames'] == [[[.5, .5], [0, 1]]]


def test_train_model_records_snapshots_without_changing_the_result():
    def run(**kwargs):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.BatchNorm1d(8), torch.nn.Dropout(.5), torch.nn.Linear(8, 1))
        x = torch.randn(32, 3)
        return train_model(model, torch.nn.MSELoss(), torch.optim.SGD(model.parameters(), lr=.1), train_inputs=x,
                           train_targets=x.sum(1, keepdim=True), num_epochs=3, device='cpu', verbose=False,
                           return_history=True, **kwargs)
    plain, history = run()
    watched, recorded = run(snapshot=torch.ones(2, 3))
    assert 'snapshots' not in history and [tuple(s.shape) for s in recorded['snapshots']] == [(2, 1)] * 3
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), watched.state_dict().values()))
