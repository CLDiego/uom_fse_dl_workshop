"""Tests for Session 6: the plotting helpers and the code participants write or take home."""

import json
import re

import matplotlib
import pytest
import torch
import torch.nn as nn

import utils
from utils.data import segmentation_transforms

matplotlib.use('Agg')
ROOT = utils.find_project_root()


@pytest.fixture(scope='module')
def code_cells():
    nb = json.loads(next((ROOT / 'solutions').glob('SE06_SL_*.ipynb')).read_text(encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def _define(cells, name, **names):
    """Run only the function or class ``name`` from the notebook and return it."""
    cell = next(c for c in cells if re.search(rf'^(def|class) {name}\b', c, re.M))
    block = re.search(rf'^(?:def|class) {name}\b.*?(?=^\S|\Z)', cell, re.M | re.S)[0]
    scope = {'torch': torch, 'nn': nn, 'utils': utils, 'device': torch.device('cpu'), **names}
    exec(block, scope)
    return scope[name]


def test_soft_dice_exercise_matches_the_library(code_cells):
    loss = _define(code_cells, 'soft_dice_loss')
    logits, target = torch.randn(3, 1, 16, 16), (torch.rand(3, 1, 16, 16) > .9).float()
    assert torch.isclose(loss(logits, target), utils.ml.soft_dice_loss(logits, target))


def test_sort_pixels_gives_the_dice_score(code_cells):
    sort_pixels = _define(code_cells, 'sort_pixels')
    probs, truth = torch.rand(1, 1, 32, 32), torch.rand(1, 1, 32, 32) > .7
    found, missed, false_alarm = (m.sum().item() for m in sort_pixels(probs, truth, .5))
    dice = 2 * found / (2 * found + missed + false_alarm)
    assert dice == pytest.approx(utils.ml.dice_score(probs.logit(), truth.float()), abs=1e-5)


def test_notebook_unet_loads_catch_up_checkpoints(code_cells):
    parts = {}
    for name in ('DoubleConv', 'Down', 'Up', 'UNet'):
        parts[name] = _define(code_cells, name, **parts)
    parts['UNet']().load_state_dict(utils.models.UNet().state_dict())


@pytest.mark.parametrize('height, width', [(256, 256), (384, 544), (300, 700)])
def test_tiled_prediction_covers_the_image_once(code_cells, height, width):
    class FirstChannel(nn.Module):
        def forward(self, x):
            return x[:, :1]

    image = torch.randn(3, height, width)
    probs = _define(code_cells, 'predict_tiled')(FirstChannel(), image)
    assert torch.allclose(probs, torch.sigmoid(image[:1]), atol=1e-5)


def test_plots_accept_notebook_tensors():
    from torchvision import tv_tensors
    photo = tv_tensors.Image(torch.rand(3, 64, 96))
    mask = tv_tensors.Mask((torch.rand(1, 64, 96) > .9).float())
    utils.plotting.show_augmented(photo, mask, segmentation_transforms(True, (32, 32)), n=2)
    parts = tuple(torch.rand(2, 1, 32, 32) > .8 for _ in range(3))
    utils.plotting.show_error_maps(torch.randn(2, 3, 32, 32), {'a': parts, 'b': parts})
    utils.plotting.plot_threshold_sweep([.25, .5, .75], [.5, .6, .7], [.9, .8, .4], [.6, .7, .5])
