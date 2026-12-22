"""Tests for the Session 5 helpers, on artificial images: cached images, plots and Grad-CAM."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import utils
from utils.data import CachedImageFolder, neu_transforms
from utils.models import MobileNetV1, SimpleCNN

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def image_folder(tmp_path):
    rng = np.random.default_rng(0)
    for cls in ('crazing', 'patches'):
        (tmp_path / cls).mkdir()
        for i in range(3):
            Image.fromarray(rng.integers(0, 255, (200, 200), np.uint8)).save(tmp_path / cls / f'{cls}_{i}.png')
    return tmp_path


def test_cached_image_folder_matches_image_folder(image_folder):
    from torchvision.datasets import ImageFolder
    plain, cached = ImageFolder(image_folder, neu_transforms(False)), CachedImageFolder(image_folder, neu_transforms(False))
    assert cached.classes == plain.classes and cached.targets == plain.targets
    assert all(torch.equal(a[0], b[0]) and a[1] == b[1] for a, b in zip(plain, cached))
    for path, _ in cached.samples:
        Path(path).unlink()                                             # the files are no longer needed
    assert cached[0][0].shape == (1, 128, 128)


def test_cached_images_are_still_augmented(image_folder):
    utils.set_seed(0)
    data = CachedImageFolder(image_folder, neu_transforms(True))
    assert not torch.equal(data[0][0], data[0][0])


def test_grad_cam_finds_the_region_that_drives_the_score():
    """A network that only counts bright pixels must look at the bright square."""
    conv = torch.nn.Conv2d(1, 1, 1, bias=False)
    torch.nn.init.ones_(conv.weight)
    head = torch.nn.Linear(1, 2, bias=False)
    head.weight.data = torch.tensor([[-1.], [1.]])
    model = torch.nn.Sequential(conv, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), head)
    image = torch.zeros(1, 1, 16, 16)
    image[..., 2:6, 9:13] = 1
    cam, target = utils.plotting.grad_cam(model, image, conv)
    assert target == 1 and cam.shape == (16, 16)
    assert cam[2:6, 9:13].min() == 1 and cam.sum() == 16
    assert not conv._forward_hooks


def test_session_5_plots(image_folder):
    classes = ['crazing', 'patches']
    data = CachedImageFolder(image_folder, neu_transforms(False))
    images, labels = torch.stack([x for x, _ in data]), torch.tensor(data.targets)
    grid = utils.plotting.plot_image_grid(images, [f'image {i}' for i in range(6)], cols=3)
    assert {a.text for a in grid.layout.annotations} == {f'image {i}' for i in range(6)}
    probs = torch.tensor([[.9, .1]] * 6)
    titles = [a.text for a in utils.plotting.plot_predictions(images, labels, probs, classes).layout.annotations]
    assert sum(t.startswith('✅') for t in titles) == 3 and sum('true: patches' in t for t in titles) == 3
    assert utils.plotting.plot_confusion(torch.eye(2, dtype=torch.long) * 3, classes).data
    assert utils.plotting.plot_accuracy_vs_size({'a': {'parameters': 1e5, 'test accuracy': .9}}).data
    model = MobileNetV1(n_classes=2)
    assert utils.plotting.plot_grad_cam(model, model.blocks[-1].pointwise, data, [0, 3], classes).data


def test_slide_numbers_match_the_models():
    n_params = lambda model: sum(p.numel() for p in model.parameters())     # noqa: E731
    assert n_params(SimpleCNN()) == 526_998 and n_params(MobileNetV1()) == 135_174
    assert n_params(utils.models.resnet18_classifier(6, pretrained=False)) == 11_179_590
    block = utils.models.DepthwiseSeparableConv(128, 256)
    assert block.depthwise.weight.numel() + block.pointwise.weight.numel() == 33_920
    assert torch.nn.Conv2d(128, 256, 3, bias=False).weight.numel() == 294_912


def test_notebook_mobilenet_fits_the_checkpoint_model():
    """utils.catch_up loads weights by name, so the notebook block must use the names of utils.models."""
    nb = json.loads(next((ROOT / 'solutions').glob('SE05_SL_*.ipynb')).read_text(encoding='utf-8'))
    scope = {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}
    for cell in nb['cells']:
        src = ''.join(cell['source'])
        if cell['cell_type'] == 'code' and src.startswith(('# Exercise 5 ', '# ▶️ Run: assemble the MobileNet')):
            exec(src, scope)
    ours, reference = scope['MobileNetV1']().state_dict(), MobileNetV1().state_dict()
    assert {k: v.shape for k, v in ours.items()} == {k: v.shape for k, v in reference.items()}
