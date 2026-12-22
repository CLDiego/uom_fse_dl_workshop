"""Tests for Session 7. The notebook runs with artificial images and an untrained stand-in for DINOv2."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

import utils

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'solutions' / 'SE07_SL_Attention_and_Foundation_Models.ipynb'


def _nut(rng, defect=None):
    """A bright ring on a dark background, like an MVTec metal nut. Returns the image and the defect mask."""
    image, mask = Image.new('RGB', (256, 256), (15, 15, 18)), Image.new('L', (256, 256), 0)
    draw, draw_mask = ImageDraw.Draw(image), ImageDraw.Draw(mask)
    draw.ellipse((30, 30, 226, 226), fill=(110, 110, 115))
    draw.ellipse((90, 90, 166, 166), fill=(15, 15, 18))
    if defect:
        x, y = rng.integers(45, 70, 2)
        box = (int(x), int(y), int(x) + 45, int(y) + 45)
        draw.rectangle(box, fill={'scratch': (250, 250, 250), 'color': (230, 40, 20)}[defect])
        draw_mask.rectangle(box, fill=255)
    noise = rng.normal(0, 4, (256, 256, 3))
    return Image.fromarray((np.asarray(image) + noise).clip(0, 255).astype(np.uint8)), mask


@pytest.fixture
def artificial(tmp_path, monkeypatch):
    """Artificial MVTec and EuroSAT images, untrained models, no downloads and no windows."""
    import matplotlib
    matplotlib.use('Agg')
    import plotly.graph_objects as go
    import timm

    rng = np.random.default_rng(0)
    mvtec = tmp_path / 'datasets' / 'mvtec_ad' / 'metal_nut'
    for folder, n, defect in [('train/good', 48, None), ('test/good', 16, None), ('test/scratch', 16, 'scratch'),
                              ('test/color', 16, 'color')]:
        (mvtec / folder).mkdir(parents=True)
        truth = mvtec / 'ground_truth' / folder.split('/')[1]
        truth.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            image, mask = _nut(rng, defect)
            image.save(mvtec / folder / f'{i:03d}.png')
            if defect:
                mask.save(truth / f'{i:03d}_mask.png')

    class FakeEuroSAT(torch.utils.data.Dataset):
        classes = [f'class {c}' for c in range(10)]
        targets = [c for c in range(10) for _ in range(10)]

        def __init__(self, root, download, transform=None):
            self.transform = transform

        def __len__(self):
            return len(self.targets)

        def __getitem__(self, i):
            image = Image.new('RGB', (64, 64), (20 * self.targets[i], 100, 50))
            return (self.transform(image) if self.transform else image), self.targets[i]

    create = timm.create_model
    monkeypatch.setattr(timm, 'create_model', lambda *a, pretrained=False, **kw: create(*a, pretrained=False, **kw))
    monkeypatch.setattr('torchvision.datasets.EuroSAT', FakeEuroSAT)
    resnet = utils.models.resnet18_classifier
    monkeypatch.setattr(utils.models, 'resnet18_classifier', lambda n: resnet(n, pretrained=False))
    monkeypatch.setattr(go.Figure, 'show', lambda self, *a, **kw: None)
    monkeypatch.setenv('WORKSHOP_FAST', '1')
    monkeypatch.chdir(tmp_path)


def test_notebook_runs_with_artificial_data(artificial, capsys):
    namespace = {'__name__': 'se07'}
    for i, cell in enumerate(json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']):
        if cell['cell_type'] == 'code':
            exec(compile(''.join(cell['source']), f'cell {i}', 'exec'), namespace)
    out = capsys.readouterr().out
    # The untrained stand-in cannot reach the few-shot accuracy, so that one check may fail.
    assert out.count('❌') <= 1, out
    assert namespace['train_X'].shape == (120, 384)
    assert namespace['patch_scores'].shape[1] == 256
    assert namespace['roc_auc_score'](namespace['is_defect'], namespace['image_scores']) > .9
    assert namespace['maps'].shape == (5, 16, 16)


def test_pick_per_class():
    labels = torch.tensor([0] * 10 + [1] * 3)
    picks = utils.data.pick_per_class(labels, 5)
    assert sorted(labels[picks].tolist()) == [0] * 5 + [1] * 3 and len(set(picks.tolist())) == 8
    assert (picks == utils.data.pick_per_class(labels, 5)).all()
    assert (picks != utils.data.pick_per_class(labels, 5, seed=1)).any()


def test_interrupted_mvtec_download_is_repeated(tmp_path, monkeypatch):
    hub = pytest.importorskip('huggingface_hub')
    calls = []

    def download(repo, repo_type, allow_patterns, local_dir):
        calls.append(allow_patterns)
        (local_dir / 'metal_nut' / 'train' / 'good').mkdir(parents=True, exist_ok=True)
        if len(calls) == 1:
            raise ConnectionError('network lost')

    monkeypatch.setattr(hub, 'snapshot_download', download)
    with pytest.raises(ConnectionError):
        utils.data.get_mvtec('metal_nut', tmp_path)
    utils.data.get_mvtec('metal_nut', tmp_path)
    utils.data.get_mvtec('metal_nut', tmp_path)
    assert len(calls) == 2


def test_saved_results(tmp_path, monkeypatch, capsys):
    path = tmp_path / 'saved.npz'
    np.savez(path, patch_scores=np.ones((2, 256), np.float16), kinds=np.array(['good', 'bent']))
    monkeypatch.setattr('utils.data.loaders._read_bytes', lambda name: path.read_bytes())
    saved = utils.data.load_se07_results('metal_nut')
    assert saved['patch_scores'].dtype == torch.float32 and saved['kinds'] == ['good', 'bent']
    monkeypatch.setattr('utils.data.loaders._read_bytes', lambda name: open(tmp_path / 'missing').read())
    assert utils.data.load_se07_results('metal_nut') is None
    assert 'No saved results' in capsys.readouterr().out
