"""Tests for the Day 2 helpers: NEU preparation, segmentation data, models, losses and catch-up."""

import importlib.util
import json
import subprocess

import numpy as np
import pytest
import torch
from PIL import Image

import utils
from utils.data import SegmentationFolder, neu_transforms, prepare_neu_cls, segmentation_transforms
from utils.ml import DiceBCELoss, dice_score, iou_score, soft_dice_loss
from utils.models import MobileNetV1, ResNetUNet, SimpleCNN, UNet


def test_prepare_neu_cls_stratified_split(tmp_path):
    src = tmp_path / 'raw' / 'train' / 'train' / 'images'
    src.mkdir(parents=True)
    for cls in ['crazing', 'pitted_surface']:
        for i in range(20):
            Image.fromarray(np.full((8, 8), i, np.uint8)).save(src / f'{cls}_{i}.jpg')
    out = prepare_neu_cls(tmp_path / 'raw', tmp_path / 'split', val_fraction=0.2, test_fraction=0.2, verbose=False)
    for split, n in [('train', 12), ('val', 4), ('test', 4)]:
        for cls in ['crazing', 'pitted_surface']:
            assert len(list((out[split] / cls).glob('*.jpg'))) == n
    all_files = [p.name for p in (tmp_path / 'split').rglob('*.jpg')]
    assert len(all_files) == len(set(all_files)) == 40              # no image in two splits
    assert prepare_neu_cls(tmp_path / 'raw', tmp_path / 'split', verbose=False) == out   # reused


def test_neu_transforms_shapes():
    img = Image.fromarray(np.random.randint(0, 255, (200, 200, 3), np.uint8))
    assert neu_transforms(True)(img).shape == (1, 128, 128)
    assert neu_transforms(False, pretrained=True)(img).shape == (3, 128, 128)


def _seg_folder(tmp_path, n=4, suffix=''):
    (tmp_path / 'img').mkdir()
    (tmp_path / 'mask').mkdir()
    for i in range(n):
        Image.fromarray(np.random.randint(0, 255, (40, 60, 3), np.uint8)).save(tmp_path / 'img' / f'{i}.jpg')
        mask = np.zeros((40, 60), np.uint8)
        mask[:, :30] = 255                                           # left half is foreground
        Image.fromarray(mask).save(tmp_path / 'mask' / f'{i}{suffix}.png')
    return tmp_path / 'img', tmp_path / 'mask'


def test_segmentation_folder_joint_transforms(tmp_path):
    from torchvision.transforms import v2
    img_dir, mask_dir = _seg_folder(tmp_path, suffix='_Segmentation')
    ds = SegmentationFolder(img_dir, mask_dir, v2.RandomHorizontalFlip(p=1.0), mask_suffix='_Segmentation')
    image, mask = ds[0]
    assert image.shape == (3, 40, 60) and mask.shape == (1, 40, 60)
    assert mask.dtype == torch.float32 and set(mask.unique().tolist()) == {0.0, 1.0}
    assert mask[0, :, 30:].mean() == 1 and mask[0, :, :30].mean() == 0       # flipped together with the image

    train, val = SegmentationFolder.train_val_split(img_dir, mask_dir, val_fraction=0.25, mask_suffix='_Segmentation',
                                                    train_transform=segmentation_transforms(True, (32, 32)),
                                                    val_transform=segmentation_transforms(False, (32, 64)))
    assert len(train) == 3 and len(val) == 1 and not set(train.stems) & set(val.stems)
    assert train[0][0].shape == (3, 32, 32) and val[0][1].shape == (1, 32, 64)


def test_models_forward_shapes():
    x = torch.randn(2, 1, 128, 128)
    assert SimpleCNN(6)(x).shape == (2, 6)
    assert MobileNetV1(6)(x).shape == (2, 6)
    rgb = torch.randn(2, 3, 64, 96)
    assert UNet(base=8)(rgb).shape == (2, 1, 64, 96)
    model = ResNetUNet(pretrained=False)
    assert model(rgb).shape == (2, 1, 64, 96)
    n_enc = sum(p.numel() for p in model.encoder_parameters())
    n_dec = sum(p.numel() for p in model.decoder_parameters())
    assert n_enc + n_dec == sum(p.numel() for p in model.parameters())


def test_segmentation_losses_and_metrics():
    target = torch.zeros(2, 1, 8, 8)
    target[:, :, :4] = 1
    perfect = (target * 2 - 1) * 20
    assert soft_dice_loss(perfect, target) < 1e-3
    assert dice_score(perfect, target) == pytest.approx(1.0) and iou_score(perfect, target) == pytest.approx(1.0)
    assert dice_score(-perfect, target) == pytest.approx(0.0, abs=1e-6)
    loss = DiceBCELoss()(torch.zeros(2, 1, 8, 8, requires_grad=True), target)
    loss.backward()
    assert loss.item() > 0


def test_catch_up_missing_checkpoint_is_friendly(tmp_path, monkeypatch, capsys):
    registry = {'SE00_missing': {'url': (tmp_path / 'nope.pt').as_uri(), 'filename': 'nope.pt'}}
    monkeypatch.setattr('utils.helpers._load_registry', lambda: registry)
    model = torch.nn.Linear(2, 1)
    assert utils.catch_up('SE00_missing', model=model, cache_dir=tmp_path / 'cache') is model
    assert 'not available' in capsys.readouterr().out
    assert not (tmp_path / 'cache' / 'nope.pt').exists()


def test_checkpoint_registry_models_build():
    registry = json.loads((utils.find_project_root() / 'utils' / 'checkpoints.json').read_text())
    for key, entry in registry.items():
        if key.startswith('//'):
            continue
        assert entry['url'].endswith(entry['filename'])
        assert entry['model'].startswith('utils.models.')


def test_resnet_unet_freezes_encoder_bn_stats():
    model = ResNetUNet(pretrained=False)
    for p in model.encoder_parameters():
        p.requires_grad = False
    bn = model.stem[1]
    before = bn.running_mean.clone()
    model.train()
    _ = model(torch.randn(2, 3, 64, 64) + 5.0)
    assert torch.allclose(before, bn.running_mean), 'Frozen encoder BatchNorm running stats should not drift'


def test_upload_adds_files_to_the_weights_branch(tmp_path):
    spec = importlib.util.spec_from_file_location('train_checkpoints', utils.find_project_root() / 'tools' / 'train_checkpoints.py')
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    remote, work = tmp_path / 'remote', tmp_path / 'work'

    def git(*args, cwd=work):
        return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *args], cwd=cwd, check=True,
                              capture_output=True, text=True).stdout

    work.mkdir()
    git('init', '--bare', str(remote))
    git('init', '-b', 'weights')
    (work / 'old.pt').write_text('old')
    git('add', '.')
    git('commit', '-m', 'first')
    git('push', str(remote), 'weights')

    (tmp_path / 'new.pt').write_text('new')
    env = {'GIT_CONFIG_COUNT': '2', 'GIT_CONFIG_KEY_0': 'user.name', 'GIT_CONFIG_VALUE_0': 't',
           'GIT_CONFIG_KEY_1': 'user.email', 'GIT_CONFIG_VALUE_1': 't@t'}
    with pytest.MonkeyPatch.context() as patch:
        for key, value in env.items():
            patch.setenv(key, value)
        tool.upload([tmp_path / 'new.pt'], remote=remote.as_uri())
    assert git('ls-tree', '--name-only', 'weights', cwd=remote).split() == ['new.pt', 'old.pt']
