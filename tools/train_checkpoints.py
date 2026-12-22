#!/usr/bin/env python3
"""
Train the catch-up checkpoints for SE05 and SE06 and (optionally) publish them.

Participants who fall behind can load these with ``utils.catch_up(key, model=...)``.
The recipes use the same number of epochs as the solution notebooks, so the
weights match what people see live. Run on a GPU
(Colab, CSF3, a workstation):

    python tools/train_checkpoints.py                      # train everything except ISIC
    python tools/train_checkpoints.py --only SE05_mobilenet SE06_unet_cracks
    python tools/train_checkpoints.py --include-isic       # also ISIC 2016 (about 1 GB download)
    python tools/train_checkpoints.py --upload             # train, then push to the weights branch
    python tools/train_checkpoints.py --fast               # 1-epoch smoke test on a small subset

``--upload`` needs git with write access to the repository. It pushes the files to
the ``weights`` branch, which holds only trained weights, and replaces files with
the same name. GitHub refuses files over 100 MB. The download URLs are listed in
``utils/checkpoints.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

import utils  # noqa: E402
from utils.data import (SEGMENTATION_DATASETS, SegmentationFolder, get_segmentation_dataset,  # noqa: E402
                        neu_transforms, prepare_neu_cls, segmentation_transforms)
from utils.ml import DiceBCELoss, dice_score, iou_score, train_model  # noqa: E402
from utils.models import MobileNetV1, ResNetUNet, UNet, resnet18_classifier  # noqa: E402

WEIGHTS_BRANCH = 'weights'


def _subset(ds, fast, n=48):
    """Evenly spaced subset (covers every class of a sorted ImageFolder) for --fast smoke tests."""
    if not fast:
        return ds
    step = max(1, len(ds) // n)
    return Subset(ds, list(range(0, len(ds), step))[:n])


def _accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for x, y in loader:
            correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
            total += len(y)
    return correct / total


def _seg_scores(model, loader, device):
    model.eval()
    dice = iou = n = 0
    with torch.inference_mode():
        for x, y in loader:
            logits = model(x.to(device))
            dice += dice_score(logits, y.to(device)) * len(x)
            iou += iou_score(logits, y.to(device)) * len(x)
            n += len(x)
    return {'dice': dice / n, 'iou': iou / n}


def train_neu(key, args, device):
    from torchvision.datasets import ImageFolder
    raw = utils.data.download_dataset('neu-cls', dest_path=args.data, extract=True, remove_compressed=False)
    folders = prepare_neu_cls(raw, args.data / 'NEU-CLS-split')
    pretrained = key == 'SE05_resnet18'
    train_ds = _subset(ImageFolder(folders['train'], neu_transforms(True, pretrained=pretrained)), args.fast)
    val_ds = _subset(ImageFolder(folders['val'], neu_transforms(False, pretrained=pretrained)), args.fast)
    test_ds = _subset(ImageFolder(folders['test'], neu_transforms(False, pretrained=pretrained)), args.fast)
    loaders = {name: DataLoader(ds, batch_size=32, shuffle=name == 'train', num_workers=2)
               for name, ds in [('train', train_ds), ('val', val_ds), ('test', test_ds)]}

    if pretrained:
        model, epochs, lr = resnet18_classifier(n_classes=6), 5, 3e-4
    else:
        model, epochs, lr = MobileNetV1(n_classes=6, in_channels=1), 25, 3e-3
    epochs = 1 if args.fast else epochs
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, epochs=epochs,
                                                    steps_per_epoch=len(loaders['train']))
    train_model(model, nn.CrossEntropyLoss(), optimizer, train_loader=loaders['train'], val_loader=loaders['val'],
                num_epochs=epochs, scheduler=scheduler, amp=True, return_best_model=True, device=device,
                verbose=args.verbose)
    return model, {'test_accuracy': _accuracy(model, loaders['test'], device)}


def train_segmentation(key, args, device):
    name = 'isic' if key.endswith('isic') else 'cracks'
    info = get_segmentation_dataset(name, dest_path=args.data)
    cfg = SEGMENTATION_DATASETS[name]
    train_ds, val_ds = SegmentationFolder.train_val_split(
        info['train_images'], info['train_masks'], val_fraction=0.15, mask_suffix=cfg['mask_suffix'],
        train_transform=segmentation_transforms(True, cfg['train_size']),
        val_transform=segmentation_transforms(False, cfg['eval_size']))
    test_ds = SegmentationFolder(info['test_images'], info['test_masks'], segmentation_transforms(False, cfg['eval_size']),
                                 mask_suffix=cfg['mask_suffix'])
    train_dl = DataLoader(_subset(train_ds, args.fast), batch_size=8, shuffle=True, num_workers=2)
    val_dl = DataLoader(_subset(val_ds, args.fast), batch_size=8, num_workers=2)
    test_dl = DataLoader(_subset(test_ds, args.fast), batch_size=8, num_workers=2)
    loss_fn = DiceBCELoss()
    common = dict(train_loader=train_dl, val_loader=val_dl, amp=True, return_best_model=True,
                  device=device, verbose=args.verbose, metrics={'dice': dice_score})

    if 'resnet' in key:
        model = ResNetUNet(out_channels=1).to(device)
        for p in model.encoder_parameters():           # phase 1: frozen encoder
            p.requires_grad = False
        warm = 1 if args.fast else 5
        optimizer = torch.optim.AdamW(model.decoder_parameters(), lr=1e-3, weight_decay=1e-4)
        train_model(model, loss_fn, optimizer, num_epochs=warm, **common)
        for p in model.encoder_parameters():           # phase 2: fine-tune everything
            p.requires_grad = True
        epochs = 1 if args.fast else 25
        optimizer = torch.optim.AdamW([{'params': model.encoder_parameters(), 'lr': 1e-4},
                                       {'params': model.decoder_parameters(), 'lr': 1e-3}], weight_decay=1e-4)
    else:
        model = UNet(in_channels=3, out_channels=1, base=32).to(device)
        epochs = 1 if args.fast else 30
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    train_model(model, loss_fn, optimizer, num_epochs=epochs, scheduler=scheduler, **common)
    return model, _seg_scores(model, test_dl, device)


def upload(files, remote=None):
    """Push the files to the weights branch, through a temporary clone of that branch."""
    def git(*args, cwd=ROOT):
        return subprocess.run(['git', *map(str, args)], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    remote = remote or git('remote', 'get-url', 'origin')
    with tempfile.TemporaryDirectory() as tmp:
        git('clone', '--depth', 1, '--single-branch', '--branch', WEIGHTS_BRANCH, remote, tmp)
        for file in files:
            shutil.copy(file, tmp)
        git('add', '--all', cwd=tmp)
        if not git('status', '--porcelain', cwd=tmp):
            return print('The published weights are already the same')
        for key in ('user.name', 'user.email'):
            git('config', key, git('config', key), cwd=tmp)
        git('commit', '-m', 'Update ' + ', '.join(Path(f).name for f in files), cwd=tmp)
        git('push', 'origin', WEIGHTS_BRANCH, cwd=tmp)
    print(f'Pushed {len(files)} file(s) to the {WEIGHTS_BRANCH} branch')


def main(argv=None) -> int:
    registry = {k: v for k, v in json.loads((ROOT / 'utils' / 'checkpoints.json').read_text()).items()
                if not k.startswith('//')}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', nargs='*', choices=sorted(registry), help='Checkpoints to train (default: all)')
    parser.add_argument('--include-isic', action='store_true', help='Also train the ISIC checkpoints')
    parser.add_argument('--out', type=Path, default=ROOT / 'checkpoints', help='Output folder')
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets', help='Dataset download folder')
    parser.add_argument('--fast', action='store_true', help='1 epoch on a small subset (smoke test)')
    parser.add_argument('--upload', action='store_true', help='Push to the weights branch afterwards')
    parser.add_argument('--verbose', action='store_true', help='Show progress bars')
    args = parser.parse_args(argv)

    keys = args.only or [k for k in registry if args.include_isic or not k.endswith('isic')]
    args.out.mkdir(parents=True, exist_ok=True)
    device = utils.get_device()
    written = []
    for key in keys:
        utils.set_seed(42)
        print(f'\n=== {key}: {registry[key]["description"]}')
        model, scores = (train_neu if key.startswith('SE05') else train_segmentation)(key, args, device)
        path = args.out / registry[key]['filename']
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
        written.append(path)
        print(f'Saved {path}  ' + '  '.join(f'{k}={v:.3f}' for k, v in scores.items()))

    if args.upload and not args.fast:
        upload(written)
    return 0


if __name__ == '__main__':
    sys.exit(main())
