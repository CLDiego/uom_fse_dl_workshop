"""
Image dataset helpers for the Day 2 sessions.

* ``prepare_neu_cls`` turns the NEU-CLS download into an ``ImageFolder`` layout
  with a stratified train/validation/test split (SE05).
* ``CachedImageFolder`` is an ``ImageFolder`` that decodes every file only once (SE05).
* ``SegmentationFolder`` pairs images with masks and applies torchvision v2
  transforms *jointly*, so a random flip or crop is identical for the image and
  its mask (SE06).
"""

from __future__ import annotations

import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torchvision.datasets import ImageFolder

__all__ = ['prepare_neu_cls', 'CachedImageFolder', 'SegmentationFolder', 'neu_transforms', 'segmentation_transforms',
           'get_segmentation_dataset', 'SEGMENTATION_DATASETS',
           'IMAGENET_MEAN', 'IMAGENET_STD', 'NEU_MEAN', 'NEU_STD']

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NEU_MEAN, NEU_STD = (0.5,), (0.2,)          # approximate grayscale statistics of NEU-CLS


def neu_transforms(train: bool, size: int = 128, pretrained: bool = False):
    """torchvision v2 transforms for NEU-CLS.

    ``pretrained=False``: 1-channel images normalised with NEU statistics (models trained from scratch).
    ``pretrained=True``: grayscale replicated to 3 channels and ImageNet normalisation (pretrained models).
    """
    from torchvision.transforms import v2
    channels, mean, std = (3, IMAGENET_MEAN, IMAGENET_STD) if pretrained else (1, NEU_MEAN, NEU_STD)
    steps = [v2.Grayscale(num_output_channels=channels), v2.Resize((size, size))]
    if train:
        steps += [v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomRotation(15)]
    steps += [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
    return v2.Compose(steps)


def segmentation_transforms(train: bool, size=(256, 256)):
    """Joint image/mask v2 transforms for SegmentationFolder (ImageNet normalisation).

    Training: random resized crop, flips and colour jitter. Evaluation: resize only.
    """
    from torchvision.transforms import v2
    if train:
        steps = [v2.RandomResizedCrop(size, scale=(0.4, 1.0), antialias=True),
                 v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
                 v2.ColorJitter(brightness=0.2, contrast=0.2)]
    else:
        steps = [v2.Resize(size, antialias=True)]
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return v2.Compose(steps)


def prepare_neu_cls(dataset_path, out_dir=None, val_fraction: float = 0.15, test_fraction: float = 0.15,
                    seed: int = 42, verbose: bool = True) -> Dict[str, Path]:
    """Reorganise the NEU-CLS download into ``out_dir/{train,val,test}/<class>/``.

    The class of each image is the prefix of its file name
    (``pitted_surface_12.jpg`` → ``pitted_surface``). The split is stratified,
    so every class keeps the same proportions in each split. Running the
    function again reuses an existing split.

    Returns:
        ``{'train': Path, 'val': Path, 'test': Path}``
    """
    dataset_path = Path(dataset_path)
    out_dir = Path(out_dir) if out_dir is not None else dataset_path.parent / 'NEU-CLS-split'
    splits = {name: out_dir / name for name in ('train', 'val', 'test')}

    files = sorted(dataset_path.rglob('*.jpg'))
    if all(p.exists() for p in splits.values()) and \
            sum(1 for _ in out_dir.rglob('*.jpg')) == len(files) and files:
        if verbose:
            print(f'Using the existing split in {out_dir}')
        return splits

    by_class: Dict[str, List[Path]] = defaultdict(list)
    for f in files:
        by_class[f.stem.rsplit('_', 1)[0]].append(f)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    rng = random.Random(seed)
    counts = defaultdict(dict)
    for cls, cls_files in sorted(by_class.items()):
        cls_files = sorted(cls_files)
        rng.shuffle(cls_files)
        n_val, n_test = round(len(cls_files) * val_fraction), round(len(cls_files) * test_fraction)
        parts = {'val': cls_files[:n_val], 'test': cls_files[n_val:n_val + n_test],
                 'train': cls_files[n_val + n_test:]}
        for split, split_files in parts.items():
            target = splits[split] / cls
            target.mkdir(parents=True, exist_ok=True)
            for f in split_files:
                shutil.copy2(f, target / f.name)
            counts[cls][split] = len(split_files)

    if verbose:
        total = {s: sum(c[s] for c in counts.values()) for s in ('train', 'val', 'test')}
        print(f"{len(by_class)} classes · train {total['train']} · val {total['val']} · test {total['test']} images")
    return splits


class CachedImageFolder(ImageFolder):
    """An ``ImageFolder`` that keeps the decoded images in memory.

    Opening and decoding a file takes longer than flipping or rotating it, and a
    small dataset fits in memory. The images are read once, when the dataset is
    created; the random transforms still run every time an item is requested.
    """

    def __init__(self, root, transform: Optional[Callable] = None):
        super().__init__(root, transform=transform)
        self._images = {path: self._read(path) for path, _ in self.samples}
        self.loader = self._images.__getitem__

    @staticmethod
    def _read(path):
        with Image.open(path) as img:
            return img.convert('RGB')


class SegmentationFolder(torch.utils.data.Dataset):
    """Pairs of images and binary masks stored in two folders.

    The mask of ``<image_dir>/<stem>.<ext>`` is ``<mask_dir>/<stem><mask_suffix>.png``.

    Args:
        image_dir, mask_dir: Folders with images and masks.
        transform: A torchvision **v2** transform called as ``transform(image, mask)``.
            Geometric transforms are applied identically to both; colour transforms and
            ``Normalize`` only to the image.
        mask_suffix: Text between the stem and ``.png`` in mask names, e.g. ``'_Segmentation'`` for ISIC.
        stems: Optional subset of file stems to use (e.g. a train/validation split).
        threshold: Mask pixels above this value (0–255) count as foreground.

    Each item is ``(image, mask)``: a float image ``(3, H, W)`` and a float mask ``(1, H, W)`` of 0/1.
    """

    IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

    def __init__(self, image_dir, mask_dir, transform: Optional[Callable] = None, mask_suffix: str = '',
                 stems: Optional[Sequence[str]] = None, threshold: int = 127):
        self.image_dir, self.mask_dir = Path(image_dir), Path(mask_dir)
        self.transform, self.mask_suffix, self.threshold = transform, mask_suffix, threshold
        images = {p.stem: p for p in sorted(self.image_dir.iterdir()) if p.suffix.lower() in self.IMAGE_EXTENSIONS}
        if stems is not None:
            images = {s: images[s] for s in stems}
        self.items = [(p, self.mask_dir / f'{s}{mask_suffix}.png') for s, p in images.items()
                      if (self.mask_dir / f'{s}{mask_suffix}.png').exists()]
        if not self.items:
            raise FileNotFoundError(f'No image/mask pairs found in {self.image_dir} and {self.mask_dir}')

    def __len__(self):
        return len(self.items)

    @property
    def stems(self) -> List[str]:
        return [p.stem for p, _ in self.items]

    def __getitem__(self, idx):
        from torchvision import tv_tensors
        image_path, mask_path = self.items[idx]
        image = tv_tensors.Image(torch.from_numpy(np.array(Image.open(image_path).convert('RGB'))).permute(2, 0, 1))
        mask = tv_tensors.Mask(torch.from_numpy(
            (np.array(Image.open(mask_path).convert('L')) > self.threshold).astype(np.uint8))[None])
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        if not torch.is_floating_point(image):
            image = image.float() / 255.0
        return image.as_subclass(torch.Tensor), mask.as_subclass(torch.Tensor).float()

    @classmethod
    def train_val_split(cls, image_dir, mask_dir, val_fraction: float = 0.15, seed: int = 42,
                        train_transform=None, val_transform=None, **kwargs):
        """Split by file into a training and a validation dataset with different transforms."""
        stems = cls(image_dir, mask_dir, **kwargs).stems
        rng = random.Random(seed)
        rng.shuffle(stems)
        n_val = max(1, round(len(stems) * val_fraction))
        return (cls(image_dir, mask_dir, train_transform, stems=sorted(stems[n_val:]), **kwargs),
                cls(image_dir, mask_dir, val_transform, stems=sorted(stems[:n_val]), **kwargs))


#: Settings for the SE06 segmentation datasets (image sizes are (height, width), divisible by 32).
SEGMENTATION_DATASETS = {
    'cracks': {'name': 'DeepCrack (concrete, asphalt and stone cracks)', 'mask_suffix': '',
               'train_size': (256, 256), 'eval_size': (256, 352)},
    'isic': {'name': 'ISIC 2016 skin lesions', 'mask_suffix': '_Segmentation',
             'train_size': (192, 192), 'eval_size': (192, 192)},
}


def _image_folder(root: Path, pattern: str) -> Path:
    """The folder under ``root`` that directly contains files matching ``pattern``."""
    hit = next(Path(root).rglob(pattern), None)
    if hit is None:
        raise FileNotFoundError(f'No {pattern} files under {root}')
    return hit.parent


def get_segmentation_dataset(name: str = 'cracks', dest_path=None) -> dict:
    """Download a SE06 segmentation dataset and return its folders and settings.

    Args:
        name: ``'cracks'`` (DeepCrack, 68 MB) or ``'isic'`` (ISIC 2016, about 1 GB).
        dest_path: Download folder (default ``./datasets``).

    Returns:
        A dict with ``train_images``, ``train_masks``, ``test_images``, ``test_masks``
        plus the entries of ``SEGMENTATION_DATASETS[name]``.
    """
    from .download import download_dataset

    if name not in SEGMENTATION_DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(SEGMENTATION_DATASETS)}")
    dest_path = Path(dest_path) if dest_path is not None else Path.cwd() / 'datasets'
    info = dict(SEGMENTATION_DATASETS[name])

    if name == 'cracks':
        root = Path(download_dataset('deepcrack', dest_path=dest_path, extract=True, remove_compressed=True))
        info.update(train_images=root / 'train_img', train_masks=root / 'train_lab',
                    test_images=root / 'test_img', test_masks=root / 'test_lab')
    else:
        parts = {key: Path(download_dataset(entry, dest_path=dest_path, extract=True, remove_compressed=True))
                 for key, entry in [('train_images', 'skin lesions'), ('train_masks', 'skin lesions masks'),
                                    ('test_images', 'skin lesions test'), ('test_masks', 'skin lesions test masks')]}
        info.update({key: _image_folder(path, '*.png' if 'masks' in key else '*.jpg') for key, path in parts.items()})
    return info
