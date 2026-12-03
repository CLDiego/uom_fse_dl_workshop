"""
Datasets for SE06 (attention, Vision Transformers and foundation models).

* ``get_mvtec`` downloads one category of the MVTec Anomaly Detection dataset
  (Bergmann et al., CVPR 2019; CC BY-NC-SA 4.0) from a Hugging Face mirror.
* ``eurosat_subset`` returns small, stratified train/val/test subsets of EuroSAT
  RGB (Helber et al., 2019) so a ViT can be fine-tuned live in a few minutes.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from torch.utils.data import Subset

__all__ = ['get_mvtec', 'MVTEC_CATEGORIES', 'mvtec_files', 'eurosat_subset']

MVTEC_REPO = 'foersben/mvtec-ad'
MVTEC_CATEGORIES = ('bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather', 'metal_nut',
                    'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper')


def get_mvtec(category: str = 'metal_nut', dest_path=None) -> Path:
    """Download one MVTec AD category and return its folder.

    The folder contains ``train/good`` (defect-free images only), ``test/<type>``
    (``good`` plus one folder per defect type) and ``ground_truth/<type>`` masks.
    Licence: CC BY-NC-SA 4.0 (non-commercial use).
    """
    if category not in MVTEC_CATEGORIES:
        raise ValueError(f"Unknown category '{category}'. Choose from {MVTEC_CATEGORIES}")
    dest_path = Path(dest_path) if dest_path is not None else Path.cwd() / 'datasets' / 'mvtec_ad'
    folder = dest_path / category
    if not (folder / 'train' / 'good').exists():
        from huggingface_hub import snapshot_download
        print(f"⬇️  Downloading MVTec AD '{category}' (CC BY-NC-SA 4.0)...")
        snapshot_download(MVTEC_REPO, repo_type='dataset', allow_patterns=[f'{category}/*'], local_dir=dest_path)
    return folder


def mvtec_files(folder) -> Dict[str, List[Tuple[Path, Optional[Path], str]]]:
    """List MVTec images as ``(image, mask or None, defect type)`` tuples per split."""
    folder = Path(folder)
    train = [(p, None, 'good') for p in sorted((folder / 'train' / 'good').glob('*.png'))]
    test = []
    for defect_dir in sorted((folder / 'test').iterdir()):
        for p in sorted(defect_dir.glob('*.png')):
            mask = folder / 'ground_truth' / defect_dir.name / f'{p.stem}_mask.png'
            test.append((p, mask if mask.exists() else None, defect_dir.name))
    return {'train': train, 'test': test}


def eurosat_subset(transform=None, per_class_train: int = 100, per_class_val: int = 30, per_class_test: int = 60,
                   seed: int = 42, root=None) -> Dict[str, Subset]:
    """Stratified train/val/test subsets of EuroSAT RGB (10 land-cover classes, 64×64 px).

    The full dataset (27,000 images, ≈ 90 MB) is downloaded once through
    ``torchvision.datasets.EuroSAT``; only the requested number of images per
    class is used, so a model can be fine-tuned during a live session.
    """
    from torchvision.datasets import EuroSAT

    root = Path(root) if root is not None else Path.cwd() / 'datasets'
    dataset = EuroSAT(root=root, download=True, transform=transform)
    by_class = defaultdict(list)
    for idx, target in enumerate(dataset.targets):
        by_class[target].append(idx)

    rng = random.Random(seed)
    splits = {'train': [], 'val': [], 'test': []}
    for target, indices in sorted(by_class.items()):
        indices = indices[:]
        rng.shuffle(indices)
        a, b = per_class_train, per_class_train + per_class_val
        splits['train'] += indices[:a]
        splits['val'] += indices[a:b]
        splits['test'] += indices[b:b + per_class_test]
    subsets = {name: Subset(dataset, sorted(idx)) for name, idx in splits.items()}
    subsets['classes'] = dataset.classes
    return subsets
