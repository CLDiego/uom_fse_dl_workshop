"""
Datasets for SE07 (attention, Vision Transformers and foundation models).

* ``get_mvtec`` downloads one category of the MVTec Anomaly Detection dataset
  (Bergmann et al., CVPR 2019; CC BY-NC-SA 4.0) from a Hugging Face mirror.
* ``eurosat_subset`` returns small, stratified train/val/test subsets of EuroSAT
  RGB (Helber et al., 2019) so a ViT can be fine-tuned in a few minutes.
* ``pick_per_class`` draws the same number of samples from every class.
* ``prefetch_se07`` starts the large SE07 downloads in the background.
* ``load_se07_results`` loads saved DINOv2 results, for when a download fails.
"""

from __future__ import annotations

import io
import random
import threading
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Subset

__all__ = ['get_mvtec', 'MVTEC_CATEGORIES', 'mvtec_files', 'eurosat_subset', 'pick_per_class', 'prefetch_se07',
           'load_se07_results']

DINOV2 = 'vit_small_patch14_dinov2.lvd142m'

MVTEC_REPO = 'foersben/mvtec-ad'
MVTEC_CATEGORIES = ('bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather', 'metal_nut',
                    'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper')


_mvtec_lock = threading.Lock()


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
    partial = dest_path / f'.{category}.partial'                     # present while a download is incomplete
    with _mvtec_lock:                                                # wait for a download that is already running
        if partial.exists() or not (folder / 'train' / 'good').exists():
            from huggingface_hub import snapshot_download
            print(f"⬇️  Downloading MVTec AD '{category}' (CC BY-NC-SA 4.0)...")
            dest_path.mkdir(parents=True, exist_ok=True)
            partial.touch()
            snapshot_download(MVTEC_REPO, repo_type='dataset', allow_patterns=[f'{category}/*'], local_dir=dest_path)
            partial.unlink()
    return folder


def prefetch_se07(category: str = 'metal_nut') -> threading.Thread:
    """Download DINOv2 and one MVTec category in the background, while the session starts.

    The cells that need the files later find them in the cache, or wait for the
    download to finish. Errors are ignored here: those cells report them.
    """
    def run():
        try:
            import timm
            timm.create_model(DINOV2, pretrained=True, num_classes=0, img_size=224)
        except Exception:
            pass
        try:
            get_mvtec(category)
        except Exception:
            pass

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def load_se07_results(name: str) -> Optional[dict]:
    """Saved DINOv2 results, so that a failed download does not end the session.

    ``'neu'`` holds the features of the NEU steel images (``train_X``, ``train_y``,
    ``test_X``, ``test_y``). ``'metal_nut'`` holds the ``patch_scores`` and
    ``kinds`` of the MVTec test images. ``tools/save_se07_results.py`` writes both.
    Returns ``None``, with a message, if the file is not available.
    """
    from .loaders import _read_bytes
    try:
        data = np.load(io.BytesIO(_read_bytes(f'training_data/se07_{name}.npz')))
    except Exception as exc:
        print(f"⚠️  No saved results for '{name}' ({type(exc).__name__}). Follow this section on the slides.")
        return None
    out = {k: data[k].tolist() if data[k].dtype.kind == 'U' else torch.from_numpy(data[k]) for k in data.files}
    out = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in out.items()}
    print(f"✅ Loaded saved results: {', '.join(out)}")
    return out


def pick_per_class(labels, n: int, seed: int = 0) -> np.ndarray:
    """Positions of ``n`` random samples from every class (all of them if a class has fewer)."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    picks = [rng.permutation(np.flatnonzero(labels == c))[:n] for c in np.unique(labels)]
    return np.concatenate(picks)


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
