"""
Reproducibility and device helpers for the UoM Deep Learning Workshop.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch

__all__ = ['set_seed', 'seed_worker', 'get_device']


def set_seed(seed: int = 42, deterministic: bool = False) -> torch.Generator:
    """Seed Python, NumPy and PyTorch (CPU and all GPUs).

    Args:
        seed: The random seed.
        deterministic: Also ask PyTorch for deterministic algorithms. This
            makes runs repeatable on the same hardware but can be slower.

    Returns:
        A seeded ``torch.Generator`` to pass to ``DataLoader(generator=...)``
        so that shuffling is reproducible too.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device

    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and ``random`` inside each DataLoader worker.

    Use as ``DataLoader(..., worker_init_fn=seed_worker, generator=g)``.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device(verbose: bool = True) -> torch.device:
    """Return the best available device: CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        name = torch.cuda.get_device_name(0)
    elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        device = torch.device('mps')
        name = 'Apple Silicon GPU (MPS)'
    else:
        device = torch.device('cpu')
        name = 'CPU'

    if verbose:
        print(f'Using device: {device} ({name})')
        if device.type == 'cpu':
            print('Tip: on Colab enable a GPU via Runtime > Change runtime type > GPU')
    return device
