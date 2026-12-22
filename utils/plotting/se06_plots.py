"""Plots for Session 6 (segmentation).

Each function takes tensors from the notebook and draws one Matplotlib figure,
so the notebook cells show only the PyTorch code.
"""

from __future__ import annotations

from typing import Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

__all__ = ['show_pairs', 'show_augmented', 'show_error_maps', 'plot_threshold_sweep', 'ERROR_COLOURS']

#: Okabe-Ito colours, which stay distinct for colour-blind readers.
ERROR_COLOURS = {'found': (0.00, 0.45, 0.70), 'missed': (0.84, 0.37, 0.00), 'false alarm': (0.95, 0.90, 0.25)}


def _photo(image: torch.Tensor) -> np.ndarray:
    """``(3, H, W)`` image, 0-255, 0-1 or ImageNet-normalised, as an array Matplotlib can show."""
    from ..data.images import IMAGENET_MEAN, IMAGENET_STD
    image = image.detach().cpu().as_subclass(torch.Tensor)
    if image.dtype == torch.uint8:
        image = image / 255
    elif image.min() < 0:
        image = image * torch.tensor(IMAGENET_STD)[:, None, None] + torch.tensor(IMAGENET_MEAN)[:, None, None]
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def _finish(axes) -> None:
    for ax in np.ravel(axes):
        ax.axis('off')
    plt.tight_layout()
    plt.show()


def show_pairs(dataset, indices: Sequence[int]) -> None:
    """Images of a ``SegmentationFolder`` above their masks, with the share of crack pixels."""
    fig, axes = plt.subplots(2, len(indices), figsize=(3.5 * len(indices), 5.5), squeeze=False)
    for (top, bottom), i in zip(axes.T, indices):
        image, mask = dataset[i]
        top.imshow(_photo(image))
        top.set_title(dataset.stems[i])
        bottom.imshow(mask[0], cmap='gray', vmin=0, vmax=1)
        bottom.set_title(f'mask: {mask.mean():.1%} of the pixels')
    _finish(axes)


def show_augmented(image, mask, transform, n: int = 3) -> None:
    """The original pair and ``n`` random versions of it, with the mask outlined in red."""
    fig, axes = plt.subplots(1, n + 1, figsize=(3.5 * (n + 1), 3.6))
    pairs = [('original', (image, mask))] + [(f'version {i + 1}', transform(image, mask)) for i in range(n)]
    for ax, (title, (img, msk)) in zip(axes, pairs):
        ax.imshow(_photo(img))
        if msk.any():
            ax.contour(np.asarray(msk[0]), levels=[.5], colors='red', linewidths=.8)
        ax.set_title(title)
    _finish(axes)


def show_error_maps(images: torch.Tensor, results: Mapping[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> None:
    """Images next to an error map for each model.

    Args:
        images: Batch ``(B, 3, H, W)``.
        results: ``{model name: (found, missed, false_alarm)}``, boolean masks ``(B, 1, H, W)``.
    """
    fig, axes = plt.subplots(len(images), 1 + len(results), figsize=(4.6 * (1 + len(results)), 3.3 * len(images)),
                             squeeze=False)
    for i, row in enumerate(axes):
        photo = _photo(images[i])
        row[0].imshow(photo)
        row[0].set_title('image')
        for ax, (name, masks) in zip(row[1:], results.items()):
            found, missed, false_alarm = (m[i, 0].cpu().numpy().astype(bool) for m in masks)
            overlay = photo.copy()
            for region, colour in zip((found, missed, false_alarm), ERROR_COLOURS.values()):
                overlay[region] = colour
            total = 2 * found.sum() + missed.sum() + false_alarm.sum()
            ax.imshow(overlay)
            ax.set_title(f'{name}: Dice {2 * found.sum() / max(total, 1):.2f}')
    fig.suptitle('Blue: crack found  ·  Vermilion: crack missed  ·  Yellow: false alarm')
    _finish(axes)


def plot_threshold_sweep(thresholds: Sequence[float], precision: Sequence[float], recall: Sequence[float],
                         dice: Sequence[float]) -> None:
    """Precision, recall and Dice against the threshold, with the best Dice marked."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, values, style in (('precision', precision, '--'), ('recall', recall, ':'), ('Dice', dice, '-')):
        ax.plot(thresholds, values, style, label=name, linewidth=2)
    best = int(np.argmax(dice))
    ax.axvline(thresholds[best], color='gray', linewidth=1)
    ax.set(xlabel='threshold', ylabel='score on the validation set', ylim=(0, 1),
           title=f'Best validation Dice at a threshold of {thresholds[best]:.2f}')
    ax.legend()
    plt.tight_layout()
    plt.show()
