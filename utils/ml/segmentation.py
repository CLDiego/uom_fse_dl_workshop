"""
Losses and metrics for binary segmentation (SE05).

All functions take **logits** (raw network outputs) and 0/1 masks of the same shape.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ['soft_dice_loss', 'DiceBCELoss', 'dice_score', 'iou_score']


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """1 − soft Dice coefficient, computed per image and averaged over the batch."""
    probs = torch.sigmoid(logits).flatten(1)
    target = target.flatten(1)
    intersection = (probs * target).sum(dim=1)
    dice = (2 * intersection + smooth) / (probs.sum(dim=1) + target.sum(dim=1) + smooth)
    return 1 - dice.mean()


class DiceBCELoss(nn.Module):
    """Binary cross-entropy plus soft Dice.

    BCE gives smooth per-pixel gradients; Dice focuses on the overlap of the
    (often tiny) foreground, which counters class imbalance such as thin cracks.
    """

    def __init__(self, bce_weight: float = 0.5, pos_weight: float | None = None):
        super().__init__()
        self.bce_weight = bce_weight
        pw = torch.tensor([pos_weight]) if pos_weight is not None else None
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pw)

    def forward(self, logits, target):
        if self.bce.pos_weight is not None and self.bce.pos_weight.device != logits.device:
            self.bce.pos_weight = self.bce.pos_weight.to(logits.device)
        return self.bce_weight * self.bce(logits, target) + (1 - self.bce_weight) * soft_dice_loss(logits, target)


@torch.no_grad()
def dice_score(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> float:
    """Hard Dice (F1) of the thresholded prediction, averaged over the batch."""
    pred = (torch.sigmoid(logits) > threshold).float().flatten(1)
    target = target.flatten(1)
    inter = (pred * target).sum(dim=1)
    return ((2 * inter + eps) / (pred.sum(dim=1) + target.sum(dim=1) + eps)).mean().item()


@torch.no_grad()
def iou_score(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> float:
    """Intersection over union (Jaccard index) of the thresholded prediction, averaged over the batch."""
    pred = (torch.sigmoid(logits) > threshold).float().flatten(1)
    target = target.flatten(1)
    inter = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1) - inter
    return ((inter + eps) / (union + eps)).mean().item()
