"""Plots for Session 7 (attention, Vision Transformers and foundation models).

Each function takes the results from the notebook and draws one figure, so the
notebook cells show only the idea.
"""

from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from PIL import Image

__all__ = ['plot_attention_weights', 'plot_patches', 'plot_few_shot', 'plot_anomaly_scores', 'plot_heat_maps',
           'plot_attention_maps']

BLUE, ORANGE = '#163794', '#EE4C2C'


def plot_attention_weights(weights: torch.Tensor, words: Sequence[str]) -> go.Figure:
    """Attention weights as a table: one row per query, one column per key."""
    fig = px.imshow(weights.detach().numpy(), x=list(words), y=list(words), text_auto='.2f', color_continuous_scale='Blues',
                    labels={'x': 'key (attended to)', 'y': 'query', 'color': 'weight'},
                    title='Who attends to whom? Every row sums to 1', width=560, height=480)
    return fig


def plot_patches(tokens: torch.Tensor) -> None:
    """Draw flattened square patches in their original positions, with gaps between them."""
    n_side, patch = int(len(tokens) ** .5), int(tokens.shape[1] ** .5)
    fig, axes = plt.subplots(n_side, n_side, figsize=(5, 5))
    for ax, t in zip(axes.flat, tokens):
        ax.imshow(t.reshape(patch, patch), cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
    fig.suptitle(f'{len(tokens)} patches, each a vector of {tokens.shape[1]} numbers')
    fig.subplots_adjust(wspace=.08, hspace=.08)
    plt.show()


def plot_few_shot(rows: Sequence[dict]) -> go.Figure:
    """Mean accuracy against labels per class. A ``features`` key in the rows gives one line per model."""
    keys = [k for k in ('features', 'labels per class') if k in rows[0]]
    curve = pd.DataFrame(rows).groupby(keys, as_index=False)['accuracy'].mean()
    colour = 'features' if 'features' in keys else None
    fig = px.line(curve, x='labels per class', y='accuracy', color=colour, symbol=colour, markers=True, log_x=True,
                  color_discrete_sequence=[BLUE, ORANGE], title='Accuracy on steel defects with frozen features',
                  width=750, height=400)
    ticks = sorted(curve['labels per class'].unique())
    fig.update_xaxes(tickvals=ticks, ticktext=[str(t) for t in ticks])
    return fig.update_yaxes(tickformat='.0%')


def plot_anomaly_scores(image_scores: torch.Tensor, kinds: Sequence[str]) -> go.Figure:
    """Anomaly score of every test image, grouped by defect type."""
    df = pd.DataFrame({'anomaly score': np.asarray(image_scores), 'type': list(kinds)})
    df['part'] = np.where(df['type'] == 'good', 'good', 'defective')
    order = ['good'] + sorted(set(kinds) - {'good'})
    return px.strip(df, x='type', y='anomaly score', color='part', category_orders={'type': order},
                    color_discrete_map={'good': BLUE, 'defective': ORANGE},
                    title='Distance to the nearest normal patch, one point per image', width=750, height=380)


def plot_heat_maps(paths: Sequence, masks: Sequence, kinds: Sequence[str], patch_scores: torch.Tensor,
                   columns: int = 5) -> None:
    """One image per defect type above its patch scores. White lines mark the true defect."""
    kinds = list(kinds)
    order = (['good'] if 'good' in kinds else []) + sorted(set(kinds) - {'good'})
    picks = [kinds.index(k) for k in order][:columns]
    side = int(patch_scores.shape[1] ** .5)
    low, high = np.percentile(patch_scores.numpy(), [5, 99])
    fig, axes = plt.subplots(2, len(picks), figsize=(3 * len(picks), 6.2), squeeze=False)
    for col, i in enumerate(picks):
        image = Image.open(paths[i]).convert('RGB').resize((224, 224))
        heat = F.interpolate(patch_scores[i].reshape(1, 1, side, side), size=224, mode='bilinear')[0, 0]
        axes[0, col].imshow(image)
        axes[0, col].set_title(f'{kinds[i]} (score {patch_scores[i].max():.1f})')
        axes[1, col].imshow(image)
        axes[1, col].imshow(heat, cmap='inferno', alpha=.55, vmin=low, vmax=high)
        if masks[i] is not None:
            outline = np.array(Image.open(masks[i]).convert('L').resize((224, 224))) > 0
            axes[1, col].contour(outline, levels=[.5], colors='white', linewidths=1)
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle('Bright: far from every normal patch. White outline: the true defect')
    fig.tight_layout()
    plt.show()


def plot_attention_maps(paths: Sequence, maps: torch.Tensor, titles: Optional[Sequence[str]] = None) -> None:
    """Images above the attention of the CLS token, given as ``(images, side, side)``."""
    fig, axes = plt.subplots(2, len(paths), figsize=(3 * len(paths), 6), squeeze=False)
    for i, path in enumerate(paths):
        axes[0, i].imshow(Image.open(path).convert('L').resize((224, 224)), cmap='gray')
        axes[0, i].set_title(titles[i] if titles else '')
        axes[1, i].imshow(F.interpolate(maps[i][None, None], size=224, mode='bilinear')[0, 0], cmap='inferno')
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle('Where the CLS token looks (bright: high attention)')
    fig.tight_layout()
    plt.show()
