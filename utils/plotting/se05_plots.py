"""Plots for Session 5 (CNNs for engineering images).

Each function takes the tensors from the notebook and returns a Plotly figure,
so the notebook cells show only the PyTorch code.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import torch
import torch.nn.functional as F

__all__ = ['plot_image_grid', 'plot_confusion', 'plot_predictions', 'plot_accuracy_vs_size', 'grad_cam', 'plot_grad_cam']


def _to_uint8(img) -> np.ndarray:
    """Stretch one image to 0-255. Accepts (H, W), (1, H, W), (H, W, 3) or a PIL image."""
    a = np.asarray(img.detach().cpu() if isinstance(img, torch.Tensor) else img, dtype=np.float32)
    a = a[0] if a.ndim == 3 and a.shape[0] == 1 else a
    low, high = float(a.min()), float(a.max())
    return ((a - low) / max(high - low, 1e-8) * 255).astype(np.uint8)


def plot_image_grid(images: Sequence, titles: Sequence[str], cols: int = 6, title: str = '',
                    cell: int = 185) -> go.Figure:
    """Show images of the same size side by side. Each one is stretched to its own full brightness range."""
    stack = np.stack([_to_uint8(img) for img in images])
    cols = min(cols, len(stack))
    rows = -(-len(stack) // cols)
    fig = px.imshow(stack, facet_col=0, facet_col_wrap=cols, binary_string=True, facet_col_spacing=0.01,
                    facet_row_spacing=0.24 / rows if rows > 1 else 0)
    for note in fig.layout.annotations:                  # "facet_col=3" -> title of image 3
        note.text = titles[int(note.text.split('=')[1])]
        note.font.size = 12
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig.update_layout(width=cols * cell, height=rows * (cell + 30) + (75 if title else 35), title=title or None,
                             margin=dict(l=0, r=0, b=0, t=80 if title else 40))


def plot_confusion(cm: torch.Tensor, classes: Sequence[str]) -> go.Figure:
    """Confusion matrix with the number of images in every cell."""
    return px.imshow(cm.cpu().numpy(), x=list(classes), y=list(classes), text_auto=True, color_continuous_scale='Blues',
                     labels={'x': 'predicted', 'y': 'true', 'color': 'images'}, title='Confusion matrix (test set)',
                     width=620, height=540)


def plot_predictions(images: torch.Tensor, labels: torch.Tensor, probs: torch.Tensor,
                     classes: Sequence[str]) -> go.Figure:
    """Images with the predicted class and its probability. Mistakes also show the true class."""
    conf, pred = probs.max(dim=1)
    titles = []
    for p, t, c in zip(pred.tolist(), labels.tolist(), conf.tolist()):
        titles.append(f'✅ {classes[p]}<br>{c:.0%}' if p == t else f'❌ {classes[p]} {c:.0%}<br>true: {classes[t]}')
    fig = plot_image_grid(images, titles)
    return fig.update_layout(height=fig.layout.height + 30, margin_t=60)


def plot_accuracy_vs_size(results: Mapping[str, Mapping[str, float]]) -> go.Figure:
    """Test accuracy against number of parameters, one labelled point per model."""
    names = list(results)
    size = [results[n]['parameters'] for n in names]
    acc = [100 * results[n]['test accuracy'] for n in names]
    fig = px.scatter(x=size, y=acc, text=names, log_x=True, title='Accuracy against size', width=750, height=420,
                     labels={'x': 'parameters (log scale)', 'y': 'test accuracy [%]'})
    fig.update_traces(marker_size=14, textposition='bottom center')
    fig.update_xaxes(range=[np.log10(min(size)) - .5, np.log10(max(size)) + .5])
    return fig.update_yaxes(range=[min(acc) - 5, 101.5])


def grad_cam(model: torch.nn.Module, image: torch.Tensor, layer: torch.nn.Module,
             target: Optional[int] = None) -> Tuple[torch.Tensor, int]:
    """Grad-CAM (Selvaraju et al., 2017): which regions raised the score of a class?

    Args:
        model: A classifier that returns ``(batch, classes)`` logits.
        image: One normalised image, ``(1, C, H, W)``, on the device of the model.
        layer: The convolutional layer to look at, usually the last one.
        target: Class to explain. Defaults to the predicted class.

    Returns:
        ``(heatmap, target)``: an ``(H, W)`` map between 0 and 1, and the class it explains.
    """
    saved = {}
    hook = layer.register_forward_hook(lambda module, inputs, output: saved.update(maps=output))
    try:
        model.eval()
        with torch.enable_grad():
            logits = model(image)
            target = int(logits.argmax(1)) if target is None else target
            grads, = torch.autograd.grad(logits[0, target], saved['maps'])
    finally:
        hook.remove()
    weights = grads.mean(dim=(2, 3), keepdim=True)                       # importance of each feature map
    cam = F.relu((weights * saved['maps']).sum(dim=1, keepdim=True))     # keep evidence *for* the class
    cam = F.interpolate(cam, size=image.shape[-2:], mode='bilinear', align_corners=False)[0, 0].detach().cpu()
    return cam / cam.max().clamp(min=1e-8), target


def plot_grad_cam(model: torch.nn.Module, layer: torch.nn.Module, dataset, indices: Sequence[int],
                  classes: Sequence[str]) -> go.Figure:
    """Each image above its Grad-CAM heatmap. Bright regions raised the score of the predicted class."""
    from matplotlib import colormaps

    device = next(model.parameters()).device
    top, bottom, titles = [], [], []
    for i in indices:
        image, label = dataset[i]
        cam, pred = grad_cam(model, image[None].to(device), layer)
        gray = _to_uint8(image[0]).astype(np.float32)[..., None].repeat(3, axis=2) / 255
        heat = colormaps['inferno'](cam.numpy())[..., :3]
        top.append(gray)
        bottom.append(.5 * gray + .5 * heat)
        titles.append(f'true: {classes[label]}<br>predicted: {classes[pred]}')
    fig = plot_image_grid(top + bottom, titles + ['heatmap'] * len(bottom), cols=len(top),
                          title='Grad-CAM: bright regions drove the prediction')
    return fig.update_layout(height=fig.layout.height + 20, margin_t=100)
