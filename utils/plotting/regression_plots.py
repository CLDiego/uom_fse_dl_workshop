"""
Plotly helpers for regression results and training-run comparisons.

Used in SE02 (airfoil self-noise) and SE03 (training-loop experiments). The
functions take plain arrays rather than models, so they work with any
preprocessing pipeline.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Union

import numpy as np
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

from .se02_plots import COLORS, FONT_FAMILY

__all__ = ['r2', 'plot_parity', 'plot_feature_slice', 'plot_response_surface', 'plot_loss_curves']

ArrayLike = Union[np.ndarray, torch.Tensor, Sequence[float]]
# Okabe-Ito colour-blind-safe palette
PALETTE = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#2c3e50']
LINE_DASHES = ['solid', 'dash', 'dot', 'dashdot']


def _np(x: ArrayLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float).reshape(-1)


def r2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Coefficient of determination R² (1 = perfect, 0 = predicts the mean)."""
    y_true, y_pred = _np(y_true), _np(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def _style(fig: go.Figure, title: str, width: int, height: int) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family=FONT_FAMILY, size=18)),
        font=dict(family=FONT_FAMILY),
        plot_bgcolor='white', paper_bgcolor='white',
        width=width, height=height,
        legend=dict(bgcolor='rgba(255,255,255,0.8)', bordercolor='black', borderwidth=1),
    )
    fig.update_xaxes(gridcolor=COLORS['grid'], showline=True, linecolor='black')
    fig.update_yaxes(gridcolor=COLORS['grid'], showline=True, linecolor='black')
    return fig


def plot_parity(y_true: ArrayLike, predictions: Mapping[str, ArrayLike], units: str = '',
                title: str = 'Predicted vs measured', width: int = 1000, height: int = 450) -> go.Figure:
    """Parity plots (prediction against truth) for one or more models.

    Points on the dashed diagonal are perfect predictions; R² is shown per model.
    """
    y_true = _np(y_true)
    names = list(predictions)
    fig = make_subplots(rows=1, cols=len(names),
                        subplot_titles=[f'{n} (R² = {r2(y_true, predictions[n]):.2f})' for n in names])
    lo, hi = float(y_true.min()), float(y_true.max())
    suffix = f' [{units}]' if units else ''
    for i, name in enumerate(names, start=1):
        fig.add_trace(go.Scatter(x=y_true, y=_np(predictions[name]), mode='markers', name=name,
                                 marker=dict(size=5, opacity=0.6, color=PALETTE[(i - 1) % len(PALETTE)]),
                                 showlegend=False), row=1, col=i)
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode='lines', showlegend=False,
                                 line=dict(color='black', dash='dash')), row=1, col=i)
        fig.update_xaxes(title_text=f'Measured{suffix}', row=1, col=i)
        fig.update_yaxes(title_text=f'Predicted{suffix}', row=1, col=i)
    return _style(fig, title, width, height)


def plot_feature_slice(x: ArrayLike, predictions: Mapping[str, ArrayLike],
                       x_measured: Optional[ArrayLike] = None, y_measured: Optional[ArrayLike] = None,
                       x_label: str = 'x', y_label: str = 'y', log_x: bool = False,
                       title: str = 'Model response along one input', width: int = 800,
                       height: int = 450) -> go.Figure:
    """Model predictions along one input with the others held fixed.

    Args:
        x: Values of the varied input (the slice).
        predictions: ``{model name: predictions along x}``.
        x_measured, y_measured: Optional measured points for the same conditions.
    """
    fig = go.Figure()
    if x_measured is not None and y_measured is not None:
        fig.add_trace(go.Scatter(x=_np(x_measured), y=_np(y_measured), mode='markers', name='Measured',
                                 marker=dict(size=8, color='black', symbol='circle-open')))
    for i, (name, y) in enumerate(predictions.items()):
        dash = 'dash' if 'linear' in name.lower() else LINE_DASHES[i % len(LINE_DASHES)]
        fig.add_trace(go.Scatter(x=_np(x), y=_np(y), mode='lines', name=name,
                                 line=dict(width=3, color=PALETTE[i % len(PALETTE)], dash=dash)))
    fig.update_xaxes(title_text=x_label, type='log' if log_x else 'linear')
    fig.update_yaxes(title_text=y_label)
    return _style(fig, title, width, height)


def plot_response_surface(x: ArrayLike, y: ArrayLike, z: Union[np.ndarray, torch.Tensor],
                          x_label: str = 'x', y_label: str = 'y', z_label: str = 'z',
                          log_x: bool = False, title: str = 'Model response surface',
                          width: int = 750, height: int = 550) -> go.Figure:
    """Filled contour of a model output over a grid of two inputs.

    ``z`` has shape ``(len(y), len(x))``.
    """
    z = z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else np.asarray(z)
    fig = go.Figure(go.Contour(x=_np(x), y=_np(y), z=z, colorscale='Viridis',
                               colorbar=dict(title=z_label), contours=dict(showlabels=True)))
    fig.update_xaxes(title_text=x_label, type='log' if log_x else 'linear')
    fig.update_yaxes(title_text=y_label)
    return _style(fig, title, width, height)


def plot_loss_curves(histories: Mapping[str, Union[Sequence[float], Dict[str, Sequence[float]]]],
                     key: str = 'val_loss', log_y: bool = True, title: Optional[str] = None,
                     y_label: Optional[str] = None,
                     width: int = 850, height: int = 450) -> go.Figure:
    """Overlay loss curves from several training runs.

    Args:
        histories: ``{run name: list of losses}`` or ``{run name: history dict}``
            (as returned by ``train_model(..., return_history=True)``).
        key: Which history entry to plot when dictionaries are given.
        y_label: Optional custom y-axis label (defaults to formatted ``key``).
    """
    fig = go.Figure()
    for i, (name, hist) in enumerate(histories.items()):
        values = hist[key] if isinstance(hist, Mapping) else hist
        dash = 'dash' if 'linear' in name.lower() else LINE_DASHES[i % len(LINE_DASHES)]
        fig.add_trace(go.Scatter(x=list(range(1, len(values) + 1)), y=list(values), mode='lines',
                                 name=name, line=dict(width=2.5, color=PALETTE[i % len(PALETTE)], dash=dash)))
    label = y_label or (key or 'loss').replace('_', ' ')
    fig.update_xaxes(title_text='Epoch')
    fig.update_yaxes(title_text=label, type='log' if log_y else 'linear')
    return _style(fig, title or f'Comparison of {label}', width, height)
