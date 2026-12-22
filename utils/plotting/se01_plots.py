"""Plots for Session 1 (PyTorch through real data).

Each function takes the tensors from the notebook and returns a Plotly figure,
so the notebook cells show only the PyTorch code.
"""

from __future__ import annotations

from typing import Sequence

import plotly.express as px
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

__all__ = ['plot_feature_map', 'plot_image', 'plot_waveform', 'plot_heartbeat', 'plot_fit_history']


def plot_feature_map(features: torch.Tensor, labels: Sequence[str]) -> go.Figure:
    """Project features to two dimensions with PCA and colour the points by label."""
    centred = features - features.mean(dim=0)
    u, s, _ = torch.linalg.svd(centred, full_matrices=False)     # exact, so every run gives the same map
    coords = (u[:, :2] * s[:2]).cpu().numpy()                    # principal component scores
    return px.scatter(x=coords[:, 0], y=coords[:, 1], color=labels, symbol=labels,
                      title='What a pretrained network sees in steel defects (PCA of 512 features)',
                      labels={'x': 'PC 1', 'y': 'PC 2', 'color': 'defect', 'symbol': 'defect'},
                      width=750, height=480)


def plot_image(img: torch.Tensor, title: str = '') -> go.Figure:
    """Show a 2-D tensor as a grayscale image."""
    return px.imshow(img.cpu().numpy(), color_continuous_scale='gray', title=title,
                     labels={'x': 'column [px]', 'y': 'row [px]', 'color': 'intensity'}, width=460, height=420)


def plot_waveform(wave: torch.Tensor, sr: int, seconds: float = 3.0) -> go.Figure:
    """Show the first seconds of an audio signal."""
    n = int(seconds * sr)
    return px.line(x=(torch.arange(len(wave[:n])) / sr).numpy(), y=wave[:n].numpy(),
                   labels={'x': 'time [s]', 'y': 'amplitude'},
                   title=f"First {seconds:g} seconds: each beat is a 'lub' (S1) and a 'dub' (S2)",
                   width=900, height=300)


def plot_heartbeat(rms: torch.Tensor, freqs: torch.Tensor, spectrum: torch.Tensor,
                   f_heart: torch.Tensor, frame_rate: float) -> go.Figure:
    """Loudness envelope next to its spectrum, with the heart rate marked."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=('Loudness envelope', 'Spectrum of the envelope'))
    fig.add_trace(go.Scatter(x=(torch.arange(len(rms)) / frame_rate).numpy(), y=rms.numpy()), row=1, col=1)
    fig.add_trace(go.Scatter(x=freqs[1:200].numpy(), y=spectrum[1:200].numpy()), row=1, col=2)
    fig.add_vline(x=float(f_heart), line_dash='dash', row=1, col=2)
    fig.update_xaxes(title_text='time [s]', row=1, col=1)
    fig.update_yaxes(title_text='RMS amplitude', row=1, col=1)
    fig.update_xaxes(title_text='frequency [Hz]', row=1, col=2)
    fig.update_yaxes(title_text='magnitude', row=1, col=2)
    return fig.update_layout(width=1000, height=350, showlegend=False)


def plot_fit_history(history: Sequence[float], true_value: float) -> go.Figure:
    """Parameter estimate at every gradient-descent step, with the true value dashed."""
    fig = px.line(y=list(history), labels={'index': 'step', 'x': 'step', 'y': 'estimate of C_D'},
                  title='Gradient descent finds the drag coefficient', width=700, height=320)
    return fig.add_hline(y=true_value, line_dash='dash', annotation_text='true value')
