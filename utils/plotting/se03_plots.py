"""Plots for Session 3 (training loop and anomaly detection in heart sounds).

Each function takes the arrays from the notebook and returns a Plotly figure,
so the notebook cells show only the PyTorch code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

__all__ = ['plot_heart_spectrograms', 'plot_reconstructions', 'plot_error_histogram', 'plot_flagged_by_type']

NORMAL, ABNORMAL = '#0072B2', '#D55E00'                  # colour-blind safe


def plot_heart_spectrograms(files: Mapping[str, Path], seconds: float = 5.0) -> go.Figure:
    """Mel spectrograms of several recordings, side by side. ``files`` maps names to WAV files."""
    import librosa

    fig = make_subplots(rows=1, cols=len(files), subplot_titles=list(files), shared_yaxes=True)
    for col, path in enumerate(files.values(), start=1):
        audio, sr = librosa.load(path, sr=None, duration=seconds)
        power = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=512, hop_length=64, n_mels=48)
        fig.add_trace(go.Heatmap(z=librosa.power_to_db(power, ref=np.max), colorscale='Viridis', coloraxis='coloraxis',
                                 x=librosa.frames_to_time(np.arange(power.shape[1]), sr=sr, hop_length=64),
                                 y=librosa.mel_frequencies(n_mels=48, fmax=sr / 2)), row=1, col=col)
    fig.update_xaxes(title_text='time [s]')
    fig.update_yaxes(range=[0, 800])
    fig.update_yaxes(title_text='frequency [Hz]', col=1)
    return fig.update_layout(title=f'Loudness of each frequency over the first {seconds:g} seconds', width=1000, height=380,
                             coloraxis=dict(colorscale='Viridis', colorbar=dict(title='dB')))


def plot_reconstructions(model: torch.nn.Module, segments: Mapping[str, torch.Tensor], n_mfcc: int = 13) -> go.Figure:
    """Input, reconstruction and squared error of single segments, as MFCC images. One row per segment."""
    device = next(model.parameters()).device
    titles = [f'{name}: {part}' for name in segments for part in ('input', 'reconstruction', 'squared error')]
    fig = make_subplots(rows=len(segments), cols=3, subplot_titles=titles, vertical_spacing=.18)
    model.eval()
    for row, x in enumerate(segments.values(), start=1):
        with torch.inference_mode():
            out = model(x[None].to(device))[0].cpu()
        for col, values in enumerate((x, out, (out - x) ** 2), start=1):
            fig.add_trace(go.Heatmap(z=values.reshape(n_mfcc, -1).numpy(), coloraxis='coloraxis2' if col == 3 else 'coloraxis'),
                          row=row, col=col)
    fig.update_xaxes(title_text='time frame', row=len(segments))
    fig.update_yaxes(title_text='MFCC', col=1)
    return fig.update_layout(
        width=1000, height=270 * len(segments) + 60, title='A good reconstruction leaves a dark error image',
        coloraxis=dict(colorscale='RdBu', cmin=-3, cmax=3, colorbar=dict(title='value', x=1.0)),
        coloraxis2=dict(colorscale='Inferno', cmin=0, cmax=6, colorbar=dict(title='error', x=1.1)))


def plot_error_histogram(errors: torch.Tensor, y: torch.Tensor, threshold: float) -> go.Figure:
    """Reconstruction errors of normal and abnormal segments, with the alarm threshold."""
    data = pd.DataFrame({'error': np.asarray(errors), 'class': np.where(np.asarray(y) == 1, 'abnormal', 'normal')})
    fig = px.histogram(data, x='error', color='class', nbins=50, barmode='overlay', opacity=.65,
                       category_orders={'class': ['abnormal', 'normal']}, labels={'error': 'reconstruction error'},
                       color_discrete_map={'normal': NORMAL, 'abnormal': ABNORMAL}, width=850, height=380,
                       title='Test segments to the right of the line raise an alarm')
    return fig.add_vline(x=float(threshold), line_dash='dash', annotation_text='threshold')


def plot_flagged_by_type(flagged: torch.Tensor, types: np.ndarray) -> go.Figure:
    """Fraction of segments that raise an alarm, for each heart-sound type."""
    rate = pd.DataFrame({'type': types, 'flagged': np.asarray(flagged, dtype=float)}).groupby('type')['flagged'].mean()
    rate = rate.sort_values()
    fig = go.Figure(go.Bar(x=rate.values, y=rate.index, orientation='h', text=[f'{v:.0%}' for v in rate.values],
                           marker_color=[NORMAL if name == 'Normal' else ABNORMAL for name in rate.index]))
    fig.update_xaxes(title_text='fraction of segments flagged', tickformat='.0%', range=[0, 1.08])
    return fig.update_layout(title='Some conditions are easier to catch than others', width=850, height=420)
