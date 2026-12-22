"""Plots for the Session 0 pre-read (scientific Python refresher).

Each function takes the arrays or the table from the notebook and returns a Plotly figure.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

__all__ = ['plot_field', 'plot_lab_table', 'plot_polynomials', 'plot_descent']

BLUE, ORANGE, GREY = '#163794', '#EE4C2C', '#8A8FA3'


def plot_field(field: np.ndarray, extent: float = 5.0) -> go.Figure:
    """Show a square temperature field with physical coordinates."""
    axis = np.linspace(-extent, extent, len(field))
    return px.imshow(field, x=axis, y=axis, origin='lower', title='Temperature of a heated plate',
                     color_continuous_scale='Inferno', width=520, height=440,
                     labels={'x': 'x [cm]', 'y': 'y [cm]', 'color': '°C'})


def plot_lab_table(table: pd.DataFrame) -> go.Figure:
    """Reaction rate against concentration, one colour and symbol per reactor."""
    return px.scatter(table, x='concentration_mM', y='rate_mM_s', color='reactor', symbol='reactor',
                      color_discrete_sequence=[BLUE, ORANGE], width=750, height=380,
                      title='The rate levels off at high concentration',
                      labels={'concentration_mM': 'concentration [mM]', 'rate_mM_s': 'rate [mM/s]'})


def plot_polynomials(models: dict, c: np.ndarray, rate: np.ndarray, train: Sequence[int], val: Sequence[int],
                     errors: pd.DataFrame, show: Sequence[int] = (1, 3, 12)) -> go.Figure:
    """Three fitted polynomials over the training points, and the error of every degree.

    Args:
        models: Maps a polynomial degree to a fitted model that can be called on concentrations.
        c, rate: All inputs and targets.
        train, val: Positions of the training and validation rows.
        errors: One row per degree, with the columns ``train`` and ``validation``.
        show: The three degrees to draw.
    """
    fig = make_subplots(rows=1, cols=4, column_widths=[.23, .23, .23, .31], horizontal_spacing=.05,
                        subplot_titles=[f'degree {d}' for d in show] + ['mean squared error'])
    grid = np.linspace(c[train].min(), c[train].max(), 300)
    top = rate.max() * 1.25
    for i, degree in enumerate(show, start=1):
        fig.add_scatter(x=c[val], y=rate[val], mode='markers', marker=dict(color=GREY, symbol='circle-open'),
                        name='validation rows', showlegend=i == 1, row=1, col=i)
        fig.add_scatter(x=c[train], y=rate[train], mode='markers', marker=dict(color=BLUE, size=8),
                        name='training rows', showlegend=i == 1, row=1, col=i)
        fig.add_scatter(x=grid, y=models[degree](grid), line=dict(color=ORANGE, width=3), name='model',
                        showlegend=i == 1, row=1, col=i)
        fig.update_yaxes(range=[0, top], row=1, col=i)
        fig.update_xaxes(title_text='concentration [mM]', row=1, col=i)
    for name, colour, dash in (('train', BLUE, 'solid'), ('validation', ORANGE, 'dash')):
        fig.add_scatter(x=errors.index, y=errors[name], mode='lines+markers', name=f'{name} error',
                        line=dict(color=colour, dash=dash), row=1, col=4)
    fig.update_xaxes(title_text='degree', row=1, col=4)
    fig.update_yaxes(type='log', row=1, col=4)
    return fig.update_layout(width=1150, height=380, legend=dict(orientation='h', y=-.28))


def plot_descent(history: Sequence[tuple], x: np.ndarray, y: np.ndarray) -> go.Figure:
    """The loss as a function of the weight, with every gradient-descent step on it."""
    weights, losses = np.array(history).T
    low, high = min(weights.min(), 0), max(weights.max(), 0)
    pad = .35 * (high - low) or 1
    grid = np.linspace(low - pad, high + pad, 200)
    curve = ((grid[:, None] * x - y) ** 2).mean(axis=1)
    fig = go.Figure()
    fig.add_scatter(x=grid, y=curve, line=dict(color=BLUE, width=3), name='loss for every weight')
    fig.add_scatter(x=weights, y=losses, mode='lines+markers', line=dict(color=ORANGE), marker=dict(size=9),
                    name='your steps')
    return fig.update_layout(title='Gradient descent on the loss curve',
                             xaxis_title='weight w', yaxis_title='loss', width=700, height=380)
