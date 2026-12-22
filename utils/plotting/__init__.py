"""
Plotting utilities for the UoM Deep Learning Workshop.

This module provides various plotting functions and utilities for visualizing
machine learning concepts, data, and results, including:

- Loss and accuracy curve visualization
- Network architecture visualization
- Interactive visualizations for neural network concepts
- Distribution plots 
- Custom formatting and styling utilities
- Matplotlib font management and configuration

Key Components:
- plots: Core plotting functions for visualizing model performance and architectures
- formatting: Utilities for consistent and aesthetically pleasing plot styling
- fonts: Custom font loading and management
- interactive: Interactive widgets and visualizations for educational purposes
- web_figures: Figures of the workshop website, and replays of a training run
"""

__all__ = []

from .fonts import *
from .formatting import *
from .plots import *
from .interactive import *
from .se00_plots import *
from .se01_plots import *
from .se02_plots import *
from .se03_plots import *
from .se04_plots import *
from .se05_plots import *
from .se06_plots import *
from .se07_plots import *
from .regression_plots import *
from .web_figures import *

from .fonts import __all__ as fonts_all
from .formatting import __all__ as formatting_all
from .plots import __all__ as plots_all
from .interactive import __all__ as interactive_all
from .se00_plots import __all__ as se00_plots_all
from .se01_plots import __all__ as se01_plots_all
from .se02_plots import __all__ as se02_plots_all
from .se03_plots import __all__ as se03_plots_all
from .se04_plots import __all__ as se04_plots_all
from .se05_plots import __all__ as se05_plots_all
from .se06_plots import __all__ as se06_plots_all
from .se07_plots import __all__ as se07_plots_all
from .regression_plots import __all__ as regression_plots_all
from .web_figures import __all__ as web_figures_all

__all__.extend(fonts_all)
__all__.extend(formatting_all)
__all__.extend(plots_all)
__all__.extend(interactive_all)
__all__.extend(se00_plots_all)
__all__.extend(se01_plots_all)
__all__.extend(se02_plots_all)
__all__.extend(se03_plots_all)
__all__.extend(se04_plots_all)
__all__.extend(se05_plots_all)
__all__.extend(se06_plots_all)
__all__.extend(se07_plots_all)
__all__.extend(regression_plots_all)
__all__.extend(web_figures_all)

from .plots import plot_loss, plot_distribution, visualize_network_nx
from .formatting import format_tick_label, format_axis_ticks, format_spines, make_fig_pretty
from .fonts import load_font
from .interactive import create_interactive_neuron_visualizer
from .se01_plots import plot_feature_map, plot_image, plot_waveform, plot_heartbeat, plot_fit_history
from .se02_plots import plot_2d_classification, plot_training_loss, plot_model_comparison
from .regression_plots import r2, plot_parity, plot_feature_slice, plot_response_surface, plot_loss_curves

__all__ = [
    "plot_loss", "plot_distribution", "visualize_network_nx",
    "format_tick_label", "format_axis_ticks", "format_spines", "make_fig_pretty",
    "load_font", "create_interactive_neuron_visualizer", "plot_2d_classification", "plot_training_loss", "plot_model_comparison",
    "plot_feature_map", "plot_image", "plot_waveform", "plot_heartbeat", "plot_fit_history",
    "r2", "plot_parity", "plot_feature_slice", "plot_response_surface", "plot_loss_curves"
]
__all__ += [name for names in (se00_plots_all, se03_plots_all, se04_plots_all, se05_plots_all, se06_plots_all, se07_plots_all, web_figures_all) for name in names]
