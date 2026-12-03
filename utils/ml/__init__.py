"""
Machine learning utilities for the UoM Deep Learning Workshop.

This module provides functions for:
- Data scaling and normalization
- Model training and optimization
- Evaluation metrics and performance analysis
- Reproducibility (seeding) and device selection
- Segmentation losses and metrics
"""

__all__ = []

from .scaling import *
from .training import *
from .metrics import *
from .reproducibility import *
from .segmentation import *

from .scaling import __all__ as scaling_all
from .training import __all__ as training_all
from .metrics import __all__ as metrics_all
from .reproducibility import __all__ as reproducibility_all
from .segmentation import __all__ as segmentation_all

__all__.extend(scaling_all)
__all__.extend(training_all)
__all__.extend(metrics_all)
__all__.extend(reproducibility_all)
__all__.extend(segmentation_all)