"""
Data handling utilities for the UoM Deep Learning Workshop.

This module provides functions and utilities for:
1. Downloading datasets from various sources
2. Extracting and processing datasets
3. Loading the small Day 1 datasets (airfoil noise, heart sounds)
4. HLS-CMDS heart-sound feature extraction for SE03
5. Image classification/segmentation folders for SE04 and SE05
6. MVTec AD and EuroSAT subsets for SE06

Key components:
- download: Functions for downloading and extracting datasets
"""

__all__ = []

# Import submodules and expose their public interfaces
from .download import *
from .download import __all__ as download_all
from .loaders import *
from .loaders import __all__ as loaders_all
from .hls import *
from .hls import __all__ as hls_all
from .images import *
from .images import __all__ as images_all
from .foundation import *
from .foundation import __all__ as foundation_all

# Update the module's __all__ to include submodules' public interfaces
__all__.extend(download_all)
__all__.extend(loaders_all)
__all__.extend(hls_all)
__all__.extend(images_all)
__all__.extend(foundation_all)
