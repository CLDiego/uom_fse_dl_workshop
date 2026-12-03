"""
Data handling utilities for the UoM Deep Learning Workshop.

This module provides functions and utilities for:
1. Downloading datasets from various sources
2. Extracting and processing datasets

Key components:
- download: Functions for downloading and extracting datasets
"""

__all__ = []

# Import submodules and expose their public interfaces
from .download import *
from .download import __all__ as download_all

# Update the module's __all__ to include submodules' public interfaces
__all__.extend(download_all)
