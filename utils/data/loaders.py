"""
Small dataset loaders used in the Day 1 sessions.

Each loader looks for a copy in the repository first (``training_data/``), then
downloads it from GitHub, so the notebooks keep working if an external data
host is slow or down on the day.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..core import find_project_root

__all__ = ['load_airfoil', 'load_heart_sample', 'load_neu_files', 'load_higgs', 'AIRFOIL_COLUMNS', 'HEART_SAMPLES']

#: Column names for the NASA Airfoil Self-Noise data (inputs first, target last).
AIRFOIL_COLUMNS = [
    'frequency_hz',      # frequency of the measured noise band
    'angle_deg',         # angle of attack
    'chord_m',           # chord length of the airfoil section
    'velocity_ms',       # free-stream velocity
    'thickness_m',       # suction-side displacement thickness
    'spl_db',            # scaled sound pressure level (target)
]

#: Heart-sound clips from HLS-CMDS (Torabi et al., 2025, CC BY 4.0).
HEART_SAMPLES = {
    'normal': 'heart_normal_F_N_RC.wav',
    'atrial_fibrillation': 'heart_af_F_AF_A.wav',
}


def _read_bytes(relative_path: str) -> bytes:
    """Read a repository file locally if possible, otherwise from GitHub."""
    try:
        local = find_project_root() / relative_path
        if local.exists():
            return local.read_bytes()
    except FileNotFoundError:
        pass

    from ..helpers import REPO_RAW_URL
    with urllib.request.urlopen(f'{REPO_RAW_URL}/{relative_path}', timeout=60) as response:
        return response.read()


def load_airfoil() -> pd.DataFrame:
    """Load the NASA Airfoil Self-Noise dataset (1,503 rows, 6 columns).

    Brooks, Pope and Marcolini (1989), UCI Machine Learning Repository #291,
    CC BY 4.0. Columns are given by ``AIRFOIL_COLUMNS``; the target is
    ``spl_db``, the scaled sound pressure level in decibels.
    """
    raw = _read_bytes('training_data/airfoil_self_noise.dat')
    return pd.read_csv(io.BytesIO(raw), sep=r'\s+', header=None, names=AIRFOIL_COLUMNS)


def load_heart_sample(name: str = 'normal') -> Tuple[np.ndarray, int]:
    """Load a 15-second heart-sound recording from HLS-CMDS.

    Args:
        name: ``'normal'`` or ``'atrial_fibrillation'``.

    Returns:
        ``(waveform, sample_rate)`` where ``waveform`` is a float32 NumPy array
        scaled to [-1, 1].
    """
    from scipy.io import wavfile

    if name not in HEART_SAMPLES:
        raise ValueError(f"Unknown sample '{name}'. Choose from {list(HEART_SAMPLES)}")
    raw = _read_bytes(f'training_data/samples/{HEART_SAMPLES[name]}')
    sample_rate, audio = wavfile.read(io.BytesIO(raw))
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
    return audio.astype(np.float32), int(sample_rate)


def load_neu_files(dest_path=None) -> Dict[str, List[Path]]:
    """Image files of the NEU-CLS steel surface defects, grouped by defect type.

    Downloads and extracts the dataset on first use (into ``./datasets``).
    """
    from .download import download_dataset
    dest = Path(dest_path) if dest_path is not None else Path.cwd() / 'datasets'
    images = sorted(dest.glob('**/NEU-CLS/**/images/*.jpg'))
    if len(images) < 1800:                                            # first use, or an interrupted download
        root = download_dataset('neu-cls', dest_path=dest, extract=True, remove_compressed=False)
        images = sorted(Path(root).glob('*/*/images/*.jpg'))
    files: Dict[str, List[Path]] = {}
    for f in images:
        files.setdefault(f.stem.rsplit('_', 1)[0], []).append(f)      # "pitted_surface_12" -> "pitted_surface"
    return dict(sorted(files.items()))


def load_higgs(n_events: int = 10_000) -> pd.DataFrame:
    """First events of the ATLAS Higgs Boson ML Challenge (30 features and ``Label``).

    ``Label`` is 1 for signal and 0 for background. Missing measurements are left
    as the original sentinel value, -999.0.
    """
    df = pd.read_csv(io.BytesIO(_read_bytes('training_data/HIGGS.zip')), nrows=n_events, compression='zip')
    df['Label'] = (df['Label'] == 's').astype(int)
    return df.drop(columns=['EventId', 'Weight'])                     # ID and analysis weight, not features
