"""
HLS-CMDS heart-sound preprocessing for SE03 (autoencoder anomaly detection).

Pipeline: load each recording (resampled to a uniform 4 kHz rate) → slice into
overlapping fixed-length windows (sliding-window framing) → MFCC features →
flatten. Training and validation data are *normal* heart sounds from the ``Mix``
recordings, split **by recording** so that overlapping windows of the same
recording never end up on both sides of the split (that would leak information).
The test set uses the independent ``HS`` recordings, normal and abnormal.

Dataset: Torabi, Shirani and Reilly (2025), HLS-CMDS, UCI #1202, CC BY 4.0.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

__all__ = ['slice_audio', 'extract_mfcc', 'load_hls_cmds']


def slice_audio(audio: np.ndarray, sr: int, segment_duration: float = 3.0,
                overlap: float = 0.5) -> List[np.ndarray]:
    """Slice a signal into overlapping segments of ``segment_duration`` seconds."""
    segment = int(segment_duration * sr)
    hop = max(1, int(segment * (1 - overlap)))
    return [audio[start:start + segment] for start in range(0, len(audio) - segment + 1, hop)]


def extract_mfcc(audio: np.ndarray, sr: int, n_mfcc: int = 13) -> np.ndarray:
    """Return the MFCC matrix (``n_mfcc`` × time frames) of a signal."""
    import librosa
    return librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)


def _features_for_recordings(ids, folder: Path, segment_duration, overlap, n_mfcc, target_sr: int = 4000):
    import librosa

    features, groups = [], []
    for sound_id in ids:
        sound_id = str(sound_id).strip()
        path = folder / f'{sound_id}.wav'
        if not path.exists():
            continue
        audio, sr = librosa.load(path, sr=target_sr)
        for segment in slice_audio(audio, sr, segment_duration, overlap):
            features.append(extract_mfcc(segment, sr, n_mfcc).flatten())
            groups.append(sound_id)
    return np.asarray(features, dtype=np.float32), np.asarray(groups)


def load_hls_cmds(dataset_path, segment_duration: float = 3.0, overlap: float = 0.5,
                  n_mfcc: int = 13, val_fraction: float = 0.2, seed: int = 42,
                  target_sr: int = 4000, verbose: bool = True) -> Dict[str, np.ndarray]:
    """Build train/validation/test MFCC features from the HLS-CMDS dataset.

    Args:
        dataset_path: Folder containing ``HS.csv``, ``Mix.csv``, ``HS/`` and ``Mix/``.
        segment_duration: Segment length in seconds.
        overlap: Fraction of overlap between consecutive segments.
        n_mfcc: Number of MFCC coefficients.
        val_fraction: Fraction of *recordings* used for validation.
        seed: Random seed for the recording-level split.
        target_sr: Sample rate in Hz to resample all recordings to (default 4000).

    Returns:
        Dictionary with ``X_train``, ``X_val``, ``X_test`` (float32 arrays of
        flattened MFCCs), ``y_test`` (0 = normal, 1 = abnormal), ``test_types``
        (heart-sound type of each test segment), ``test_groups`` (recording ID of
        each test segment, for recording-level evaluation) and ``n_mfcc``/``n_frames``.
    """
    root = Path(dataset_path)
    mix = pd.read_csv(root / 'Mix.csv')
    hs = pd.read_csv(root / 'HS.csv')

    # --- training/validation: normal heart sounds (H####.wav) from the Mix collection
    folder = root / 'Mix'
    normal_ids = mix.loc[mix['Heart Sound Type'] == 'Normal', 'Heart Sound ID']

    rng = np.random.default_rng(seed)
    recordings = np.array(sorted(set(map(str, normal_ids))))
    rng.shuffle(recordings)
    n_val = max(1, int(round(len(recordings) * val_fraction)))
    val_ids, train_ids = recordings[:n_val], recordings[n_val:]

    X_train, _ = _features_for_recordings(train_ids, folder, segment_duration, overlap, n_mfcc, target_sr=target_sr)
    X_val, _ = _features_for_recordings(val_ids, folder, segment_duration, overlap, n_mfcc, target_sr=target_sr)

    # --- test: the independent HS recordings, normal and abnormal
    test_parts, labels, types, test_groups = [], [], [], []
    for heart_type, ids in hs.groupby('Heart Sound Type')['Heart Sound ID']:
        X, groups = _features_for_recordings(ids, root / 'HS', segment_duration, overlap, n_mfcc, target_sr=target_sr)
        if len(X) == 0:
            continue
        test_parts.append(X)
        labels.append(np.full(len(X), 0 if heart_type == 'Normal' else 1))
        types.extend([heart_type] * len(X))
        test_groups.extend(groups.tolist())
    X_test = np.concatenate(test_parts)
    y_test = np.concatenate(labels)

    n_frames = X_train.shape[1] // n_mfcc
    if verbose:
        print(f'Train: {len(X_train)} segments from {len(train_ids)} normal recordings')
        print(f'Val:   {len(X_val)} segments from {len(val_ids)} normal recordings')
        print(f'Test:  {len(X_test)} segments ({int((y_test == 0).sum())} normal, '
              f'{int((y_test == 1).sum())} abnormal) from {len(hs)} recordings')
        print(f'Features per segment: {X_train.shape[1]} ({n_mfcc} MFCCs × {n_frames} frames)')

    return {
        'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
        'y_test': y_test, 'test_types': np.asarray(types),
        'test_groups': np.asarray(test_groups),
        'n_mfcc': n_mfcc, 'n_frames': n_frames,
    }
