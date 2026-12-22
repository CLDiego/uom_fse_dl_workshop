"""
HLS-CMDS heart sounds for SE03 (autoencoder anomaly detection).

``get_heart_sounds`` finds the recordings: a small copy in the workshop repository
first, then the UCI site, then artificial sounds, so the session can always run.
``load_heart_features`` turns them into MFCC features.

Pipeline: load each recording (resampled to a uniform 4 kHz rate) → slice into
overlapping fixed-length windows (sliding-window framing) → MFCC features →
flatten. Training and validation data are *normal* heart sounds from the ``Mix``
recordings, split **by recording** so that overlapping windows of the same
recording never end up on both sides of the split (that would leak information).
The test set uses the independent ``HS`` recordings, normal and abnormal.

Dataset: Torabi, Shirani and Reilly (2025), HLS-CMDS, UCI #1202, CC BY 4.0.

Make the small copy once, on a computer that can reach the UCI site::

    python -m utils.data.hls          # writes training_data/HLS-CMDS.zip (heart sounds used in SE03 only)
"""

from __future__ import annotations

import io
import json
import wave
import zipfile
from pathlib import Path, PurePosixPath
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

__all__ = ['get_heart_sounds', 'simulate_heart_sounds', 'make_classroom_copy', 'slice_audio', 'extract_mfcc',
           'load_heart_features', 'load_hls_cmds']

CLASSROOM_COPY = 'training_data/HLS-CMDS.zip'


# --------------------------------------------------------------------------
# Finding the recordings
# --------------------------------------------------------------------------

def get_heart_sounds(source: str = 'auto', dest_path=None) -> Path:
    """Return the folder with ``HS.csv``, ``Mix.csv``, ``HS/`` and ``Mix/``.

    Args:
        source: ``'auto'`` tries the copy in the workshop repository, then the UCI
            site (38 MB), then falls back to artificial sounds. ``'simulated'``
            always uses artificial sounds.
        dest_path: Where to store the files. Defaults to ``./datasets``.
    """
    if source not in ('auto', 'simulated'):
        raise ValueError(f"Unknown source '{source}'. Use 'auto' or 'simulated'")
    dest = Path(dest_path) if dest_path is not None else Path.cwd() / 'datasets'
    folder = dest / 'HLS-CMDS'
    if source == 'auto':
        if _is_complete(folder):
            print(f'✅ Heart sounds ready in {folder}')
            return folder
        for name, fetch in (('workshop copy', _fetch_classroom_copy), ('UCI repository', _fetch_uci)):
            try:
                fetch(folder)
            except Exception as exc:                     # no network, site down, damaged file: try the next source
                print(f'ℹ️  {name}: not available ({type(exc).__name__})')
                continue
            if _is_complete(folder):
                print(f'✅ Heart sounds downloaded from the {name}')
                return folder
    print('⚠️  Using ARTIFICIAL heart sounds. The code is the same, but the results say nothing about real hearts.')
    return simulate_heart_sounds(dest / 'HLS-CMDS-simulated')


def _is_complete(folder: Path) -> bool:
    """True if every recording that the session needs is there."""
    if not ((folder / 'HS.csv').exists() and (folder / 'Mix.csv').exists()):
        return False
    return all(path.exists() for path in _session_files(folder))


def _session_files(folder: Path) -> List[Path]:
    """Recordings used in SE03: normal hearts from ``Mix`` and all of ``HS``."""
    mix, hs = pd.read_csv(folder / 'Mix.csv'), pd.read_csv(folder / 'HS.csv')
    normal = mix.loc[mix['Heart Sound Type'] == 'Normal', 'Heart Sound ID'].astype(str).str.strip().unique()
    return ([folder / 'Mix' / f'{i}.wav' for i in normal]
            + [folder / 'HS' / f'{i}.wav' for i in hs['Heart Sound ID'].astype(str).str.strip()])


def _fetch_classroom_copy(folder: Path) -> None:
    from .loaders import _read_bytes
    with zipfile.ZipFile(io.BytesIO(_read_bytes(CLASSROOM_COPY))) as archive:
        archive.extractall(folder)


def _fetch_uci(folder: Path) -> None:
    import requests

    url = json.loads((Path(__file__).parent / 'datasets.json').read_text(encoding='utf-8'))['HLS-CMDS']['url']
    print('Downloading HLS-CMDS (38 MB) from the UCI repository...')
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder.parent / 'HLS-CMDS-uci.zip'         # the original name has a colon, which Windows does not allow
    try:
        with requests.get(url, stream=True, timeout=15, headers={'User-Agent': 'Mozilla/5.0'}) as response:
            response.raise_for_status()
            with open(archive, 'wb') as f:
                for chunk in response.iter_content(1 << 20):
                    f.write(chunk)
        with zipfile.ZipFile(archive) as z:
            _unpack(z, folder, collection='')
    finally:
        archive.unlink(missing_ok=True)


def _unpack(archive: zipfile.ZipFile, folder: Path, collection: str) -> None:
    """Take the tables and the ``HS`` and ``Mix`` recordings out of an archive that contains more archives."""
    for name in archive.namelist():
        path = PurePosixPath(name)
        if '__MACOSX' in path.parts or name.endswith('/'):
            continue
        parent = path.parent.name if path.parent.name in ('HS', 'LS', 'Mix') else collection
        if path.suffix == '.zip':
            with zipfile.ZipFile(io.BytesIO(archive.read(name))) as inner:
                _unpack(inner, folder, collection=path.stem)
        elif path.name in ('HS.csv', 'Mix.csv'):
            (folder / path.name).write_bytes(archive.read(name))
        elif path.suffix == '.wav' and parent in ('HS', 'Mix'):
            (folder / parent).mkdir(exist_ok=True)
            (folder / parent / path.name).write_bytes(archive.read(name))


def make_classroom_copy(data_path, out_path=None) -> Path:
    """Write a ZIP with only the recordings that SE03 uses (CC BY 4.0, with attribution)."""
    folder = Path(data_path)
    if out_path is None:
        from ..core import find_project_root
        out_path = find_project_root() / CLASSROOM_COPY
    credit = ('Heart sounds from HLS-CMDS (Torabi, Shirani and Reilly, 2025), UCI Machine Learning Repository #1202, '
              'https://archive.ics.uci.edu/dataset/1202, licence CC BY 4.0. Subset: the normal heart sounds of the Mix '
              'collection and all of the HS collection. The files are unchanged.\n')
    with zipfile.ZipFile(out_path, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('LICENCE.txt', credit)
        for path in [folder / 'HS.csv', folder / 'Mix.csv', *_session_files(folder)]:
            archive.write(path, path.relative_to(folder))
    print(f'Wrote {out_path} ({Path(out_path).stat().st_size / 1e6:.1f} MB)')
    return Path(out_path)


# --------------------------------------------------------------------------
# Artificial recordings, for testing and as a last resort
# --------------------------------------------------------------------------

#: Heart-sound types of the HS collection: name and number of artificial recordings.
_SIMULATED_TYPES = {
    'Normal': 9, 'Atrial Fibrillation': 4, 'AV Block': 5, 'Early Systolic Murmur': 5, 'Late Diastolic Murmur': 4,
    'Late Systolic Murmur': 5, 'Mid Systolic Murmur': 5, 'S3': 4, 'S4': 4, 'Tachycardia': 5,
}
#: Murmur position between S1 and S2 (0 to 1), or between S2 and the next S1 (1 to 2), and loudness.
_MURMURS = {'Early Systolic Murmur': (.25, .5), 'Mid Systolic Murmur': (.5, .12), 'Late Systolic Murmur': (.75, .5),
            'Late Diastolic Murmur': (1.8, .4)}


def _simulate_recording(kind: str, rng: np.random.Generator, sr: int, seconds: float, noise: float) -> np.ndarray:
    """A heart sound built from short tone bursts (S1, S2, S3, S4), filtered noise (murmurs) and background noise."""
    t = np.arange(int(sr * seconds)) / sr
    out = np.zeros_like(t)

    def burst(at, freq, width, loudness):
        window = np.exp(-.5 * ((t - at) / width) ** 2)
        return loudness * window * np.sin(2 * np.pi * freq * (t - at) + rng.uniform(0, .6))

    def hiss(low, high):
        spectrum = np.fft.rfft(rng.standard_normal(len(t)))
        freqs = np.fft.rfftfreq(len(t), 1 / sr)
        x = np.fft.irfft(spectrum * ((freqs > low) & (freqs < high)), len(t))
        return x / x.std()

    murmur = hiss(120, 450)
    rate = rng.uniform(125, 150) if kind == 'Tachycardia' else rng.uniform(62, 82)
    f1, f2 = rng.normal(50, 4), rng.normal(68, 5)        # pitch of S1 and S2: differs between recordings
    beat, at = 60 / rate, rng.uniform(0, .5)
    while at < seconds:
        length = beat * (rng.uniform(.55, 1.5) if kind == 'Atrial Fibrillation' else rng.normal(1, .02))
        systole = min(.32, .42 * length)
        out += burst(at, f1, .018, rng.normal(1, .06)) + burst(at + systole, f2, .014, rng.normal(.75, .05))
        if kind == 'S3':
            out += burst(at + systole + .14, 35, .02, .6)
        if kind == 'S4':
            out += burst(at - .11, 32, .02, .6)
        if kind in _MURMURS:
            place, loudness = _MURMURS[kind]
            centre = at + (place * systole if place < 1 else systole + (place - 1) * (length - systole))
            out += loudness * murmur * np.exp(-.5 * ((t - centre) / .05) ** 2)
        at += length * (2 if kind == 'AV Block' and rng.random() < .3 else 1)
    out += noise * hiss(20, 1200)
    return (out / np.abs(out).max() * rng.uniform(.4, .8)).astype(np.float32)


def simulate_heart_sounds(dest_path, seconds: float = 15.0, sr: int = 4000, n_mix: int = 13, seed: int = 0) -> Path:
    """Write artificial recordings with the same folders, names and types as HLS-CMDS.

    They are for testing the code. The ``HS`` recordings have a little more background
    noise than the ``Mix`` ones, like a different collection.
    """
    root = Path(dest_path)
    rng = np.random.default_rng(seed)

    def write(path, audio):
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), 'wb') as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sr)
            f.writeframes((audio * 32767).astype('<i2').tobytes())

    mix = [('Normal', f'H{i:04d}') for i in range(1, n_mix + 1)]
    for kind, name in mix:
        write(root / 'Mix' / f'{name}.wav', _simulate_recording(kind, rng, sr, seconds, rng.uniform(.01, .025)))
    places, hs = ('RC', 'LC', 'RUSB', 'LUSB', 'LLSB', 'Apex', 'RLA', 'LMA', 'LUA'), []
    for kind, count in _SIMULATED_TYPES.items():
        letters = 'N' if kind == 'Normal' else ''.join(word[0] for word in kind.split()) if ' ' in kind else kind[:2]
        for i in range(count):
            name = f"{'FM'[i % 2] if i else 'F'}_{letters}_{places[i]}"
            write(root / 'HS' / f'{name}.wav', _simulate_recording(kind, rng, sr, seconds, rng.uniform(.015, .04)))
            hs.append((kind, name))
    for rows, name in ((mix, 'Mix'), (hs, 'HS')):
        pd.DataFrame(rows, columns=['Heart Sound Type', 'Heart Sound ID']).to_csv(root / f'{name}.csv', index=False)
    return root


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------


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


def load_heart_features(dataset_path, segment_duration: float = 3.0, overlap: float = 0.5, n_mfcc: int = 13,
                        target_sr: int = 4000) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Cut every recording into segments and compute their MFCCs. Nothing is split or scaled yet.

    Args:
        dataset_path: Folder from ``get_heart_sounds``.
        segment_duration: Segment length in seconds.
        overlap: Fraction of overlap between consecutive segments.
        n_mfcc: Number of MFCC coefficients.
        target_sr: Sample rate in Hz to resample all recordings to.

    Returns:
        ``(normal, test)``. ``normal`` holds the normal heart sounds of the ``Mix``
        collection, for training and validation. ``test`` holds the independent ``HS``
        collection, normal and abnormal. Both have ``X`` (one row of flattened MFCCs per
        segment) and ``recording`` (which recording each segment comes from). ``test``
        also has ``y`` (0 = normal, 1 = abnormal) and ``type``.
    """
    root = Path(dataset_path)
    mix, hs = pd.read_csv(root / 'Mix.csv'), pd.read_csv(root / 'HS.csv')
    settings = (segment_duration, overlap, n_mfcc, target_sr)

    ids = sorted(set(mix.loc[mix['Heart Sound Type'] == 'Normal', 'Heart Sound ID'].astype(str)))
    X, recording = _features_for_recordings(ids, root / 'Mix', *settings)
    normal = {'X': X, 'recording': recording}

    parts, recordings, types = [], [], []
    for heart_type, ids in hs.groupby('Heart Sound Type')['Heart Sound ID']:
        X, groups = _features_for_recordings(ids, root / 'HS', *settings)
        if len(X):
            parts.append(X)
            recordings.append(groups)
            types += [heart_type] * len(X)
    types = np.asarray(types)
    test = {'X': np.concatenate(parts), 'recording': np.concatenate(recordings), 'type': types,
            'y': (types != 'Normal').astype(int)}
    return normal, test


def load_hls_cmds(dataset_path, segment_duration: float = 3.0, overlap: float = 0.5,
                  n_mfcc: int = 13, val_fraction: float = 0.2, seed: int = 42,
                  target_sr: int = 4000, verbose: bool = True) -> Dict[str, np.ndarray]:
    """``load_heart_features`` followed by the split by recording that SE03 types by hand.

    Args:
        val_fraction: Fraction of *recordings* used for validation.
        seed: Random seed for the recording-level split.
        (the others are those of ``load_heart_features``)

    Returns:
        Dictionary with ``X_train``, ``X_val``, ``X_test`` (float32 arrays of
        flattened MFCCs), ``y_test`` (0 = normal, 1 = abnormal), ``test_types``
        (heart-sound type of each test segment), ``test_groups`` (recording ID of
        each test segment, for recording-level evaluation) and ``n_mfcc``/``n_frames``.
    """
    normal, test = load_heart_features(dataset_path, segment_duration, overlap, n_mfcc, target_sr)
    recordings = np.unique(normal['recording'])
    np.random.default_rng(seed).shuffle(recordings)
    n_val = max(1, int(round(len(recordings) * val_fraction)))
    is_val = np.isin(normal['recording'], recordings[:n_val])
    X_train, X_val = normal['X'][~is_val], normal['X'][is_val]
    n_frames = X_train.shape[1] // n_mfcc
    if verbose:
        print(f'Train: {len(X_train)} segments from {len(recordings) - n_val} normal recordings')
        print(f'Val:   {len(X_val)} segments from {n_val} normal recordings')
        print(f"Test:  {len(test['X'])} segments ({int((test['y'] == 0).sum())} normal, "
              f"{int((test['y'] == 1).sum())} abnormal) from {len(np.unique(test['recording']))} recordings")
        print(f'Features per segment: {X_train.shape[1]} ({n_mfcc} MFCCs × {n_frames} frames)')
    return {
        'X_train': X_train, 'X_val': X_val, 'X_test': test['X'],
        'y_test': test['y'], 'test_types': test['type'], 'test_groups': test['recording'],
        'n_mfcc': n_mfcc, 'n_frames': n_frames,
    }


if __name__ == '__main__':
    path = get_heart_sounds()
    if 'simulated' in path.name:
        raise SystemExit('The UCI site is not reachable from here, so no copy was written.')
    make_classroom_copy(path)
