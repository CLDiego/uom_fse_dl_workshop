"""
Code-along helpers for the UoM Deep Learning Workshop.

These helpers keep everyone moving during live sessions:

* ``show_solution(session, exercise)`` prints the reference solution for an
  exercise and can paste it into a new cell, so nobody gets stuck typing.
* ``catch_up(key)`` downloads and loads a pre-computed checkpoint (trained
  weights or tensors), so anyone who fell behind can rejoin at the next section.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

import torch

from .core import find_project_root

__all__ = ['show_solution', 'catch_up', 'list_checkpoints', 'REPO_RAW_URL']

#: Branch to fetch files from when they are not available locally (e.g. on Colab).
WORKSHOP_BRANCH = os.environ.get('WORKSHOP_BRANCH', 'main')
REPO_RAW_URL = f'https://raw.githubusercontent.com/CLDiego/uom_fse_dl_workshop/{WORKSHOP_BRANCH}'


def _project_root() -> Path:
    try:
        return find_project_root()
    except FileNotFoundError:
        return Path.cwd()


# --------------------------------------------------------------------------
# Solutions
# --------------------------------------------------------------------------

def _find_solution_notebook(session: str) -> dict:
    """Load the solution notebook for a session, locally or from GitHub."""
    root = _project_root()
    matches = sorted((root / 'solutions').glob(f'{session}_SL_*.ipynb'))
    if matches:
        with open(matches[0], 'r', encoding='utf-8') as f:
            return json.load(f)

    # Not available locally (e.g. on Colab): look up the name via the GitHub API.
    api = f'https://api.github.com/repos/CLDiego/uom_fse_dl_workshop/contents/solutions?ref={WORKSHOP_BRANCH}'
    with urllib.request.urlopen(api, timeout=30) as response:
        listing = json.load(response)
    for item in listing:
        if item['name'].startswith(f'{session}_SL_') and item['name'].endswith('.ipynb'):
            with urllib.request.urlopen(item['download_url'], timeout=30) as response:
                return json.load(response)
    raise FileNotFoundError(f'No solution notebook found for session {session}')


_FILL_MARKER = re.compile(r'\s*#\s*@fill\b.*$')


def strip_markers(source: str) -> str:
    """Remove the ``# @fill ...`` authoring markers from solution code."""
    return '\n'.join(_FILL_MARKER.sub('', line) for line in source.split('\n'))


def _extract_exercise(notebook: dict, exercise: int) -> Optional[str]:
    pattern = re.compile(rf'^#\s*Exercise\s+{exercise}\b', re.MULTILINE)
    for cell in notebook.get('cells', []):
        if cell.get('cell_type') != 'code':
            continue
        source = ''.join(cell.get('source', []))
        if pattern.search(source):
            return strip_markers(source)
    return None


def show_solution(session: str, exercise: int, insert: bool = False) -> Optional[str]:
    """Show the reference solution for an exercise.

    Args:
        session: Session code, e.g. ``'SE03'``.
        exercise: Exercise number, as written in the ``# Exercise N`` header.
        insert: If True, also paste the solution into a new cell below
            (Jupyter and Colab), ready to run.

    Returns:
        The solution source code, or ``None`` if it could not be found.
    """
    try:
        notebook = _find_solution_notebook(session)
    except Exception as exc:  # network issues, missing files, ...
        print(f'❌ Could not load the solutions for {session}: {exc}')
        return None

    code = _extract_exercise(notebook, exercise)
    if code is None:
        print(f'❌ Exercise {exercise} not found in the {session} solutions.')
        return None

    print(f'💡 Solution for {session} – Exercise {exercise}\n' + '-' * 60)
    print(code)
    print('-' * 60)

    if insert:
        try:
            from IPython import get_ipython
            shell = get_ipython()
            if shell is None:
                raise RuntimeError('not running inside IPython')
            shell.set_next_input(code, replace=False)
            print('📋 The solution has been added to a new cell below; run it to continue.')
        except Exception:
            print('📋 Copy the code above into the exercise cell to continue.')
    return code


# --------------------------------------------------------------------------
# Catch-up checkpoints
# --------------------------------------------------------------------------

def _load_registry() -> dict:
    root = _project_root()
    path = root / 'utils' / 'checkpoints.json'
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            registry = json.load(f)
    else:
        with urllib.request.urlopen(f'{REPO_RAW_URL}/utils/checkpoints.json', timeout=30) as response:
            registry = json.load(response)
    return {k: v for k, v in registry.items() if not k.startswith('//')}


def list_checkpoints(session: Optional[str] = None) -> None:
    """Print the available catch-up checkpoints (optionally for one session)."""
    registry = _load_registry()
    for key, entry in registry.items():
        if session is None or key.startswith(session):
            print(f"{key:<24} {entry.get('description', '')}")


def catch_up(key: str, model: Optional[torch.nn.Module] = None,
             cache_dir: Optional[Path] = None, map_location: Any = 'cpu') -> Any:
    """Download and load a catch-up checkpoint.

    Args:
        key: Checkpoint name, e.g. ``'SE04_mobilenet'`` (see ``list_checkpoints()``).
        model: If given and the checkpoint holds a ``state_dict``, the weights
            are loaded into this model, which is returned.
        cache_dir: Where to store downloads. Defaults to ``./checkpoints``.
        map_location: Device to map tensors to. Defaults to ``'cpu'``.

    Returns:
        The model with loaded weights (if ``model`` is given), otherwise the
        loaded object (a ``state_dict`` or a dictionary of tensors). If the
        checkpoint cannot be downloaded, a message is printed and ``model``
        (or ``None``) is returned unchanged.
    """
    registry = _load_registry()
    if key not in registry:
        raise KeyError(f"Unknown checkpoint '{key}'. Available: {', '.join(registry) or 'none yet'}")
    entry = registry[key]

    cache_dir = Path(cache_dir) if cache_dir is not None else Path.cwd() / 'checkpoints'
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / entry.get('filename', f'{key}.pt')

    if not path.exists():
        print(f"⬇️  Downloading checkpoint '{key}'...")
        try:
            urllib.request.urlretrieve(entry['url'], path)
        except (urllib.error.HTTPError, urllib.error.URLError) as exc:
            path.unlink(missing_ok=True)
            print(f"⚠️  Checkpoint '{key}' is not available ({exc}). "
                  "It may not be published yet: run the solution cells instead to train the model.")
            return model

    obj = torch.load(path, map_location=map_location, weights_only=True)
    print(f"✅ Loaded checkpoint '{key}': {entry.get('description', '')}")

    if model is not None:
        model.load_state_dict(obj)
        return model
    return obj
