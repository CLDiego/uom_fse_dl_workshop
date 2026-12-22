#!/usr/bin/env python3
"""
Save the DINOv2 results of SE07, so that a failed download does not end the session.

Writes ``training_data/se07_neu.npz`` (features of 120 training images and all
test images of NEU-CLS) and ``training_data/se07_metal_nut.npz`` (patch scores of
the MVTec AD test images), about 0.4 MB together. ``utils.data.load_se07_results``
reads them. Also prints the scores to compare with the slides.

Needs Hugging Face access. Takes about two minutes on a GPU, ten on a CPU::

    python tools/save_se07_results.py
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

TAKE_HOME = '# 🏠 Take-home'


def run_live_part(path: Path) -> dict:
    """Run the live code cells of a solution notebook and return its variables."""
    namespace = {'__name__': 'se07'}
    for cell in json.loads(path.read_text(encoding='utf-8'))['cells']:
        source = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown' and source.startswith(TAKE_HOME):
            break
        if cell['cell_type'] == 'code':
            exec(compile(source, 'SE07', 'exec'), namespace)
    return namespace


def main() -> None:
    os.chdir(ROOT)
    go.Figure.show = lambda self, *args, **kwargs: None
    ns = run_live_part(next((ROOT / 'solutions').glob('SE07_SL_*.ipynb')))
    out = ROOT / 'training_data'
    np.savez_compressed(out / 'se07_neu.npz', train_X=ns['train_X'].numpy().astype(np.float16), train_y=ns['train_y'].numpy(),
                        test_X=ns['test_X'].numpy().astype(np.float16), test_y=ns['test_y'].numpy())
    np.savez_compressed(out / 'se07_metal_nut.npz', patch_scores=ns['patch_scores'].numpy().astype(np.float16),
                        kinds=np.array(ns['kinds']))
    for name in ('se07_neu.npz', 'se07_metal_nut.npz'):
        print(f'Wrote training_data/{name} ({(out / name).stat().st_size / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
