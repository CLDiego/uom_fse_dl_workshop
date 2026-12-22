#!/usr/bin/env python3
"""Draw ``assets/neu_pca.png`` for the Session 1 slides: ``python slides/src/neu_pca.py``.

Runs the cell of the solution notebook itself, so the slide shows what participants see.
Downloads the steel images and the ResNet-18 weights on first use.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import utils  # noqa: E402

STYLE = {'crazing': ('#3B7DDD', 'o'), 'inclusion': ('#E2434B', 'D'), 'patches': ('#2A9393', 's'),
         'pitted_surface': ('#D9A441', 'X'), 'rolled-in_scale': ('#9B77C4', 'P'), 'scratches': ('#666666', '^')}


def main():
    nb = json.loads(next((ROOT / 'solutions').glob('SE01_SL_*.ipynb')).read_text(encoding='utf-8'))
    source = next(s for s in (''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
                  if 'plot_feature_map' in s)
    utils.set_seed(42)
    source = source.replace('utils.plotting.plot_feature_map(', 'fig = utils.plotting.plot_feature_map(').replace(').show()', ')')
    scope = {'utils': utils, 'torch': torch, 'Image': Image}
    exec(source, scope)

    for font in (ROOT / 'tools' / 'fonts').glob('*.ttf'):
        font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': 'JetBrains Mono', 'font.size': 14})
    fig, ax = plt.subplots(figsize=(7.22, 5.14), dpi=200)
    for trace in scope['fig'].data:
        colour, marker = STYLE[trace.name]
        ax.scatter(np.asarray(trace.x), np.asarray(trace.y), s=75, c=colour, marker=marker, edgecolors='white',
                   linewidths=.8, label=trace.name.replace('_', ' ').upper(), zorder=3)
    ax.set(xlabel='PC 1', ylabel='PC 2')
    ax.grid(color='#E2E2E2')
    ax.spines[['top', 'right']].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=3, fontsize=11, frameon=False,
               columnspacing=1, handletextpad=.2)
    fig.tight_layout(rect=(0, 0, 1, .89))
    fig.savefig(ROOT / 'slides' / 'src' / 'assets' / 'neu_pca.png')


if __name__ == '__main__':
    main()
