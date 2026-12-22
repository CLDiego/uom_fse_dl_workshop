"""Tests for the notebook build tool, utils.check and the Day 1 data loaders."""

import importlib.util
import json
import wave
from pathlib import Path

import numpy as np
import pytest

import torch

import utils

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('build_notebooks', ROOT / 'tools' / 'build_notebooks.py')
build_notebooks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_notebooks)


def _nb(cells, managed=True):
    meta = {'workshop': {'build_ca': True}} if managed else {}
    return {'cells': cells, 'metadata': meta, 'nbformat': 4, 'nbformat_minor': 5}


def _code(src):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': 3, 'outputs': [{'output_type': 'stream'}],
            'source': src}


def test_fill_markers_and_solution_reveal(tmp_path, monkeypatch):
    sl = tmp_path / 'solutions' / 'SE09_SL_Demo.ipynb'
    sl.parent.mkdir()
    sl.write_text(json.dumps(_nb([
        {'cell_type': 'markdown', 'metadata': {}, 'source': 'See solutions/SE09_SL_Demo.ipynb'},
        _code('# Exercise 1: add\n    y = x + 1  # @fill y = x + ___\nz = 2  # @fill\n'),
        _code('# @sl-only\nassert y == 2\n'),
        _code('print(y)\n'),
    ])))
    monkeypatch.setattr(build_notebooks, 'ROOT', tmp_path)
    ca_path, ca, blanks = build_notebooks.build(sl)

    assert ca_path == tmp_path / 'SE09_CA_Demo.ipynb'
    sources = [''.join(c['source']) for c in ca['cells']]
    assert 'SE09_CA_Demo.ipynb' in sources[0]
    assert '    y = x + ___' in sources[1] and '\n___' in sources[1]
    assert blanks == 2
    assert sources[2].startswith('<details>') and 'y = x + 1' in sources[2] and '@fill' not in sources[2]
    assert 'utils.show_solution("SE09", 1' in sources[2]
    assert not any('@sl-only' in s for s in sources)          # solution-only cell dropped
    assert all(c.get('outputs') == [] for c in ca['cells'] if c['cell_type'] == 'code')


def test_strip_markers_in_show_solution():
    from utils.helpers import strip_markers
    assert strip_markers('loss.backward()  # @fill ___') == 'loss.backward()'


def test_code_along_notebooks_are_in_sync():
    assert build_notebooks.main(['--check']) == 0


def test_check_helper(capsys):
    assert utils.check(True, 'fine') is True
    assert utils.check(lambda: undefined_name > 0, hint='define it') is False  # noqa: F821
    out = capsys.readouterr().out
    assert '✅ fine' in out and '💡 Hint: define it' in out and 'NameError' in out


def test_load_airfoil():
    df = utils.data.load_airfoil()
    assert df.shape == (1503, 6)
    assert list(df.columns) == utils.data.AIRFOIL_COLUMNS
    assert df['spl_db'].between(100, 145).all()


def test_load_heart_sample():
    audio, sr = utils.data.load_heart_sample('normal')
    assert sr == 4000 and audio.dtype == np.float32 and len(audio) == 15 * sr
    with pytest.raises(ValueError):
        utils.data.load_heart_sample('unknown')


def _write_wav(path, seconds, sr=4000, freq=50.0):
    t = np.arange(int(seconds * sr)) / sr
    data = (0.3 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(data.tobytes())


def test_load_hls_cmds_on_synthetic_data(tmp_path):
    pytest.importorskip('librosa')
    (tmp_path / 'Mix').mkdir()
    (tmp_path / 'HS').mkdir()
    mix_rows, hs_rows = [], []
    for i in range(5):
        _write_wav(tmp_path / 'Mix' / f'H{i:04d}.wav', 6)
        mix_rows.append({'Heart Sound Type': 'Normal', 'Heart Sound ID': f'H{i:04d}'})
    for i, kind in enumerate(['Normal', 'S3', 'Normal']):
        _write_wav(tmp_path / 'HS' / f'X_{i}.wav', 6, freq=50 if kind == 'Normal' else 120)
        hs_rows.append({'Heart Sound Type': kind, 'Heart Sound ID': f'X_{i}'})
    import pandas as pd
    pd.DataFrame(mix_rows).to_csv(tmp_path / 'Mix.csv', index=False)
    pd.DataFrame(hs_rows).to_csv(tmp_path / 'HS.csv', index=False)

    data = utils.data.load_hls_cmds(tmp_path, verbose=False)
    # 6 s recordings, 3 s segments with 50% overlap -> 3 segments per recording
    assert len(data['X_train']) + len(data['X_val']) == 5 * 3
    assert len(data['X_val']) == 3                           # one whole recording, never split
    assert data['X_test'].shape[0] == 9 and data['y_test'].sum() == 3
    assert len(data['test_groups']) == 9 and set(data['test_groups']) == {'X_0', 'X_1', 'X_2'}
    assert data['X_train'].shape[1] == data['n_mfcc'] * data['n_frames']


spec_sb = importlib.util.spec_from_file_location('set_branch', ROOT / 'tools' / 'set_branch.py')
set_branch = importlib.util.module_from_spec(spec_sb)
spec_sb.loader.exec_module(set_branch)


def test_set_branch_covers_the_website():
    link = 'https://github.com/CLDiego/uom_fse_dl_workshop/'
    colab = link.replace('github.com', 'colab.research.google.com/github')
    text = (f'const BRANCH = "dev-v2"; <a href="{link}blob/dev-v2/README.md"> <a href="{link}tree/dev-v2"> '
            f'<a href="{link}issues"> <a href="{colab}blob/dev-v2/SE01.ipynb">')
    assert set_branch.rewrite_website(text, 'main') == text.replace('dev-v2', 'main')
    pages = [p.read_text(encoding='utf-8') for p in set_branch.website_files(ROOT)]
    assert len(set().union(*map(set_branch.website_branches, pages))) == 1


def test_set_branch_rewrites_setup_cell_and_badges(tmp_path):
    nb = _nb([
        {'cell_type': 'markdown', 'metadata': {},
         'source': '[![Open In Colab](x)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/'
                   'blob/dev-v2/SE09_CA_Demo.ipynb)'},
        _code('REPO_BRANCH = "dev-v2"  # branch\ntry:\n    pass\nexcept Exception:\n    REPO_BRANCH = "main"\n'),
    ])
    path = tmp_path / 'SE09_SL_Demo.ipynb'
    path.write_text(json.dumps(nb))
    assert set_branch.notebook_branches(path) == {'dev-v2'}
    assert set_branch.rewrite_notebook(path, 'main')
    assert set_branch.notebook_branches(path) == {'main'}
    text = path.read_text()
    assert 'REPO_BRANCH = \\"main\\"  # branch' in text and '/blob/main/SE09_CA_Demo.ipynb' in text
    assert set_branch._rewrite_text('![](https://github.com/CLDiego/uom_fse_dl_workshop/raw/dev-v2/figs/a.png)',
                                    'main') == '![](https://github.com/CLDiego/uom_fse_dl_workshop/raw/main/figs/a.png)'
    assert not set_branch.rewrite_notebook(path, 'main')       # idempotent
    set_branch.rewrite_notebook(path, 'dev-v3')
    assert '    REPO_BRANCH = \\"main\\"' in path.read_text()       # fallback line never rewritten


def test_repository_notebooks_and_manifests_are_consistent():
    branches = set()
    for path in set_branch._notebooks(ROOT):
        branches |= set_branch.notebook_branches(path)
    assert len(branches) == 1, f'notebooks point at several branches: {branches}'
    assert set_branch.main([branches.pop(), '--check']) == 0


def test_manifest_lists_every_helper_file():
    listed = set((ROOT / 'colab_files.txt').read_text().split())
    for path in (ROOT / 'utils').rglob('*.py'):
        if '__pycache__' not in path.parts:
            assert path.relative_to(ROOT).as_posix() in listed
    urls = (ROOT / 'colab_utils.txt').read_text().split()
    assert len(urls) == len(listed) and all(u.endswith(tuple(listed)) for u in urls)


def test_fills_from_cell_metadata_keep_solutions_clean(tmp_path, monkeypatch):
    cell = _code('# Exercise 2: grads\nloss.backward()  # backprop\nstep()\n')
    cell['metadata'] = {'workshop': {'fills': [{'line': 'loss.backward()  # backprop', 'blank': '___              # backprop'}]}}
    hidden = _code('assert ok\n')
    hidden['metadata'] = {'workshop': {'sl_only': True}}
    sl = tmp_path / 'solutions' / 'SE09_SL_Meta.ipynb'
    sl.parent.mkdir()
    sl.write_text(json.dumps(_nb([cell, hidden])))
    monkeypatch.setattr(build_notebooks, 'ROOT', tmp_path)
    _, ca, blanks = build_notebooks.build(sl)
    sources = [''.join(c['source']) for c in ca['cells']]
    assert blanks == 1 and '___              # backprop' in sources[0]
    assert 'loss.backward()  # backprop' in sources[1]                 # solution reveal is the clean code
    assert len(ca['cells']) == 2                                        # sl_only cell dropped
    assert 'workshop' not in ca['cells'][0]['metadata']                 # no authoring metadata in CA


def test_solution_notebooks_contain_no_authoring_markers():
    for path in (ROOT / 'solutions').glob('SE*_SL_*.ipynb'):
        assert '@fill' not in path.read_text() and '@sl-only' not in path.read_text(), path.name


def test_all_referenced_fig_assets_exist():
    import re
    pattern = re.compile(r'uom_fse_dl_workshop/raw/[^/\s)"\'\\]+/(figs/[^)\s"\'\\]+)')
    for path in sorted(list(ROOT.glob('SE*.ipynb')) + list((ROOT / 'solutions').glob('SE*.ipynb'))):
        nb = json.loads(path.read_text(encoding='utf-8'))
        text = '\n'.join(''.join(c.get('source', [])) for c in nb.get('cells', []))
        for rel in pattern.findall(text):
            assert (ROOT / rel).is_file(), f'{path.name} references missing asset {rel}'


def test_notebooks_respect_blank_budget():
    for sl_path in sorted((ROOT / 'solutions').glob('SE*_SL_*.ipynb')):
        _, _, blanks = build_notebooks.build(sl_path)
        assert blanks <= build_notebooks.MAX_BLANKS, f'{sl_path.name} has {blanks} blanks (max {build_notebooks.MAX_BLANKS})'


def test_typed_lines_become_prompts(tmp_path, monkeypatch):
    cell = _code('# Exercise 1: type\nfor i in range(3):\n    # 1) square\n    y = i ** 2\n    print(y)\nz = 1\nw = 2\n')
    cell['metadata'] = {'workshop': {'typed': ['    y = i ** 2', 'z = 1', 'w = 2']}}
    sl = tmp_path / 'solutions' / 'SE09_SL_Typed.ipynb'
    sl.parent.mkdir()
    sl.write_text(json.dumps(_nb([cell])))
    monkeypatch.setattr(build_notebooks, 'ROOT', tmp_path)
    _, ca, _ = build_notebooks.build(sl)
    assert ''.join(ca['cells'][0]['source']) == (
        '# Exercise 1: type\nfor i in range(3):\n    # 1) square\n    \n    print(y)\n\n')
    assert 'y = i ** 2' in ''.join(ca['cells'][1]['source'])            # solution reveal keeps the code
    cell['metadata']['workshop']['typed'] = ['not there']
    sl.write_text(json.dumps(_nb([cell])))
    with pytest.raises(ValueError):
        build_notebooks.build(sl)


def test_code_along_standard():
    migrated = 0
    for sl_path in sorted((ROOT / 'solutions').glob('SE*_SL_*.ipynb')):
        nb = json.loads(sl_path.read_text(encoding='utf-8'))
        if nb['metadata'].get('workshop', {}).get('code_along'):
            migrated += 1
            assert build_notebooks.check_code_along(nb) == [], sl_path.name
    assert migrated >= 1


def test_code_along_standard_reports_problems():
    typed = _code('# Exercise 1: type\na = 1\nb = 2\n')
    typed['metadata'] = {'workshop': {'typed': ['a = 1', 'b = 2']}}
    long_run = _code('\n'.join(f'x{i} = {i}' for i in range(20)))
    problems = ' '.join(build_notebooks.check_code_along(_nb([typed, long_run])))
    assert '2 typed lines' in problems and '20 lines' in problems and 'heading' in problems


def test_notebooks_preserve_math_depth_and_modern_apis():
    for sl_path in sorted((ROOT / 'solutions').glob('SE0[1-35-7]_SL_*.ipynb')):
        nb = json.loads(sl_path.read_text(encoding='utf-8'))
        md = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown')
        code = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
        assert '$$' in md, f'{sl_path.name} should preserve mathematical formulations ($$...$$)'
        assert 'nn.BCELoss(' not in code, f'{sl_path.name} should use BCEWithLogitsLoss instead of BCELoss'
        assert 'ToTensor(' not in code, f'{sl_path.name} should use torchvision.transforms.v2 instead of ToTensor()'


def test_slide_decks_hygiene():
    pptx = pytest.importorskip('pptx')
    decks = sorted((ROOT / 'slides').glob('SE*.pptx'))
    assert len(decks) == 7
    for deck in decks:
        prs = pptx.Presentation(deck)
        assert 16 <= len(prs.slides) <= 28, f'{deck.name} has {len(prs.slides)} slides (target 16-28)'
        for idx, slide in enumerate(prs.slides, 1):
            assert slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip(), (
                f'{deck.name} slide {idx} is missing speaker notes'
            )
            full_text = '\n'.join(sh.text_frame.text for sh in slide.shapes if sh.has_text_frame)
            assert '2027' not in full_text, f'{deck.name} slide {idx} still has stale 2027 footer'
            assert 'CREATINGTENSORS' not in full_text, f'{deck.name} slide {idx} still has CREATINGTENSORS typo'
            assert 'torch.eig(' not in full_text, f'{deck.name} slide {idx} still references removed torch.eig()'


def test_notebook_diagrams_are_markdown_images_with_alt_text():
    import re
    for path in sorted((ROOT / 'solutions').glob('SE*_SL_*.ipynb')):
        for cell in json.loads(path.read_text(encoding='utf-8'))['cells']:
            for line in ''.join(cell['source']).split('\n'):
                if re.search(r'/figs/SE\d\d/', line):
                    assert re.fullmatch(r'!\[[^\]]{15,}\]\(https://github\.com/[^)]+\.png\)', line.strip()), (
                        f'{path.name}: put the diagram on its own line as ![alt text](address): {line[:90]}')


def test_figure_toolkit(tmp_path):
    pytest.importorskip('matplotlib')
    import sys
    sys.path.insert(0, str(ROOT / 'tools'))
    from figures import Figure
    f = Figure('SE09', 'demo', 3)
    f.flow(.5, .5, 11, ['A', 'B'], active=(1,))
    assert f.text(.5, 2, 2, 'long words that must **wrap to fit** the width', 14) > 2.5
    with pytest.raises(ValueError):
        f.text(0, 0, 5, 'too small', 8)
    assert f.save(tmp_path / 'demo.png').stat().st_size > 1000


def test_slide_code_matches_the_notebooks():
    """Code panels built with tools/deck.py must show the code of the solution notebook."""
    pptx = pytest.importorskip('pptx')
    panels = 0
    for deck in sorted((ROOT / 'slides').glob('SE*.pptx')):
        for idx, slide in enumerate(pptx.Presentation(deck).slides, 1):
            for shape in slide.shapes:
                parts = shape.name.split()
                if len(parts) != 3 or parts[0] != 'code':
                    continue
                panels += 1
                nb = json.loads(next((ROOT / 'solutions').glob(f'{parts[1]}_SL_*.ipynb')).read_text(encoding='utf-8'))
                cell = next(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'
                            and ''.join(c['source']).startswith(f'# Exercise {parts[2]} '))
                for line in shape.text_frame.text.split('\n'):
                    assert line.strip() in cell, (f'{deck.name} slide {idx} shows code that is not in the notebook: {line!r}. '
                                                  f'Run python slides/src/{deck.stem}.py')
    assert panels >= 6


def test_no_broken_markdown_tables():
    """Catch orphaned '| ... |' rows separated by a blank line from a table."""
    def check_md(text, label):
        lines = text.splitlines()
        in_fence = False
        for i in range(2, len(lines)):
            if lines[i].strip().startswith('```'):
                in_fence = not in_fence
            if in_fence:
                continue
            if lines[i].lstrip().startswith('|') and lines[i - 1].strip() == '' and lines[i - 2].lstrip().startswith('|'):
                raise AssertionError(f'Broken Markdown table in {label} around line {i + 1}: {lines[i][:60]}')

    check_md((ROOT / 'README.md').read_text(encoding='utf-8'), 'README.md')
    for path in sorted((ROOT / 'solutions').glob('SE*_SL_*.ipynb')):
        nb = json.loads(path.read_text(encoding='utf-8'))
        for idx, c in enumerate(nb['cells']):
            if c['cell_type'] == 'markdown':
                check_md(''.join(c['source']), f'{path.name} cell {idx}')


def test_se06_and_se07_accessibility_and_setup_guards():
    se06 = json.loads((ROOT / 'solutions' / 'SE06_SL_Transfer_Learning.ipynb').read_text(encoding='utf-8'))
    setup_src = ''.join(se06['cells'][1]['source'])
    all_code = '\n'.join(''.join(c['source']) for c in se06['cells'] if c['cell_type'] == 'code')
    assert 'timm' in setup_src, 'SE06 Colab setup cell must install timm for Section 9'
    assert '[0, 1, 0]' not in all_code and '[1, 0, 0]' not in all_code, 'SE06 overlay must be colour-blind safe'
    assert 'resolve_model_data_config' in all_code, 'SE06 ViT bridge must apply timm data config normalisation'

    se07_code = '\n'.join(
        ''.join(c['source'])
        for c in json.loads((ROOT / 'solutions' / 'SE07_SL_Attention_and_Foundation_Models.ipynb').read_text(encoding='utf-8'))['cells']
        if c['cell_type'] == 'code'
    )
    assert 'cmap="jet"' not in se07_code and "cmap='jet'" not in se07_code, 'SE07 must not use non-perceptual jet colormap'


def test_feature_map_is_exact_and_repeatable():
    """The Session 1 slide shows this map, so every participant must get the same one."""
    x = torch.randn(30, 64, generator=torch.Generator().manual_seed(0))
    trace, = utils.plotting.plot_feature_map(x, ['a'] * 30).data
    variance = torch.linalg.eigvalsh(torch.cov(x.T)).flip(0)[:2]          # two largest, from the covariance
    ours = torch.stack([torch.tensor(trace.x), torch.tensor(trace.y)]).var(dim=1)
    assert torch.allclose(ours.float(), variance, rtol=1e-3)
