"""Tests for the slide decks. They exist on the presenter branch only."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
pptx = pytest.importorskip('pptx')


def _exercise_cell(path, number):
    cells = json.loads((ROOT / path).read_text(encoding='utf-8'))['cells']
    return next(s for s in (''.join(c['source']) for c in cells if c['cell_type'] == 'code')
                if s.startswith(f'# Exercise {number}'))


def test_slide_decks_hygiene():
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
            assert 'CREATINGTENSORS' not in full_text, f'{deck.name} slide {idx} still has CREATINGTENSORS typo'
            assert 'torch.eig(' not in full_text, f'{deck.name} slide {idx} still references removed torch.eig()'


def test_slide_code_matches_the_notebooks():
    """Code panels built with tools/deck.py must show the code of the solution notebook."""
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


def test_se04_slides_show_the_buggy_code_of_the_notebook():
    panels = 0
    for slide in pptx.Presentation(ROOT / 'slides/SE04.pptx').slides:
        for shape in slide.shapes:
            if shape.name.startswith('buggy SE04'):
                panels += 1
                cell = _exercise_cell('SE04_CA_AI_Assisted_Coding.ipynb', shape.name.split()[-1])
                assert all(line.strip() in cell for line in shape.text_frame.text.split('\n'))
    assert panels == 4


def test_se04_slides_list_the_same_tools_as_the_notebook():
    slides = '\n'.join(sh.text_frame.text for s in pptx.Presentation(ROOT / 'slides/SE04.pptx').slides
                       for sh in s.shapes if sh.has_text_frame).replace('’', "'")
    for phrase in ('Microsoft 365 Copilot', 'Copilot Chat', 'NebulaONE', 'GitHub Copilot', "Colab's AI features",
                   'Coding agents', '22 December 2026'):
        assert phrase in slides


def test_participant_pdfs_match_the_decks():
    """Run python tools/make_pdfs.py after changing a deck."""
    pytest.importorskip('pypdf')
    from make_pdfs import OUT, check
    for deck in sorted((ROOT / 'slides').glob('SE*.pptx')):
        assert not check(deck, OUT / f'{deck.stem}.pdf')


def test_live_links_open_figures_that_exist():
    from deck import SITE
    for deck in sorted((ROOT / 'slides').glob('SE*.pptx')):
        links = [sh.click_action.hyperlink.address for s in pptx.Presentation(deck).slides for sh in s.shapes
                 if sh.name.startswith('live ')]
        assert links, f'{deck.name} has no links to the website'
        for link in links:
            page, figure = link.removeprefix(SITE + '/').split('#')
            html = (ROOT / 'website' / page).read_text(encoding='utf-8')
            if 'id="fig-' not in html:
                pytest.skip('this version of the website has no addresses for its figures')
            assert f'id="{figure}"' in html, link
