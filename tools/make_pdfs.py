#!/usr/bin/env python3
"""
Export the slide decks as PDFs for participants, without the speaker notes.

Usage::

    python tools/make_pdfs.py               # every slides/SE##.pptx -> website/slides/SE##.pdf
    python tools/make_pdfs.py SE01 SE03     # only these sessions

Needs LibreOffice (``soffice``), ``pip install pypdf``, and the fonts in ``tools/fonts`` installed on the computer.
The script stops if a font is replaced, a page is missing, a link is lost or a sentence from the notes appears.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from pptx import Presentation
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'website' / 'slides'
OPTIONS = {'ExportNotes': False, 'ExportNotesPages': False, 'ExportBookmarks': False, 'UseTaggedPDF': True}
FONTS = ('JetBrainsMono', 'Archivo', 'OpenSymbol')            # OpenSymbol draws the bullets


def _plain(text):
    return re.sub(r'\W+', '', text).lower()


def _links(deck):
    """``{page: address}`` of the buttons that open an interactive figure."""
    return {n: sh.click_action.hyperlink.address for n, slide in enumerate(deck.slides, 1) for sh in slide.shapes
            if sh.name.startswith('live ')}


def check(pptx, pdf):
    deck, reader = Presentation(pptx), PdfReader(pdf)
    problems = []
    if len(deck.slides) != len(reader.pages):
        problems.append(f'{len(deck.slides)} slides but {len(reader.pages)} pages')
    found, fonts = {}, set()
    for n, page in enumerate(reader.pages, 1):
        for note in page.get('/Annots') or []:
            note = note.get_object()
            if note['/Subtype'] != '/Link':
                problems.append(f'page {n} has a {note["/Subtype"]} annotation')
            elif '/URI' in note.get('/A', {}):
                found[n] = note['/A']['/URI']
        fonts |= {str(f.get_object()['/BaseFont']) for f in page['/Resources'].get('/Font', {}).values()}
    if found != _links(deck):
        problems.append('the links differ from the deck')
    if replaced := {f for f in fonts if not any(name in f for name in FONTS)}:
        problems.append(f'unexpected fonts, are those in tools/fonts installed? {sorted(replaced)}')
    text = _plain(''.join(p.extract_text() for p in reader.pages))
    for n, slide in enumerate(deck.slides, 1):
        shown = _plain(' '.join(sh.text_frame.text for sh in slide.shapes if sh.has_text_frame))
        for sentence in re.split(r'(?<=[.?!])\s', slide.notes_slide.notes_text_frame.text):
            key = _plain(sentence)
            if len(key) > 45 and key in text and key not in shown:
                problems.append(f'note of slide {n} is in the PDF: {sentence[:60]}')
    return problems


def main(sessions):
    decks = [ROOT / 'slides' / f'{s}.pptx' for s in sessions] or sorted((ROOT / 'slides').glob('SE*.pptx'))
    OUT.mkdir(parents=True, exist_ok=True)
    options = json.dumps({k: {'type': 'boolean', 'value': str(v).lower()} for k, v in OPTIONS.items()})
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(['soffice', f'-env:UserInstallation=file://{profile}', '--headless', '--convert-to',
                        f'pdf:impress_pdf_Export:{options}', '--outdir', str(OUT), *map(str, decks)],
                       check=True, stdout=subprocess.DEVNULL, timeout=600)
    failed = False
    for deck in decks:
        pdf = OUT / f'{deck.stem}.pdf'
        problems = check(deck, pdf)
        failed |= bool(problems)
        print(f'{pdf.relative_to(ROOT)}: {len(PdfReader(pdf).pages)} pages, {pdf.stat().st_size / 1e6:.1f} MB')
        for problem in problems:
            print(f'  ✗ {problem}')
    return int(failed)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
