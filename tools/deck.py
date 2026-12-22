"""
Build workshop slide decks from Python, in the workshop style.

``slides/src/SE##.py`` holds the content of a deck; this module holds its look.
The layouts, colours and fonts live in ``slides/template.pptx``, which can be
edited in PowerPoint. Diagrams, charts and code panels are native shapes, so a
finished deck can be edited in PowerPoint too.

Code panels are read from the solution notebooks (``Deck.code``), so the code on
a slide is the code participants type. Lines that participants type carry the
step number from the notebook. ``tests/test_notebooks.py`` checks that decks and
notebooks still agree.

Usage::

    python slides/src/SE01.py          # writes slides/SE01.pptx

All positions and sizes are in inches on a 22 × 12.375 inch slide.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE, MSO_THEME_COLOR
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from pygments.lexers import PythonLexer
from pygments.token import Token

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'slides' / 'template.pptx'
#: Theme fonts of the template: JetBrains Mono for titles, labels and code, Archivo for sentences.
#: Both are in tools/fonts; install them to edit or present a deck.
MONO, BODY = '+mj-lt', '+mn-lt'
BODY_SCALE = 1.12                    # Archivo is narrower than a monospaced font, so it can be larger in the same space

BLUE, GREY = MSO_THEME_COLOR.TEXT_1, MSO_THEME_COLOR.BACKGROUND_1
DARK, WHITE, ORANGE = MSO_THEME_COLOR.TEXT_2, MSO_THEME_COLOR.BACKGROUND_2, MSO_THEME_COLOR.ACCENT_2
MID, GREEN, RED = MSO_THEME_COLOR.ACCENT_3, MSO_THEME_COLOR.ACCENT_4, MSO_THEME_COLOR.ACCENT_5
SITE = 'https://cldiego.github.io/uom_fse_dl_workshop'
PAGES = {'SE01': 'pytorch', 'SE02': 'neural-networks', 'SE03': 'training', 'SE04': 'ai-coding', 'SE05': 'cnn',
         'SE06': 'segmentation', 'SE07': 'attention'}
CENTER, OVAL, ROUNDED = PP_ALIGN.CENTER, MSO_SHAPE.OVAL, MSO_SHAPE.ROUNDED_RECTANGLE

#: Code colours, chosen for contrast on the dark panel.
SYNTAX = [
    (Token.Comment, 'A9A4B8'), (Token.Literal.String, 'C3E88D'), (Token.Literal.Number, 'F7A072'),
    (Token.Keyword, 'C9A5F5'), (Token.Name.Function, '8FB4FF'), (Token.Name.Class, '8FB4FF'),
    (Token.Name.Builtin, '8FB4FF'), (Token.Operator, 'C8D3F5'),
]
CODE_TEXT, STEP = 'F2F0F7', 'FF8A5C'
_STEP = re.compile(r'^\s*#\s*(\d+)\)')


def notebook_code(session: str, exercise: int) -> list:
    """``[(step, line)]`` of an exercise. ``step`` is set on lines participants type."""
    path = next((ROOT / 'solutions').glob(f'{session}_SL_*.ipynb'))
    for cell in json.loads(path.read_text(encoding='utf-8'))['cells']:
        src = ''.join(cell['source'])
        if cell['cell_type'] == 'code' and re.match(rf'#\s*Exercise {exercise}\b', src):
            typed = cell['metadata'].get('workshop', {}).get('typed', [])
            out, step = [], ''
            for line in src.split('\n')[1:]:
                match = _STEP.match(line)
                if match:
                    step = match[1]
                    continue
                out.append((step if line in typed else '', line))
            return out
    raise KeyError(f'{session} has no exercise {exercise}')


def fit_size(rows, width, largest=26):
    """Largest font size at which every code line fits ``width`` inches (monospaced, 0.62 em per character)."""
    return min(largest, int(width * 72 / (.62 * max(len(code) for _, code in rows))))


def _colour(font_or_fill, colour):
    target = font_or_fill
    if isinstance(colour, str):
        target.rgb = RGBColor.from_string(colour)
    else:
        target.theme_color = colour


class Slide:
    """One slide. ``fg`` and ``bg`` are the text and background colours of its layout."""

    def __init__(self, deck, layout, title, part, notes, **text):
        self.deck = deck
        lay = next(x for x in deck.prs.slide_layouts if x.name == layout)
        self.slide = deck.prs.slides.add_slide(lay)
        self.dark = 'grey' not in layout
        self.fg, self.bg = (GREY, BLUE) if self.dark else (BLUE, GREY)
        by_prompt = {p.text_frame.text: p.placeholder_format.idx for p in lay.placeholders if p.has_text_frame}
        by_name = {}
        for ph in list(self.slide.placeholders):
            prompt = next((k for k, v in by_prompt.items() if v == ph.placeholder_format.idx), '')
            key = 'title' if ph.placeholder_format.type == 1 else prompt.lower()
            by_name[key] = ph
        for key, value in {'title': title, 'part': part, **text}.items():
            if value:
                self.write(by_name.pop(key), value)
        for ph in by_name.values():                        # leave no empty placeholder behind
            ph._element.getparent().remove(ph._element)
        for ph in lay.placeholders:                        # python-pptx does not copy the slide number
            if ph._element.ph.get('type') == 'sldNum':
                self.slide.shapes._spTree.append(copy.deepcopy(ph._element))
        self.slide.notes_slide.notes_text_frame.text = notes.strip()

    # ---- text -------------------------------------------------------------
    def write(self, shape, text, size=None, colour=None, align=None, bold=False, gap=0, font=None):
        """Fill a shape. ``**bold**`` marks key words; ``- `` starts a bullet; newlines start paragraphs."""
        frame = shape.text_frame
        for i, line in enumerate(text.split('\n')):
            par = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            if align:
                par.alignment = align
            if gap and i:
                par.space_before = Pt(gap)
            if line.startswith('- '):
                line = line[2:]
                ppr = par._p.get_or_add_pPr()
                ppr.set('marL', '342900')
                ppr.set('indent', '-342900')
                bullet = etree.SubElement(ppr, qn('a:buChar'))
                bullet.set('char', '•')
            for j, piece in enumerate(re.split(r'\*\*', line)):
                if not piece:
                    continue
                run = par.add_run()
                run.text = piece
                if size:
                    run.font.size = Pt(size)
                if colour is not None:
                    _colour(run.font.color, colour)
                if font:
                    run.font.name = font
                if bold or j % 2:
                    run.font.bold = True
        return shape

    def text(self, x, y, w, h, text, size=20, colour=None, align=None, bold=False, anchor='top', gap=8, font=None):
        """A text box. Headings (``bold=True``) use the title font, other text the body font."""
        box = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        frame.vertical_anchor = {'top': MSO_ANCHOR.TOP, 'middle': MSO_ANCHOR.MIDDLE, 'bottom': MSO_ANCHOR.BOTTOM}[anchor]
        font = font or (MONO if bold else BODY)
        if font == BODY:
            size = round(size * BODY_SCALE)
        return self.write(box, text, size, self.fg if colour is None else colour, align, bold, gap, font)

    def source(self, text):
        return self.text(1.11, 10.3, 19.8, .35, text, size=12)

    # ---- shapes -----------------------------------------------------------
    def box(self, x, y, w, h, text='', fill=None, line=None, size=18, colour=None, bold=False,
            shape=MSO_SHAPE.RECTANGLE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, name=None, weight=1.25):
        """A rectangle (or other shape) with text. Unfilled by default, outlined in the text colour."""
        s = self.slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        s.shadow.inherit = False
        if name:
            s.name = name
        if fill is None:
            s.fill.background()
        else:
            s.fill.solid()
            _colour(s.fill.fore_color, fill)
        if line is False:
            s.line.fill.background()
        else:
            _colour(s.line.color, self.fg if line is None else line)
            s.line.width = Pt(weight)
        frame = s.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = Inches(.12)
        frame.margin_top = frame.margin_bottom = Inches(.06)
        frame.vertical_anchor = anchor
        if text:
            default = self.fg if fill is None else (self.bg if fill == self.fg else self.fg)
            self.write(s, text, size, default if colour is None else colour, align, bold, font=MONO)
        return s

    def card(self, x, y, w, h, head, body, size=18, fill=None):
        """An outlined card with a bold heading."""
        colour = self.fg if fill is None else self.bg
        self.box(x, y, w, h, fill=fill)
        self.text(x + .3, y + .3, w - .6, .5, head, size=size + 2, bold=True, colour=colour)
        self.text(x + .3, y + 1.05, w - .6, h - 1.2, body, size=size, colour=colour)

    def pill(self, text, x=7.75, y=.7, w=6.5):
        """Marker in the header for slides that go with the notebook."""
        return self.box(x, y, w, .55, text, fill=self.fg, line=False, size=17, bold=True, colour=self.bg,
                        shape=MSO_SHAPE.ROUNDED_RECTANGLE)

    def live(self, figure, label):
        """A button in the footer that opens an interactive figure of the workshop website."""
        s = self.box(7.75, 11.2, 6.5, .6, f'{label} →', fill=ORANGE, line=False, size=17, bold=True, colour=DARK,
                     shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=f'live {figure}')
        s.click_action.hyperlink.address = f'{SITE}/sessions/{PAGES[self.deck.session]}.html#{figure}'
        s._element.nvSpPr.cNvPr.set('descr', f'Link to the interactive figure: {label.lower()}')
        return s

    def line(self, x1, y1, x2, y2, arrow=False, colour=None, weight=1.5, dash=False):
        c = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        _colour(c.line.color, self.fg if colour is None else colour)
        c.line.width = Pt(weight)
        if dash:
            c.line.dash_style = MSO_LINE.DASH
        if arrow:
            tail = etree.SubElement(c.line._get_or_add_ln(), qn('a:tailEnd'))
            tail.set('type', 'triangle')
        return c

    def flow(self, x, y, w, labels, h=1.4, size=17, active=(), gap=.55):
        """A row of boxes joined by arrows. ``active`` boxes are filled."""
        n = len(labels)
        bw = (w - gap * (n - 1)) / n
        for i, label in enumerate(labels):
            bx = x + i * (bw + gap)
            self.box(bx, y, bw, h, label, fill=self.fg if i in active else None, size=size)
            if i:
                self.line(bx - gap + .06, y + h / 2, bx - .06, y + h / 2, arrow=True)
        return bw

    def curve(self, points, colour=None, weight=2.0, closed=False, fill=None):
        """A native freeform through ``[(x, y), ...]``."""
        scale = 914400
        pts = [(int(px * scale), int(py * scale)) for px, py in points]
        builder = self.slide.shapes.build_freeform(*pts[0], scale=1.0)
        builder.add_line_segments(pts[1:], close=closed)
        s = builder.convert_to_shape()
        s.shadow.inherit = False
        if fill is None:
            s.fill.background()
        else:
            s.fill.solid()
            _colour(s.fill.fore_color, fill)
        _colour(s.line.color, self.fg if colour is None else colour)
        s.line.width = Pt(weight)
        return s

    def picture(self, path, x, y, w=None, h=None, alt=''):
        pic = self.slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                            Inches(w) if w else None, Inches(h) if h else None)
        pic._element.nvPicPr.cNvPr.set('descr', alt)
        return pic

    # ---- code -------------------------------------------------------------
    def code(self, exercise, x, y, w, size=None, skip=(), title=None):
        """The code of a notebook exercise. Returns the bottom edge of the panel.

        ``skip`` leaves out lines that contain one of these strings. Comments after
        code and repeated blank lines are left out to save space. The text is as large as
        the width allows, up to 26 pt, unless ``size`` is given.
        """
        session = self.deck.session
        rows = []
        for step, code in notebook_code(session, exercise):
            if any(s in code for s in skip):
                continue
            code = re.sub(r'\s{2,}#.*$', '', code)
            if not code.strip() and (not rows or not rows[-1][1].strip()):
                continue
            rows.append((step, code))
        while rows and not rows[-1][1].strip():
            rows.pop()
        size = size or fit_size(rows, w - 1.2)
        return self.panel(rows, x, y, w, size, title or f'{session} · exercise {exercise}', f'code {session} {exercise}')

    def panel(self, rows, x, y, w, size=18, title='', name='code'):
        """A dark code panel. ``rows`` is ``[(step, line)]``."""
        step_h = size * 1.42 / 72
        h = .95 + step_h * len(rows) + .35
        panel = self.box(x, y, w, h, fill=DARK, line=False, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        panel.adjustments[0] = .25 / min(w, h)
        for i, colour in enumerate(('FF5F57', 'FEBC2E', '28C840')):
            self.box(x + .35 + i * .33, y + .3, .19, .19, fill=colour, line=False, shape=MSO_SHAPE.OVAL)
        self.text(x + 1.55, y + .2, w - 2, .4, title, size=13, colour=CODE_TEXT, anchor='middle', font=MONO)
        gutter = any(s for s, _ in rows)
        if gutter:
            steps = self.text(x + .35, y + .95, .5, step_h * len(rows), '', size=size)
            self._lines(steps, [[(s or ' ', STEP)] for s, _ in rows], size, bold=True)
            steps.name = f'{name} steps'
        left = x + (.95 if gutter else .4)
        box = self.text(left, y + .95, w - (left - x) - .1, step_h * len(rows), '', size=size)
        box.name = name
        self._lines(box, [self._highlight(code) for _, code in rows], size)
        return y + h

    @staticmethod
    def _highlight(line):
        out = []
        for kind, value in PythonLexer(stripnl=False, ensurenl=False).get_tokens(line):
            colour = next((c for t, c in SYNTAX if kind in t), CODE_TEXT)
            if value:
                out.append((value, colour))
        return out or [(' ', CODE_TEXT)]

    @staticmethod
    def _lines(box, lines, size, bold=False):
        frame = box.text_frame
        for i, runs in enumerate(lines):
            par = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            par.line_spacing = Pt(size * 1.42)
            for value, colour in runs:
                run = par.add_run()
                run.text = value
                run.font.size, run.font.name = Pt(size), MONO
                run.font.bold = bold
                _colour(run.font.color, colour)

    # ---- charts -----------------------------------------------------------
    def line_chart(self, x, y, w, h, series, x_title, y_title, y_range=None, x_range=None, size=15, legend=None,
                   colours=None, alt=''):
        """Native scatter-line chart. ``series`` maps names to ``[(x, y), ...]``."""
        data = XyChartData()
        for name, points in series.items():
            s = data.add_series(name)
            for px, py in points:
                s.add_data_point(px, py)
        frame = self.slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(x), Inches(y),
                                            Inches(w), Inches(h), data)
        frame._element.nvGraphicFramePr.cNvPr.set('descr', alt)
        chart = frame.chart
        chart.has_title = False
        chart.has_legend = (len(series) > 1) if legend is None else legend
        if chart.has_legend:
            chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
            chart.legend.font.size = Pt(size)
            chart.legend.font.name = BODY
            _colour(chart.legend.font.color, self.fg)
        for axis, title, rng in ((chart.category_axis, x_title, x_range), (chart.value_axis, y_title, y_range)):
            axis.has_major_gridlines = False
            axis.has_title = True
            axis.axis_title.text_frame.text = title
            font = axis.axis_title.text_frame.paragraphs[0].runs[0].font
            font.size, font.bold, font.name = Pt(size), False, BODY
            _colour(font.color, self.fg)
            axis.tick_labels.font.size, axis.tick_labels.font.name = Pt(size), BODY
            _colour(axis.tick_labels.font.color, self.fg)
            _colour(axis.format.line.color, self.fg)
            if rng:
                axis.minimum_scale, axis.maximum_scale = rng[:2]
                if len(rng) > 2:
                    axis.major_unit = rng[2]
        for i, s in enumerate(chart.plots[0].series):
            s.smooth = False
            s.marker.style = XL_MARKER_STYLE.NONE
            s.format.line.width = Pt(2.5)
            _colour(s.format.line.color, (colours or [self.fg, ORANGE, GREEN, MID])[i])
        return chart


class Deck:
    def __init__(self, session: str):
        self.session = session
        self.prs = Presentation(TEMPLATE)
        ids = self.prs.slides._sldIdLst                       # drop the template's sample slides
        for sld in list(ids):
            self.prs.part.drop_rel(sld.rId)
            ids.remove(sld)
        for ext in self.prs.part._element.findall(qn('p:extLst')):
            self.prs.part._element.remove(ext)                # sections that listed the sample slides

    def slide(self, layout, title, part='', notes='', **text):
        return Slide(self, layout, title, part, notes, **text)

    def grey(self, title, part='', notes='', **text):
        return self.slide('Title and text, grey' if text else 'Title only, grey', title, part, notes, **text)

    def blue(self, title, part='', notes='', **text):
        return self.slide('Title and text, blue' if text else 'Title only, blue', title, part, notes, **text)

    def divider(self, title, subtitle, text, part, notes):
        return self.slide('Part divider', title, part, notes, subtitle=subtitle, text=text)

    def question(self, question, part, notes, text='', kicker='PAUSE. DECIDE YOUR ANSWER.'):
        return self.slide('Question', question, part, notes, kicker=kicker, text=text)

    def save(self, path=None):
        path = Path(path) if path else ROOT / 'slides' / f'{self.session}.pptx'
        self.prs.core_properties.title = f'FSE DL Workshop, session {int(self.session[2:])}'
        self.prs.core_properties.subject = 'Two-day introduction to deep learning with PyTorch'
        self.prs.save(path)
        print(f'Wrote {path.name}: {len(self.prs.slides)} slides')
