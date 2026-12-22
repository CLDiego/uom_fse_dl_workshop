#!/usr/bin/env python3
"""
Build the code-along (CA) notebooks from the solution (SL) notebooks.

The solution notebooks in ``solutions/`` are the single source of truth. Each
``solutions/SE##_SL_<name>.ipynb`` produces ``SE##_CA_<name>.ipynb`` in the
repository root. What to blank out is stored in each code cell's metadata, so
the solution notebooks contain only clean, runnable code:

* ``cell.metadata.workshop.fills``: a list of ``{"line": ..., "blank": ...}``.
  Every source line equal to ``line`` becomes ``blank`` in the CA notebook
  (e.g. ``loss.backward()`` → ``___``).
* ``cell.metadata.workshop.typed``: a list of source lines that participants
  type live with the presenter. Each line is left out of the CA notebook, so the
  numbered comment above it becomes the prompt.
* ``cell.metadata.workshop.sl_only: true``: the cell is left out of the CA
  notebook (e.g. solution-only checks).

Inline markers are still understood for quick edits: a line ending in
``# @fill <replacement>`` becomes ``<replacement>`` (default ``___``), keeping its
indentation, and a code cell starting with ``# @sl-only`` is dropped.
* A code cell whose first line is ``# Exercise N: ...`` is followed, in the CA
  notebook, by a collapsed "Show solution" markdown cell with the solution code.

Notebooks with ``{"workshop": {"code_along": true}}`` follow the code-along
standard, which ``check_code_along`` enforces: every code cell is *Type* (3 to 8
typed lines), *Run* (at most 15 lines) or *Take-home* (below the take-home
heading, never run live). ``cell.metadata.workshop.setup`` and ``.fix`` (broken code to
repair) exempt a cell; ``typed_range`` in the notebook metadata replaces the 20 to 30
typed lines per session. ``tools/deck.py`` reads slide code from the same cells.

Only solution notebooks whose metadata contains ``{"workshop": {"build_ca": true}}``
are processed, so sessions can be migrated to this workflow one at a time.

CA notebooks are written without outputs. Links to ``solutions/SE##_SL_`` in
markdown are rewritten to the matching CA notebook.

Usage::

    python tools/build_notebooks.py           # rebuild all CA notebooks
    python tools/build_notebooks.py --check   # exit 1 if any CA notebook is stale
    python tools/build_notebooks.py SE02      # rebuild one session
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOLUTIONS = ROOT / 'solutions'

FILL = re.compile(r'^(?P<indent>\s*)(?P<code>.*?)\s*#\s*@fill(?:\s+(?P<text>.*?))?\s*$')
EXERCISE = re.compile(r'^#\s*Exercise\s+(?P<num>\d+)\b')
SL_ONLY = re.compile(r'^#\s*@sl-only\b')
MARKER = re.compile(r'\s*#\s*@fill\b.*$')

#: Upper bound on blanks per code-along notebook (keeps typing time short).
MAX_BLANKS = 10

#: Code-along standard (notebooks with ``workshop.code_along``).
TYPED_PER_CELL = (3, 8)
TYPED_PER_SESSION = (20, 30)
MAX_RUN_LINES = 15
TAKE_HOME = '🏠 Take-home'


def _source(cell: dict) -> str:
    src = cell.get('source', '')
    return ''.join(src) if isinstance(src, list) else src


def _as_lines(text: str) -> list:
    lines = text.split('\n')
    return [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def strip_markers(code: str) -> str:
    return '\n'.join(MARKER.sub('', line) for line in code.split('\n'))


def code_lines(code: str) -> list:
    """Lines of a cell that are neither blank nor a comment."""
    return [line for line in code.split('\n') if line.strip() and not line.strip().startswith('#')]


def to_code_along(code: str, fills=(), typed=()) -> str:
    """Blank out the exercise lines of a solution cell and remove the typed ones."""
    replacements = {f['line']: f['blank'] for f in fills}
    out, left_gap = [], False
    for line in code.split('\n'):
        match = FILL.match(line)
        if line in typed:
            if not left_gap:                    # one empty line to type on, however many were removed
                out.append(line[:len(line) - len(line.lstrip())])
            left_gap = True
            continue
        left_gap = False
        if line in replacements:
            out.append(replacements[line])
        elif match:
            out.append(match['indent'] + (match['text'] or '___'))
        else:
            out.append(line)
    return '\n'.join(out)


def _workshop_meta(cell: dict) -> dict:
    return cell.get('metadata', {}).get('workshop', {})


def check_code_along(notebook: dict) -> list:
    """Return the ways a solution notebook breaks the code-along standard."""
    problems, total, take_home = [], 0, False
    for i, cell in enumerate(notebook['cells']):
        src = _source(cell)
        if cell['cell_type'] == 'markdown':
            take_home = take_home or any(l.startswith('#') and TAKE_HOME in l for l in src.split('\n'))
            continue
        meta = _workshop_meta(cell)
        if cell['cell_type'] != 'code' or meta.get('setup'):
            continue
        typed, n_lines = meta.get('typed', []), len(code_lines(src))
        if meta.get('fix'):                      # broken code that participants repair
            continue
        if typed:
            total += len(typed)
            if take_home:
                problems.append(f'cell {i}: Type cell inside the take-home part')
            if not TYPED_PER_CELL[0] <= len(typed) <= TYPED_PER_CELL[1]:
                problems.append(f'cell {i}: {len(typed)} typed lines, expected {TYPED_PER_CELL}')
            if not EXERCISE.match(src):
                problems.append(f'cell {i}: Type cell without an "# Exercise N" header')
        elif not take_home and n_lines > MAX_RUN_LINES:
            problems.append(f'cell {i}: Run cell has {n_lines} lines (max {MAX_RUN_LINES})')
    low, high = _workshop_meta(notebook).get('typed_range', TYPED_PER_SESSION)
    if not low <= total <= high:
        problems.append(f'{total} typed lines in the session, expected {low} to {high}')
    if not take_home:
        problems.append(f'no "{TAKE_HOME}" heading')
    return problems


def solution_cell(session: str, number: str, code: str) -> dict:
    body = (
        '<details>\n'
        f'<summary>💡 <b>Stuck? Click to reveal the solution to Exercise {number}</b></summary>\n\n'
        f'```python\n{strip_markers(code).strip()}\n```\n\n'
        f'Or run `utils.show_solution("{session}", {number}, insert=True)` to paste it into a new cell.\n'
        '</details>'
    )
    return {'cell_type': 'markdown', 'metadata': {}, 'source': _as_lines(body)}


def build(sl_path: Path) -> tuple:
    """Return ``(ca_path, ca_notebook, n_blanks)`` for a solution notebook."""
    session = sl_path.name.split('_')[0]
    ca_path = ROOT / sl_path.name.replace('_SL_', '_CA_')
    sl = json.loads(sl_path.read_text(encoding='utf-8'))
    ca = copy.deepcopy(sl)
    cells, blanks = [], 0

    for cell in sl['cells']:
        cell = copy.deepcopy(cell)
        cell.pop('id', None)
        src = _source(cell)
        if cell['cell_type'] == 'markdown':
            src = re.sub(r'solutions/(SE\d+)_SL_', r'\1_CA_', src)
            cell['source'] = _as_lines(src)
            cells.append(cell)
            continue
        if cell['cell_type'] != 'code':
            cells.append(cell)
            continue
        meta = _workshop_meta(cell)
        if meta.get('sl_only') or SL_ONLY.match(src.lstrip()):
            continue
        fills = meta.get('fills', [])
        missing = [f['line'] for f in fills if f['line'] not in src.split('\n')]
        if missing:
            raise ValueError(f'{sl_path.name}: fill line(s) not found in cell: {missing}')
        typed = meta.get('typed', [])
        missing = [line for line in typed if src.split('\n').count(line) != 1]
        if missing:
            raise ValueError(f'{sl_path.name}: typed line(s) not found exactly once in cell: {missing}')
        ca_src = to_code_along(src, fills, typed)
        cell['metadata'] = {k: v for k, v in cell.get('metadata', {}).items() if k != 'workshop'}
        blanks += ca_src.count('___')
        cell['source'] = _as_lines(ca_src)
        cell['outputs'] = []
        cell['execution_count'] = None
        cells.append(cell)
        match = EXERCISE.match(src.lstrip())
        if match:
            cells.append(solution_cell(session, match['num'], src))

    ca['cells'] = cells
    ca.setdefault('metadata', {})
    ca['nbformat'], ca['nbformat_minor'] = sl.get('nbformat', 4), max(sl.get('nbformat_minor', 5), 5)
    for i, cell in enumerate(ca['cells']):
        cell['id'] = f'{session.lower()}-{i:03d}'
    return ca_path, ca, blanks


def _is_managed(sl_path: Path) -> bool:
    meta = json.loads(sl_path.read_text(encoding='utf-8')).get('metadata', {})
    return bool(meta.get('workshop', {}).get('build_ca'))


def dumps(notebook: dict) -> str:
    return json.dumps(notebook, indent=1, ensure_ascii=False) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sessions', nargs='*', help='Session codes to build, e.g. SE01 SE02 (default: all)')
    parser.add_argument('--check', action='store_true', help='Only check that CA notebooks are up to date')
    args = parser.parse_args(argv)

    sources = [p for p in sorted(SOLUTIONS.glob('SE*_SL_*.ipynb')) if _is_managed(p)]
    if args.sessions:
        sources = [p for p in sources if p.name.split('_')[0] in args.sessions]

    status = 0
    for sl_path in sources:
        ca_path, ca, blanks = build(sl_path)
        text = dumps(ca)
        over = ' ⚠️  over budget' if blanks > MAX_BLANKS else ''
        if args.check:
            current = ca_path.read_text(encoding='utf-8') if ca_path.exists() else ''
            if current != text:
                print(f'✗ {ca_path.name} is out of date (run tools/build_notebooks.py)')
                status = 1
            else:
                print(f'✓ {ca_path.name} ({blanks} blanks){over}')
        else:
            ca_path.write_text(text, encoding='utf-8')
            print(f'Built {ca_path.name}: {blanks} blanks{over}')
    return status


if __name__ == '__main__':
    sys.exit(main())
