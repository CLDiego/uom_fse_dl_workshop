"""
Rejoin a session after falling behind.

``rejoin("SE03", section=4)`` runs every code cell of the solution notebook that
comes before Section 4, silently, in the participant's own notebook. The
variables, functions and trained models are then the same as on the presenter's
screen. Setup cells are not run again.
"""

from __future__ import annotations

import re
import time

from .helpers import _find_solution_notebook, strip_markers

__all__ = ['rejoin']

_SECTION = re.compile(r'^# (?:<img[^>]*>\s*)?(\d+)\.\s', re.MULTILINE)


def cells_before(notebook: dict, section: int) -> list:
    """Source of the code cells before a numbered section, without the setup cells."""
    out = []
    for cell in notebook['cells']:
        source = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown':
            match = _SECTION.search(source)
            if match and int(match[1]) >= section:
                return out
        elif cell['cell_type'] == 'code' and not cell['metadata'].get('workshop', {}).get('setup'):
            out.append(strip_markers(source))
    raise ValueError(f'There is no section {section} in this notebook')


def rejoin(session: str, section: int) -> None:
    """Run the solutions of everything before ``section`` in the current notebook."""
    from IPython import get_ipython
    from IPython.utils.capture import capture_output

    shell = get_ipython()
    if shell is None:
        raise RuntimeError('rejoin only works inside a notebook')
    sources, start = cells_before(_find_solution_notebook(session), section), time.perf_counter()
    print(f'⏳ Running {len(sources)} cells...')
    for source in sources:
        with capture_output():
            result = shell.run_cell(source, store_history=False)
        if not result.success:
            print(f'❌ This cell failed: {source.splitlines()[0]}\n   {result.error_in_exec or result.error_before_exec}')
            return
    print(f'✅ You are ready for Section {section} ({time.perf_counter() - start:.0f} s)')
