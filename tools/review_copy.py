#!/usr/bin/env python3
"""
Make a copy of a code-along notebook that runs from a development branch.

Notebooks in the repository point at the branch they will be merged into. This
script writes a copy whose setup cell, images and data links use another branch,
so it can be uploaded to Colab and reviewed before the merge.

Usage::

    python tools/review_copy.py SE01 claude/my-branch /tmp/SE01_review.ipynb
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from set_branch import BRANCH_LINE, RAW_LINK  # noqa: E402


def main(session: str, branch: str, out: str) -> None:
    nb = json.loads(next(ROOT.glob(f'{session}_CA_*.ipynb')).read_text(encoding='utf-8'))
    for cell in nb['cells']:
        src = ''.join(cell['source'])
        src = BRANCH_LINE.sub(lambda m: f'{m[1]}"{branch}"', src)
        cell['source'] = RAW_LINK.sub(lambda m: f'{m[1]}{branch}/', src).splitlines(True)
    Path(out).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Wrote {out}')


if __name__ == '__main__':
    if len(sys.argv) != 4 or not re.fullmatch(r'SE\d\d', sys.argv[1]):
        sys.exit(__doc__)
    main(*sys.argv[1:])
