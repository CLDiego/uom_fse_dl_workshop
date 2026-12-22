#!/usr/bin/env python3
"""
Point every workshop notebook at a branch of the repository, and keep the Colab
download manifests in sync.

Each notebook's first code cell sets ``REPO_BRANCH = "<branch>"`` (the branch the
helper files are downloaded from on Colab), its "Open in Colab" badge links to
``.../blob/<branch>/...`` and its images are embedded from ``.../raw/<branch>/...``. Development happens on a branch such as ``dev-v2``;
before (or right after) merging into ``main`` everything must point at ``main``.
The links in ``website/`` are rewritten too.

The script also regenerates ``colab_files.txt`` (relative paths of every file in
``utils/``, used by the setup cell) and ``colab_utils.txt`` (the same files as
absolute ``main`` URLs, used by older copies of the notebooks).

Usage::

    python tools/set_branch.py main           # rewrite notebooks + manifests, rebuild CA notebooks
    python tools/set_branch.py main --check   # exit 1 if anything points elsewhere or is stale

The GitHub workflow runs ``set_branch.py main`` automatically on every push to main.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = 'CLDiego/uom_fse_dl_workshop'
# Only the top-level assignment (no indentation); the indented fallback to "main" stays untouched.
BRANCH_LINE = re.compile(r'^(REPO_BRANCH\s*=\s*)"[^"]*"', re.MULTILINE)
BADGE = re.compile(rf'(colab\.research\.google\.com/github/{re.escape(REPO)}/blob/)([^/\s)]+)/')
# Images and other files embedded from the repository (e.g. .../raw/main/figs/se01.png or .../blob/main/docs/...)
RAW_LINK = re.compile(rf'(github\.com/{re.escape(REPO)}/(?:raw|blob)/)([^/\s)"\']+)/')
# The website: page links (also .../tree/<branch>/...) and the constant that builds the notebook links
SITE_LINK = re.compile(rf'((?:github\.com|colab\.research\.google\.com/github)/{re.escape(REPO)}/(?:raw|blob|tree)/)([^/\s)"\']+)')
SITE_CONSTANT = re.compile(r'(\bBRANCH = ")([^"]+)')
MANIFEST_SUFFIXES = {'.py', '.json'}


def _notebooks(root: Path):
    return sorted(list(root.glob('*.ipynb')) + list((root / 'solutions').glob('*.ipynb')))


def _rewrite_text(text: str, branch: str) -> str:
    text = BRANCH_LINE.sub(lambda m: f'{m.group(1)}"{branch}"', text)
    text = RAW_LINK.sub(lambda m: f'{m.group(1)}{branch}/', text)
    return BADGE.sub(lambda m: f'{m.group(1)}{branch}/', text)


def _branches_in(text: str) -> set:
    found = {m.group(0).split('"')[1] for m in BRANCH_LINE.finditer(text)}
    found |= {m.group(2) for m in BADGE.finditer(text)}
    found |= {m.group(2) for m in RAW_LINK.finditer(text) if m.group(2) != 'refs'}
    return found


def rewrite_notebook(path: Path, branch: str) -> bool:
    """Rewrite one notebook in place. Returns True if it changed."""
    nb = json.loads(path.read_text(encoding='utf-8'))
    changed = False
    for cell in nb.get('cells', []):
        src = ''.join(cell.get('source', []))
        new = _rewrite_text(src, branch)
        if new != src:
            lines = new.split('\n')
            cell['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
            changed = True
    if changed:
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return changed


def notebook_branches(path: Path) -> set:
    nb = json.loads(path.read_text(encoding='utf-8'))
    found = set()
    for cell in nb.get('cells', []):
        found |= _branches_in(''.join(cell.get('source', [])))
    return found


def website_files(root: Path) -> list:
    return sorted(p for p in (root / 'website').rglob('*') if p.suffix in {'.html', '.js'})


def website_branches(text: str) -> set:
    return {m.group(2) for pattern in (SITE_LINK, SITE_CONSTANT) for m in pattern.finditer(text)}


def rewrite_website(text: str, branch: str) -> str:
    for pattern in (SITE_LINK, SITE_CONSTANT):
        text = pattern.sub(lambda m: m.group(1) + branch, text)
    return text


def manifest_files(root: Path) -> list:
    """Relative paths of every helper file Colab needs (all .py/.json under utils/)."""
    files = [p.relative_to(root).as_posix() for p in (root / 'utils').rglob('*')
             if p.is_file() and p.suffix in MANIFEST_SUFFIXES and '__pycache__' not in p.parts]
    return sorted(files, key=lambda f: (f.count('/'), f))


def manifests(root: Path) -> dict:
    files = manifest_files(root)
    raw = f'https://raw.githubusercontent.com/{REPO}/main'
    return {
        root / 'colab_files.txt': '\n'.join(files) + '\n',
        root / 'colab_utils.txt': '\n'.join(f'{raw}/{f}' for f in files) + '\n',
    }


def _load_builder(root: Path):
    spec = importlib.util.spec_from_file_location('build_notebooks', root / 'tools' / 'build_notebooks.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('branch', help='Branch to point the notebooks at, e.g. main or dev-v2')
    parser.add_argument('--check', action='store_true', help='Only check; exit 1 if anything needs changing')
    args = parser.parse_args(argv)

    problems = []
    for path in _notebooks(root):
        others = notebook_branches(path) - {args.branch}
        if not others:
            continue
        if args.check:
            problems.append(f'{path.relative_to(root)} points at {sorted(others)}')
        elif rewrite_notebook(path, args.branch):
            print(f'Pointed {path.relative_to(root)} at {args.branch}')

    for path in website_files(root):
        text = path.read_text(encoding='utf-8')
        others = website_branches(text) - {args.branch}
        if not others:
            continue
        if args.check:
            problems.append(f'{path.relative_to(root)} points at {sorted(others)}')
        else:
            path.write_text(rewrite_website(text, args.branch), encoding='utf-8')
            print(f'Pointed {path.relative_to(root)} at {args.branch}')

    for path, content in manifests(root).items():
        current = path.read_text(encoding='utf-8') if path.exists() else ''
        if current == content:
            continue
        if args.check:
            problems.append(f'{path.name} is out of date')
        else:
            path.write_text(content, encoding='utf-8')
            print(f'Updated {path.name}')

    if args.check:
        for problem in problems:
            print(f'✗ {problem}')
        if not problems:
            print(f'✓ All notebooks, manifests and website links point at {args.branch}')
        return 1 if problems else 0

    # Regenerate the code-along notebooks from the (possibly rewritten) solutions.
    builder = _load_builder(root)
    builder.ROOT, builder.SOLUTIONS = root, root / 'solutions'
    return builder.main([])


if __name__ == '__main__':
    sys.exit(main())
