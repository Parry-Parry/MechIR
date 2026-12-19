"""No file may reference the pre-rename `mechir.pipeline` path.

`mechir.pipeline` became `mechir.rag` as a clean break with no compatibility
shim, so any surviving reference is a `ModuleNotFoundError` waiting to be
hit. One did survive the rename, because the sweep that rewrote the imports
used `git grep`, which only sees *tracked* files, and that script was
still untracked at the time. It failed at import on its first real run.

This walks the filesystem rather than the git index, which is the whole
point -- a tracked-files-only check would have missed the file that broke.
"""

from pathlib import Path

import pytest

#: Module paths that no longer exist, mapped to what replaced them.
RENAMED = {"mechir.pipeline": "mechir.rag"}

ROOT = Path(__file__).resolve().parents[2]
SEARCHED = ("src", "test", "experiments", "docs", ".github")
SUFFIXES = {".py", ".md", ".yml", ".yaml", ".toml", ".cfg", ".ipynb"}


def candidate_files():
    """Every text file under the searched directories, plus top-level docs."""
    for directory in SEARCHED:
        base = ROOT / directory
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.suffix in SUFFIXES and "__pycache__" not in path.parts:
                yield path
    for name in ("README.md", "CHANGELOG.md", "pyproject.toml", "Makefile"):
        path = ROOT / name
        if path.is_file():
            yield path


@pytest.mark.parametrize("old,new", sorted(RENAMED.items()))
def test_no_file_references_a_renamed_module(old: str, new: str):
    offenders = []
    for path in candidate_files():
        # This test file names the old path on purpose, as does the
        # changelog entry recording the rename.
        if path.resolve() == Path(__file__).resolve():
            continue
        if path.name == "CHANGELOG.md":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if old in text:
            offenders.append(str(path.relative_to(ROOT)))

    assert not offenders, (
        f"{old} no longer exists and was renamed to {new}; still referenced "
        f"in: {sorted(offenders)}"
    )
