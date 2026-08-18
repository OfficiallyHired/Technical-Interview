"""The document corpus, and the one file that is not part of it.

data/real_world_cvs/7.pdf has no text layer, and reading it through the vision
path shows it is a Software Tester job description, not a CV. It is misfiled
rather than malformed. Excluding it in one place keeps every script agreeing on
the same corpus: 14 CVs and 5 JDs, hence a 14 x 5 = 70 pair matrix.
"""

from __future__ import annotations

from pathlib import Path

# Keyed by directory so a name that is legitimate elsewhere is not caught by it.
NOT_A_CV = {("real_world_cvs", "7.pdf")}


def is_cv(path: Path) -> bool:
    return (path.parent.name, path.name) not in NOT_A_CV


def cv_paths(root: Path, folders: tuple[str, ...]) -> list[Path]:
    """Every CV in `folders`, in a stable order, with the misfiled file dropped."""
    return [
        path
        for folder in folders
        for path in sorted((root / folder).glob("*.pdf"))
        if is_cv(path)
    ]
