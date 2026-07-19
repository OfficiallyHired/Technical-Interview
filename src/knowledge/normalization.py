"""Surface-form normalization shared by the loader and the resolver.

Both sides must agree exactly: the loader uses these variants to prove no two nodes
claim the same surface form, and the resolver uses them to look surfaces up. If they
disagreed, the loader's uniqueness guarantee would not cover what the resolver
actually queries.

No single canonical form works. `C++`, `.NET`, and `scikit-learn` need mutually
incompatible rules -- strip punctuation and `C++` becomes `c`; keep it and
`scikit-learn` never matches `scikit learn`. So instead of choosing, generate several
variants per surface and index all of them.
"""

from __future__ import annotations

import re
import unicodedata

# Separators that are noise inside a technology name: scikit-learn / scikit_learn /
# scikit learn are the same thing. `+` and `#` are NOT here -- they are load-bearing
# in C++ and C#.
_SEPARATORS = re.compile(r"[-_/.]+")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_WHITESPACE = re.compile(r"\s+")

# Below this length, stripping all non-alphanumerics destroys meaning rather than
# normalizing it: "C++" -> "c" would collide with the C language node and silently
# mis-resolve every C++ requirement for the life of the system.
_MIN_STRIPPED_LENGTH = 4


def normalize(surface: str) -> str:
    """The base form: NFKC, casefolded, whitespace-collapsed."""
    folded = unicodedata.normalize("NFKC", surface).casefold().strip()
    return _WHITESPACE.sub(" ", folded)


def variants(surface: str) -> tuple[str, ...]:
    """Up to three lookup keys for one surface form, most to least faithful.

    >>> variants("scikit-learn")
    ('scikit-learn', 'scikit learn', 'scikitlearn')
    >>> variants("C++")
    ('c++',)
    """
    base = normalize(surface)
    if not base:
        return ()

    found = [base]

    separated = _WHITESPACE.sub(" ", _SEPARATORS.sub(" ", base)).strip()
    if separated and separated not in found:
        found.append(separated)

    stripped = _NON_ALNUM.sub("", base)
    if len(stripped) >= _MIN_STRIPPED_LENGTH and stripped not in found:
        found.append(stripped)

    return tuple(found)


__all__ = ["normalize", "variants"]
