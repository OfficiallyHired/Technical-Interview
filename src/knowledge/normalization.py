from __future__ import annotations

import re
import unicodedata

_SEPARATORS = re.compile(r"[-_/.]+")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_WHITESPACE = re.compile(r"\s+")

_MIN_STRIPPED_LENGTH = 4


def normalize(surface: str) -> str:
    folded = unicodedata.normalize("NFKC", surface).casefold().strip()
    return _WHITESPACE.sub(" ", folded)


def variants(surface: str) -> tuple[str, ...]:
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
