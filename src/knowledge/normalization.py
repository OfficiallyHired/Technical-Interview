from __future__ import annotations

import unicodedata

from core.schemas.constants import (
    MIN_STRIPPED_LENGTH,
    NON_ALNUM_PATTERN,
    SEPARATORS_PATTERN,
    WHITESPACE_PATTERN,
)


def normalize(surface: str) -> str:
    folded = unicodedata.normalize("NFKC", surface).casefold().strip()
    return WHITESPACE_PATTERN.sub(" ", folded)


def variants(surface: str) -> tuple[str, ...]:
    base = normalize(surface)
    if not base:
        return ()
    found = [base]
    separated = WHITESPACE_PATTERN.sub(" ", SEPARATORS_PATTERN.sub(" ", base)).strip()
    if separated and separated not in found:
        found.append(separated)
    stripped = NON_ALNUM_PATTERN.sub("", base)
    if len(stripped) >= MIN_STRIPPED_LENGTH and stripped not in found:
        found.append(stripped)
    return tuple(found)


__all__ = ["normalize", "variants"]
