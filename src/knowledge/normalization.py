from __future__ import annotations

import unicodedata

from core.schemas.constants import (
    MIN_INFLECTION_LENGTH,
    MIN_STRIPPED_LENGTH,
    NO_SINGULAR_ENDINGS,
    NON_ALNUM_PATTERN,
    SEPARATORS_PATTERN,
    SIBILANT_ENDINGS,
    VOWELS,
    WHITESPACE_PATTERN,
)


def normalize(surface: str) -> str:
    folded = unicodedata.normalize("NFKC", surface).casefold().strip()
    return WHITESPACE_PATTERN.sub(" ", folded)


def singular(word: str) -> str | None:
    if len(word) < MIN_INFLECTION_LENGTH or not word.endswith("s"):
        return None
    if word.endswith(NO_SINGULAR_ENDINGS):
        return None
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    return word[:-1]


def plural(word: str) -> str | None:
    if len(word) < MIN_INFLECTION_LENGTH:
        return None
    if word.endswith("y") and word[-2] not in VOWELS:
        return word[:-1] + "ies"
    if word.endswith(SIBILANT_ENDINGS):
        return word + "es"
    return word + "s"


def _number_forms(base: str) -> tuple[str, ...]:
    head, _, last = base.rpartition(" ")
    other = singular(last) if last.endswith("s") else plural(last)
    if other is None or other == last:
        return (base,)
    return (base, f"{head} {other}" if head else other)


def _shape_forms(base: str) -> tuple[str, ...]:
    found = [base]
    separated = WHITESPACE_PATTERN.sub(" ", SEPARATORS_PATTERN.sub(" ", base)).strip()
    if separated and separated not in found:
        found.append(separated)
    stripped = NON_ALNUM_PATTERN.sub("", base)
    if len(stripped) >= MIN_STRIPPED_LENGTH and stripped not in found:
        found.append(stripped)
    return tuple(found)


def variants(surface: str) -> tuple[str, ...]:
    base = normalize(surface)
    return _shape_forms(base) if base else ()


def query_variants(surface: str) -> tuple[str, ...]:
    base = normalize(surface)
    if not base:
        return ()
    found: list[str] = []
    for form in _number_forms(base):
        for shaped in _shape_forms(form):
            if shaped not in found:
                found.append(shaped)
    return tuple(found)


__all__ = ["normalize", "plural", "query_variants", "singular", "variants"]
