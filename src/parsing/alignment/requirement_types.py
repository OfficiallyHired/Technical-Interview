from __future__ import annotations

import re
from enum import Enum


class RequirementKind(str, Enum):
    SKILL = "skill"
    DURATION = "duration"


_YEARS = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:\+|–|-\s*\d+(?:\.\d+)?)?\s*year(?:s)?\b",
    re.IGNORECASE,
)


def required_years(text: str) -> float | None:
    match = _YEARS.search(text)
    if match is None:
        return None
    return float(match.group(1))


def requirement_kind(text: str) -> RequirementKind:
    if required_years(text) is not None:
        return RequirementKind.DURATION
    return RequirementKind.SKILL
