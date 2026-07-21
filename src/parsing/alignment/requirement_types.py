from __future__ import annotations

from enum import Enum

from core.schemas.constants import REQUIREMENT_YEARS_PATTERN


class RequirementKind(str, Enum):
    SKILL = "skill"
    DURATION = "duration"


def required_years(text: str) -> float | None:
    match = REQUIREMENT_YEARS_PATTERN.search(text)
    if match is None:
        return None
    return float(match.group(1))


def requirement_kind(text: str) -> RequirementKind:
    if required_years(text) is not None:
        return RequirementKind.DURATION
    return RequirementKind.SKILL
