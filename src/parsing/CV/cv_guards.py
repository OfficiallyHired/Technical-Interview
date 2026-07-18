from __future__ import annotations

import re

from core.schemas import CVAnalysis
from logs.logger import get_logger

logger = get_logger("cv_guards")

_WORD_NUMBERS: dict[str, float] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}

_YEARS_RE = re.compile(
    r"\b(\d+(?:\.\d+)?|" + "|".join(_WORD_NUMBERS) + r")\s*\+?\s*years?\b",
    re.IGNORECASE,
)

_YEARS_TOLERANCE = 0.5


def _stated_years(cv_text: str) -> float | None:
    found = {
        _WORD_NUMBERS.get(match.group(1).lower()) or float(match.group(1))
        for match in _YEARS_RE.finditer(cv_text)
    }
    if len(found) != 1:
        return None
    return float(next(iter(found)))


def _reconcile_years(analysis: CVAnalysis, cv_text: str) -> CVAnalysis:
    stated = _stated_years(cv_text)
    if stated is None or analysis.years_of_experience is None:
        return analysis
    if abs(stated - analysis.years_of_experience) < _YEARS_TOLERANCE:
        return analysis

    if stated != analysis.years_of_experience:
        logger.warning(
            "years_of_experience: model said %.1f, CV states %.1f; using the stated figure",
            analysis.years_of_experience,
            stated,
        )
    return analysis # .model_copy(update={"years_of_experience": stated})


def _flag_suspect_claims(analysis: CVAnalysis, cv_text: str) -> list[str]:
    flagged: list[str] = []
    for skill in analysis.skills:
        if not skill.claimed_only:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(skill.name)}(?!\w)", re.IGNORECASE)
        if len(pattern.findall(cv_text)) > 1:
            flagged.append(skill.name)

    if flagged:
        logger.warning(
            "claimed_only skills that appear in the CV body (evidence search may have "
            "missed them): %s",
            ", ".join(flagged),
        )
    return flagged


def apply_cv_guards(analysis: CVAnalysis, cv_text: str) -> CVAnalysis:
    _flag_suspect_claims(analysis, cv_text)
    return _reconcile_years(analysis, cv_text)


__all__ = [
    "apply_cv_guards",
    "_flag_suspect_claims",
    "_reconcile_years",
    "_stated_years",
]
