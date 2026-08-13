from __future__ import annotations

import re

from core.schemas import CVAnalysis
from core.schemas.constants import (
    CV_YEARS_PATTERN,
    WORD_NUMBERS,
    YEARS_TOLERANCE,
)
from logs.logger import get_logger

logger = get_logger("cv_guards")


def _stated_years(cv_text: str) -> float | None:
    found = {
        WORD_NUMBERS.get(match.group(1).lower()) or float(match.group(1))
        for match in CV_YEARS_PATTERN.finditer(cv_text)
    }
    if len(found) != 1:
        return None
    return float(next(iter(found)))


def _reconcile_years(analysis: CVAnalysis, cv_text: str) -> CVAnalysis:
    stated = _stated_years(cv_text)
    if stated is None or analysis.years_of_experience is None:
        return analysis
    if abs(stated - analysis.years_of_experience) < YEARS_TOLERANCE:
        return analysis
    if stated != analysis.years_of_experience:
        logger.warning(
            "years_of_experience: model said %.1f, CV states %.1f; using the stated figure",
            analysis.years_of_experience,
            stated,
        )
    return analysis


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
    "_flag_suspect_claims",
    "_reconcile_years",
    "_stated_years",
    "apply_cv_guards",
]
