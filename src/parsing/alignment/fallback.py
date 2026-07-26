from __future__ import annotations

import re

from core import (
    CVAnalysis,
    JDRequirement,
    MatchEvidenceKind,
    MatchStatus,
    Project,
    Settings,
)
from logs.logger import get_logger

logger = get_logger("fallback_alignment")


def cv_corpus(cv_analysis: CVAnalysis, cv_text: str = "") -> str:
    parts: list[str] = [cv_text, cv_analysis.professional_summary]
    for skill in cv_analysis.skills:
        parts += [skill.name, skill.evidence_snippet]
    for project in cv_analysis.projects:
        parts += _project_parts(project)
    parts += cv_analysis.education_highlights
    parts += cv_analysis.probing_points
    return " ".join(part for part in parts if part)


def _project_parts(project: Project) -> list[str]:
    parts = [project.name, project.description, *project.technologies]
    parts += [part for part in (project.role, project.outcomes) if part]
    return parts


def mentions(corpus: str, term: str) -> bool:
    cleaned = term.strip()
    if not cleaned:
        return False
    return (
        re.search(rf"(?<!\w){re.escape(cleaned)}(?!\w)", corpus, re.IGNORECASE)
        is not None
    )


def score_unresolved(
    requirement: JDRequirement,
    corpus: str,
    settings: Settings,
) -> tuple[MatchStatus, MatchEvidenceKind, float]:
    term = requirement.topic.strip() or requirement.text.strip()
    if mentions(corpus, term):
        status = settings.unresolved_status_ceiling
        logger.info(
            "fallback: %r is absent from the ontology but present in the CV -> %s",
            term,
            status.value,
        )
        return status, MatchEvidenceKind.TEXT_FALLBACK, 0.5
    logger.info("fallback: %r is absent from both the ontology and the CV -> gap", term)
    return MatchStatus.GAP, MatchEvidenceKind.TEXT_FALLBACK, 0.0


__all__ = ["cv_corpus", "mentions", "score_unresolved"]
