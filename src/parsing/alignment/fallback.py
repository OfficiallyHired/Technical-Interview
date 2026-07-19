"""Degraded scoring for requirements the ontology does not recognise.

Quarantined in its own module so its blast radius stays visible. Every row decided
here is a row the graph could not reason about, and the honest response to that is a
capped, conservative answer plus a loud log entry -- not a confident guess.

Two rules:

1. **Never MATCHED.** `unresolved_status_ceiling` caps this path at PARTIAL, so the
   worst outcome is an extra interview question rather than a fabricated match. The
   old engine's characteristic failure was a confident false MATCHED on exactly these
   rows, and that direction of error is the expensive one.

2. **Presence, not similarity.** Whether a CV mentions "Laravel" is decidable by
   reading, so it is decided by reading. This generalises `_names_absent_technology`
   from the old scorer -- which used the same check to *force* GAP -- and turns it
   around to promote to PARTIAL instead.

Deliberately does NOT consult embeddings. Reaching for cosine here would reintroduce
the mechanism this rewrite exists to remove, on precisely the inputs where it is least
reliable (terms nobody has curated), to decide the one distinction the PARTIAL ceiling
already makes cheap. Presence is a weaker signal than cosine in principle and a far
more trustworthy one in practice.
"""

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

logger = get_logger("alignment")


def cv_corpus(cv_analysis: CVAnalysis) -> str:
    """Every scrap of CV text, for whole-word presence checks."""
    parts: list[str] = [cv_analysis.professional_summary]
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
    """Whole-word, case-insensitive presence.

    Whole-word matters: "R" must not match inside "React", and "Go" must not match
    inside "Google". Substring matching here would manufacture evidence.
    """
    cleaned = term.strip()
    if not cleaned:
        return False
    return re.search(rf"(?<!\w){re.escape(cleaned)}(?!\w)", corpus, re.IGNORECASE) is not None


def score_unresolved(
    requirement: JDRequirement,
    corpus: str,
    settings: Settings,
) -> tuple[MatchStatus, MatchEvidenceKind, float]:
    """Decide a requirement the resolver could not place on the graph."""
    term = requirement.topic.strip() or requirement.text.strip()

    if mentions(corpus, term):
        status = settings.unresolved_status_ceiling
        logger.info(
            "fallback: %r is absent from the ontology but present in the CV -> %s",
            term,
            status.value,
        )
        return status, MatchEvidenceKind.TEXT_FALLBACK, 0.5

    logger.info(
        "fallback: %r is absent from both the ontology and the CV -> gap", term
    )
    return MatchStatus.GAP, MatchEvidenceKind.TEXT_FALLBACK, 0.0


__all__ = ["cv_corpus", "mentions", "score_unresolved"]
