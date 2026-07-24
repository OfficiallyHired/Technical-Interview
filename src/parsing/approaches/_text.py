"""Text handling shared by the lexical baselines.

Kept in one place so keyword, fuzzy and BM25 all see the candidate through the same
window. If each baseline segmented the CV its own way, a difference in the comparison
table could come from the segmentation rather than the matching technique, and the
whole point of the exercise is to attribute differences to the technique.
"""

from __future__ import annotations

import re

from core import CVAnalysis, JDRequirement

TOKEN_PATTERN = re.compile(r"[a-z0-9+#.]+")


def tokens(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, keeping the characters that carry meaning in
    tech names: c++, c#, scikit-learn's dots, node.js."""
    return TOKEN_PATTERN.findall(text.casefold())


def requirement_text(requirement: JDRequirement) -> str:
    """What a baseline matches against, and the key its verdict is filed under.

    The topic when the analyzer produced one, else the full sentence -- the same choice
    the ontology resolver makes, so no approach gets a cleaner query string than another.

    Deliberately `topic or text` with no strip(), byte-identical to the keying in
    approaches/ontology and in evaluate.paired(). If this drifted, rows would fail to
    line up against the labels and the mismatch would surface as a fabricated error
    rather than as a lookup bug.
    """
    return requirement.topic or requirement.text


def cv_segments(cv_analysis: CVAnalysis, cv_text: str = "") -> list[str]:
    """The CV as a list of retrievable units.

    One segment per skill (name plus its evidence quote), per project, plus the summary
    and any raw document text. BM25 needs documents rather than one blob, and max-over-
    segments is a fairer scoring rule than scoring one giant concatenation, where term
    frequency saturates and every requirement looks equally well supported.
    """
    segments: list[str] = []
    if cv_analysis.professional_summary:
        segments.append(cv_analysis.professional_summary)
    for skill in cv_analysis.skills:
        segments.append(f"{skill.name} {skill.evidence_snippet}".strip())
    for project in cv_analysis.projects:
        parts = [project.name, project.description, *project.technologies]
        parts += [part for part in (project.role, project.outcomes) if part]
        segments.append(" ".join(part for part in parts if part))
    segments += [line for line in cv_analysis.education_highlights if line]
    # The raw document is one more segment rather than a replacement for the structured
    # ones: it carries the bullets extraction dropped, which is exactly the recall the
    # lexical baselines are entitled to exploit.
    if cv_text.strip():
        segments.append(cv_text)
    return [segment for segment in segments if segment.strip()]


__all__ = ["cv_segments", "requirement_text", "tokens"]
