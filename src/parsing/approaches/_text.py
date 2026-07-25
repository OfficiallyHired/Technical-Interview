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
    return TOKEN_PATTERN.findall(text.casefold())


def requirement_text(requirement: JDRequirement) -> str:
    return requirement.topic or requirement.text


def cv_segments(cv_analysis: CVAnalysis, cv_text: str = "") -> list[str]:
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
    if cv_text.strip():
        segments.append(cv_text)
    return [segment for segment in segments if segment.strip()]


__all__ = ["cv_segments", "requirement_text", "tokens"]
