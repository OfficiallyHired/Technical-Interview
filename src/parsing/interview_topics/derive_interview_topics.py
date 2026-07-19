"""Choose and rank what the interview should probe. Deterministic throughout.

Interview time is the scarce resource, so this stage decides where to spend it. The
ordering is arithmetic over facts the alignment already established -- status, whether
the requirement is a must-have, its JD weight, and how foundational the node is in the
skill graph. No model is asked to rank anything.

WHY PARTIAL OUTRANKS GAP
------------------------
A gap is close to known: the candidate shows no sign of the skill, and an interview
question mostly confirms that. A partial is genuinely ambiguous -- they have adjacent
or inferred evidence and the truth could go either way -- so a question there buys the
most information per minute. An unevidenced claim ranks next: it is a specific,
checkable assertion the candidate made, and verifying it is cheap.
"""

from __future__ import annotations

import re

from core import (
    CVAnalysis,
    InterviewTopic,
    JDRequirement,
    JDRequirements,
    MatchStatus,
    RequirementMatch,
    Settings,
    SkillCategory,
    SkillEvidence,
    TopicSource,
)
from knowledge import SkillGraph

_INTERVIEWABLE_CLAIMED_CATEGORIES = frozenset(
    {SkillCategory.FRAMEWORK, SkillCategory.CONCEPT, SkillCategory.DOMAIN}
)

# Base score per source, before weighting. See the module docstring for the ordering.
_SOURCE_BASE: dict[TopicSource, float] = {
    TopicSource.PARTIAL_REQ: 0.85,
    TopicSource.GAP_REQ: 0.70,
    TopicSource.CLAIMED_ONLY: 0.60,
    TopicSource.SENIORITY: 0.45,
    TopicSource.DOMAIN_FOCUS: 0.25,
}

# A nice-to-have still matters, but never as much as a must-have of the same kind.
_NICE_TO_HAVE_FACTOR = 0.7

# How much a node's position in the graph can lift it. Small on purpose: centrality
# breaks ties between comparable topics, it does not reorder classes.
_CENTRALITY_WEIGHT = 0.15


def derive_interview_focus_topics(
    cv_analysis: CVAnalysis,
    jd_requirements: JDRequirements,
    matches: list[RequirementMatch],
    settings: Settings,
    graph: SkillGraph | None = None,
    is_under_levelled: bool = False,
) -> list[InterviewTopic]:
    candidates: list[InterviewTopic] = []

    for match in matches:
        if match.status is MatchStatus.MATCHED:
            continue
        source = (
            TopicSource.PARTIAL_REQ
            if match.status is MatchStatus.PARTIAL
            else TopicSource.GAP_REQ
        )
        candidates.append(
            _topic(
                text=_requirement_topic(match.requirement),
                node_id=match.provenance.requirement_node,
                source=source,
                must_have=match.requirement.must_have,
                weight=match.requirement.weight,
                graph=graph,
                rationale=_requirement_rationale(match, source),
            )
        )

    if is_under_levelled:
        for text in ("system design and architecture", "technical leadership and mentoring"):
            candidates.append(
                _topic(
                    text=text,
                    node_id=None,
                    source=TopicSource.SENIORITY,
                    must_have=True,
                    weight=1.0,
                    graph=graph,
                    rationale="the candidate appears under-levelled for the role",
                )
            )

    for skill in cv_analysis.skills:
        if not skill.claimed_only:
            continue
        if skill.category not in _INTERVIEWABLE_CLAIMED_CATEGORIES:
            continue
        if not _claim_is_role_relevant(skill, jd_requirements.requirements):
            continue
        candidates.append(
            _topic(
                text=skill.name,
                node_id=None,
                source=TopicSource.CLAIMED_ONLY,
                must_have=False,
                weight=1.0,
                graph=graph,
                rationale="listed on the CV with no supporting evidence",
            )
        )

    for text in jd_requirements.domain_focus:
        candidates.append(
            _topic(
                text=text,
                node_id=None,
                source=TopicSource.DOMAIN_FOCUS,
                must_have=False,
                weight=1.0,
                graph=graph,
                rationale="a core theme of the role",
            )
        )

    return _rank_and_dedupe(candidates, settings)


def _topic(
    *,
    text: str,
    node_id: str | None,
    source: TopicSource,
    must_have: bool,
    weight: float,
    graph: SkillGraph | None,
    rationale: str,
) -> InterviewTopic:
    priority = _SOURCE_BASE[source]
    if not must_have:
        priority *= _NICE_TO_HAVE_FACTOR
    # A JD weight of 1.0 leaves the base untouched; a low weight discounts it without
    # collapsing it, since even a lightly weighted must-have is still a must-have.
    priority *= 0.6 + 0.4 * weight
    if graph is not None and node_id is not None and node_id in graph:
        priority += _CENTRALITY_WEIGHT * graph.centrality(node_id)

    return InterviewTopic(
        topic=text.strip(),
        node_id=node_id,
        source=source,
        priority=round(min(max(priority, 0.0), 1.0), 4),
        rationale=rationale,
    )


def _rank_and_dedupe(
    candidates: list[InterviewTopic], settings: Settings
) -> list[InterviewTopic]:
    """Highest priority first, then alphabetical so the order never depends on input
    ordering. Near-duplicates are dropped, keeping whichever ranked higher."""
    ordered = sorted(candidates, key=lambda topic: (-topic.priority, topic.topic))

    kept: list[InterviewTopic] = []
    for candidate in ordered:
        if not candidate.topic:
            continue
        if _restates_a_kept_topic(candidate.topic, [topic.topic for topic in kept]):
            continue
        kept.append(candidate)
        if len(kept) == settings.max_focus_topics:
            break
    return kept


def _restates_a_kept_topic(candidate: str, kept: list[str]) -> bool:
    return any(
        kept_topic.lower() == candidate.lower()
        or re.search(rf"\b{re.escape(kept_topic)}\b", candidate, re.IGNORECASE)
        for kept_topic in kept
    )


def _requirement_topic(requirement: JDRequirement) -> str:
    return requirement.topic.strip() or requirement.text.strip()


def _requirement_rationale(match: RequirementMatch, source: TopicSource) -> str:
    """Reuse the provenance explanation -- it is already the honest reason."""
    if source is TopicSource.PARTIAL_REQ:
        return f"partial match: {match.provenance.explanation}"
    return "no evidence of this requirement in the CV"


def _claim_is_role_relevant(
    skill: SkillEvidence, requirements: list[JDRequirement]
) -> bool:
    name = skill.name.lower()
    for requirement in requirements:
        haystack = f"{requirement.text} {requirement.topic}"
        if re.search(rf"\b{re.escape(name)}\b", haystack, re.IGNORECASE):
            return True
    must_have_categories = {r.category for r in requirements if r.must_have}
    return skill.category in must_have_categories


__all__ = ["derive_interview_focus_topics"]
