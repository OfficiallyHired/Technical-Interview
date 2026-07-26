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
    SkillEvidence,
    TopicSource,
)
from core.schemas.constants import (
    CENTRALITY_WEIGHT,
    INTERVIEWABLE_CLAIMED_CATEGORIES,
    NICE_TO_HAVE_FACTOR,
    TOPIC_SOURCE_BASE,
)
from knowledge import Resolver, SkillGraph


def derive_interview_focus_topics(
    cv_analysis: CVAnalysis,
    jd_requirements: JDRequirements,
    matches: list[RequirementMatch],
    settings: Settings,
    graph: SkillGraph | None = None,
    is_under_levelled: bool = False,
    resolver: Resolver | None = None,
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
        for text in (
            "system design and architecture",
            "technical leadership and mentoring",
        ):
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
        if skill.category not in INTERVIEWABLE_CLAIMED_CATEGORIES:
            continue
        if not _claim_is_role_relevant(skill, jd_requirements.requirements):
            continue
        candidates.append(
            _topic(
                text=skill.name,
                node_id=_resolve_node(resolver, skill.name),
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
                node_id=_resolve_node(resolver, text),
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
    priority = TOPIC_SOURCE_BASE[source]
    if not must_have:
        priority *= NICE_TO_HAVE_FACTOR
    priority *= 0.6 + 0.4 * weight
    if graph is not None and node_id is not None and node_id in graph:
        priority += CENTRALITY_WEIGHT * graph.centrality(node_id)
    return InterviewTopic(
        topic=text.strip(),
        node_id=node_id,
        source=source,
        priority=round(min(max(priority, 0.0), 1.0), 4),
        rationale=rationale,
    )


def _resolve_node(resolver: Resolver | None, text: str) -> str | None:
    """Anchor a free-text topic (a domain theme or an unbacked claim) to an ontology node
    so retrieval can pull node-tagged questions. Returns None when the resolver is absent
    or the text has no confident match -- an honest null, never a wrong anchor."""
    if resolver is None:
        return None
    return resolver.resolve(text).node_id


def _rank_and_dedupe(
    candidates: list[InterviewTopic], settings: Settings
) -> list[InterviewTopic]:
    ordered = sorted(candidates, key=lambda topic: (-topic.priority, topic.topic))
    kept: list[InterviewTopic] = []
    seen_node_ids: set[str] = set()
    for candidate in ordered:
        if not candidate.topic:
            continue
        # Iteration is highest-priority-first, so the first topic reaching a node wins and
        # later ones for the same node (e.g. a requirement and the domain theme both
        # resolving to data_engineering) are dropped. Null-node topics skip this check.
        if candidate.node_id is not None and candidate.node_id in seen_node_ids:
            continue
        if _restates_a_kept_topic(candidate.topic, [topic.topic for topic in kept]):
            continue
        kept.append(candidate)
        if candidate.node_id is not None:
            seen_node_ids.add(candidate.node_id)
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
