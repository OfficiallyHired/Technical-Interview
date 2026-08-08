from __future__ import annotations

from dataclasses import dataclass

from core import (
    CandidateProfile,
    EdgeKind,
    MatchStatus,
    SeniorityLevel,
    TopicSource,
)
from knowledge import SkillGraph
from retrieval.text import normalize_text


@dataclass(frozen=True, slots=True)
class RetrievalIntent:
    position: int
    topic: str
    node_id: str | None
    source: TopicSource
    priority: float
    text: str
    requirement_text: str
    match_status: MatchStatus | None
    target_seniority: SeniorityLevel | None
    weighted_topics: dict[str, float]
    fallback_ancestors: dict[str, float]

    @property
    def is_gap(self) -> bool:
        return self.source is TopicSource.GAP_REQ


def _alignment_match(profile: CandidateProfile, topic: str, node_id: str | None):
    normalized = normalize_text(topic)
    for match in profile.alignment.matches:
        if node_id and match.provenance.requirement_node == node_id:
            return match
        if normalize_text(match.requirement.topic) == normalized:
            return match
    return None


def _explicit_nodes(text: str, graph: SkillGraph) -> set[str]:
    normalized = f" {normalize_text(text)} "
    found: set[str] = set()
    for node_id in graph.node_ids:
        node = graph.node(node_id)
        for surface in (node.label, *node.aliases):
            candidate = normalize_text(surface)
            if candidate and f" {candidate} " in normalized:
                found.add(node_id)
                break
    return found


def _weighted_nodes(
    node_id: str | None, requirement: str, graph: SkillGraph
) -> tuple[dict[str, float], dict[str, float]]:
    weighted: dict[str, float] = {}
    fallback: dict[str, float] = {}
    if node_id and node_id in graph:
        weighted[node_id] = 1.0
        fallback[node_id] = 0.25
        for predecessor in graph.hard_view.predecessors(node_id):
            kind = graph.hard_view.edges[predecessor, node_id]["kind"]
            if kind is EdgeKind.BROADER:
                weighted[str(predecessor)] = max(weighted.get(str(predecessor), 0), 0.55)
        for associated in graph.associates_of(node_id):
            fallback[str(associated)] = 0.20
    specializations = graph.specializations_of(node_id) if node_id and node_id in graph else set()
    for explicit in _explicit_nodes(requirement, graph):
        if node_id is None or explicit == node_id or explicit in specializations:
            weighted[explicit] = max(weighted.get(explicit, 0), 0.90)
    return weighted, fallback


def build_intents(profile: CandidateProfile, graph: SkillGraph) -> list[RetrievalIntent]:
    role = profile.jd_requirements.role_title
    target = profile.jd_requirements.seniority_level
    level = target.value if target is not None else "appropriate-level"
    intents: list[RetrievalIntent] = []
    for position, focus in enumerate(profile.interview_focus_topics):
        match = _alignment_match(profile, focus.topic, focus.node_id)
        requirement = match.requirement.text if match is not None else focus.topic
        status = match.status if match is not None else None
        evidence = ""
        if match is not None and match.matched_evidence is not None:
            snippet = match.matched_evidence.evidence_snippet[:300]
            evidence = f" Candidate evidence: {match.matched_evidence.name}"
            if snippet:
                evidence += f" ({snippet})"
            evidence += "."
        if focus.source is TopicSource.GAP_REQ:
            probe = "Use a foundational question to validate basic understanding."
        elif focus.source is TopicSource.CLAIMED_ONLY:
            probe = "Use a practical verification question."
        elif focus.source is TopicSource.DOMAIN_FOCUS:
            probe = "Use a role-relevant general coverage question."
        else:
            probe = "Probe fundamentals and practical understanding."
        text = (
            f"{level.title()} {role} interview question about {focus.topic}. "
            f"Assess {requirement}.{evidence} {probe}"
        )
        weighted, fallback = _weighted_nodes(focus.node_id, requirement, graph)
        if not weighted:
            normalized_topic = normalize_text(focus.topic).replace(" ", "_")
            weighted[normalized_topic] = 1.0
        intents.append(
            RetrievalIntent(
                position=position,
                topic=focus.topic,
                node_id=focus.node_id,
                source=focus.source,
                priority=focus.priority,
                text=text,
                requirement_text=requirement,
                match_status=status,
                target_seniority=target,
                weighted_topics=weighted,
                fallback_ancestors=fallback,
            )
        )
    return intents


__all__ = ["RetrievalIntent", "build_intents"]
