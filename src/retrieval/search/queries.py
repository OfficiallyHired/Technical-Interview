from __future__ import annotations

from dataclasses import dataclass

from core import CandidateProfile, SeniorityLevel, TopicSource


@dataclass(frozen=True, slots=True)
class QueryIntent:
    position: int
    focus_topic: str
    node_id: str | None
    source: TopicSource
    priority: float
    query: str
    target_seniority: SeniorityLevel | None


class ProfileQueryBuilder:
    def build(self, profile: CandidateProfile) -> list[QueryIntent]:
        role = profile.jd_requirements.role_title
        seniority = profile.jd_requirements.seniority_level
        level = seniority.value if seniority is not None else "unspecified"
        intents: list[QueryIntent] = []
        for position, focus in enumerate(profile.interview_focus_topics):
            requirement = self._requirement_text(profile, focus.topic, focus.node_id)
            node = focus.node_id or "unresolved"
            query = (
                f"Focus topic: {focus.topic}. Ontology node: {node}. "
                f"Job requirement: {requirement}. Role: {role}. "
                f"Target seniority: {level}."
            )
            intents.append(
                QueryIntent(
                    position=position,
                    focus_topic=focus.topic,
                    node_id=focus.node_id,
                    source=focus.source,
                    priority=focus.priority,
                    query=query,
                    target_seniority=seniority,
                )
            )
        return intents

    @staticmethod
    def _requirement_text(
        profile: CandidateProfile, topic: str, node_id: str | None
    ) -> str:
        normalized = topic.casefold().strip()
        for match in profile.alignment.matches:
            if node_id and match.provenance.requirement_node == node_id:
                return match.requirement.text
            if match.requirement.topic.casefold().strip() == normalized:
                return match.requirement.text
        return topic


__all__ = ["ProfileQueryBuilder", "QueryIntent"]
