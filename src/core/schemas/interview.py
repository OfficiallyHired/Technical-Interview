from __future__ import annotations

from pydantic import Field

from core.schemas.alignment import AlignmentAnalysis
from core.schemas.base import Schema
from core.schemas.constants import SCHEMA_VERSION
from core.schemas.cv import CVAnalysis
from core.schemas.enums import TopicSource
from core.schemas.jd import JDRequirements


class InterviewTopic(Schema):
    topic: str = Field(
        min_length=1,
        description="Retrieval query text, indexed by subject in Phase 2's vector search.",
    )
    node_id: str | None = Field(
        default=None,
        description="Ontology anchor for node-tagged retrieval. Null when the topic has no "
        "confident ontology match -- a broad JD requirement (e.g. 'computer science') or a "
        "seniority theme. Retrieval anchors on this when present; null topics fall back to "
        "vector search over the topic text.",
    )
    source: TopicSource = Field(
        description="What put this topic on the list.",
    )
    priority: float = Field(
        ge=0.0,
        le=1.0,
        description="Deterministic ranking score computed from the source, whether the "
        "requirement is a must-have, its JD weight, and node centrality. Never "
        "model-assigned.",
    )
    rationale: str = Field(
        default="",
        description="One line explaining why this is worth asking about.",
    )


class CandidateProfile(Schema):
    schema_version: str = Field(
        default=SCHEMA_VERSION,
        description="Contract version, so downstream phases can detect breaking changes.",
    )
    cv_analysis: CVAnalysis = Field(
        description="Full structured analysis of the CV.",
    )
    jd_requirements: JDRequirements = Field(
        description="Full structured analysis of the job description.",
    )
    alignment: AlignmentAnalysis = Field(
        description="Deterministic CV<->JD alignment plus its qualitative narrative.",
    )
    interview_focus_topics: list[InterviewTopic] = Field(
        default_factory=list,
        description=(
            "Topics Phase 2 should retrieve questions for, highest priority first. "
            "Partial matches outrank gaps, then unevidenced claims, then seniority and "
            "role themes."
        ),
    )


__all__ = ["CandidateProfile", "InterviewTopic"]
