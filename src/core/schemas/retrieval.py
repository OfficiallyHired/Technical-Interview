from __future__ import annotations

from pydantic import Field

from core.schemas.base import Schema
from core.schemas.constants import SCHEMA_VERSION
from core.schemas.enums import SeniorityLevel, TopicSource


class RetrievedQuestion(Schema):
    rank: int = Field(ge=1)
    id: str
    question: str
    answer: str
    primary_topic: str
    topics: list[str] = Field(default_factory=list)
    seniority: list[SeniorityLevel] = Field(default_factory=list)
    matched_focus_topics: list[str] = Field(default_factory=list)
    focus_sources: list[TopicSource] = Field(default_factory=list)
    selection_reason: str
    source_title: str = ""
    source_url: str = ""
    section: str = ""
    score: float = 0.0


class RetrievalResult(Schema):
    schema_version: str = SCHEMA_VERSION
    corpus_generation: str
    corpus_fingerprint: str
    questions: list[RetrievedQuestion] = Field(default_factory=list)
    covered_focus_topics: list[str] = Field(default_factory=list)
    uncovered_focus_topics: list[str] = Field(default_factory=list)
    retrieval_time_ms: float = Field(ge=0.0)


class RetrievalStatus(Schema):
    ready: bool
    corpus_generation: str | None = None
    corpus_fingerprint: str | None = None
    question_count: int = 0
    model_spec: str | None = None
    embedding_model: str | None = None
    model_revision: str | None = None
    embedding_dimension: int | None = None
    deployment_alpha: float | None = None
    manifest_verified: bool = False
    detail: str = ""


__all__ = ["RetrievalResult", "RetrievalStatus", "RetrievedQuestion"]
