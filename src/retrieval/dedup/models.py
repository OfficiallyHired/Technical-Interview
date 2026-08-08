from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class RecordState(StrEnum):
    STAGED = "staged"
    ACTIVE = "active"
    DUPLICATE = "duplicate"


class BatchState(StrEnum):
    STAGED = "staged"
    REVIEW = "review"
    COMMITTED = "committed"


class Decision(StrEnum):
    DUPLICATE = "duplicate"
    RELATED = "related"
    DISTINCT = "distinct"
    UNSURE = "unsure"


@dataclass(slots=True)
class QuestionRecord:
    id: str
    question: str
    answer: str
    raw: dict[str, Any]
    content_hash: str
    normalized_question: str
    question_hash: str
    answer_hash: str
    fts_text: str
    batch_id: str
    vector_key: int
    original_order: int
    state: str = RecordState.STAGED
    embedding_file: str | None = None
    embedding_row: int | None = None
    embedding_model: str | None = None
    embedding_preprocessing: str | None = None
    embedding_dimension: int | None = None

    @property
    def primary_topic(self) -> str:
        return str(self.raw.get("primary_topic") or "")

    @property
    def topics(self) -> list[str]:
        return [str(value) for value in self.raw.get("topics") or []]

    @property
    def ancestors(self) -> list[str]:
        return [str(value) for value in self.raw.get("ancestors") or []]

    @property
    def source_url(self) -> str:
        return str(self.raw.get("source_url") or "")

    def json(self) -> str:
        return json.dumps(self.raw, ensure_ascii=False, sort_keys=True)


@dataclass(slots=True)
class CandidatePair:
    pair_id: str
    batch_id: str
    left_id: str
    right_id: str
    scope: str
    question_cosine: float
    answer_cosine: float
    question_lexical_similarity: float
    answer_lexical_similarity: float
    token_jaccard: float
    primary_topic_same: float
    topic_jaccard: float
    ancestor_jaccard: float
    same_source: float
    question_length_ratio: float
    score: float
    forced_reason: str | None = None
    probability: float | None = None
    classifier_version: int | None = None
    rank: int | None = None
    calibration: bool = False
    review: bool = False

    def features(self) -> list[float]:
        return [
            self.question_cosine,
            self.answer_cosine,
            self.question_lexical_similarity,
            self.answer_lexical_similarity,
            self.token_jaccard,
            self.primary_topic_same,
            self.topic_jaccard,
            self.ancestor_jaccard,
            self.same_source,
            self.question_length_ratio,
        ]

    def asdict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class IndexManifest:
    generation: int
    catalog_generation: int
    model_name: str
    preprocessing_version: str
    dimension: int
    record_count: int
    sha256: str
