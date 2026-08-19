from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReviewLabel(str, Enum):
    DUPLICATE = "DUPLICATE"
    NOT_DUPLICATE = "NOT_DUPLICATE"
    UNCERTAIN = "UNCERTAIN"


class SourceRecord(StrictModel):
    schema_version: Literal["source-record-v1"] = "source-record-v1"
    record_key: str = Field(min_length=64, max_length=64)
    id: str = Field(min_length=1)
    source_directory: str
    source_path: str
    source_index: int = Field(ge=0)
    source_file_sha256: str = Field(min_length=64, max_length=64)
    original_question: str
    original_answer: str
    raw: dict[str, Any]


class PreparedRecord(SourceRecord):
    schema_version: Literal["prepared-record-v1"] = "prepared-record-v1"  # type: ignore[assignment]
    display_question: str
    display_answer: str
    matching_question: str
    matching_tokens: list[str]
    validation_warnings: list[str] = Field(default_factory=list)
    publication_eligible: bool


class CandidateSource(StrictModel):
    method: str
    rank: int = Field(ge=1)
    score: float


class CandidatePair(StrictModel):
    schema_version: Literal["candidate-pair-v1"] = "candidate-pair-v1"
    pair_id: str = Field(min_length=64, max_length=64)
    left_record_key: str
    right_record_key: str
    candidate_sources: list[CandidateSource]
    exact_match: bool = False

    @model_validator(mode="after")
    def ordered_distinct_pair(self) -> CandidatePair:
        if self.left_record_key >= self.right_record_key:
            raise ValueError("Pair record keys must be distinct and sorted")
        methods = [source.method for source in self.candidate_sources]
        if len(methods) != len(set(methods)):
            raise ValueError("Candidate methods must be unique within a pair")
        return self


class PairEvidence(CandidatePair):
    schema_version: Literal["pair-evidence-v1"] = "pair-evidence-v1"  # type: ignore[assignment]
    run_id: str
    features: dict[str, float | None] = Field(default_factory=dict)
    guards: list[str] = Field(default_factory=list)
    preprocessing_fingerprint: str
    model_fingerprints: dict[str, str] = Field(default_factory=dict)


class ReviewItem(StrictModel):
    schema_version: Literal["review-item-v1"] = "review-item-v1"
    review_batch_id: str
    presentation_id: str
    pair_id: str
    left: dict[str, str]
    right: dict[str, str]


class ReviewDecision(StrictModel):
    schema_version: Literal["review-decision-v1"] = "review-decision-v1"
    review_batch_id: str
    pair_id: str
    reviewer_id: str
    label: ReviewLabel
    preferred_record_key: str | None = None
    rationale_tags: list[str] = Field(default_factory=list)
    notes: str = ""
    reviewed_at: str

    @model_validator(mode="after")
    def duplicate_requires_preference(self) -> ReviewDecision:
        if self.label is ReviewLabel.DUPLICATE and not self.preferred_record_key:
            raise ValueError("DUPLICATE decisions require preferred_record_key")
        if self.label is not ReviewLabel.DUPLICATE and self.preferred_record_key:
            raise ValueError("Only DUPLICATE decisions may select a preferred record")
        return self


class AdjudicatedDecision(StrictModel):
    schema_version: Literal["adjudicated-decision-v1"] = "adjudicated-decision-v1"
    pair_id: str
    label: ReviewLabel
    preferred_record_key: str | None = None
    adjudicator_id: str
    input_annotation_hashes: list[str]
    rationale_tags: list[str] = Field(default_factory=list)
    notes: str = ""
    adjudicated_at: str

    @model_validator(mode="after")
    def duplicate_requires_preference(self) -> AdjudicatedDecision:
        if self.label is ReviewLabel.DUPLICATE and not self.preferred_record_key:
            raise ValueError("DUPLICATE adjudication requires preferred_record_key")
        if self.label is not ReviewLabel.DUPLICATE and self.preferred_record_key:
            raise ValueError("Only DUPLICATE adjudication may select a preferred record")
        return self


class DuplicateGroup(StrictModel):
    schema_version: Literal["duplicate-group-v1"] = "duplicate-group-v1"
    group_id: str
    canonical_record_key: str
    member_record_keys: list[str]
    decision_sources: list[str]
    weakest_evidence: float | None = None
    pending_closure_pair_ids: list[str] = Field(default_factory=list)
    blocked_pair_ids: list[str] = Field(default_factory=list)
    finalized: bool = True


class RunManifest(StrictModel):
    schema_version: Literal["question-bank-run-v1"] = "question-bank-run-v1"
    run_id: str
    approach: str
    dataset_fingerprint: str
    configuration_fingerprint: str
    preprocessing_fingerprint: str
    model_fingerprints: dict[str, str] = Field(default_factory=dict)
    seed: int
    record_count: int
    candidate_pair_count: int = 0
    duplicate_pair_count: int = 0
    duplicate_group_count: int = 0
    final_record_count: int = 0
    runtime_seconds: float = Field(ge=0.0)
    peak_rss_mb: float = Field(ge=0.0)
    package_versions: dict[str, str] = Field(default_factory=dict)
    artifact_hashes: dict[str, str] = Field(default_factory=dict)
    created_at: str


__all__ = [
    "AdjudicatedDecision",
    "CandidatePair",
    "CandidateSource",
    "DuplicateGroup",
    "PairEvidence",
    "PreparedRecord",
    "ReviewDecision",
    "ReviewItem",
    "ReviewLabel",
    "RunManifest",
    "SourceRecord",
]
