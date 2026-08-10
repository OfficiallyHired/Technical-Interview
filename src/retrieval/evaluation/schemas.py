from __future__ import annotations  # noqa: EXE002

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from retrieval.core.exceptions import EvaluationError

ALPHA_GRID = (0.25, 0.50, 0.65, 0.75, 1.00)
# The live product surfaces 1-3 questions per skill, so quality is judged at @5.
# Pool depth stays >= metric depth so every top-5 candidate of every system is graded.
POOL_DEPTH = 15
METRIC_DEPTH = 5
BOOTSTRAP_SAMPLES = 10_000
EVALUATION_SEED = 20260806


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(min_length=1)
    profile_id: str = Field(min_length=1)
    profile_path: str = Field(min_length=1)
    focus_position: int = Field(ge=0)
    split: Literal["dev", "test"]
    skill: str = Field(min_length=1)
    critical_subgroups: list[str] = Field(default_factory=list)


class EncoderCases(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["encoder-cases-v1"] = "encoder-cases-v1"
    split_seed: int = EVALUATION_SEED
    cases: list[EvaluationCase]

    @model_validator(mode="after")
    def validate_design(self) -> EncoderCases:
        query_ids = [case.query_id for case in self.cases]
        if len(query_ids) != len(set(query_ids)):
            raise ValueError("Evaluation query IDs must be unique")
        profile_splits: dict[str, set[str]] = defaultdict(set)
        for case in self.cases:
            profile_splits[case.profile_id].add(case.split)
        leaked = [key for key, splits in profile_splits.items() if len(splits) != 1]
        if leaked:
            raise ValueError(
                "Complete profiles must stay in one split: " + ", ".join(leaked)
            )
        if len(self.cases) < 60 or len(profile_splits) < 12:
            raise ValueError(
                "Encoder selection requires at least 60 queries from 12 profiles"
            )
        if {case.split for case in self.cases} != {"dev", "test"}:
            raise ValueError("Evaluation cases require both dev and test splits")
        profiles_per_split = {
            split: sum(
                next(iter(splits)) == split for splits in profile_splits.values()
            )
            for split in ("dev", "test")
        }
        if profiles_per_split["dev"] != round(len(profile_splits) * 0.40):
            raise ValueError(
                "Evaluation profiles must use the frozen 40% dev / 60% test split"
            )
        cases_per_split = {
            split: sum(case.split == split for case in self.cases)
            for split in ("dev", "test")
        }
        if cases_per_split["dev"] < 20 or cases_per_split["test"] < 30:
            raise ValueError(
                "Evaluation requires at least 20 dev and 30 test focus queries"
            )
        return self


class JudgmentCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: str
    question: str
    answer: str
    relevance: int | None = Field(default=None, ge=0, le=3)
    seniority_appropriate: bool | None = None
    answer_usable: bool | None = None


class JudgmentCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str
    profile_id: str
    split: Literal["dev", "test"]
    domain: str
    focus_source: str
    seniority: str
    query: str
    critical_subgroups: list[str] = Field(default_factory=list)
    candidates: list[JudgmentCandidate]


class EncoderJudgments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["encoder-judgments-v1"] = "encoder-judgments-v1"
    status: Literal["draft", "adjudicated"] = "draft"
    corpus_fingerprint: str
    cases_fingerprint: str
    model_specs_fingerprint: str
    pool_configuration_fingerprint: str
    shuffle_seed: int = EVALUATION_SEED
    second_review_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    weighted_agreement: float | None = Field(default=None, ge=0.0, le=1.0)
    cases: list[JudgmentCase]

    def require_adjudicated(self) -> None:
        if self.status != "adjudicated":
            raise EvaluationError("Encoder judgments are still a draft")
        if self.second_review_fraction < 0.20:
            raise EvaluationError("At least 20% of cases require a second review")
        for case in self.cases:
            for candidate in case.candidates:
                if (
                    candidate.relevance is None
                    or candidate.seniority_appropriate is None
                    or candidate.answer_usable is None
                ):
                    raise EvaluationError(
                        f"Judgment {case.query_id}/{candidate.question_id} is incomplete"
                    )


__all__ = [
    "ALPHA_GRID",
    "BOOTSTRAP_SAMPLES",
    "EVALUATION_SEED",
    "METRIC_DEPTH",
    "POOL_DEPTH",
    "EncoderCases",
    "EncoderJudgments",
    "EvaluationCase",
    "JudgmentCandidate",
    "JudgmentCase",
]
