from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from core import SeniorityLevel
from retrieval.text import normalize_text


class QuestionType(StrEnum):
    FOUNDATION = "foundation"
    COMPARISON = "comparison"
    PRACTICAL = "practical"
    TROUBLESHOOTING = "troubleshooting"
    DESIGN = "design"
    CONCEPTUAL = "conceptual"


_DESIGN = re.compile(r"\b(design|architect|at scale|trade[- ]?offs?|production)\b", re.I)
_TROUBLESHOOTING = re.compile(r"\b(debug|diagnos|failure|problem|issue|bottleneck)\w*\b", re.I)
_PRACTICAL = re.compile(r"\b(how would you|how do you|implement|handle|use|apply)\b", re.I)
_COMPARISON = re.compile(r"\b(compare|contrast|difference between|differ from)\b", re.I)
_FOUNDATION = re.compile(
    r"^(what (?:is|are)|define|list|name|explain the (?:concept|purpose|term)|"
    r"what is the purpose|what are the main)",
    re.I,
)


def classify_question(question: str) -> QuestionType:
    if _DESIGN.search(question):
        return QuestionType.DESIGN
    if _TROUBLESHOOTING.search(question):
        return QuestionType.TROUBLESHOOTING
    if _COMPARISON.search(question):
        return QuestionType.COMPARISON
    if _FOUNDATION.search(question):
        return QuestionType.FOUNDATION
    if _PRACTICAL.search(question):
        return QuestionType.PRACTICAL
    return QuestionType.CONCEPTUAL


@dataclass(frozen=True, slots=True)
class QuestionDocument:
    id: str
    question: str
    answer: str
    normalized_question: str
    primary_topic: str
    topics: tuple[str, ...]
    ancestors: tuple[str, ...]
    topic_labels: tuple[str, ...]
    seniority: tuple[str, ...]
    source_title: str
    source_url: str
    source_focus: str
    question_type: QuestionType
    raw: dict[str, Any]
    vector_row: int

    @classmethod
    def from_raw(cls, raw: dict[str, Any], vector_row: int) -> QuestionDocument:
        return cls(
            id=str(raw["id"]).strip(),
            question=str(raw["question"]).strip(),
            answer=str(raw["answer"]).strip(),
            normalized_question=normalize_text(str(raw["question"])),
            primary_topic=str(raw.get("primary_topic") or "").strip(),
            topics=tuple(str(value) for value in raw.get("topics") or []),
            ancestors=tuple(str(value) for value in raw.get("ancestors") or []),
            topic_labels=tuple(str(value) for value in raw.get("topic_labels") or []),
            seniority=tuple(str(value) for value in raw.get("seniority") or []),
            source_title=str(raw.get("source_title") or ""),
            source_url=str(raw.get("source_url") or ""),
            source_focus=str(raw.get("source_focus") or ""),
            question_type=classify_question(str(raw["question"])),
            raw=raw,
            vector_row=vector_row,
        )

    @classmethod
    def from_row(cls, row: Any) -> QuestionDocument:
        raw = json.loads(str(row["raw_json"]))
        return cls.from_raw(raw, int(row["vector_row"]))


VALID_SENIORITY = frozenset(level.value for level in SeniorityLevel)


@dataclass(frozen=True, slots=True)
class SearchHit:
    question_id: str
    score: float


__all__ = [
    "QuestionDocument",
    "QuestionType",
    "SearchHit",
    "VALID_SENIORITY",
    "classify_question",
]
