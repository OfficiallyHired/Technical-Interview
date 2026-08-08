from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from core import TopicSource
from retrieval.search.intents import RetrievalIntent
from retrieval.search.models import QuestionDocument, QuestionType, SearchHit

SENIORITY_RANK = {
    "intern": 0,
    "junior": 1,
    "mid": 2,
    "senior": 3,
    "staff": 4,
    "lead": 4,
    "principal": 5,
}


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    intent: RetrievalIntent
    document: QuestionDocument
    fused_score: float
    reranker_score: float
    suitability: float
    final_score: float


@dataclass(slots=True)
class PortfolioItem:
    candidate: RankedCandidate
    intents: list[RetrievalIntent] = field(default_factory=list)


def reciprocal_rank_fusion(
    rankings: Iterable[tuple[list[SearchHit], float]], *, k: int
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for hits, weight in rankings:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.question_id] = scores.get(hit.question_id, 0.0) + weight / (
                k + rank
            )
    if not scores:
        return {}
    maximum = max(scores.values())
    return {identifier: score / maximum for identifier, score in scores.items()}


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def suitability(intent: RetrievalIntent, document: QuestionDocument) -> float:
    score = 0.0
    weighted = set(intent.weighted_topics)
    if document.primary_topic in weighted:
        score += 0.45
    elif weighted.intersection(document.topics):
        score += 0.35
    elif weighted.intersection(document.ancestors):
        score += 0.12
    if intent.target_seniority is not None and document.seniority:
        target_rank = SENIORITY_RANK[intent.target_seniority.value]
        differences = [
            abs(target_rank - SENIORITY_RANK[level])
            for level in document.seniority
            if level in SENIORITY_RANK
        ]
        difference = min(differences, default=5)
        score += 0.30 if difference == 0 else 0.20 if difference == 1 else 0.05
    if intent.source is TopicSource.GAP_REQ and document.question_type is QuestionType.FOUNDATION:
        score += 0.25
    elif intent.source is TopicSource.CLAIMED_ONLY and document.question_type in {
        QuestionType.PRACTICAL,
        QuestionType.TROUBLESHOOTING,
    }:
        score += 0.25
    elif intent.source is TopicSource.PARTIAL_REQ and document.question_type in {
        QuestionType.CONCEPTUAL,
        QuestionType.COMPARISON,
        QuestionType.PRACTICAL,
    }:
        score += 0.20
    else:
        score += 0.10
    return min(score, 1.0)


def seniority_compatible(
    intent: RetrievalIntent, document: QuestionDocument
) -> bool:
    target = intent.target_seniority
    return target is None or target.value in document.seniority


def combine_score(logit: float, fused: float, fit: float) -> tuple[float, float]:
    reranker = sigmoid(logit)
    return reranker, 0.70 * reranker + 0.20 * fused + 0.10 * fit


def select_portfolio(
    candidates_by_intent: list[list[RankedCandidate]],
    embeddings: np.ndarray,
    *,
    limit: int,
    duplicate_threshold: float,
) -> tuple[list[PortfolioItem], list[RetrievalIntent]]:
    if not candidates_by_intent:
        return [], []
    intents = [candidates[0].intent for candidates in candidates_by_intent if candidates]
    selected: list[PortfolioItem] = []
    selected_by_id: dict[str, PortfolioItem] = {}
    normalized: set[str] = set()
    sources: Counter[str] = Counter()
    topic_counts: Counter[int] = Counter()
    types: Counter[QuestionType] = Counter()

    def duplicate(document: QuestionDocument) -> bool:
        if document.normalized_question in normalized:
            return True
        vector = embeddings[document.vector_row]
        return any(
            float(vector @ embeddings[item.candidate.document.vector_row])
            >= duplicate_threshold
            for item in selected
        )

    def add(candidate: RankedCandidate, *, enforce_source: bool) -> bool:
        if not seniority_compatible(candidate.intent, candidate.document):
            return False
        existing = selected_by_id.get(candidate.document.id)
        if existing is not None:
            if candidate.intent not in existing.intents:
                existing.intents.append(candidate.intent)
                topic_counts[candidate.intent.position] += 1
            return True
        source = candidate.document.source_title
        if enforce_source and source and sources[source] >= 2:
            return False
        if duplicate(candidate.document):
            return False
        item = PortfolioItem(candidate=candidate, intents=[candidate.intent])
        selected.append(item)
        selected_by_id[candidate.document.id] = item
        normalized.add(candidate.document.normalized_question)
        sources[source] += 1
        types[candidate.document.question_type] += 1
        topic_counts[candidate.intent.position] += 1
        return True

    ordered_groups = sorted(
        candidates_by_intent,
        key=lambda group: (
            -group[0].intent.priority if group else 0,
            group[0].intent.position if group else 0,
        ),
    )
    for group in ordered_groups:
        if len(selected) >= limit:
            break
        for enforce_source in (True, False):
            if any(add(candidate, enforce_source=enforce_source) for candidate in group):
                break

    def extras(enforce_source: bool) -> None:
        while len(selected) < limit:
            pool: list[tuple[float, RankedCandidate]] = []
            for group in candidates_by_intent:
                for candidate in group:
                    if topic_counts[candidate.intent.position] >= 2:
                        continue
                    diversity = 0.05 if not types[candidate.document.question_type] else 0.0
                    pool.append(
                        (
                            candidate.intent.priority * candidate.final_score + diversity,
                            candidate,
                        )
                    )
            pool.sort(
                key=lambda pair: (
                    -pair[0],
                    -pair[1].intent.priority,
                    -pair[1].final_score,
                    pair[1].document.id,
                )
            )
            added = False
            for _score, candidate in pool:
                before = len(selected)
                if add(candidate, enforce_source=enforce_source) and len(selected) > before:
                    added = True
                    break
            if not added:
                return

    extras(True)
    if len(selected) < limit:
        extras(False)
    covered_positions = {
        intent.position for item in selected for intent in item.intents
    }
    uncovered = [intent for intent in intents if intent.position not in covered_positions]
    return selected, uncovered


__all__ = [
    "PortfolioItem",
    "RankedCandidate",
    "combine_score",
    "reciprocal_rank_fusion",
    "select_portfolio",
    "seniority_compatible",
    "suitability",
]
