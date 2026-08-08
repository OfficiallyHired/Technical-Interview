from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from retrieval.dedup.catalog import RecordCatalog
from retrieval.dedup.config import DedupConfig
from retrieval.dedup.embeddings import EmbeddingStore
from retrieval.dedup.index import SemanticIndex
from retrieval.dedup.models import CandidatePair, QuestionRecord
from retrieval.dedup.normalization import (
    length_ratio,
    lexical_cosine,
    pair_id,
    set_jaccard,
    token_jaccard,
)


@dataclass(slots=True)
class _PoolEntry:
    semantic_similarity: float | None = None
    forced_reasons: set[str] | None = None

    def force(self, reason: str) -> None:
        if self.forced_reasons is None:
            self.forced_reasons = set()
        self.forced_reasons.add(reason)


def candidate_heuristic_score(
    *,
    question_cosine: float,
    answer_cosine: float,
    question_lexical: float,
    answer_lexical: float,
    question_token_jaccard: float,
    topic_jaccard: float,
) -> float:
    return (
        0.60 * max(question_cosine, 0.0)
        + 0.15 * question_lexical
        + 0.08 * question_token_jaccard
        + 0.07 * max(answer_cosine, 0.0)
        + 0.05 * answer_lexical
        + 0.05 * topic_jaccard
    )


class DuplicateCandidateGenerator:
    def __init__(
        self,
        catalog: RecordCatalog,
        embeddings: EmbeddingStore,
        config: DedupConfig,
        persistent_index: SemanticIndex,
        temporary_index_factory: Callable[[], SemanticIndex],
    ) -> None:
        self.catalog = catalog
        self.embeddings = embeddings
        self.config = config
        self.persistent_index = persistent_index
        self.temporary_index_factory = temporary_index_factory

    def generate(self, batch_id: str) -> list[CandidatePair]:
        staged = self.catalog.records_for_batch(batch_id)
        if not staged:
            return []
        self.embeddings.get_or_encode(staged)
        staged = self.catalog.records_for_batch(batch_id)
        question_vectors = self.embeddings.vectors(staged)

        pool: dict[tuple[str, str], _PoolEntry] = {}
        self._add_semantic_existing(pool, staged, question_vectors)
        self._add_semantic_within_batch(pool, staged, question_vectors)
        self._add_lexical_and_exact(pool, staged)

        all_ids = {record_id for pair in pool for record_id in pair}
        records = self.catalog.records_by_ids(all_ids)
        pairs: list[CandidatePair] = []
        for (left_id, right_id), entry in pool.items():
            left = records[left_id]
            right = records[right_id]
            pairs.append(self._score_pair(left, right, batch_id, entry))
        pairs.sort(
            key=lambda pair: (
                pair.forced_reason is None,
                -pair.score,
                pair.pair_id,
            )
        )
        for rank, pair in enumerate(pairs, start=1):
            pair.rank = rank
        self.catalog.save_candidates(pairs)
        self.catalog.connection.execute(
            "UPDATE batches SET state = 'review' WHERE batch_id = ?", (batch_id,)
        )
        self.catalog.connection.commit()
        return pairs

    @staticmethod
    def _entry(
        pool: dict[tuple[str, str], _PoolEntry],
        first_id: str,
        second_id: str,
    ) -> _PoolEntry:
        if first_id == second_id:
            raise ValueError("A candidate cannot compare a record with itself")
        key = tuple(sorted((first_id, second_id)))
        return pool.setdefault(key, _PoolEntry())

    def _add_semantic_existing(
        self,
        pool: dict[tuple[str, str], _PoolEntry],
        staged: Sequence[QuestionRecord],
        vectors: np.ndarray,
    ) -> None:
        if self.persistent_index.size == 0:
            return
        keys, distances = self.persistent_index.search(
            vectors, self.config.semantic_neighbours
        )
        key_records = self.catalog.records_by_vector_keys(keys.ravel().tolist())
        for row, record in enumerate(staged):
            for key, distance in zip(keys[row], distances[row], strict=True):
                neighbour = key_records.get(int(key))
                if neighbour is None or neighbour.id == record.id:
                    continue
                entry = self._entry(pool, record.id, neighbour.id)
                similarity = 1.0 - float(distance)
                entry.semantic_similarity = max(
                    similarity, entry.semantic_similarity or -1.0
                )

    def _add_semantic_within_batch(
        self,
        pool: dict[tuple[str, str], _PoolEntry],
        staged: Sequence[QuestionRecord],
        vectors: np.ndarray,
    ) -> None:
        index = self.temporary_index_factory()
        index.add([record.vector_key for record in staged], vectors)
        keys, distances = index.search(
            vectors, min(self.config.semantic_neighbours + 1, len(staged))
        )
        key_records = {record.vector_key: record for record in staged}
        for row, record in enumerate(staged):
            for key, distance in zip(keys[row], distances[row], strict=True):
                neighbour = key_records.get(int(key))
                if neighbour is None or neighbour.id == record.id:
                    continue
                entry = self._entry(pool, record.id, neighbour.id)
                similarity = 1.0 - float(distance)
                entry.semantic_similarity = max(
                    similarity, entry.semantic_similarity or -1.0
                )

    def _add_lexical_and_exact(
        self,
        pool: dict[tuple[str, str], _PoolEntry],
        staged: Sequence[QuestionRecord],
    ) -> None:
        for record in staged:
            for neighbour_id in self.catalog.lexical_neighbours(
                record, limit=self.config.lexical_neighbours
            ):
                self._entry(pool, record.id, neighbour_id)
            for neighbour_id in self.catalog.exact_neighbours(
                record, hash_column="question_hash"
            ):
                self._entry(pool, record.id, neighbour_id).force(
                    "exact_normalized_question"
                )
            for neighbour_id in self.catalog.exact_neighbours(
                record, hash_column="answer_hash"
            ):
                self._entry(pool, record.id, neighbour_id).force(
                    "exact_normalized_answer"
                )

    def _score_pair(
        self,
        left: QuestionRecord,
        right: QuestionRecord,
        batch_id: str,
        entry: _PoolEntry,
    ) -> CandidatePair:
        question_cosine = float(
            np.dot(
                self.embeddings.vector(left),
                self.embeddings.vector(right),
            )
        )
        answer_cosine = float(
            np.dot(
                self.embeddings.vector(left, answer=True),
                self.embeddings.vector(right, answer=True),
            )
        )
        question_lexical = lexical_cosine(left.question, right.question)
        answer_lexical = lexical_cosine(
            left.answer[: self.config.answer_prefix_chars],
            right.answer[: self.config.answer_prefix_chars],
        )
        token_score = token_jaccard(left.question, right.question)
        topic_score = set_jaccard(left.topics, right.topics)
        ancestor_score = set_jaccard(left.ancestors, right.ancestors)
        primary_same = float(
            bool(left.primary_topic) and left.primary_topic == right.primary_topic
        )
        same_source = float(
            bool(left.source_url) and left.source_url == right.source_url
        )
        ratio = length_ratio(left.question, right.question)
        score = candidate_heuristic_score(
            question_cosine=question_cosine,
            answer_cosine=answer_cosine,
            question_lexical=question_lexical,
            answer_lexical=answer_lexical,
            question_token_jaccard=token_score,
            topic_jaccard=topic_score,
        )
        reasons = sorted(entry.forced_reasons or ())
        scope = (
            "new_to_new"
            if left.batch_id == batch_id and right.batch_id == batch_id
            else "new_to_existing"
        )
        left_id, right_id = sorted((left.id, right.id))
        return CandidatePair(
            pair_id=pair_id(left_id, right_id),
            batch_id=batch_id,
            left_id=left_id,
            right_id=right_id,
            scope=scope,
            question_cosine=round(question_cosine, 6),
            answer_cosine=round(answer_cosine, 6),
            question_lexical_similarity=round(question_lexical, 6),
            answer_lexical_similarity=round(answer_lexical, 6),
            token_jaccard=round(token_score, 6),
            primary_topic_same=primary_same,
            topic_jaccard=round(topic_score, 6),
            ancestor_jaccard=round(ancestor_score, 6),
            same_source=same_source,
            question_length_ratio=round(ratio, 6),
            score=round(score, 6),
            forced_reason=",".join(reasons) if reasons else None,
        )
