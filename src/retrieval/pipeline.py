from __future__ import annotations  # noqa: EXE002

import random
import time

from core import CandidateProfile, RetrievalResult, RetrievalStatus, RetrievedQuestion
from core.config import RetrievalSettings, Settings
from retrieval.database.collections import GenerationManifest
from retrieval.database.repository import QuestionRepository
from retrieval.embedding.embeddings import LocalEmbeddingProvider
from retrieval.search.queries import ProfileQueryBuilder
from retrieval.search.selector import QuestionSelector


def select_interview_questions(
    candidate_skills_with_questions: list[RetrievedQuestion]
    | list[list[RetrievedQuestion]],
    k: int | None = None,
) -> list[RetrievedQuestion]:
    """Pool every retrieved question across all skills and randomly pick ``k`` of them.

    Accepts either the flat retrieval payload (``list[RetrievedQuestion]``) or a per-skill
    grouping (``list[list[RetrievedQuestion]]``) and flattens it either way. Whole
    ``RetrievedQuestion`` objects are sampled, so every attached field (topics, seniority,
    matched_focus_topics, score, ...) rides along untouched.

    ``k`` defaults to ``Settings().interview_question_count`` (3). Sampling is
    non-deterministic (``random.sample``) for high variability across runs; if the pool
    holds fewer than ``k``, all of it is returned.
    """
    pool: list[RetrievedQuestion] = []
    for item in candidate_skills_with_questions:
        pool.extend(item) if isinstance(item, list) else pool.append(item)

    if k is None:
        k = Settings().interview_question_count
    return random.sample(pool, min(k, len(pool)))


class RetrievalPipeline:
    """Coordinates borrowed retrieval dependencies; it owns no process resources."""

    def __init__(
        self,
        settings: RetrievalSettings,
        manifest: GenerationManifest,
        embeddings: LocalEmbeddingProvider,
        repository: QuestionRepository,
        *,
        query_builder: ProfileQueryBuilder | None = None,
        selector: QuestionSelector | None = None,
    ) -> None:
        self.settings = settings
        self.manifest = manifest
        self.embeddings = embeddings
        self.repository = repository
        self.query_builder = query_builder or ProfileQueryBuilder()
        self.selector = selector or QuestionSelector()

    def retrieve(self, profile: CandidateProfile, *, limit: int) -> RetrievalResult:
        started = time.perf_counter()
        intents = self.query_builder.build(profile)
        if not intents:
            return RetrievalResult(
                corpus_generation=self.manifest.collection_name,
                corpus_fingerprint=self.manifest.corpus_fingerprint,
                retrieval_time_ms=(time.perf_counter() - started) * 1000.0,
            )
        vectors = self.embeddings.encode_queries([intent.query for intent in intents])
        alpha = self.manifest.deployment_alpha
        if alpha is None:
            raise RuntimeError("Active generation has no deployment alpha")
        candidate_count = max(self.settings.candidate_count, limit)
        groups = [
            self.repository.hybrid_search(
                query=intent.query,
                vector=vector.tolist(),
                seniority=(
                    intent.target_seniority.value
                    if intent.target_seniority is not None
                    else None
                ),
                limit=candidate_count,
                alpha=alpha,
            )
            for intent, vector in zip(intents, vectors, strict=True)
        ]
        questions, covered, uncovered = self.selector.select(
            intents, groups, limit=limit
        )
        return RetrievalResult(
            corpus_generation=self.manifest.collection_name,
            corpus_fingerprint=self.manifest.corpus_fingerprint,
            questions=questions,
            covered_focus_topics=covered,
            uncovered_focus_topics=uncovered,
            retrieval_time_ms=(time.perf_counter() - started) * 1000.0,
        )

    def status(self, *, ready: bool = True, detail: str = "") -> RetrievalStatus:
        return RetrievalStatus(
            ready=ready,
            corpus_generation=self.manifest.collection_name,
            corpus_fingerprint=self.manifest.corpus_fingerprint,
            question_count=self.manifest.record_count,
            model_spec=self.manifest.model_spec,
            embedding_model=self.manifest.model_id,
            model_revision=self.manifest.model_revision,
            embedding_dimension=self.manifest.embedding_dimension,
            deployment_alpha=self.manifest.deployment_alpha,
            manifest_verified=ready,
            detail=detail,
        )


__all__ = ["RetrievalPipeline"]
