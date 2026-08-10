from __future__ import annotations  # noqa: EXE002

import time

from core import CandidateProfile, RetrievalResult, RetrievalStatus
from retrieval.core.config import RetrievalSettings
from retrieval.database.collections import GenerationManifest
from retrieval.database.repository import QuestionRepository
from retrieval.embedding.embeddings import LocalEmbeddingProvider
from retrieval.search.queries import ProfileQueryBuilder
from retrieval.search.selector import QuestionSelector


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
