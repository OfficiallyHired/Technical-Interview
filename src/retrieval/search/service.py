from __future__ import annotations

import threading
import time
from collections.abc import Sequence

import numpy as np

from core import (
    CandidateProfile,
    RetrievalResponse,
    RetrievalStatus,
    RetrievedQuestion,
    SeniorityLevel,
)
from knowledge import load_ontology
from retrieval.search.builder import current_generation, verify_generation
from retrieval.search.catalog import SearchCatalog
from retrieval.search.config import SearchPaths, SearchSettings
from retrieval.search.encoders import (
    RetrievalEncoder,
    SentenceTransformerRetrievalEncoder,
)
from retrieval.search.intents import RetrievalIntent, build_intents
from retrieval.search.models import QuestionDocument
from retrieval.search.ranking import (
    RankedCandidate,
    combine_score,
    reciprocal_rank_fusion,
    select_portfolio,
    seniority_compatible,
    suitability,
)
from retrieval.search.reranker import CrossEncoderReranker, RelevanceReranker
from retrieval.search.vector import ExactMatrixSearch, VectorSearchBackend


class RetrievalService:
    def __init__(
        self,
        *,
        settings: SearchSettings | None = None,
        encoder: RetrievalEncoder | None = None,
        reranker: RelevanceReranker | None = None,
        warmup: bool = True,
    ) -> None:
        self.settings = settings or SearchSettings()
        try:
            import torch

            torch.set_num_threads(self.settings.model_threads)
        except ImportError:
            pass
        paths = SearchPaths(self.settings.state_dir.resolve())
        self.generation_path = current_generation(paths)
        self.manifest = verify_generation(
            self.generation_path, expected_settings=self.settings
        )
        self.catalog = SearchCatalog(self.generation_path / "catalog.sqlite3")
        self.documents = self.catalog.documents()
        self.by_id = {document.id: document for document in self.documents}
        self.ids_by_seniority: dict[str, frozenset[str]] = {
            level.value: frozenset(
                document.id
                for document in self.documents
                if level.value in document.seniority
            )
            for level in SeniorityLevel
        }
        self.embeddings = np.asarray(
            np.load(
                self.generation_path / "question_embeddings.npy",
                allow_pickle=False,
            ),
            dtype=np.float32,
        )
        self.vector_backend: VectorSearchBackend = ExactMatrixSearch(
            [document.id for document in self.documents], self.embeddings
        )
        self.encoder = encoder or SentenceTransformerRetrievalEncoder(
            self.settings.embedding_model,
            dimension=self.settings.embedding_dimension,
            batch_size=self.settings.embedding_batch_size,
        )
        self.reranker = reranker or CrossEncoderReranker(
            self.settings.reranker_model,
            batch_size=self.settings.reranker_batch_size,
        )
        self.graph = load_ontology()
        self._inference_lock = threading.Lock()
        if warmup:
            self._warmup()

    def _warmup(self) -> None:
        with self._inference_lock:
            self.encoder.encode_queries(["Interview question about machine learning."])
            if self.settings.enable_reranker:
                self.reranker.score(
                    [("Interview question about Python.", "What is Python?")]
                )

    def close(self) -> None:
        self.catalog.close()

    def status(self) -> RetrievalStatus:
        return RetrievalStatus(
            ready=True,
            corpus_generation=self.manifest.generation,
            corpus_fingerprint=self.manifest.corpus_fingerprint,
            question_count=self.manifest.record_count,
            embedding_model=self.manifest.embedding_model,
            reranker_model=self.manifest.reranker_model,
            manifest_verified=True,
            detail="ready",
        )

    def _topic_preference(
        self, intent: RetrievalIntent, document: QuestionDocument
    ) -> float:
        explicit_nodes = {
            node_id
            for node_id, weight in intent.weighted_topics.items()
            if 0.89 <= weight < 1.0
        }
        specializations = (
            self.graph.specializations_of(intent.node_id)
            if intent.node_id and intent.node_id in self.graph
            else frozenset()
        )
        if document.primary_topic in explicit_nodes:
            return 4.0
        if explicit_nodes.intersection(document.topics):
            return 3.5
        if intent.node_id and document.primary_topic == intent.node_id:
            return 3.0
        if document.primary_topic in specializations:
            return 2.0
        if intent.node_id and intent.node_id in document.topics:
            return 1.0
        return 0.0

    def _rank(self, intents: Sequence[RetrievalIntent]) -> list[list[RankedCandidate]]:
        with self._inference_lock:
            query_vectors = self.encoder.encode_queries([intent.text for intent in intents])
            target = next(
                (
                    intent.target_seniority
                    for intent in intents
                    if intent.target_seniority is not None
                ),
                None,
            )
            allowed_ids = (
                self.ids_by_seniority[target.value] if target is not None else None
            )
            dense_rankings = self.vector_backend.search(
                query_vectors,
                self.settings.dense_candidates,
                allowed_ids=allowed_ids,
            )
            fused_groups: list[list[tuple[str, float]]] = []
            for intent, dense in zip(intents, dense_rankings, strict=True):
                metadata = self.catalog.metadata_search(
                    intent.weighted_topics,
                    intent.fallback_ancestors,
                    self.settings.metadata_candidates,
                    seniority=(
                        intent.target_seniority.value
                        if intent.target_seniority is not None
                        else None
                    ),
                )
                lexical = self.catalog.lexical_search(
                    f"{intent.text} {' '.join(intent.weighted_topics)}",
                    self.settings.lexical_candidates,
                    seniority=(
                        intent.target_seniority.value
                        if intent.target_seniority is not None
                        else None
                    ),
                )
                fused_scores = reciprocal_rank_fusion(
                    (
                        (metadata, self.settings.metadata_weight),
                        (lexical, self.settings.lexical_weight),
                        (dense, self.settings.dense_weight),
                    ),
                    k=self.settings.rrf_k,
                )
                ordered = sorted(
                    fused_scores.items(), key=lambda item: (-item[1], item[0])
                )
                if intent.is_gap:
                    ordered = [
                        item
                        for item in ordered
                        if self.by_id[item[0]].question_type.value == "foundation"
                    ]
                    focus_nodes = (
                        {intent.node_id}
                        if intent.node_id is not None
                        else set(intent.weighted_topics)
                    )
                    direct = [
                        item
                        for item in ordered
                        if self.by_id[item[0]].primary_topic in focus_nodes
                        or bool(
                            set(self.by_id[item[0]].topics).intersection(
                                focus_nodes
                            )
                        )
                    ]
                    if direct:
                        ordered = direct
                shortlist: list[tuple[str, float]] = []
                if not intent.is_gap:
                    explicit_nodes = {
                        node_id: 1.0
                        for node_id, weight in intent.weighted_topics.items()
                        if 0.89 <= weight < 1.0
                    }
                    # A broad focus can have enough exact-topic records to fill
                    # all 40 metadata slots. Reserve a few records for ontology
                    # nodes explicitly named in the full requirement so details
                    # such as "regression and tree ensembles" are not lost.
                    targeted = (
                        self.catalog.metadata_search(
                            explicit_nodes,
                            {},
                            max(8, self.settings.rerank_candidates),
                            seniority=(
                                intent.target_seniority.value
                                if intent.target_seniority is not None
                                else None
                            ),
                        )
                        if explicit_nodes
                        else []
                    )
                    metadata_by_preference = sorted(
                        [*targeted, *metadata],
                        key=lambda hit: (
                            -self._topic_preference(intent, self.by_id[hit.question_id]),
                            -hit.score,
                            hit.question_id,
                        ),
                    )
                    reserve = min(3, self.settings.rerank_candidates)
                    seeded_ids: set[str] = set()
                    for hit in metadata_by_preference:
                        if hit.question_id in seeded_ids:
                            continue
                        if self._topic_preference(intent, self.by_id[hit.question_id]) <= 0:
                            continue
                        shortlist.append(
                            (hit.question_id, fused_scores.get(hit.question_id, 0.0))
                        )
                        seeded_ids.add(hit.question_id)
                        if len(shortlist) == reserve:
                            break
                seen = {identifier for identifier, _score in shortlist}
                for item in ordered:
                    if item[0] in seen:
                        continue
                    shortlist.append(item)
                    seen.add(item[0])
                    if len(shortlist) == self.settings.rerank_candidates:
                        break
                fused_groups.append(shortlist)

            pairs: list[tuple[str, str]] = []
            locations: list[tuple[int, str, float]] = []
            for group_index, (intent, group) in enumerate(
                zip(intents, fused_groups, strict=True)
            ):
                for identifier, fused_value in group:
                    pairs.append((intent.text, self.by_id[identifier].question))
                    locations.append((group_index, identifier, fused_value))
            logits = (
                self.reranker.score(pairs)
                if self.settings.enable_reranker
                else np.zeros((len(pairs),), dtype=np.float32)
            )

        groups: list[list[RankedCandidate]] = [[] for _ in intents]
        for (group_index, identifier, fused_value), logit in zip(
            locations, logits, strict=True
        ):
            intent = intents[group_index]
            document = self.by_id[identifier]
            if not seniority_compatible(intent, document):
                continue
            fit = suitability(intent, document)
            if self.settings.enable_reranker:
                reranker_score, final = combine_score(float(logit), fused_value, fit)
            else:
                reranker_score = 0.0
                final = 0.85 * fused_value + 0.15 * fit
            groups[group_index].append(
                RankedCandidate(
                    intent=intent,
                    document=document,
                    fused_score=fused_value,
                    reranker_score=reranker_score,
                    suitability=fit,
                    final_score=final,
                )
            )
        for ranked_group in groups:
            if not ranked_group:
                continue
            intent = ranked_group[0].intent
            ranked_group.sort(
                key=lambda candidate: (
                    -self._topic_preference(intent, candidate.document),
                    -candidate.final_score,
                    candidate.document.id,
                )
            )
        return groups

    def evaluation_rankings(
        self,
        profile: CandidateProfile,
        *,
        mode: str,
        limit: int = 40,
    ) -> dict[int, list[str]]:
        intents = build_intents(profile, self.graph)
        if mode == "hybrid_rerank":
            return {
                intent.position: [candidate.document.id for candidate in group[:limit]]
                for intent, group in zip(intents, self._rank(intents), strict=True)
            }
        if mode not in {"metadata", "bm25", "dense", "hybrid"}:
            raise ValueError(f"Unknown evaluation mode: {mode}")
        with self._inference_lock:
            query_vectors = self.encoder.encode_queries([intent.text for intent in intents])
            target = profile.jd_requirements.seniority_level
            allowed_ids = (
                self.ids_by_seniority[target.value] if target is not None else None
            )
            dense_groups = self.vector_backend.search(
                query_vectors,
                max(limit, 40),
                allowed_ids=allowed_ids,
            )
        results: dict[int, list[str]] = {}
        for intent, dense in zip(intents, dense_groups, strict=True):
            metadata = self.catalog.metadata_search(
                intent.weighted_topics,
                intent.fallback_ancestors,
                max(limit, 40),
                seniority=(
                    intent.target_seniority.value
                    if intent.target_seniority is not None
                    else None
                ),
            )
            lexical = self.catalog.lexical_search(
                f"{intent.text} {' '.join(intent.weighted_topics)}",
                max(limit, 40),
                seniority=(
                    intent.target_seniority.value
                    if intent.target_seniority is not None
                    else None
                ),
            )
            if mode == "metadata":
                identifiers = [hit.question_id for hit in metadata]
            elif mode == "bm25":
                identifiers = [hit.question_id for hit in lexical]
            elif mode == "dense":
                identifiers = [hit.question_id for hit in dense]
            else:
                fused = reciprocal_rank_fusion(
                    (
                        (metadata, self.settings.metadata_weight),
                        (lexical, self.settings.lexical_weight),
                        (dense, self.settings.dense_weight),
                    ),
                    k=self.settings.rrf_k,
                )
                identifiers = [
                    identifier
                    for identifier, _score in sorted(
                        fused.items(), key=lambda item: (-item[1], item[0])
                    )
                ]
            results[intent.position] = identifiers[:limit]
        return results

    def retrieve(self, profile: CandidateProfile, *, limit: int | None = None) -> RetrievalResponse:
        started = time.perf_counter()
        requested = limit if limit is not None else self.settings.default_limit
        requested = min(max(requested, 1), self.settings.max_limit)
        intents = build_intents(profile, self.graph)
        groups = self._rank(intents) if intents else []
        selected, _ = select_portfolio(
            groups,
            self.embeddings,
            limit=requested,
            duplicate_threshold=self.settings.semantic_duplicate_threshold,
        )
        covered_positions = {
            intent.position for item in selected for intent in item.intents
        }
        questions: list[RetrievedQuestion] = []
        for rank, item in enumerate(selected, start=1):
            document = item.candidate.document
            sources = list(dict.fromkeys(intent.source for intent in item.intents))
            topics = list(dict.fromkeys(intent.topic for intent in item.intents))
            source_name = item.candidate.intent.source.value.replace("_requirement", "")
            direct = (
                document.primary_topic in item.candidate.intent.weighted_topics
                or bool(
                    set(document.topics).intersection(
                        item.candidate.intent.weighted_topics
                    )
                )
            )
            relationship = "directly tagged" if direct else "semantically matched"
            level = (
                f", {item.candidate.intent.target_seniority.value}-appropriate"
                if item.candidate.intent.target_seniority is not None
                else ""
            )
            questions.append(
                RetrievedQuestion(
                    rank=rank,
                    id=document.id,
                    question=document.question,
                    answer=document.answer,
                    primary_topic=document.primary_topic,
                    topics=list(document.topics),
                    seniority=[SeniorityLevel(level) for level in document.seniority],
                    matched_focus_topics=topics,
                    focus_sources=sources,
                    selection_reason=(
                        f"Selected for the {source_name} {item.candidate.intent.topic} "
                        f"focus; {relationship}{level}, and ranked highly by hybrid retrieval."
                    ),
                    source_title=document.source_title,
                    source_url=document.source_url,
                )
            )
        covered = [
            intent.topic for intent in intents if intent.position in covered_positions
        ]
        uncovered = [
            intent.topic for intent in intents if intent.position not in covered_positions
        ]
        elapsed = (time.perf_counter() - started) * 1000
        return RetrievalResponse(
            corpus_generation=self.manifest.generation,
            corpus_fingerprint=self.manifest.corpus_fingerprint,
            questions=questions,
            covered_focus_topics=covered,
            uncovered_focus_topics=uncovered,
            retrieval_time_ms=round(elapsed, 3),
        )


__all__ = ["RetrievalService"]
