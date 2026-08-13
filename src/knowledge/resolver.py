from __future__ import annotations

import re
from functools import cached_property

import numpy as np

from core import (
    EmbeddingBackend,
    EmbeddingError,
    NodeId,
    Resolution,
    ResolutionMethod,
    Settings,
    SkillCategory,
    get_settings,
)
from core.schemas.constants import (
    FRAMING_PATTERN,
    FRAMING_WORDS,
    MIN_CONTAINMENT_LENGTH,
    NON_ALNUM_PATTERN,
    TRAILING_PATTERN,
)
from knowledge.graph import SkillGraph
from knowledge.node_embeddings import build_node_vectors
from knowledge.normalization import normalize, query_variants, variants
from logs.logger import get_logger

logger = get_logger("ontology_resolver")


def _strip_framing(surface: str) -> str:
    return TRAILING_PATTERN.sub("", FRAMING_PATTERN.sub("", surface)).strip(" .,;:-")


def _residual_is_framing(haystack: str, match: re.Match[str]) -> bool:
    residual = f"{haystack[: match.start()]} {haystack[match.end() :]}"
    return all(
        word in FRAMING_WORDS or word.isdigit()
        for word in NON_ALNUM_PATTERN.sub(" ", residual).split()
    )


def _finalize(
    results: list[Resolution | None],
    requests: list[tuple[str, SkillCategory | None, str]],
) -> list[Resolution]:
    return [
        found
        if found is not None
        else Resolution(requests[position][0], None, ResolutionMethod.UNRESOLVED)
        for position, found in enumerate(results)
    ]


class Resolver:
    def __init__(
        self,
        graph: SkillGraph,
        embeddings: EmbeddingBackend | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._graph = graph
        self._settings = settings or get_settings()
        self._embeddings = embeddings
        self._vectors: np.ndarray | None = None

    @cached_property
    def _index(self) -> dict[str, NodeId]:
        index: dict[str, NodeId] = {}
        for node_id in self._graph.node_ids:
            node = self._graph.node(node_id)
            for surface in (node.label, *node.aliases):
                for variant in variants(surface):
                    index[variant] = node_id
        return index

    @cached_property
    def _containment_terms(self) -> tuple[tuple[str, NodeId], ...]:
        terms = [
            (variant, node_id)
            for variant, node_id in self._index.items()
            if len(variant) >= MIN_CONTAINMENT_LENGTH
        ]
        terms.sort(key=lambda pair: len(pair[0]), reverse=True)
        return tuple(terms)

    def _lookup(self, surface: str) -> NodeId | None:
        for variant in query_variants(surface):
            found = self._index.get(variant)
            if found is not None:
                return found
        return None

    def _lookup_contained(self, surface: str) -> NodeId | None:
        haystack = normalize(surface)
        for term, node_id in self._containment_terms:
            match = re.search(rf"(?<!\w){re.escape(term)}(?!\w)", haystack)
            if match is not None and _residual_is_framing(haystack, match):
                return node_id
        return None

    def _node_vectors(self) -> np.ndarray | None:
        if self._embeddings is None:
            return None
        if self._vectors is None:
            self._vectors = build_node_vectors(
                self._graph, self._embeddings, self._settings
            )
        return self._vectors

    def _resolve_by_embedding(
        self,
        surface: str,
        query_vector: np.ndarray,
        category_hint: SkillCategory | None,
    ) -> Resolution:
        vectors = self._node_vectors()
        if vectors is None or len(self._graph) == 0:
            return Resolution(surface, None, ResolutionMethod.UNRESOLVED)
        cosines = vectors @ query_vector
        order = np.argsort(cosines)[::-1]
        best_index = int(order[0])
        best = float(cosines[best_index])
        second = float(cosines[int(order[1])]) if len(order) > 1 else 0.0
        best_id = self._graph.node_ids[best_index]
        runner_up = self._graph.node_ids[int(order[1])] if len(order) > 1 else None
        required = self._settings.resolver_accept_threshold
        if (
            category_hint is not None
            and self._graph.node(best_id).category is not category_hint
        ):
            required += self._settings.resolver_cross_category_penalty
        if best < required or (best - second) < self._settings.resolver_margin:
            logger.warning(
                "ontology.unresolved surface=%r best=%s@%.3f runner_up=%s@%.3f "
                "required=%.3f margin=%.3f",
                surface,
                best_id,
                best,
                runner_up,
                second,
                required,
                self._settings.resolver_margin,
            )
            return Resolution(
                surface, None, ResolutionMethod.UNRESOLVED, best, runner_up
            )
        return Resolution(surface, best_id, ResolutionMethod.EMBEDDING, best, runner_up)

    def resolve(
        self,
        surface: str,
        category_hint: SkillCategory | None = None,
        context: str = "",
    ) -> Resolution:
        return self.resolve_many([(surface, category_hint, context)])[0]

    def resolve_many(
        self, requests: list[tuple[str, SkillCategory | None, str]]
    ) -> list[Resolution]:
        results: list[Resolution | None] = [None] * len(requests)
        needs_embedding: list[int] = []
        for position, (surface, _category, _context) in enumerate(requests):
            if not surface.strip():
                results[position] = Resolution(
                    surface, None, ResolutionMethod.UNRESOLVED
                )
                continue
            found = self._lookup(surface)
            if found is not None:
                results[position] = Resolution(surface, found, ResolutionMethod.LEXICAL)
                continue
            stripped = _strip_framing(surface)
            if stripped and stripped != normalize(surface):
                found = self._lookup(stripped)
                if found is not None:
                    results[position] = Resolution(
                        surface, found, ResolutionMethod.LEXICAL
                    )
                    continue
            found = self._lookup_contained(surface)
            if found is not None:
                results[position] = Resolution(
                    surface, found, ResolutionMethod.LEXICAL_SUBSTRING
                )
                continue
            needs_embedding.append(position)
        if not needs_embedding:
            return _finalize(results, requests)
        if self._embeddings is None or not self._settings.enable_embedding_resolution:
            for position in needs_embedding:
                surface = requests[position][0]
                logger.warning(
                    "ontology.unresolved surface=%r method=lexical_only", surface
                )
                results[position] = Resolution(
                    surface, None, ResolutionMethod.UNRESOLVED
                )
            return _finalize(results, requests)
        try:
            self._node_vectors()
            queries = [
                f"{requests[position][0]} {requests[position][2]}".strip()
                for position in needs_embedding
            ]
            query_vectors = np.asarray(
                self._embeddings.embed_texts(queries), dtype=np.float64
            )
        except EmbeddingError as exc:
            logger.warning(
                "embedding backend unavailable (%s); resolving lexically only. "
                "%d surface(s) stay unresolved and take the capped text fallback",
                exc,
                len(needs_embedding),
            )
            for position in needs_embedding:
                results[position] = Resolution(
                    requests[position][0], None, ResolutionMethod.UNRESOLVED
                )
            return _finalize(results, requests)

        for offset, position in enumerate(needs_embedding):
            surface, category_hint, _context = requests[position]
            results[position] = self._resolve_by_embedding(
                surface, query_vectors[offset], category_hint
            )
        return _finalize(results, requests)


__all__ = ["Resolver"]
