"""Map free-text skill names onto ontology nodes.

This is the one place embeddings survive in the alignment stage, and it is deliberately
narrowed. The old scorer asked cosine an impossible question -- "does this five-line
requirement describe this five-line CV bullet?" -- and no threshold could split the
answer classes. Here cosine is asked a far easier one: "is this short surface form the
name of node X?", and only after an exact alias index has already answered for most
inputs.

The cascade, most to least trustworthy::

    1. exact lexical      variant index built from labels + aliases    deterministic
    2. framing-stripped   same index, after "experience with" etc.     deterministic
    3. containment        longest indexed alias inside the surface     deterministic
    4. embedding          cosine, gated by BOTH threshold and margin   fallible
    5. unresolved         recorded, logged, handled by a capped path   honest

Steps 1-3 cover the large majority of real input and cannot be wrong: the loader has
already proven no surface form claims two nodes. Step 4 exists for the tail, and its
margin gate is what keeps it from guessing -- see `_resolve_by_embedding`.

Unresolved is a first-class outcome, never a silent degradation. Every one is logged
with a stable prefix so the curation backlog can be harvested straight from the logs;
that log is how the ontology grows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from core import EmbeddingBackend, ResolutionMethod, Settings, SkillCategory, get_settings
from knowledge.graph import NodeId, SkillGraph
from knowledge.node_embeddings import build_node_vectors
from knowledge.normalization import normalize, variants
from logs.logger import get_logger

logger = get_logger("ontology")

# Words JD and CV writers wrap around a skill name. `analyze_jd` already tries to strip
# these into `JDRequirement.topic`, but it is an LLM and will not always succeed, so the
# resolver takes a second pass rather than losing the term to the fallback path.
_FRAMING = re.compile(
    r"""^(?:
        (?:strong|solid|deep|proven|extensive|excellent|good|hands[\s-]?on|practical)\s+
      | (?:experience|expertise|proficiency|familiarity|knowledge|background|skills?)\s+
        (?:with|in|of|using)?\s*
      | (?:working|hands[\s-]?on)\s+(?:with|knowledge\s+of)\s+
      | (?:demonstrated|understanding\s+of|ability\s+to\s+use)\s+
      | \d+\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience\s+)?(?:with|in|using)?\s*
    )+""",
    re.IGNORECASE | re.VERBOSE,
)
_TRAILING = re.compile(
    r"\s+(?:experience|skills?|expertise|knowledge|proficiency|frameworks?|libraries)$",
    re.IGNORECASE,
)

# Aliases shorter than this are not searched for inside longer strings: "py" or "ml"
# appear inside unrelated words and would produce confident nonsense.
_MIN_CONTAINMENT_LENGTH = 4


@dataclass(frozen=True, slots=True)
class Resolution:
    """The outcome of one lookup, carrying enough to explain itself downstream."""

    surface: str
    node_id: NodeId | None
    method: ResolutionMethod
    score: float | None = None
    runner_up: NodeId | None = None

    @property
    def resolved(self) -> bool:
        return self.node_id is not None


def _strip_framing(surface: str) -> str:
    return _TRAILING.sub("", _FRAMING.sub("", surface)).strip(" .,;:-")


def _finalize(
    results: list[Resolution | None],
    requests: list[tuple[str, SkillCategory | None, str]],
) -> list[Resolution]:
    """Guarantee one result per request, in order.

    Callers zip this against their inputs, so a dropped entry would shift every
    subsequent skill onto the wrong requirement. Any gap becomes UNRESOLVED rather
    than a shorter list.
    """
    return [
        found if found is not None else Resolution(requests[position][0], None, ResolutionMethod.UNRESOLVED)
        for position, found in enumerate(results)
    ]


class Resolver:
    """Immutable lookup over one ontology. Safe to build once and share."""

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

    # -- lexical layer ------------------------------------------------------

    @cached_property
    def _index(self) -> dict[str, NodeId]:
        """variant -> node id. Unambiguous by construction: `loader` proved it."""
        index: dict[str, NodeId] = {}
        for node_id in self._graph.node_ids:
            node = self._graph.node(node_id)
            for surface in (node.label, *node.aliases):
                for variant in variants(surface):
                    index[variant] = node_id
        return index

    @cached_property
    def _containment_terms(self) -> tuple[tuple[str, NodeId], ...]:
        """Indexed surfaces long enough to search for inside a larger string.

        Longest first, so "pytorch lightning" wins over "pytorch" when both appear.
        """
        terms = [
            (variant, node_id)
            for variant, node_id in self._index.items()
            if len(variant) >= _MIN_CONTAINMENT_LENGTH
        ]
        terms.sort(key=lambda pair: len(pair[0]), reverse=True)
        return tuple(terms)

    def _lookup(self, surface: str) -> NodeId | None:
        for variant in variants(surface):
            found = self._index.get(variant)
            if found is not None:
                return found
        return None

    def _lookup_contained(self, surface: str) -> NodeId | None:
        haystack = normalize(surface)
        for term, node_id in self._containment_terms:
            # Whole-token only: "rust" must not match inside "trustworthy".
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", haystack):
                return node_id
        return None

    # -- embedding layer ----------------------------------------------------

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

        # Both sides are L2-normalized by core.embeddings, so a dot product is cosine.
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

        # Two independent gates. The threshold asks "is this close at all"; the margin
        # asks "did the embedder actually pick this node over the alternatives". The
        # second is the one that matters -- arbitrary English strings score ~0.7+
        # against each other, so a lone absolute cut concedes almost nothing.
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

        return Resolution(
            surface, best_id, ResolutionMethod.EMBEDDING, best, runner_up
        )

    # -- public API ---------------------------------------------------------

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
        """Resolve a batch, embedding the leftovers in a single call.

        Batching matters: a profile resolves ~20 requirements plus ~30 skills, and one
        embedding round-trip per term would dominate the pipeline's latency.
        """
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

        # Build the node matrix first. It is the expensive side (one vector per node)
        # and it is what the queries are compared against -- if it cannot be built,
        # embedding the queries would be wasted work.
        self._node_vectors()

        queries = [
            f"{requests[position][0]} {requests[position][2]}".strip()
            for position in needs_embedding
        ]
        query_vectors = np.asarray(
            self._embeddings.embed_texts(queries), dtype=np.float64
        )
        for offset, position in enumerate(needs_embedding):
            surface, category_hint, _context = requests[position]
            results[position] = self._resolve_by_embedding(
                surface, query_vectors[offset], category_hint
            )

        return _finalize(results, requests)


__all__ = ["Resolution", "Resolver"]
