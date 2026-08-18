from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core import (
    CVAnalysis,
    EmbeddingBackend,
    JDRequirements,
    Settings,
    build_embeddings,
    get_settings,
)
from parsing.alignment.fallback import cv_corpus
from parsing.approaches._cache import VectorCache
from parsing.approaches._text import requirement_text
from parsing.approaches.base import ApproachResult
from parsing.approaches.scoring import statuses_to_result, threshold_status


def _skill_texts(cv: CVAnalysis) -> list[str]:
    texts = [f"{skill.name}. {skill.evidence_snippet}".strip() for skill in cv.skills]
    texts += [
        technology
        for project in cv.projects
        for technology in project.technologies
        if technology.strip()
    ]
    return [text for text in texts if text.strip()]


@dataclass
class _CachedEmbedder:
    settings: Settings = field(default_factory=get_settings)
    embeddings: EmbeddingBackend | None = None
    _cache: VectorCache | None = field(default=None, init=False, repr=False)
    _backend: EmbeddingBackend | None = field(default=None, init=False, repr=False)

    def vectors(self, texts: list[str]) -> np.ndarray:
        if self._cache is None:
            self._cache = VectorCache(self.settings)
        if self._backend is None:
            # Resolved once and reused: a backend that falls back to a standby records
            # that switch in itself, so rebuilding it per call would let one call be
            # served by the standby and the next by the primary, and their vectors do
            # not share a space.
            self._backend = self.embeddings or build_embeddings(self.settings)
        backend = self._backend
        return self._cache.embed(texts, lambda: backend)


@dataclass
class EmbeddingApproach(_CachedEmbedder):
    name: str = "embedding"
    matched_at: float = 0.80
    partial_at: float = 0.65

    def raw_scores(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> dict[str, float]:
        topics = [requirement_text(requirement) for requirement in jd.requirements]
        skills = _skill_texts(cv)
        if not skills:
            return dict.fromkeys(topics, 0.0)
        # Vectors arrive L2-normalised from the backend, so the inner product is cosine.
        # Both sides are embedded in ONE call so they cannot come from different models:
        # a cached side can be served from a model that is no longer live (the backend
        # is never called, so a dead primary is never discovered) while the uncached
        # side falls back to the standby, and cosine across two spaces is meaningless.
        both = self.vectors([*topics, *skills])
        query, index = both[: len(topics)], both[len(topics) :]
        if query.shape[1] != index.shape[1]:
            msg = (
                f"requirement vectors are {query.shape[1]}-d but skill vectors are "
                f"{index.shape[1]}-d: the two sides came from different embedding "
                f"models and cosine between them is meaningless"
            )
            raise ValueError(msg)
        best = (query @ index.T).max(axis=1)
        return {topic: float(score) for topic, score in zip(topics, best, strict=True)}

    def run(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> ApproachResult:
        statuses = {
            topic: threshold_status(score, self.matched_at, self.partial_at)
            for topic, score in self.raw_scores(cv, jd, cv_text).items()
        }
        return statuses_to_result(statuses, jd)


__all__ = ["EmbeddingApproach"]
