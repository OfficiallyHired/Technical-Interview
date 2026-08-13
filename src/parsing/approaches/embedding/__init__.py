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

    def vectors(self, texts: list[str]) -> np.ndarray:
        if self._cache is None:
            self._cache = VectorCache(self.settings)
        return self._cache.embed(
            texts, lambda: self.embeddings or build_embeddings(self.settings)
        )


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
        query = self.vectors(topics)
        index = self.vectors(skills)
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
