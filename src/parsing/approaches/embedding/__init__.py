"""Embedding cosine similarity -- the baseline this project exists to argue against.

Two variants, because the interesting failures are different.

`EmbeddingApproach` embeds each requirement and each CV skill and takes the best cosine
per requirement. This is the standard neural approach to CV/JD matching and the method
the graph rewrite replaced. It fixes what BM25 cannot: "PyTorch" and "deep learning"
share no tokens but sit close in vector space, so the vocabulary problem largely goes
away.

What does not go away is symmetry. Cosine is an inner product of normalised vectors, so
cos(a, b) == cos(b, a) identically -- and every verdict is a threshold on that number.
The engine's central claim is that holding PyTorch should satisfy a Python requirement
while holding Python should not satisfy a PyTorch requirement. No threshold on a
symmetric score can separate those two cases, for any threshold, because the score is
the same number both times. scripts/asymmetry.py measures the consequence over 604 cases.

`DocumentEmbeddingApproach` embeds the whole CV against the whole JD and returns one
cosine. It leaves `statuses` empty on purpose. That is not an unimplemented feature: a
single document-level number cannot be decomposed into per-requirement verdicts, so the
approach is structurally incapable of entering a confusion matrix, and the empty dict is
how the harness records that. It can rank candidates; it can never say why.
"""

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
    """One text per claimed skill, mirroring what the ontology resolver is given.

    The evidence snippet is appended so the embedding sees the same context the resolver
    receives; without it the baseline would be handicapped to bare names.
    """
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
    # Defaults are placeholders; --sweep replaces them with this approach's optimum.
    # Cosine over a modern embedding model rarely drops below ~0.5 for any two English
    # strings, which is precisely why an absolute threshold discriminates so poorly.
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


@dataclass
class DocumentEmbeddingApproach(_CachedEmbedder):
    name: str = "embedding_document"

    def run(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> ApproachResult:
        jd_text = " ".join(
            f"{requirement.text}" for requirement in jd.requirements
        ).strip()
        document = cv_corpus(cv, cv_text).strip()
        if not jd_text or not document:
            return ApproachResult(overall_score=None, statuses={})
        vectors = self.vectors([document, jd_text])
        cosine = float(vectors[0] @ vectors[1])
        # Reported on 0..100 so it is comparable with every other overall_score in the
        # harness. statuses stays empty: see the module docstring.
        return ApproachResult(overall_score=100.0 * cosine, statuses={})


__all__ = ["DocumentEmbeddingApproach", "EmbeddingApproach"]
