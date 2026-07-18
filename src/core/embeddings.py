from __future__ import annotations

import hashlib
import time
from typing import Protocol, runtime_checkable

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from core.config import Settings, get_settings
from logs.logger import get_logger

logger = get_logger("embeddings")


class EmbeddingError(RuntimeError):
    """The embedding provider could not be reached, or failed every attempt."""


@runtime_checkable
class EmbeddingBackend(Protocol):
    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0.0, 1.0, norms)


def _cache_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class GoogleEmbeddings:
    def __init__(
        self,
        settings: Settings | None = None,
        client: GoogleGenerativeAIEmbeddings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client or GoogleGenerativeAIEmbeddings(
            model=self._settings.embedding_model,
            api_key=self._settings.gemini_api_key,
            task_type="SEMANTIC_SIMILARITY",
        )
        self._cache: dict[str, np.ndarray] = {}

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float64)

        keys = [_cache_key(t) for t in texts]

        # Deduplicate while preserving order: a repeated skill name should not cost
        # a second slot in the request payload.
        pending: dict[str, str] = {
            key: text
            for key, text in zip(keys, texts, strict=True)
            if key not in self._cache
        }

        if pending:
            logger.info(
                "embedding model=%s texts=%d uncached=%d",
                self._settings.embedding_model,
                len(texts),
                len(pending),
            )
            vectors = self._embed_with_retry(list(pending.values()))
            normalized = l2_normalize(np.asarray(vectors, dtype=np.float64))
            for key, row in zip(pending, normalized, strict=True):
                self._cache[key] = row

        return np.vstack([self._cache[key] for key in keys])

    def _embed_with_retry(self, texts: list[str]) -> list[list[float]]:
        last_error: BaseException | None = None

        for attempt in range(1, self._settings.max_retries + 1):
            try:
                return self._client.embed_documents(texts)
            except Exception as exc:  # noqa: BLE001 -- provider errors are not a stable type
                last_error = exc
                logger.warning(
                    "embedding attempt %d/%d failed: %s",
                    attempt,
                    self._settings.max_retries,
                    exc,
                )
                if attempt < self._settings.max_retries:
                    time.sleep(self._settings.retry_base_delay * (2 ** (attempt - 1)))

        msg = (
            f"Embedding {len(texts)} texts with {self._settings.embedding_model!r} "
            f"failed after {self._settings.max_retries} attempts. Last error: "
            f"{last_error}"
        )
        raise EmbeddingError(msg) from last_error
