from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from core.config import Settings, get_settings
from evaluation.logger import get_logger

logger = get_logger("embeddings")


class EmbeddingError(RuntimeError):
    pass


@runtime_checkable
class EmbeddingBackend(Protocol):
    def embed_texts(self, texts: list[str]) -> np.ndarray: ...

    @property
    def active_model(self) -> str:
        """Model that actually produced the vectors, which is not always the configured
        one once a fallback is in play. Callers that persist vectors must key their
        cache on this, never on the setting."""
        ...


class _DocumentEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0.0, 1.0, norms)


def _cache_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _CachingEmbeddings:
    def __init__(self, settings: Settings, client: _DocumentEmbedder) -> None:
        self._settings = settings
        self._client = client
        self._cache: dict[str, np.ndarray] = {}

    @property
    def active_model(self) -> str:
        return self._settings.embedding_model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float64)
        keys = [_cache_key(t) for t in texts]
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
            self._embed_pending(pending)
        return np.vstack([self._cache[key] for key in keys])

    def _embed_pending(self, pending: dict[str, str]) -> None:
        size = max(self._settings.embedding_batch_size, 1)
        items = list(pending.items())
        for start in range(0, len(items), size):
            chunk = items[start : start + size]
            vectors = self._embed_with_retry([text for _key, text in chunk])
            normalized = l2_normalize(np.asarray(vectors, dtype=np.float64))
            for (key, _text), row in zip(chunk, normalized, strict=True):
                self._cache[key] = row
            if start + size < len(items) and self._settings.embedding_batch_pause > 0:
                logger.info(
                    "pausing %.1fs before the next embedding batch",
                    self._settings.embedding_batch_pause,
                )
                time.sleep(self._settings.embedding_batch_pause)

    def _embed_with_retry(self, texts: list[str]) -> list[list[float]]:
        last_error: BaseException | None = None
        for attempt in range(1, self._settings.max_retries + 1):
            try:
                return self._client.embed_documents(texts)
            except Exception as exc:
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


class GoogleEmbeddings(_CachingEmbeddings):
    def __init__(
        self,
        settings: Settings | None = None,
        client: GoogleGenerativeAIEmbeddings | None = None,
    ) -> None:
        settings = settings or get_settings()
        client = client or GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.gemini_api_key,
            task_type="SEMANTIC_SIMILARITY",
        )
        super().__init__(settings, client)


class OpenAILocalEmbeddings(_CachingEmbeddings):
    def __init__(
        self,
        settings: Settings | None = None,
        client: _DocumentEmbedder | None = None,
    ) -> None:
        settings = settings or get_settings()
        super().__init__(settings, client or _build_openai_client(settings))


def _build_openai_client(settings: Settings) -> _DocumentEmbedder:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=settings.embedding_base_url,
        api_key="local",  # type: ignore[arg-type]
        check_embedding_ctx_length=False,
    )


class FallbackEmbeddings:
    """A hosted backend with a local standby, mirroring the chat gateway's fallback.

    The switch is sticky and covers the whole backend, because the two models do not
    share a vector space: the hosted model returns 3072 dimensions and the local one
    1024, so a vector from either is meaningless against the other. Each backend keeps
    its own cache, and `active_model` reports which one is live so that anything
    persisting vectors keys them by their real producer. The differing dimensions mean
    an accidental mix raises rather than quietly returning nonsense similarities.

    Sticky matters for cost as well as correctness: the primary only fails after
    exhausting its retries, so re-attempting it on every call would pay that latency
    repeatedly for an outage that is almost never transient within one run.
    """

    def __init__(
        self, primary: EmbeddingBackend, build_standby: Callable[[], EmbeddingBackend]
    ) -> None:
        self._primary = primary
        self._build_standby = build_standby
        self._standby: EmbeddingBackend | None = None

    @property
    def active_model(self) -> str:
        backend = self._standby or self._primary
        return backend.active_model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if self._standby is not None:
            return self._standby.embed_texts(texts)
        try:
            return self._primary.embed_texts(texts)
        except EmbeddingError as exc:
            logger.warning(
                "primary embeddings (%s) failed: %s -- switching to the local standby "
                "for the rest of this process",
                self._primary.active_model,
                exc,
            )
            self._standby = self._build_standby()
            logger.warning(
                "embeddings now served by %s; vectors from this point are in a "
                "different space and are cached separately",
                self._standby.active_model,
            )
            return self._standby.embed_texts(texts)


def _build_standby(settings: Settings) -> EmbeddingBackend:
    local = settings.model_copy(
        update={
            "embedding_provider": "openai",
            "embedding_model": settings.embedding_fallback_model,
            "embedding_base_url": settings.embedding_fallback_base_url,
            # the standby is local: no per-minute quota to pace against
            "embedding_batch_pause": 0.0,
        }
    )
    return OpenAILocalEmbeddings(local)


def build_embeddings(settings: Settings | None = None) -> EmbeddingBackend:
    settings = settings or get_settings()
    if settings.embedding_provider == "openai":
        return OpenAILocalEmbeddings(settings)
    primary = GoogleEmbeddings(settings)
    if not settings.embedding_fallback_base_url:
        return primary
    return FallbackEmbeddings(primary, lambda: _build_standby(settings))
