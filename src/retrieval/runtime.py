from __future__ import annotations

from collections.abc import Callable
from typing import Any

from core import CandidateProfile, RetrievalResult, RetrievalStatus
from retrieval.database.client import WeaviateClientManager
from retrieval.database.collections import QuestionCollectionManager
from retrieval.core.config import RetrievalSettings
from retrieval.embedding.embeddings import LocalEmbeddingProvider
from retrieval.core.exceptions import RetrievalUnavailableError
from retrieval.core.model_specs import EmbeddingModelSpec, get_model_spec
from retrieval.database.repository import QuestionRepository
from retrieval.pipeline import RetrievalPipeline


class RetrievalRuntime:
    def __init__(
        self,
        settings: RetrievalSettings | None = None,
        *,
        manager: WeaviateClientManager | None = None,
        provider_factory: Callable[
            [EmbeddingModelSpec, RetrievalSettings], LocalEmbeddingProvider
        ] = LocalEmbeddingProvider,
    ) -> None:
        self.settings = settings or RetrievalSettings()
        self.manager = manager or WeaviateClientManager(self.settings)
        self.provider_factory = provider_factory
        self._provider: LocalEmbeddingProvider | None = None
        self._service: RetrievalPipeline | None = None
        self._closed = False
        self._health_error = ""

    def __enter__(self) -> RetrievalRuntime:
        if self._closed:
            raise RetrievalUnavailableError("RetrievalRuntime cannot be reopened")
        if self._service is not None:
            return self
        try:
            self.manager.open()
            collections = QuestionCollectionManager(self.manager.client, self.settings)
            target = collections.alias_target()
            if target is None:
                raise RetrievalUnavailableError(
                    "No active retrieval generation; run benchmark and activate first"
                )
            manifest = collections.verify_generation(target)
            spec = get_model_spec(manifest.model_spec)
            if (
                manifest.model_spec_fingerprint != spec.fingerprint
                or manifest.model_revision != spec.revision
            ):
                raise RetrievalUnavailableError(
                    "Active generation does not match the pinned model registry"
                )
            if manifest.deployment_alpha is None:
                raise RetrievalUnavailableError(
                    "Active generation is missing benchmark deployment metadata"
                )
            provider = self.provider_factory(spec, self.settings)
            provider.load()
            provider.warmup()
            self._provider = provider
            self._service = RetrievalPipeline(
                self.settings,
                manifest,
                provider,
                QuestionRepository(self.manager.client, self.settings.collection_alias),
            )
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        self._service = None
        if self._provider is not None:
            self._provider.close()
            self._provider = None
        self.manager.close()
        self._closed = True

    def retrieve(
        self, profile: CandidateProfile, *, limit: int | None = None
    ) -> RetrievalResult:
        service = self._require_service()
        actual_limit = self.settings.default_limit if limit is None else limit
        if not 1 <= actual_limit <= self.settings.max_limit:
            raise ValueError(f"limit must be between 1 and {self.settings.max_limit}")
        try:
            return service.retrieve(profile, limit=actual_limit)
        except Exception as exc:
            self._health_error = f"Retrieval failed: {type(exc).__name__}"
            raise

    def status(self) -> RetrievalStatus:
        service = self._require_service()
        return service.status(
            ready=not self._health_error,
            detail=self._health_error,
        )

    def _require_service(self) -> RetrievalPipeline:
        if self._service is None:
            state = "closed" if self._closed else "not entered"
            raise RetrievalUnavailableError(f"RetrievalRuntime is {state}")
        return self._service


__all__ = ["RetrievalRuntime"]
