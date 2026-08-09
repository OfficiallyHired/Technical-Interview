from __future__ import annotations

import fcntl
import os
from collections.abc import Callable
from typing import Any

from retrieval.core.config import RetrievalSettings
from retrieval.core.exceptions import RetrievalUnavailableError


class WeaviateClientManager:
    def __init__(
        self,
        settings: RetrievalSettings | None = None,
        *,
        client_factory: Callable[[RetrievalSettings], Any] | None = None,
    ) -> None:
        self.settings = settings or RetrievalSettings()
        self._client_factory = client_factory or self._create_client
        self._client: Any | None = None
        self._lock_handle: Any | None = None

    @property
    def client(self) -> Any:
        if self._client is None:
            raise RetrievalUnavailableError("Weaviate client manager is not open")
        return self._client

    def __enter__(self) -> WeaviateClientManager:
        self.open()
        return self

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        self.close()

    def open(self) -> None:
        if self._client is not None:
            return
        self._acquire_lock()
        try:
            client = self._client_factory(self.settings)
            if not client.is_ready():
                raise RetrievalUnavailableError(
                    "Embedded Weaviate did not become ready"
                )
            metadata = client.get_meta()
            actual = str(metadata.get("version", ""))
            if actual != self.settings.weaviate_version:
                raise RetrievalUnavailableError(
                    f"Embedded Weaviate version {actual or 'unknown'} does not match "
                    f"the pinned {self.settings.weaviate_version}"
                )
            self._client = client
        except RetrievalUnavailableError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise RetrievalUnavailableError(
                "Unable to start or connect to Embedded Weaviate"
            ) from exc
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        client, self._client = self._client, None
        try:
            if client is not None:
                client.close()
        finally:
            if self._lock_handle is not None:
                try:
                    fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
                finally:
                    self._lock_handle.close()
                    self._lock_handle = None

    def _acquire_lock(self) -> None:
        path = self.settings.lock_path
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.close()
            raise RetrievalUnavailableError(
                f"Another retrieval runtime or CLI owns {path}"
            ) from exc
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()}\n")
        handle.flush()
        self._lock_handle = handle

    @staticmethod
    def _create_client(settings: RetrievalSettings) -> Any:
        try:
            import weaviate
            from weaviate.classes.init import AdditionalConfig, Timeout
        except ImportError as exc:
            raise RetrievalUnavailableError(
                "weaviate-client is required; run `uv sync --locked`"
            ) from exc
        settings.binary_path.mkdir(parents=True, exist_ok=True)
        settings.data_path.mkdir(parents=True, exist_ok=True)
        return weaviate.connect_to_embedded(
            hostname="127.0.0.1",
            port=settings.weaviate_http_port,
            grpc_port=settings.weaviate_grpc_port,
            version=settings.weaviate_version,
            persistence_data_path=str(settings.data_path),
            binary_path=str(settings.binary_path),
            environment_variables={"LOG_LEVEL": "warn"},
            additional_config=AdditionalConfig(
                timeout=Timeout(
                    init=settings.connect_timeout_seconds,
                    query=settings.query_timeout_seconds,
                    insert=settings.insert_timeout_seconds,
                )
            ),
        )


__all__ = ["WeaviateClientManager"]
