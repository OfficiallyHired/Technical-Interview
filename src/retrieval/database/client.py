from __future__ import annotations

import fcntl
import os
import threading
from collections.abc import Callable
from typing import Any, Self

from core.config import RetrievalSettings
from core.exceptions import RetrievalUnavailableError

# Embedded Weaviate is one server process guarded by one exclusive flock, so a
# second manager in the same process could never get in -- it would fail with
# "Another retrieval runtime or CLI owns ...". That is fine while retrieval is
# the only consumer, but the evaluation unit now reads its ground-truth claims
# from the same database, and a /turn can land while a /process background task
# still holds the runtime open.
#
# So the connection is process-wide and reference counted: the first open()
# takes the flock and starts the server, later ones join it, and only the last
# close() tears it down. Each manager still behaves like it owns a connection.
_SHARED_MUTEX = threading.Lock()
_SHARED_CLIENT: Any | None = None
_SHARED_LOCK_HANDLE: Any | None = None
_SHARED_REFCOUNT = 0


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

    @property
    def client(self) -> Any:
        if self._client is None:
            raise RetrievalUnavailableError("Weaviate client manager is not open")
        return self._client

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(self, _type , _value, _traceback) -> None: 
        self.close()

    def open(self) -> None:
        global _SHARED_CLIENT, _SHARED_LOCK_HANDLE, _SHARED_REFCOUNT
        if self._client is not None:
            return
        with _SHARED_MUTEX:
            if _SHARED_CLIENT is None:
                handle = self._acquire_lock()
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
                            f"Embedded Weaviate version {actual or 'unknown'} does "
                            f"not match the pinned {self.settings.weaviate_version}"
                        )
                except RetrievalUnavailableError:
                    _release_lock(handle)
                    raise
                except BaseException as exc:
                    _release_lock(handle)
                    raise RetrievalUnavailableError(
                        "Unable to start or connect to Embedded Weaviate"
                    ) from exc
                _SHARED_CLIENT = client
                _SHARED_LOCK_HANDLE = handle
            _SHARED_REFCOUNT += 1
            self._client = _SHARED_CLIENT

    def close(self) -> None:
        global _SHARED_CLIENT, _SHARED_LOCK_HANDLE, _SHARED_REFCOUNT
        with _SHARED_MUTEX:
            if self._client is None:
                return
            self._client = None
            _SHARED_REFCOUNT -= 1
            if _SHARED_REFCOUNT > 0:
                return
            client, _SHARED_CLIENT = _SHARED_CLIENT, None
            handle, _SHARED_LOCK_HANDLE = _SHARED_LOCK_HANDLE, None
        try:
            if client is not None:
                client.close()
        finally:
            _release_lock(handle)

    def _acquire_lock(self) -> Any:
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
        return handle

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


def _release_lock(handle: Any | None) -> None:
    if handle is None:
        return
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


__all__ = ["WeaviateClientManager"]
