from __future__ import annotations

import hashlib
import os
import re
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from core import EmbeddingBackend, Settings
from core.schemas.constants import REPO_ROOT
from logs.logger import get_logger

logger = get_logger("approaches")

CACHE_DIR = REPO_ROOT / "data" / "eval" / "cache"
_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def _key(model: str, text: str) -> str:
    digest = hashlib.sha256()
    digest.update(model.encode("utf-8"))
    digest.update(b"\0")
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def _slug(model: str) -> str:
    return _UNSAFE.sub("-", model).strip("-") or "unknown"


class VectorCache:
    """Persistent {text -> vector} maps, one .npz per embedding model.

    Splitting by model is what keeps the file loadable. Vectors from two models have
    different widths and cannot be stacked into one array, so a single mixed file
    breaks every subsequent save -- and a fallback to a standby backend makes mixing
    the normal case rather than an exotic one.
    """

    def __init__(self, settings: Settings, name: str = "baselines") -> None:
        self._settings = settings
        self._name = name
        self._stores: dict[str, dict[str, np.ndarray]] = {}
        self._dirty: set[str] = set()

    def _path(self, model: str) -> Path:
        return CACHE_DIR / f"{self._name}.{_slug(model)}.npz"

    def _store(self, model: str) -> dict[str, np.ndarray]:
        if model not in self._stores:
            self._stores[model] = self._load(model)
        return self._stores[model]

    def _load(self, model: str) -> dict[str, np.ndarray]:
        path = self._path(model)
        if not path.exists():
            # Vectors written before the cache was split by model live in the unsuffixed
            # file and belong to the configured model, which is what wrote them.
            legacy = CACHE_DIR / f"{self._name}.npz"
            if model != self._settings.embedding_model or not legacy.exists():
                return {}
            path = legacy
        try:
            with np.load(path, allow_pickle=False) as payload:
                keys = [str(key) for key in payload["keys"]]
                rows = np.asarray(payload["vectors"], dtype=np.float64)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            logger.warning("vector cache %s unreadable (%s); rebuilding", path, exc)
            return {}
        if len(keys) != rows.shape[0]:
            logger.warning("vector cache %s is misaligned; rebuilding", path)
            return {}
        logger.info("vector cache: %d vectors from %s", len(keys), path.name)
        return dict(zip(keys, rows, strict=True))

    def save(self, model: str | None = None) -> None:
        for name in [model] if model else list(self._dirty):
            if name not in self._dirty:
                continue
            vectors = self._stores.get(name) or {}
            if not vectors:
                continue
            path = self._path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            keys = sorted(vectors)
            temporary = path.with_suffix(f".{os.getpid()}.tmp.npz")
            try:
                np.savez_compressed(
                    temporary,
                    keys=np.array(keys),
                    vectors=np.vstack([vectors[key] for key in keys]),
                )
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            self._dirty.discard(name)
            logger.info("vector cache: wrote %d vectors to %s", len(keys), path.name)

    def embed(
        self,
        texts: list[str],
        backend: Callable[[], EmbeddingBackend],
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float64)
        client = backend()
        # Two passes at most: the first under whichever model is live, the second only
        # if a fallback switched backends mid-request, so the returned matrix never
        # mixes two vector spaces.
        for _pass in range(2):
            model = self._active_model(client)
            store = self._store(model)
            keys = [_key(model, text) for text in texts]
            missing = {
                key: text
                for key, text in zip(keys, texts, strict=True)
                if key not in store
            }
            if missing:
                logger.info(
                    "vector cache: %d/%d texts missing, calling the embedding backend",
                    len(missing),
                    len(texts),
                )
                self._fill(client, list(missing.items()), model)
            produced_by = self._active_model(client)
            if produced_by == model:
                store = self._store(model)
                return np.vstack([store[key] for key in keys])
            logger.warning(
                "embedding backend switched %s -> %s mid-request; re-keying so the "
                "returned matrix stays in one vector space",
                model,
                produced_by,
            )
        msg = "embedding backend kept switching models; refusing to mix vector spaces"
        raise RuntimeError(msg)

    def _active_model(self, client: EmbeddingBackend) -> str:
        return getattr(client, "active_model", None) or self._settings.embedding_model

    def _fill(
        self, client: EmbeddingBackend, items: list[tuple[str, str]], model: str
    ) -> None:
        size = max(self._settings.embedding_batch_size, 1)
        for start in range(0, len(items), size):
            chunk = items[start : start + size]
            rows = client.embed_texts([text for _key, text in chunk])
            # Re-read per batch: a fallback can trigger inside this loop, and every row
            # must be filed under the model that actually produced it.
            batch_model = self._active_model(client)
            store = self._store(batch_model)
            for (_stale, text), row in zip(chunk, np.asarray(rows), strict=True):
                store[_key(batch_model, text)] = np.asarray(row, dtype=np.float64)
            self._dirty.add(batch_model)
            self.save(batch_model)
            logger.info(
                "vector cache: %d/%d embedded",
                min(start + size, len(items)),
                len(items),
            )
            if batch_model != model:
                return


def cache_path(name: str = "baselines") -> Path:
    return CACHE_DIR / f"{name}.npz"


__all__ = ["CACHE_DIR", "VectorCache", "cache_path"]
