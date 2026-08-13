from __future__ import annotations

import hashlib
import os
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from core import EmbeddingBackend, Settings
from core.schemas.constants import REPO_ROOT
from logs.logger import get_logger

logger = get_logger("approaches")

CACHE_DIR = REPO_ROOT / "data" / "eval" / "cache"


def _key(model: str, text: str) -> str:
    digest = hashlib.sha256()
    digest.update(model.encode("utf-8"))
    digest.update(b"\0")
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()


class VectorCache:
    """A persistent {text -> vector} map stored as one .npz."""

    def __init__(self, settings: Settings, name: str = "baselines") -> None:
        self._settings = settings
        self._path = CACHE_DIR / f"{name}.npz"
        self._vectors: dict[str, np.ndarray] = {}
        self._dirty = False
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            with np.load(self._path, allow_pickle=False) as payload:
                keys = [str(key) for key in payload["keys"]]
                rows = np.asarray(payload["vectors"], dtype=np.float64)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            logger.warning(
                "vector cache %s unreadable (%s); rebuilding", self._path, exc
            )
            return
        if len(keys) != rows.shape[0]:
            logger.warning("vector cache %s is misaligned; rebuilding", self._path)
            return
        self._vectors = dict(zip(keys, rows, strict=True))
        logger.info(
            "vector cache: %d vectors from %s", len(self._vectors), self._path.name
        )

    def save(self) -> None:
        if not self._dirty or not self._vectors:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self._vectors)
        temporary = self._path.with_suffix(f".{os.getpid()}.tmp.npz")
        try:
            np.savez_compressed(
                temporary,
                keys=np.array(keys),
                vectors=np.vstack([self._vectors[key] for key in keys]),
            )
            os.replace(temporary, self._path)
        finally:
            temporary.unlink(missing_ok=True)
        self._dirty = False
        logger.info("vector cache: wrote %d vectors to %s", len(keys), self._path)

    def embed(
        self,
        texts: list[str],
        backend: Callable[[], EmbeddingBackend],
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float64)
        model = self._settings.embedding_model
        keys = [_key(model, text) for text in texts]
        missing = {
            key: text
            for key, text in zip(keys, texts, strict=True)
            if key not in self._vectors
        }
        if missing:
            logger.info(
                "vector cache: %d/%d texts missing, calling the embedding backend",
                len(missing),
                len(texts),
            )
            items = list(missing.items())
            client = backend()
            size = max(self._settings.embedding_batch_size, 1)
            for start in range(0, len(items), size):
                chunk = items[start : start + size]
                rows = client.embed_texts([text for _key, text in chunk])
                for (key, _text), row in zip(chunk, np.asarray(rows), strict=True):
                    self._vectors[key] = np.asarray(row, dtype=np.float64)
                self._dirty = True
                self.save()
                logger.info(
                    "vector cache: %d/%d embedded",
                    min(start + size, len(items)),
                    len(items),
                )
        return np.vstack([self._vectors[key] for key in keys])


def cache_path(name: str = "baselines") -> Path:
    return CACHE_DIR / f"{name}.npz"


__all__ = ["CACHE_DIR", "VectorCache", "cache_path"]
