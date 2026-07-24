"""Disk-backed vector cache, so an embedding baseline is paid for once.

The embedding backend in core already batches, retries and normalises, and caches within
a process. This adds the part the comparison needs: persistence *across* processes.

Two properties follow, and both matter for a result that has to be defensible months
later. The evaluation is reproducible -- the same vectors produce the same table on
every run, so a reported number can be re-derived rather than taken on trust. And after
the first run the harness needs neither network nor an API key, which keeps the whole
comparison runnable on a machine that has never held a credential.

Vectors are keyed by a hash of the embedding model plus the text. Changing the model
therefore misses rather than silently reusing vectors from a different vector space,
which would produce cosines that look plausible and mean nothing.
"""

from __future__ import annotations

import hashlib
import os
import zipfile
from pathlib import Path
from typing import Callable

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
            # BadZipFile is the one that actually happens: an .npz is a zip, and a
            # reader that opens it mid-write sees a truncated archive. save() writes
            # atomically to prevent that, but a cache left corrupt by an older build or
            # a killed process must degrade to a rebuild rather than crash a run.
            logger.warning("vector cache %s unreadable (%s); rebuilding", self._path, exc)
            return
        if len(keys) != rows.shape[0]:
            logger.warning("vector cache %s is misaligned; rebuilding", self._path)
            return
        self._vectors = dict(zip(keys, rows, strict=True))
        logger.info("vector cache: %d vectors from %s", len(self._vectors), self._path.name)

    def save(self) -> None:
        if not self._dirty or not self._vectors:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self._vectors)
        # Write to a temporary file and rename it into place. os.replace is atomic on
        # POSIX, so a concurrent reader sees either the previous cache or the new one
        # and never a half-written archive. Chunked saving makes long runs resumable,
        # which means writes now happen repeatedly while other runs may be reading --
        # exactly the window a direct write would leave open.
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
        """Vectors for `texts`, embedding only what is missing.

        `backend` is a factory rather than a backend so that a fully cached run never
        constructs a client, and therefore never needs an API key.
        """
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
            # Persist after every chunk rather than once at the end. Hosted free tiers
            # meter per request and per minute, so a long run WILL be interrupted by a
            # quota error partway through; writing only at the end would throw away
            # every vector already paid for and make the next attempt start from
            # nothing. Chunked persistence makes the run resumable: rerun it and it
            # picks up from the last chunk that landed.
            size = max(self._settings.embedding_batch_size, 1)
            for start in range(0, len(items), size):
                chunk = items[start : start + size]
                rows = client.embed_texts([text for _key, text in chunk])
                for (key, _text), row in zip(chunk, np.asarray(rows), strict=True):
                    self._vectors[key] = np.asarray(row, dtype=np.float64)
                self._dirty = True
                self.save()
                logger.info(
                    "vector cache: %d/%d embedded", min(start + size, len(items)),
                    len(items),
                )
        return np.vstack([self._vectors[key] for key in keys])


def cache_path(name: str = "baselines") -> Path:
    return CACHE_DIR / f"{name}.npz"


__all__ = ["CACHE_DIR", "VectorCache", "cache_path"]
