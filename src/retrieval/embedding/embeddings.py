from __future__ import annotations  # noqa: EXE002

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from retrieval.core.config import RetrievalSettings
from retrieval.core.exceptions import EmbeddingError
from retrieval.core.model_specs import EmbeddingModelSpec


class SentenceModel(Protocol):
    tokenizer: Any
    max_seq_length: int

    def encode(self, sentences: Sequence[str], **kwargs: Any) -> Any: ...

    def eval(self) -> Any: ...


@dataclass(frozen=True, slots=True)
class EncodingStats:
    count: int
    maximum_tokens: int
    truncated: bool


class LocalEmbeddingProvider:
    def __init__(
        self,
        spec: EmbeddingModelSpec,
        settings: RetrievalSettings,
        *,
        model_factory: Callable[[EmbeddingModelSpec], SentenceModel] | None = None,
    ) -> None:
        self.spec = spec
        self.settings = settings
        self._model_factory = model_factory or self._load_sentence_transformer
        self._model: SentenceModel | None = None
        self._lock = threading.RLock()
        self.last_stats = EncodingStats(0, 0, False)

    @property
    def dimension(self) -> int:
        return self.spec.output_dimension

    @property
    def batch_size(self) -> int:
        return int(getattr(self.settings, self.spec.batch_size_setting))

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            try:
                model = self._model_factory(self.spec)
                model.max_seq_length = self.settings.max_sequence_length
                if hasattr(model, "eval"):
                    model.eval()
                self._model = model # type: ignore
            except EmbeddingError:
                raise
            except Exception as exc:
                raise EmbeddingError(
                    f"Unable to load pinned embedding model {self.spec.key}: {exc}"
                ) from exc

    def warmup(self) -> None:
        self.encode_queries(["Python interview question for a junior engineer"])

    def close(self) -> None:
        with self._lock:
            self._model = None

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(list(texts), query=False)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(
            [self.spec.format_query(text) for text in texts], query=True
        )

    def _encode(self, texts: list[str], *, query: bool) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise EmbeddingError("Embedding inputs must be nonblank strings")
        self.load()
        with self._lock:
            assert self._model is not None
            maximum_tokens = self._maximum_token_count(self._model, texts)
            self.last_stats = EncodingStats(len(texts), maximum_tokens, False)
            if maximum_tokens > self.settings.max_sequence_length:
                kind = "query" if query else "document"
                raise EmbeddingError(
                    f"A {kind} requires {maximum_tokens} tokens, exceeding the frozen "
                    f"limit {self.settings.max_sequence_length}; evaluation aborted"
                )
            try:
                import torch

                with torch.inference_mode():
                    raw = self._model.encode(
                        texts,
                        batch_size=self.batch_size,
                        convert_to_numpy=True,
                        normalize_embeddings=False,
                        show_progress_bar=False,
                    )
            except Exception as exc:
                raise EmbeddingError(f"{self.spec.key} inference failed") from exc
        vectors = np.asarray(raw, dtype=np.float32)
        expected_native = (len(texts), self.spec.native_dimension)
        if vectors.shape != expected_native:
            raise EmbeddingError(
                f"{self.spec.key} returned shape {vectors.shape}; expected {expected_native}"
            )
        vectors = vectors[:, : self.dimension]
        if not np.isfinite(vectors).all():
            raise EmbeddingError(f"{self.spec.key} produced non-finite vectors")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 0.0) or not np.isfinite(norms).all():
            raise EmbeddingError(f"{self.spec.key} produced zero-length vectors")
        return np.asarray(vectors / norms, dtype=np.float32)

    @staticmethod
    def _maximum_token_count(model: SentenceModel, texts: Sequence[str]) -> int:
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            return max(len(text.split()) for text in texts)
        encoded = tokenizer(
            list(texts),
            add_special_tokens=True,
            padding=False,
            truncation=False,
            return_length=True,
        )
        lengths = encoded.get("length")
        if lengths is None:
            lengths = [len(ids) for ids in encoded["input_ids"]]
        return max(int(length) for length in lengths)

    def _load_sentence_transformer(self, spec: EmbeddingModelSpec):
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers and PyTorch are required for local embeddings"
            ) from exc
        torch.set_num_threads(self.settings.model_threads)
        torch.manual_seed(42)
        model = SentenceTransformer(
            spec.model_id,
            revision=spec.revision,
            trust_remote_code=spec.trust_remote_code,
            device="cpu",
            model_kwargs={"torch_dtype": torch.float32},
            config_kwargs=dict(spec.config_overrides),
        )
        model.tokenizer.padding_side = spec.padding_side
        return model


__all__ = ["EncodingStats", "LocalEmbeddingProvider", "SentenceModel"]
