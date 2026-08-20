from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from question_bank.candidates import as_candidate_pair
from question_bank.io import read_jsonl, sha256_json, write_immutable_jsonl
from question_bank.methods.embeddings import resolve_model_revision
from question_bank.models import CandidatePair, PairEvidence, PreparedRecord


class CrossEncoderScorer:
    name = "cross_encoder_quora"

    def __init__(
        self,
        model_id: str,
        revision: str,
        *,
        cache_root: Path,
        device: str = "cpu",
        batch_size: int = 8,
        score_chunk_size: int = 5_000,
        predictor: Callable[[Sequence[tuple[str, str]]], Sequence[float]] | None = None,
    ) -> None:
        if device not in {"cpu", "cuda", "auto"}:
            raise ValueError("Cross-encoder device must be 'cpu', 'cuda', or 'auto'")
        if batch_size < 1:
            raise ValueError("Cross-encoder batch size must be positive")
        if score_chunk_size < 1:
            raise ValueError("Cross-encoder score chunk size must be positive")
        self.model_id = model_id
        self.revision = resolve_model_revision(model_id, revision)
        self.requested_device = device
        self.device = device
        self.batch_size = batch_size
        self.score_chunk_size = score_chunk_size
        self.cache_root = cache_root
        self.model_fingerprint = sha256_json(
            {
                "model_id": model_id,
                "revision": self.revision,
                "task": "duplicate-question",
                "device": device,
                "batch_size": batch_size,
            }
        )
        self._predictor = predictor
        self._model: Any | None = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        import torch
        from sentence_transformers import CrossEncoder

        device = self.requested_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "Cross-encoder requires CUDA, but this Torch build cannot access it. "
                "Install the configured CUDA-enabled Torch build and verify "
                "torch.cuda.is_available() before retrying."
            )
        self.device = device
        model = CrossEncoder(self.model_id, revision=self.revision, device=device)
        try:
            actual_device = next(model.model.parameters()).device.type
        except (AttributeError, StopIteration) as exc:
            raise RuntimeError("Could not verify the cross-encoder model device") from exc
        if device == "cuda" and actual_device != "cuda":
            raise RuntimeError(
                f"Cross-encoder requested CUDA but loaded on {actual_device!r}"
            )
        self._model = model
        return model

    def _predict(self, values: Sequence[tuple[str, str]]) -> Sequence[float]:
        if self._predictor is not None:
            return self._predictor(values)
        model = self._load_model()
        try:
            return model.predict(
                list(values),
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        except RuntimeError as exc:
            if self.device == "cuda" and "out of memory" in str(exc).casefold():
                raise RuntimeError(
                    "CUDA ran out of memory while scoring cross-encoder pairs. "
                    "Reduce cross_encoder_batch_size and rerun; completed cache "
                    "shards will be reused."
                ) from exc
            raise

    def score(
        self,
        pairs: Sequence[CandidatePair],
        records: Sequence[PreparedRecord],
    ) -> dict[str, float | None]:
        cache_directory = self.cache_root / self.model_fingerprint
        snapshots = sorted(cache_directory.glob("pair_scores-*.jsonl"))
        cached: dict[str, float] = {}
        for snapshot in snapshots:
            cached.update(
                {row["pair_id"]: float(row["score"]) for row in read_jsonl(snapshot)}
            )
        by_key = {record.record_key: record for record in records}
        missing = [pair for pair in pairs if pair.pair_id not in cached]
        for offset in range(0, len(missing), self.score_chunk_size):
            chunk = missing[offset : offset + self.score_chunk_size]
            inputs = [
                (
                    by_key[pair.left_record_key].display_question,
                    by_key[pair.right_record_key].display_question,
                )
                for pair in chunk
            ]
            scores = self._predict(inputs)
            if len(scores) != len(chunk):
                raise RuntimeError("Cross-encoder returned the wrong number of scores")
            rows: list[dict[str, object]] = []
            chunk_scores: dict[str, float] = {}
            for pair, raw_score in zip(chunk, scores, strict=True):
                score = float(raw_score)
                if not math.isfinite(score):
                    raise RuntimeError(
                        f"Cross-encoder returned a non-finite score for {pair.pair_id}"
                    )
                rows.append(
                    {
                        "schema_version": "cross-encoder-score-v1",
                        "pair_id": pair.pair_id,
                        "score": score,
                        "model_fingerprint": self.model_fingerprint,
                    }
                )
                chunk_scores[pair.pair_id] = score
            rows.sort(key=lambda row: str(row["pair_id"]))
            cache_path = cache_directory / f"pair_scores-{sha256_json(rows)[:12]}.jsonl"
            write_immutable_jsonl(cache_path, rows)
            cached.update(chunk_scores)
        return {pair.pair_id: cached.get(pair.pair_id) for pair in pairs}


def reciprocal_rank_fusion_shortlist(
    evidence: Sequence[PairEvidence], *, top_k_per_record: int = 50, rrf_k: int = 60
) -> list[CandidatePair]:
    scores: dict[str, float] = defaultdict(float)
    touching: dict[str, list[PairEvidence]] = defaultdict(list)
    for item in evidence:
        for source in item.candidate_sources:
            scores[item.pair_id] += 1.0 / (rrf_k + source.rank)
        touching[item.left_record_key].append(item)
        touching[item.right_record_key].append(item)
    selected: dict[str, PairEvidence] = {}
    for record_key in sorted(touching):
        ranked = sorted(touching[record_key], key=lambda row: (-scores[row.pair_id], row.pair_id))
        for item in ranked[:top_k_per_record]:
            selected[item.pair_id] = item
    for item in evidence:
        methods = {source.method for source in item.candidate_sources}
        if item.guards or (len(methods) >= 2 and not item.exact_match):
            selected[item.pair_id] = item
    return [
        as_candidate_pair(item)
        for item in sorted(selected.values(), key=lambda row: row.pair_id)
    ]


__all__ = ["CrossEncoderScorer", "reciprocal_rank_fusion_shortlist"]
