from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from retrieval.dedup.calibration import (
    CalibrationResult,
    DuplicateCalibrator,
)
from retrieval.dedup.candidates import (
    DuplicateCandidateGenerator,
    candidate_heuristic_score,
)
from retrieval.dedup.catalog import CatalogError, RecordCatalog
from retrieval.dedup.config import (
    DEFAULT_CORPUS,
    DedupConfig,
    DedupPaths,
)
from retrieval.dedup.embeddings import (
    EmbeddingStore,
    SentenceTransformerEncoder,
    TextEncoder,
)
from retrieval.dedup.index import (
    SemanticIndex,
    USearchSemanticIndex,
    atomic_json,
    file_sha256,
)
from retrieval.dedup.models import Decision, QuestionRecord, RecordState
from retrieval.dedup.normalization import (
    content_hash,
    fts_text,
    input_fingerprint,
    lexical_cosine,
    normalize_text,
    sha256_text,
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _load_input(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise CatalogError(f"Input file does not exist: {path}")
    if path.suffix.lower() == ".jsonl":
        values: list[dict[str, Any]] = []
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise CatalogError(f"{path}:{line_number} must contain a JSON object")
            values.append(value)
        return values
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise CatalogError(f"{path} must contain a JSON array of objects")
    return value


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root

    def components(self) -> list[list[str]]:
        groups: dict[str, list[str]] = {}
        for value in self.parent:
            groups.setdefault(self.find(value), []).append(value)
        return [sorted(values) for values in groups.values()]


class DedupService:
    def __init__(
        self,
        *,
        paths: DedupPaths | None = None,
        config: DedupConfig | None = None,
        encoder: TextEncoder | None = None,
        persistent_index: SemanticIndex | None = None,
        index_factory: Callable[[], SemanticIndex] | None = None,
    ) -> None:
        self.paths = paths or DedupPaths()
        self.config = config or DedupConfig()
        self.paths.create()
        self.catalog = RecordCatalog(self.paths.catalog)
        self.encoder = encoder or SentenceTransformerEncoder(self.config)
        self.embeddings = EmbeddingStore(
            self.paths, self.config, self.catalog, self.encoder
        )
        self._index_factory = index_factory or (
            lambda: USearchSemanticIndex(self.config)
        )
        self._index_load_error: str | None = None
        if persistent_index is not None:
            self.persistent_index = persistent_index
        else:
            try:
                self.persistent_index = USearchSemanticIndex(
                    self.config,
                    path=(
                        self.paths.semantic_index
                        if self.paths.semantic_index.exists()
                        else None
                    ),
                )
            except Exception as exc:
                self._index_load_error = str(exc)
                self.persistent_index = USearchSemanticIndex(self.config)
        self.calibrator = DuplicateCalibrator(self.catalog, self.paths, self.config)

    def close(self) -> None:
        self.catalog.close()

    def __enter__(self) -> DedupService:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def initialize(self, input_path: Path = DEFAULT_CORPUS) -> dict[str, Any]:
        if self.catalog.list_batches():
            raise CatalogError(
                "The catalog is already initialized; use `ingest` for another batch."
            )
        batch_id = self._stage(input_path, is_initial=True)
        self._assert_index_consistent()
        pairs = self._generate_candidates(batch_id)
        calibration_size = self.calibrator.ensure_calibration_queue(batch_id)
        return {
            "batch_id": batch_id,
            "records": len(self.catalog.records_for_batch(batch_id)),
            "raw_candidate_pairs_stored": len(pairs),
            "manual_calibration_queue": calibration_size,
            "next": (
                "Label until there are at least 20 duplicate and 20 nonduplicate "
                "examples, then run `calibrate`; the raw pool is not manual work."
            ),
        }

    def ingest(self, input_path: Path) -> dict[str, Any]:
        if not self.catalog.list_batches():
            raise CatalogError(
                "Initialize the current corpus before ingesting batches."
            )
        open_batch = self.catalog.latest_batch(committed=False)
        if open_batch:
            raise CatalogError(
                f"Batch {open_batch['batch_id']} is still open; finalize it before "
                "ingesting another batch."
            )
        self._assert_index_consistent()
        batch_id = self._stage(input_path, is_initial=False)
        pairs = self._generate_candidates(batch_id)
        if self.calibrator.exists():
            review_size = self.calibrator.apply(batch_id)
        else:
            review_size = self.calibrator.select_uncalibrated_review(batch_id)
        return {
            "batch_id": batch_id,
            "records": len(self.catalog.records_for_batch(batch_id)),
            "raw_candidate_pairs_stored": len(pairs),
            "manual_review_queue": review_size,
        }

    def calibrate(
        self, batch_id: str | None = None, *, force: bool = False
    ) -> CalibrationResult:
        batch_id = batch_id or self._require_latest_open_batch()
        return self.calibrator.train(batch_id, force=force)

    def refresh_features(self, batch_id: str | None = None) -> dict[str, Any]:
        if batch_id is not None:
            batch_ids = [str(self.catalog.get_batch(batch_id)["batch_id"])]
        else:
            batch_ids = [str(row["batch_id"]) for row in self.catalog.list_batches()]
        refreshed: dict[str, int] = {}
        for current_batch_id in batch_ids:
            rows = self.catalog.connection.execute(
                """
                SELECT pair_id, left_id, right_id, question_cosine,
                       answer_cosine, token_jaccard, topic_jaccard
                FROM candidate_pairs
                WHERE batch_id = ?
                """,
                (current_batch_id,),
            ).fetchall()
            record_ids = {
                str(row[column]) for row in rows for column in ("left_id", "right_id")
            }
            records = self.catalog.records_by_ids(record_ids)
            updates: list[tuple[float, float, float, str]] = []
            for row in rows:
                left = records[str(row["left_id"])]
                right = records[str(row["right_id"])]
                question_lexical = lexical_cosine(left.question, right.question)
                answer_lexical = lexical_cosine(
                    left.answer[: self.config.answer_prefix_chars],
                    right.answer[: self.config.answer_prefix_chars],
                )
                score = candidate_heuristic_score(
                    question_cosine=float(row["question_cosine"]),
                    answer_cosine=float(row["answer_cosine"]),
                    question_lexical=question_lexical,
                    answer_lexical=answer_lexical,
                    question_token_jaccard=float(row["token_jaccard"]),
                    topic_jaccard=float(row["topic_jaccard"]),
                )
                updates.append(
                    (
                        round(question_lexical, 6),
                        round(answer_lexical, 6),
                        round(score, 6),
                        str(row["pair_id"]),
                    )
                )
            refreshed[current_batch_id] = self.catalog.update_lexical_features(
                current_batch_id,
                updates,
            )
            self.calibrator.ensure_calibration_queue(current_batch_id)
        return {
            "refreshed_pairs": refreshed,
            "classifier_recalibration_required": self.calibrator.exists(),
        }

    def _stage(self, input_path: Path, *, is_initial: bool) -> str:
        raw_records = _load_input(input_path)
        self._validate_input(raw_records)
        fingerprint = input_fingerprint(raw_records)
        batch_id = fingerprint[:16]
        first_key = self.catalog.next_vector_key()
        first_order = self.catalog.next_original_order()
        records: list[QuestionRecord] = []
        for offset, raw in enumerate(raw_records):
            normalized_question = normalize_text(str(raw["question"]))
            normalized_answer = normalize_text(str(raw["answer"]))
            records.append(
                QuestionRecord(
                    id=str(raw["id"]),
                    question=str(raw["question"]).strip(),
                    answer=str(raw["answer"]).strip(),
                    raw=dict(raw),
                    content_hash=content_hash(raw),
                    normalized_question=normalized_question,
                    question_hash=sha256_text(normalized_question),
                    answer_hash=sha256_text(normalized_answer),
                    fts_text=fts_text(str(raw["question"])),
                    batch_id=batch_id,
                    vector_key=first_key + offset,
                    original_order=first_order + offset,
                )
            )
        added = self.catalog.stage_batch(
            batch_id=batch_id,
            batch_hash=fingerprint,
            input_path=str(input_path.resolve()),
            model_name=self.config.model_name,
            preprocessing_version=self.config.preprocessing_version,
            records=records,
            is_initial=is_initial,
        )
        if not added:
            raise CatalogError("The batch contains no new records")
        self.embeddings.get_or_encode(added)
        return batch_id

    @staticmethod
    def _validate_input(records: Sequence[Mapping[str, Any]]) -> None:
        if not records:
            raise CatalogError("The input question bank is empty")
        seen: set[str] = set()
        for index, record in enumerate(records):
            missing = [
                field
                for field in ("id", "question", "answer")
                if not str(record.get(field) or "").strip()
            ]
            if missing:
                raise CatalogError(
                    f"Record {index} is missing required fields: {', '.join(missing)}"
                )
            record_id = str(record["id"])
            if record_id in seen:
                raise CatalogError(f"Input contains duplicate record id {record_id!r}")
            seen.add(record_id)

    def _generate_candidates(self, batch_id: str) -> list[Any]:
        generator = DuplicateCandidateGenerator(
            catalog=self.catalog,
            embeddings=self.embeddings,
            config=self.config,
            persistent_index=self.persistent_index,
            temporary_index_factory=self._index_factory,
        )
        return generator.generate(batch_id)

    def review_clusters(self, batch_id: str) -> list[dict[str, Any]]:
        rows = [
            row
            for row in self.catalog.decision_rows(batch_id)
            if row["decision"] == Decision.DUPLICATE
        ]
        union = _UnionFind()
        preferred: dict[str, int] = Counter()
        for row in rows:
            union.union(str(row["left_id"]), str(row["right_id"]))
            if row["preferred_id"]:
                preferred[str(row["preferred_id"])] += 1
        choices = self.catalog.cluster_choices(batch_id)
        clusters: list[dict[str, Any]] = []
        for members in union.components():
            cluster_id = sha256_text("\0".join(members))[:24]
            nominated = sorted(member for member in members if preferred.get(member, 0))
            stored = choices.get(cluster_id)
            if stored and stored not in members:
                stored = None
            canonical = stored or (nominated[0] if len(nominated) == 1 else None)
            clusters.append(
                {
                    "cluster_id": cluster_id,
                    "batch_id": batch_id,
                    "members": members,
                    "preferred_votes": {
                        member: preferred[member] for member in nominated
                    },
                    "canonical_id": canonical,
                    "needs_choice": canonical is None,
                }
            )
        return clusters

    def choose_cluster(self, batch_id: str, cluster_id: str, canonical_id: str) -> None:
        clusters = {
            cluster["cluster_id"]: cluster for cluster in self.review_clusters(batch_id)
        }
        cluster = clusters.get(cluster_id)
        if cluster is None:
            raise CatalogError(f"Unknown duplicate cluster {cluster_id!r}")
        if canonical_id not in cluster["members"]:
            raise CatalogError("The canonical record must belong to the cluster")
        self.catalog.save_cluster_choice(cluster_id, batch_id, canonical_id)

    def finalize(self, batch_id: str | None = None) -> dict[str, Any]:
        batch_id = batch_id or self._require_latest_open_batch()
        self._assert_index_consistent()
        progress = self.catalog.progress(batch_id, queue="review")
        if progress["pending"]:
            raise CatalogError(f"{progress['pending']} review pairs are still pending")
        if progress["unsure"]:
            raise CatalogError(
                f"{progress['unsure']} review pairs remain marked unsure"
            )
        pairs = self.catalog.candidates(batch_id)
        if pairs and progress["total"] == 0 and not self.calibrator.exists():
            raise CatalogError(
                "No review queue has been selected. Complete calibration first."
            )
        clusters = self.review_clusters(batch_id)
        unresolved = [cluster for cluster in clusters if cluster["needs_choice"]]
        if unresolved:
            raise CatalogError(
                f"{len(unresolved)} duplicate clusters need a canonical choice"
            )

        staged_before = self.catalog.records_for_batch(batch_id)
        active_before = {record.id: record for record in self.catalog.active_records()}
        removed_to_canonical: dict[str, str] = {}
        for cluster in clusters:
            canonical = str(cluster["canonical_id"])
            for member in cluster["members"]:
                if member != canonical:
                    removed_to_canonical[str(member)] = canonical

        new_generation = self.catalog.catalog_generation + 1
        index_generation = self._next_index_generation()
        temporary_index = self.paths.semantic_index.with_suffix(".usearch.tmp")
        try:
            with self.catalog.transaction():
                self.catalog.connection.execute(
                    "UPDATE records SET state = 'active' "
                    "WHERE batch_id = ? AND state = 'staged'",
                    (batch_id,),
                )
                for removed_id, canonical_id in removed_to_canonical.items():
                    self.catalog.connection.execute(
                        "UPDATE records SET state = 'duplicate' WHERE id = ?",
                        (removed_id,),
                    )
                    self.catalog.connection.execute(
                        """
                        INSERT INTO canonical_map(
                            removed_id, canonical_id, batch_id, created_at
                        ) VALUES (?, ?, ?, ?)
                        ON CONFLICT(removed_id) DO UPDATE SET
                            canonical_id = excluded.canonical_id,
                            batch_id = excluded.batch_id,
                            created_at = excluded.created_at
                        """,
                        (removed_id, canonical_id, batch_id, _now()),
                    )
                    self.catalog.connection.execute(
                        "UPDATE canonical_map SET canonical_id = ? "
                        "WHERE canonical_id = ?",
                        (canonical_id, removed_id),
                    )

                active_after = self.catalog.active_records()
                active_after_ids = {record.id for record in active_after}
                removed_active = [
                    record.vector_key
                    for record_id, record in active_before.items()
                    if record_id not in active_after_ids
                ]
                newly_active = [
                    record for record in staged_before if record.id in active_after_ids
                ]
                self.persistent_index.remove(removed_active)
                if newly_active:
                    self.persistent_index.add(
                        [record.vector_key for record in newly_active],
                        self.embeddings.vectors(newly_active),
                    )
                if self.persistent_index.size != len(active_after):
                    raise CatalogError(
                        "Index record count does not match the active catalog "
                        f"({self.persistent_index.size} != {len(active_after)})"
                    )
                self.persistent_index.save(temporary_index)
                index_hash = file_sha256(temporary_index)
                os.replace(temporary_index, self.paths.semantic_index)
                manifest = {
                    "generation": index_generation,
                    "catalog_generation": new_generation,
                    "model_name": self.config.model_name,
                    "preprocessing_version": self.config.preprocessing_version,
                    "dimension": self.config.embedding_dimension,
                    "record_count": len(active_after),
                    "sha256": index_hash,
                }
                atomic_json(self.paths.index_manifest, manifest)
                self.catalog.connection.execute(
                    "UPDATE batches SET state = 'committed', committed_at = ? "
                    "WHERE batch_id = ?",
                    (_now(), batch_id),
                )
                self.catalog.connection.execute(
                    "INSERT INTO metadata(key, value) VALUES "
                    "('catalog_generation', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (str(new_generation),),
                )
                self.catalog.add_index_generation(
                    generation=index_generation,
                    catalog_generation=new_generation,
                    index_path=str(self.paths.semantic_index),
                    index_sha256=index_hash,
                    model_name=self.config.model_name,
                    preprocessing_version=self.config.preprocessing_version,
                    dimension=self.config.embedding_dimension,
                    record_count=len(active_after),
                )
        except BaseException:
            temporary_index.unlink(missing_ok=True)
            self._reload_persistent_index()
            raise

        exports = self.export()
        audit = self._write_batch_audit(batch_id, clusters, removed_to_canonical)
        try:
            self.calibrator.maybe_retrain(batch_id)
        except CatalogError:
            # The committed corpus is valid even if calibration still lacks labels.
            pass
        return {
            "batch_id": batch_id,
            "removed": len(removed_to_canonical),
            "active": len(self.catalog.active_records()),
            "index_generation": index_generation,
            "exports": exports,
            "audit": str(audit),
        }

    def export(self) -> dict[str, str]:
        active = self.catalog.active_records()
        json_path = self.paths.exports / "interview_questions_canonical.json"
        jsonl_path = self.paths.exports / "interview_questions_canonical.jsonl"
        summary_path = self.paths.exports / "dedup_summary.json"
        self._atomic_text(
            json_path,
            json.dumps(
                [record.raw for record in active],
                ensure_ascii=False,
                indent=2,
            ),
        )
        self._atomic_text(
            jsonl_path,
            "".join(
                json.dumps(record.raw, ensure_ascii=False) + "\n" for record in active
            ),
        )
        topic_counts = Counter(topic for record in active for topic in record.topics)
        source_counts = Counter(record.source_url for record in active)
        seniority_counts = Counter(
            level for record in active for level in record.raw.get("seniority") or []
        )
        duplicate_count = len(self.catalog.records_in_state(RecordState.DUPLICATE))
        summary = {
            "generated_at": _now(),
            "active_records": len(active),
            "duplicate_records": duplicate_count,
            "total_records": len(active) + duplicate_count,
            "topic_counts": dict(topic_counts.most_common()),
            "source_counts": dict(source_counts.most_common()),
            "seniority_counts": dict(seniority_counts.most_common()),
        }
        atomic_json(summary_path, summary)
        return {
            "json": str(json_path),
            "jsonl": str(jsonl_path),
            "summary": str(summary_path),
        }

    def status(self) -> dict[str, Any]:
        status = self.catalog.raw_status()
        status["index"] = self._index_status()
        latest_open = self.catalog.latest_batch(committed=False)
        if latest_open:
            batch_id = str(latest_open["batch_id"])
            status["review_progress"] = self.catalog.progress(batch_id, queue="review")
            status["calibration_progress"] = self.catalog.progress(
                batch_id, queue="calibration"
            )
        return status

    def verify_index(self) -> dict[str, Any]:
        self._assert_index_consistent()
        active = self.catalog.active_records()
        if not active:
            return {"record_count": 0, "recall_at_50": 1.0}
        sample_count = min(self.config.verification_queries, len(active))
        rng = np.random.default_rng(42)
        positions = np.sort(rng.choice(len(active), size=sample_count, replace=False))
        sampled = [active[int(position)] for position in positions]
        queries = self.embeddings.vectors(sampled)
        count = min(self.config.semantic_neighbours, len(active))
        ann_keys, _ = self.persistent_index.search(queries, count)
        exact_keys = self._exact_neighbours(queries, active, count)
        recalls = [
            len(set(map(int, ann)) & set(map(int, exact))) / count
            for ann, exact in zip(ann_keys, exact_keys, strict=True)
        ]
        recall = float(np.mean(recalls))
        if recall + 1e-12 < self.config.verification_recall:
            raise CatalogError(
                f"ANN recall@{count} is {recall:.4f}, below the required "
                f"{self.config.verification_recall:.4f}"
            )
        return {
            "record_count": len(active),
            "sampled_queries": sample_count,
            f"recall_at_{count}": recall,
        }

    def rebuild_index(self) -> dict[str, Any]:
        active = self.catalog.active_records()
        self.embeddings.get_or_encode(active)
        active = self.catalog.active_records()
        index = self._index_factory()
        if active:
            index.add(
                [record.vector_key for record in active],
                self.embeddings.vectors(active),
            )
        generation = self._next_index_generation()
        temporary = self.paths.semantic_index.with_suffix(".usearch.tmp")
        index.save(temporary)
        checksum = file_sha256(temporary)
        os.replace(temporary, self.paths.semantic_index)
        manifest = {
            "generation": generation,
            "catalog_generation": self.catalog.catalog_generation,
            "model_name": self.config.model_name,
            "preprocessing_version": self.config.preprocessing_version,
            "dimension": self.config.embedding_dimension,
            "record_count": len(active),
            "sha256": checksum,
        }
        atomic_json(self.paths.index_manifest, manifest)
        with self.catalog.transaction():
            self.catalog.add_index_generation(
                generation=generation,
                catalog_generation=self.catalog.catalog_generation,
                index_path=str(self.paths.semantic_index),
                index_sha256=checksum,
                model_name=self.config.model_name,
                preprocessing_version=self.config.preprocessing_version,
                dimension=self.config.embedding_dimension,
                record_count=len(active),
            )
        self.persistent_index = index
        self._index_load_error = None
        return manifest

    def _exact_neighbours(
        self,
        queries: np.ndarray,
        active: Sequence[QuestionRecord],
        count: int,
    ) -> np.ndarray:
        best_scores = np.full((len(queries), count), -np.inf, dtype=np.float32)
        best_keys = np.zeros((len(queries), count), dtype=np.uint64)
        for start in range(0, len(active), 5_000):
            chunk = active[start : start + 5_000]
            vectors = self.embeddings.vectors(chunk)
            scores = queries @ vectors.T
            keys = np.asarray([record.vector_key for record in chunk], dtype=np.uint64)
            combined_scores = np.concatenate((best_scores, scores), axis=1)
            combined_keys = np.concatenate(
                (
                    best_keys,
                    np.broadcast_to(keys, (len(queries), len(keys))),
                ),
                axis=1,
            )
            positions = np.argpartition(combined_scores, -count, axis=1)[:, -count:]
            best_scores = np.take_along_axis(combined_scores, positions, axis=1)
            best_keys = np.take_along_axis(combined_keys, positions, axis=1)
        ordering = np.argsort(-best_scores, axis=1)
        return np.take_along_axis(best_keys, ordering, axis=1)

    def _write_batch_audit(
        self,
        batch_id: str,
        clusters: Sequence[dict[str, Any]],
        removed_to_canonical: Mapping[str, str],
    ) -> Path:
        decisions = [
            {
                key: row[key]
                for key in (
                    "pair_id",
                    "decision",
                    "preferred_id",
                    "updated_at",
                    "left_id",
                    "right_id",
                )
            }
            for row in self.catalog.decision_rows(batch_id)
        ]
        removed_records = {
            record_id: self.catalog.get_record(record_id).raw
            for record_id in removed_to_canonical
        }
        payload = {
            "batch": dict(self.catalog.get_batch(batch_id)),
            "model_name": self.config.model_name,
            "preprocessing_version": self.config.preprocessing_version,
            "decisions": decisions,
            "clusters": list(clusters),
            "removed_to_canonical": dict(removed_to_canonical),
            "removed_records": removed_records,
        }
        path = self.paths.reviews / f"{batch_id}.audit.json"
        atomic_json(path, payload)
        atomic_json(
            self.paths.reviews / f"{batch_id}.decisions.json",
            decisions,
        )
        atomic_json(
            self.paths.reviews / f"{batch_id}.clusters.json",
            list(clusters),
        )
        atomic_json(
            self.paths.reviews / f"{batch_id}.canonical-map.json",
            dict(removed_to_canonical),
        )
        return path

    def _assert_index_consistent(self) -> None:
        if self._index_load_error is not None:
            raise CatalogError(
                "The semantic index could not be loaded "
                f"({self._index_load_error}); run `rebuild-index`."
            )
        catalog_generation = self.catalog.catalog_generation
        if catalog_generation == 0 and not self.paths.index_manifest.exists():
            if self.persistent_index.size != 0:
                raise CatalogError("The catalog is empty but the semantic index is not")
            return
        if (
            not self.paths.index_manifest.exists()
            or not self.paths.semantic_index.exists()
        ):
            raise CatalogError(
                "The semantic index or manifest is missing; run `rebuild-index`."
            )
        manifest = json.loads(self.paths.index_manifest.read_text(encoding="utf-8"))
        if int(manifest["catalog_generation"]) != catalog_generation:
            raise CatalogError(
                "Catalog and semantic-index generations disagree; run `rebuild-index`."
            )
        if manifest["model_name"] != self.config.model_name:
            raise CatalogError(
                "The embedding model changed; run `rebuild-index` with regenerated "
                "embeddings."
            )
        if manifest["preprocessing_version"] != self.config.preprocessing_version:
            raise CatalogError(
                "The preprocessing version changed; regenerate embeddings and rebuild."
            )
        checksum = file_sha256(self.paths.semantic_index)
        if checksum != manifest["sha256"]:
            raise CatalogError(
                "The semantic index checksum is invalid; run `rebuild-index`."
            )
        active_count = len(self.catalog.active_records())
        if (
            int(manifest["record_count"]) != active_count
            or self.persistent_index.size != active_count
        ):
            raise CatalogError(
                "The semantic index count disagrees with the active catalog; "
                "run `rebuild-index`."
            )

    def _index_status(self) -> dict[str, Any]:
        manifest = None
        if self.paths.index_manifest.exists():
            manifest = json.loads(self.paths.index_manifest.read_text(encoding="utf-8"))
        return {
            "path": str(self.paths.semantic_index),
            "exists": self.paths.semantic_index.exists(),
            "loaded_size": self.persistent_index.size,
            "load_error": self._index_load_error,
            "manifest": manifest,
        }

    def _next_index_generation(self) -> int:
        row = self.catalog.latest_index_generation()
        return int(row["generation"]) + 1 if row else 1

    def _reload_persistent_index(self) -> None:
        try:
            self.persistent_index = USearchSemanticIndex(
                self.config,
                path=(
                    self.paths.semantic_index
                    if self.paths.semantic_index.exists()
                    else None
                ),
            )
            self._index_load_error = None
        except Exception as exc:
            self._index_load_error = str(exc)
            self.persistent_index = USearchSemanticIndex(self.config)

    def _require_latest_open_batch(self) -> str:
        batch = self.catalog.latest_batch(committed=False)
        if batch is None:
            raise CatalogError("There is no open batch")
        return str(batch["batch_id"])

    @staticmethod
    def _atomic_text(path: Path, text: str) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
