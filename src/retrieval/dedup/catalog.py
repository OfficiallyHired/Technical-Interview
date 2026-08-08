from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from retrieval.dedup.models import (
    BatchState,
    CandidatePair,
    Decision,
    QuestionRecord,
    RecordState,
)


class CatalogError(RuntimeError):
    pass


class DuplicateBatchError(CatalogError):
    pass


class RecordConflictError(CatalogError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat()


SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batches (
    batch_id TEXT PRIMARY KEY,
    batch_hash TEXT NOT NULL UNIQUE,
    input_path TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('staged', 'review', 'committed')),
    is_initial INTEGER NOT NULL DEFAULT 0,
    model_name TEXT NOT NULL,
    preprocessing_version TEXT NOT NULL,
    record_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    committed_at TEXT
);

CREATE TABLE IF NOT EXISTS records (
    id TEXT PRIMARY KEY,
    record_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    normalized_question TEXT NOT NULL,
    question_hash TEXT NOT NULL,
    answer_hash TEXT NOT NULL,
    fts_text TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('staged', 'active', 'duplicate')),
    batch_id TEXT NOT NULL REFERENCES batches(batch_id),
    vector_key INTEGER NOT NULL UNIQUE,
    embedding_file TEXT,
    embedding_row INTEGER,
    embedding_model TEXT,
    embedding_preprocessing TEXT,
    embedding_dimension INTEGER,
    original_order INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_records_state ON records(state);
CREATE INDEX IF NOT EXISTS idx_records_batch ON records(batch_id);
CREATE INDEX IF NOT EXISTS idx_records_qhash ON records(question_hash);
CREATE INDEX IF NOT EXISTS idx_records_ahash ON records(answer_hash);

CREATE TABLE IF NOT EXISTS embedding_cache (
    content_hash TEXT NOT NULL,
    model_name TEXT NOT NULL,
    preprocessing_version TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    embedding_file TEXT NOT NULL,
    embedding_row INTEGER NOT NULL,
    PRIMARY KEY (content_hash, model_name, preprocessing_version, dimension)
);

CREATE TABLE IF NOT EXISTS candidate_pairs (
    pair_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES batches(batch_id),
    left_id TEXT NOT NULL REFERENCES records(id),
    right_id TEXT NOT NULL REFERENCES records(id),
    scope TEXT NOT NULL,
    question_cosine REAL NOT NULL,
    answer_cosine REAL NOT NULL,
    -- lexical_similarity is retained as a compatibility alias for question
    -- lexical similarity in catalogs created before the two-feature migration.
    lexical_similarity REAL NOT NULL,
    question_lexical_similarity REAL NOT NULL,
    answer_lexical_similarity REAL NOT NULL,
    token_jaccard REAL NOT NULL,
    primary_topic_same REAL NOT NULL,
    topic_jaccard REAL NOT NULL,
    ancestor_jaccard REAL NOT NULL,
    same_source REAL NOT NULL,
    question_length_ratio REAL NOT NULL,
    score REAL NOT NULL,
    forced_reason TEXT,
    probability REAL,
    classifier_version INTEGER,
    rank INTEGER,
    calibration INTEGER NOT NULL DEFAULT 0,
    review INTEGER NOT NULL DEFAULT 0,
    UNIQUE (left_id, right_id)
);
CREATE INDEX IF NOT EXISTS idx_pairs_batch ON candidate_pairs(batch_id);
CREATE INDEX IF NOT EXISTS idx_pairs_review ON candidate_pairs(batch_id, review, rank);
CREATE INDEX IF NOT EXISTS idx_pairs_calibration
    ON candidate_pairs(batch_id, calibration, rank);

CREATE TABLE IF NOT EXISTS decisions (
    pair_id TEXT PRIMARY KEY REFERENCES candidate_pairs(pair_id) ON DELETE CASCADE,
    decision TEXT NOT NULL CHECK (
        decision IN ('duplicate', 'related', 'distinct', 'unsure')
    ),
    preferred_id TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS canonical_map (
    removed_id TEXT PRIMARY KEY REFERENCES records(id),
    canonical_id TEXT NOT NULL REFERENCES records(id),
    batch_id TEXT NOT NULL REFERENCES batches(batch_id),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cluster_choices (
    cluster_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES batches(batch_id),
    canonical_id TEXT NOT NULL REFERENCES records(id),
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS index_generations (
    generation INTEGER PRIMARY KEY,
    catalog_generation INTEGER NOT NULL,
    index_path TEXT NOT NULL,
    index_sha256 TEXT NOT NULL,
    model_name TEXT NOT NULL,
    preprocessing_version TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    record_count INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
"""


class RecordCatalog:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        # FastAPI executes synchronous review handlers in worker threads. The
        # application has one reviewer and one catalog connection, so allow that
        # connection to cross those thread boundaries.
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA journal_mode = WAL")
        self.connection.execute("PRAGMA synchronous = FULL")
        self.connection.executescript(SCHEMA)
        self._ensure_record_embedding_columns()
        self._ensure_candidate_columns()
        self.connection.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_pairs_question_cosine
                ON candidate_pairs(batch_id, question_cosine);
            CREATE INDEX IF NOT EXISTS idx_pairs_answer_cosine
                ON candidate_pairs(batch_id, answer_cosine);
            CREATE INDEX IF NOT EXISTS idx_pairs_question_lexical
                ON candidate_pairs(batch_id, question_lexical_similarity);
            CREATE INDEX IF NOT EXISTS idx_pairs_answer_lexical
                ON candidate_pairs(batch_id, answer_lexical_similarity);
            """
        )
        try:
            self.connection.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS question_fts "
                "USING fts5(record_id UNINDEXED, text, tokenize='unicode61 "
                "remove_diacritics 2')"
            )
        except sqlite3.OperationalError as exc:
            raise CatalogError(
                "This Python SQLite build does not provide FTS5, which the "
                "deduplication lexical index requires."
            ) from exc
        self.connection.commit()
        if self.get_metadata("catalog_generation") is None:
            self.set_metadata("catalog_generation", "0")

    def _ensure_record_embedding_columns(self) -> None:
        columns = {
            str(row["name"])
            for row in self.connection.execute("PRAGMA table_info(records)")
        }
        additions = {
            "embedding_model": "TEXT",
            "embedding_preprocessing": "TEXT",
            "embedding_dimension": "INTEGER",
        }
        for name, data_type in additions.items():
            if name not in columns:
                self.connection.execute(
                    f"ALTER TABLE records ADD COLUMN {name} {data_type}"
                )

    def _ensure_candidate_columns(self) -> None:
        columns = {
            str(row["name"])
            for row in self.connection.execute("PRAGMA table_info(candidate_pairs)")
        }
        additions = {
            "classifier_version": "INTEGER",
            "question_lexical_similarity": "REAL",
            "answer_lexical_similarity": "REAL",
        }
        for name, data_type in additions.items():
            if name not in columns:
                self.connection.execute(
                    f"ALTER TABLE candidate_pairs ADD COLUMN {name} {data_type}"
                )
        self.connection.execute(
            """
            UPDATE candidate_pairs
            SET question_lexical_similarity = lexical_similarity
            WHERE question_lexical_similarity IS NULL
            """
        )

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> RecordCatalog:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        if self.connection.in_transaction:
            yield self.connection
            return
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            yield self.connection
        except BaseException:
            self.connection.rollback()
            raise
        else:
            self.connection.commit()

    def get_metadata(self, key: str) -> str | None:
        row = self.connection.execute(
            "SELECT value FROM metadata WHERE key = ?", (key,)
        ).fetchone()
        return str(row["value"]) if row else None

    def set_metadata(self, key: str, value: str) -> None:
        with self.transaction():
            self.connection.execute(
                "INSERT INTO metadata(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    @property
    def catalog_generation(self) -> int:
        return int(self.get_metadata("catalog_generation") or "0")

    def next_vector_key(self) -> int:
        row = self.connection.execute(
            "SELECT COALESCE(MAX(vector_key), 0) + 1 AS next_key FROM records"
        ).fetchone()
        return int(row["next_key"])

    def next_original_order(self) -> int:
        row = self.connection.execute(
            "SELECT COALESCE(MAX(original_order), -1) + 1 AS next_order FROM records"
        ).fetchone()
        return int(row["next_order"])

    def batch_by_hash(self, batch_hash: str) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM batches WHERE batch_hash = ?", (batch_hash,)
        ).fetchone()

    def get_batch(self, batch_id: str) -> sqlite3.Row:
        row = self.connection.execute(
            "SELECT * FROM batches WHERE batch_id = ?", (batch_id,)
        ).fetchone()
        if row is None:
            raise CatalogError(f"Unknown batch {batch_id!r}")
        return row

    def latest_batch(self, *, committed: bool | None = None) -> sqlite3.Row | None:
        clause = ""
        params: tuple[Any, ...] = ()
        if committed is True:
            clause = "WHERE state = ?"
            params = (BatchState.COMMITTED,)
        elif committed is False:
            clause = "WHERE state != ?"
            params = (BatchState.COMMITTED,)
        return self.connection.execute(
            f"SELECT * FROM batches {clause} ORDER BY created_at DESC LIMIT 1",
            params,
        ).fetchone()

    def list_batches(self) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                "SELECT * FROM batches ORDER BY created_at DESC"
            ).fetchall()
        )

    def stage_batch(
        self,
        *,
        batch_id: str,
        batch_hash: str,
        input_path: str,
        model_name: str,
        preprocessing_version: str,
        records: Sequence[QuestionRecord],
        is_initial: bool,
    ) -> list[QuestionRecord]:
        if self.batch_by_hash(batch_hash):
            raise DuplicateBatchError(
                f"Batch content {batch_hash[:12]} has already been imported"
            )
        to_add: list[QuestionRecord] = []
        for record in records:
            existing = self.connection.execute(
                "SELECT content_hash FROM records WHERE id = ?", (record.id,)
            ).fetchone()
            if existing:
                if existing["content_hash"] != record.content_hash:
                    raise RecordConflictError(
                        f"Record id {record.id!r} already exists with different content"
                    )
                continue
            to_add.append(record)
        if not to_add:
            raise CatalogError("The batch contains no new records")
        added: list[QuestionRecord] = []
        with self.transaction():
            self.connection.execute(
                """
                INSERT INTO batches(
                    batch_id, batch_hash, input_path, state, is_initial,
                    model_name, preprocessing_version, record_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    batch_hash,
                    input_path,
                    BatchState.STAGED,
                    int(is_initial),
                    model_name,
                    preprocessing_version,
                    len(to_add),
                    _now(),
                ),
            )
            for record in to_add:
                self.connection.execute(
                    """
                    INSERT INTO records(
                        id, record_json, content_hash, normalized_question,
                        question_hash, answer_hash, fts_text, state, batch_id,
                        vector_key, embedding_file, embedding_row,
                        embedding_model, embedding_preprocessing,
                        embedding_dimension, original_order, created_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        record.id,
                        record.json(),
                        record.content_hash,
                        record.normalized_question,
                        record.question_hash,
                        record.answer_hash,
                        record.fts_text,
                        RecordState.STAGED,
                        batch_id,
                        record.vector_key,
                        record.embedding_file,
                        record.embedding_row,
                        record.embedding_model,
                        record.embedding_preprocessing,
                        record.embedding_dimension,
                        record.original_order,
                        _now(),
                    ),
                )
                self.connection.execute(
                    "INSERT INTO question_fts(record_id, text) VALUES (?, ?)",
                    (record.id, record.fts_text),
                )
                added.append(record)
        return added

    @staticmethod
    def _record_from_row(row: sqlite3.Row) -> QuestionRecord:
        raw = json.loads(row["record_json"])
        return QuestionRecord(
            id=str(row["id"]),
            question=str(raw["question"]),
            answer=str(raw["answer"]),
            raw=raw,
            content_hash=str(row["content_hash"]),
            normalized_question=str(row["normalized_question"]),
            question_hash=str(row["question_hash"]),
            answer_hash=str(row["answer_hash"]),
            fts_text=str(row["fts_text"]),
            state=str(row["state"]),
            batch_id=str(row["batch_id"]),
            vector_key=int(row["vector_key"]),
            embedding_file=(
                str(row["embedding_file"]) if row["embedding_file"] else None
            ),
            embedding_row=(
                int(row["embedding_row"]) if row["embedding_row"] is not None else None
            ),
            embedding_model=(
                str(row["embedding_model"]) if row["embedding_model"] else None
            ),
            embedding_preprocessing=(
                str(row["embedding_preprocessing"])
                if row["embedding_preprocessing"]
                else None
            ),
            embedding_dimension=(
                int(row["embedding_dimension"])
                if row["embedding_dimension"] is not None
                else None
            ),
            original_order=int(row["original_order"]),
        )

    def get_record(self, record_id: str) -> QuestionRecord:
        row = self.connection.execute(
            "SELECT * FROM records WHERE id = ?", (record_id,)
        ).fetchone()
        if row is None:
            raise CatalogError(f"Unknown record {record_id!r}")
        return self._record_from_row(row)

    def records_by_ids(self, record_ids: Iterable[str]) -> dict[str, QuestionRecord]:
        ids = list(dict.fromkeys(record_ids))
        result: dict[str, QuestionRecord] = {}
        for start in range(0, len(ids), 900):
            chunk = ids[start : start + 900]
            marks = ",".join("?" for _ in chunk)
            rows = self.connection.execute(
                f"SELECT * FROM records WHERE id IN ({marks})", chunk
            ).fetchall()
            result.update((str(row["id"]), self._record_from_row(row)) for row in rows)
        return result

    def records_by_vector_keys(
        self, vector_keys: Iterable[int]
    ) -> dict[int, QuestionRecord]:
        keys = list(dict.fromkeys(int(key) for key in vector_keys))
        result: dict[int, QuestionRecord] = {}
        for start in range(0, len(keys), 900):
            chunk = keys[start : start + 900]
            marks = ",".join("?" for _ in chunk)
            rows = self.connection.execute(
                f"SELECT * FROM records WHERE vector_key IN ({marks})", chunk
            ).fetchall()
            result.update(
                (
                    int(row["vector_key"]),
                    self._record_from_row(row),
                )
                for row in rows
            )
        return result

    def records_for_batch(self, batch_id: str) -> list[QuestionRecord]:
        rows = self.connection.execute(
            "SELECT * FROM records WHERE batch_id = ? ORDER BY original_order",
            (batch_id,),
        ).fetchall()
        return [self._record_from_row(row) for row in rows]

    def records_in_state(self, state: RecordState | str) -> list[QuestionRecord]:
        rows = self.connection.execute(
            "SELECT * FROM records WHERE state = ? ORDER BY original_order",
            (str(state),),
        ).fetchall()
        return [self._record_from_row(row) for row in rows]

    def active_records(self) -> list[QuestionRecord]:
        return self.records_in_state(RecordState.ACTIVE)

    def attach_embedding(
        self,
        record_id: str,
        *,
        embedding_file: str,
        embedding_row: int,
        model_name: str,
        preprocessing_version: str,
        dimension: int,
    ) -> None:
        record = self.get_record(record_id)
        with self.transaction():
            self.connection.execute(
                """
                UPDATE records SET
                    embedding_file = ?, embedding_row = ?,
                    embedding_model = ?, embedding_preprocessing = ?,
                    embedding_dimension = ?
                WHERE id = ?
                """,
                (
                    embedding_file,
                    embedding_row,
                    model_name,
                    preprocessing_version,
                    dimension,
                    record_id,
                ),
            )
            self.connection.execute(
                """
                INSERT INTO embedding_cache(
                    content_hash, model_name, preprocessing_version, dimension,
                    embedding_file, embedding_row
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(
                    content_hash, model_name, preprocessing_version, dimension
                ) DO UPDATE SET
                    embedding_file = excluded.embedding_file,
                    embedding_row = excluded.embedding_row
                """,
                (
                    record.content_hash,
                    model_name,
                    preprocessing_version,
                    dimension,
                    embedding_file,
                    embedding_row,
                ),
            )

    def cached_embedding(
        self,
        content_hash: str,
        model_name: str,
        preprocessing_version: str,
        dimension: int,
    ) -> sqlite3.Row | None:
        return self.connection.execute(
            """
            SELECT embedding_file, embedding_row
            FROM embedding_cache
            WHERE content_hash = ? AND model_name = ?
              AND preprocessing_version = ? AND dimension = ?
            """,
            (content_hash, model_name, preprocessing_version, dimension),
        ).fetchone()

    def lexical_neighbours(self, record: QuestionRecord, *, limit: int) -> list[str]:
        tokens = record.fts_text.split()
        if not tokens:
            return []
        query = " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)
        rows = self.connection.execute(
            """
            SELECT f.record_id, bm25(question_fts) AS score
            FROM question_fts AS f
            JOIN records AS r ON r.id = f.record_id
            WHERE question_fts MATCH ?
              AND f.record_id != ?
              AND (
                  r.state = 'active'
                  OR (r.state = 'staged' AND r.batch_id = ?)
              )
            ORDER BY score
            LIMIT ?
            """,
            (query, record.id, record.batch_id, limit),
        ).fetchall()
        return [str(row["record_id"]) for row in rows]

    def exact_neighbours(
        self, record: QuestionRecord, *, hash_column: str
    ) -> list[str]:
        if hash_column not in {"question_hash", "answer_hash"}:
            raise ValueError(f"Unsupported hash column {hash_column!r}")
        value = getattr(record, hash_column)
        rows = self.connection.execute(
            f"""
            SELECT id FROM records
            WHERE {hash_column} = ? AND id != ?
              AND (
                  state = 'active'
                  OR (state = 'staged' AND batch_id = ?)
              )
            """,
            (value, record.id, record.batch_id),
        ).fetchall()
        return [str(row["id"]) for row in rows]

    def save_candidates(self, pairs: Sequence[CandidatePair]) -> None:
        if not pairs:
            return
        rows = [
            (
                pair.pair_id,
                pair.batch_id,
                pair.left_id,
                pair.right_id,
                pair.scope,
                pair.question_cosine,
                pair.answer_cosine,
                pair.question_lexical_similarity,
                pair.question_lexical_similarity,
                pair.answer_lexical_similarity,
                pair.token_jaccard,
                pair.primary_topic_same,
                pair.topic_jaccard,
                pair.ancestor_jaccard,
                pair.same_source,
                pair.question_length_ratio,
                pair.score,
                pair.forced_reason,
                pair.probability,
                pair.classifier_version,
                pair.rank,
                int(pair.calibration),
                int(pair.review),
            )
            for pair in pairs
        ]
        with self.transaction():
            self.connection.executemany(
                """
                INSERT INTO candidate_pairs(
                    pair_id, batch_id, left_id, right_id, scope,
                    question_cosine, answer_cosine, lexical_similarity,
                    question_lexical_similarity, answer_lexical_similarity,
                    token_jaccard, primary_topic_same, topic_jaccard,
                    ancestor_jaccard, same_source, question_length_ratio,
                    score, forced_reason, probability, classifier_version,
                    rank, calibration, review
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?
                )
                ON CONFLICT(pair_id) DO UPDATE SET
                    question_cosine = excluded.question_cosine,
                    answer_cosine = excluded.answer_cosine,
                    lexical_similarity = excluded.lexical_similarity,
                    question_lexical_similarity =
                        excluded.question_lexical_similarity,
                    answer_lexical_similarity =
                        excluded.answer_lexical_similarity,
                    token_jaccard = excluded.token_jaccard,
                    primary_topic_same = excluded.primary_topic_same,
                    topic_jaccard = excluded.topic_jaccard,
                    ancestor_jaccard = excluded.ancestor_jaccard,
                    same_source = excluded.same_source,
                    question_length_ratio = excluded.question_length_ratio,
                    score = excluded.score,
                    forced_reason = COALESCE(
                        excluded.forced_reason, candidate_pairs.forced_reason
                    ),
                    probability = COALESCE(
                        excluded.probability, candidate_pairs.probability
                    ),
                    classifier_version = COALESCE(
                        excluded.classifier_version,
                        candidate_pairs.classifier_version
                    ),
                    rank = COALESCE(excluded.rank, candidate_pairs.rank),
                    calibration = MAX(
                        excluded.calibration, candidate_pairs.calibration
                    ),
                    review = MAX(excluded.review, candidate_pairs.review)
                """,
                rows,
            )

    @staticmethod
    def _candidate_from_row(row: sqlite3.Row) -> CandidatePair:
        return CandidatePair(
            pair_id=str(row["pair_id"]),
            batch_id=str(row["batch_id"]),
            left_id=str(row["left_id"]),
            right_id=str(row["right_id"]),
            scope=str(row["scope"]),
            question_cosine=float(row["question_cosine"]),
            answer_cosine=float(row["answer_cosine"]),
            question_lexical_similarity=float(
                row["question_lexical_similarity"]
                if row["question_lexical_similarity"] is not None
                else row["lexical_similarity"]
            ),
            answer_lexical_similarity=float(
                row["answer_lexical_similarity"]
                if row["answer_lexical_similarity"] is not None
                else 0.0
            ),
            token_jaccard=float(row["token_jaccard"]),
            primary_topic_same=float(row["primary_topic_same"]),
            topic_jaccard=float(row["topic_jaccard"]),
            ancestor_jaccard=float(row["ancestor_jaccard"]),
            same_source=float(row["same_source"]),
            question_length_ratio=float(row["question_length_ratio"]),
            score=float(row["score"]),
            forced_reason=(str(row["forced_reason"]) if row["forced_reason"] else None),
            probability=(
                float(row["probability"]) if row["probability"] is not None else None
            ),
            classifier_version=(
                int(row["classifier_version"])
                if row["classifier_version"] is not None
                else None
            ),
            rank=int(row["rank"]) if row["rank"] is not None else None,
            calibration=bool(row["calibration"]),
            review=bool(row["review"]),
        )

    def incomplete_lexical_feature_count(self, batch_id: str | None = None) -> int:
        clause = ""
        params: tuple[str, ...] = ()
        if batch_id is not None:
            clause = " AND batch_id = ?"
            params = (batch_id,)
        row = self.connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM candidate_pairs
            WHERE (
                question_lexical_similarity IS NULL
                OR answer_lexical_similarity IS NULL
            )
            """
            + clause,
            params,
        ).fetchone()
        return int(row["count"])

    def update_lexical_features(
        self,
        batch_id: str,
        updates: Iterable[tuple[float, float, float, str]],
    ) -> int:
        values = list(updates)
        with self.transaction():
            self.connection.executemany(
                """
                UPDATE candidate_pairs
                SET lexical_similarity = ?,
                    question_lexical_similarity = ?,
                    answer_lexical_similarity = ?,
                    score = ?,
                    probability = NULL,
                    classifier_version = NULL,
                    review = 0
                WHERE pair_id = ? AND batch_id = ?
                """,
                [
                    (
                        question_lexical,
                        question_lexical,
                        answer_lexical,
                        score,
                        pair_id_value,
                        batch_id,
                    )
                    for (
                        question_lexical,
                        answer_lexical,
                        score,
                        pair_id_value,
                    ) in values
                ],
            )
            ordered = self.connection.execute(
                """
                SELECT pair_id
                FROM candidate_pairs
                WHERE batch_id = ?
                ORDER BY (forced_reason IS NULL), score DESC, pair_id
                """,
                (batch_id,),
            ).fetchall()
            self.connection.executemany(
                "UPDATE candidate_pairs SET rank = ? WHERE pair_id = ?",
                [
                    (rank, str(row["pair_id"]))
                    for rank, row in enumerate(ordered, start=1)
                ],
            )
        return len(values)

    def candidates(
        self,
        batch_id: str,
        *,
        calibration: bool | None = None,
        review: bool | None = None,
    ) -> list[CandidatePair]:
        clauses = ["batch_id = ?"]
        params: list[Any] = [batch_id]
        if calibration is not None:
            clauses.append("calibration = ?")
            params.append(int(calibration))
        if review is not None:
            clauses.append("review = ?")
            params.append(int(review))
        rows = self.connection.execute(
            "SELECT * FROM candidate_pairs WHERE "
            + " AND ".join(clauses)
            + " ORDER BY COALESCE(rank, 2147483647), score DESC, pair_id",
            params,
        ).fetchall()
        return [self._candidate_from_row(row) for row in rows]

    def mark_candidate_flags(
        self,
        pair_ids: Iterable[str],
        *,
        calibration: bool | None = None,
        review: bool | None = None,
    ) -> None:
        assignments: list[str] = []
        values: list[Any] = []
        if calibration is not None:
            assignments.append("calibration = ?")
            values.append(int(calibration))
        if review is not None:
            assignments.append("review = ?")
            values.append(int(review))
        if not assignments:
            return
        rows = [(*values, pair) for pair in pair_ids]
        with self.transaction():
            self.connection.executemany(
                "UPDATE candidate_pairs SET "
                + ", ".join(assignments)
                + " WHERE pair_id = ?",
                rows,
            )

    def replace_candidate_queue(
        self,
        batch_id: str,
        pair_ids: Iterable[str],
        *,
        queue: str,
    ) -> None:
        if queue not in {"calibration", "review"}:
            raise ValueError("queue must be 'calibration' or 'review'")
        selected = list(dict.fromkeys(pair_ids))
        with self.transaction():
            self.connection.execute(
                f"UPDATE candidate_pairs SET {queue} = 0 WHERE batch_id = ?",
                (batch_id,),
            )
            self.connection.executemany(
                f"UPDATE candidate_pairs SET {queue} = 1 "
                "WHERE batch_id = ? AND pair_id = ?",
                [(batch_id, pair_id_value) for pair_id_value in selected],
            )

    def update_probabilities(
        self,
        updates: Iterable[tuple[float, int, int, str]],
    ) -> None:
        with self.transaction():
            self.connection.executemany(
                "UPDATE candidate_pairs SET "
                "probability = ?, rank = ?, classifier_version = ? "
                "WHERE pair_id = ?",
                list(updates),
            )

    def save_decision(
        self,
        pair_id_value: str,
        decision: Decision,
        preferred_id: str | None,
    ) -> None:
        pair = self.connection.execute(
            "SELECT left_id, right_id FROM candidate_pairs WHERE pair_id = ?",
            (pair_id_value,),
        ).fetchone()
        if pair is None:
            raise CatalogError(f"Unknown candidate pair {pair_id_value!r}")
        if decision is Decision.DUPLICATE:
            if preferred_id not in {pair["left_id"], pair["right_id"]}:
                raise CatalogError(
                    "A duplicate decision must prefer the left or right record"
                )
        elif preferred_id is not None:
            raise CatalogError("preferred_id is only valid for a duplicate decision")
        with self.transaction():
            self.connection.execute(
                """
                INSERT INTO decisions(pair_id, decision, preferred_id, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(pair_id) DO UPDATE SET
                    decision = excluded.decision,
                    preferred_id = excluded.preferred_id,
                    updated_at = excluded.updated_at
                """,
                (pair_id_value, decision, preferred_id, _now()),
            )

    def delete_decision(self, pair_id_value: str) -> None:
        with self.transaction():
            self.connection.execute(
                "DELETE FROM decisions WHERE pair_id = ?", (pair_id_value,)
            )

    def decisions_for_batch(self, batch_id: str) -> dict[str, sqlite3.Row]:
        rows = self.connection.execute(
            """
            SELECT d.*, p.left_id, p.right_id
            FROM decisions AS d
            JOIN candidate_pairs AS p ON p.pair_id = d.pair_id
            WHERE p.batch_id = ?
            """,
            (batch_id,),
        ).fetchall()
        return {str(row["pair_id"]): row for row in rows}

    def decision_rows(self, batch_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT d.*, p.left_id, p.right_id, p.calibration, p.review
                FROM decisions AS d
                JOIN candidate_pairs AS p ON p.pair_id = d.pair_id
                WHERE p.batch_id = ?
                ORDER BY p.rank, p.pair_id
                """,
                (batch_id,),
            ).fetchall()
        )

    def progress(self, batch_id: str, *, queue: str = "review") -> dict[str, int]:
        if queue not in {"review", "calibration"}:
            raise ValueError("queue must be 'review' or 'calibration'")
        rows = self.connection.execute(
            f"""
            SELECT COALESCE(d.decision, 'pending') AS decision, COUNT(*) AS count
            FROM candidate_pairs AS p
            LEFT JOIN decisions AS d ON d.pair_id = p.pair_id
            WHERE p.batch_id = ? AND p.{queue} = 1
            GROUP BY COALESCE(d.decision, 'pending')
            """,
            (batch_id,),
        ).fetchall()
        result = {
            "pending": 0,
            "duplicate": 0,
            "related": 0,
            "distinct": 0,
            "unsure": 0,
        }
        for row in rows:
            result[str(row["decision"])] = int(row["count"])
        result["total"] = sum(result.values())
        result["resolved"] = (
            result["duplicate"] + result["related"] + result["distinct"]
        )
        return result

    def save_cluster_choice(
        self, cluster_id: str, batch_id: str, canonical_id: str
    ) -> None:
        with self.transaction():
            self.connection.execute(
                """
                INSERT INTO cluster_choices(
                    cluster_id, batch_id, canonical_id, updated_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(cluster_id) DO UPDATE SET
                    canonical_id = excluded.canonical_id,
                    updated_at = excluded.updated_at
                """,
                (cluster_id, batch_id, canonical_id, _now()),
            )

    def cluster_choices(self, batch_id: str) -> dict[str, str]:
        rows = self.connection.execute(
            "SELECT cluster_id, canonical_id FROM cluster_choices WHERE batch_id = ?",
            (batch_id,),
        ).fetchall()
        return {str(row["cluster_id"]): str(row["canonical_id"]) for row in rows}

    def latest_index_generation(self) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM index_generations ORDER BY generation DESC LIMIT 1"
        ).fetchone()

    def add_index_generation(
        self,
        *,
        generation: int,
        catalog_generation: int,
        index_path: str,
        index_sha256: str,
        model_name: str,
        preprocessing_version: str,
        dimension: int,
        record_count: int,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO index_generations(
                generation, catalog_generation, index_path, index_sha256,
                model_name, preprocessing_version, dimension, record_count,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                generation,
                catalog_generation,
                index_path,
                index_sha256,
                model_name,
                preprocessing_version,
                dimension,
                record_count,
                _now(),
            ),
        )

    def raw_status(self) -> dict[str, Any]:
        record_counts = {
            str(row["state"]): int(row["count"])
            for row in self.connection.execute(
                "SELECT state, COUNT(*) AS count FROM records GROUP BY state"
            ).fetchall()
        }
        latest = self.latest_index_generation()
        return {
            "catalog": str(self.path),
            "catalog_generation": self.catalog_generation,
            "records": record_counts,
            "batches": [dict(row) for row in self.list_batches()],
            "latest_index_generation": dict(latest) if latest else None,
        }
