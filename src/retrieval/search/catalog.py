from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path

from retrieval.search.models import QuestionDocument, SearchHit
from retrieval.text import fts_query

SCHEMA = """
CREATE TABLE questions (
    id TEXT PRIMARY KEY,
    vector_row INTEGER NOT NULL UNIQUE,
    raw_json TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    normalized_question TEXT NOT NULL,
    primary_topic TEXT NOT NULL,
    seniority_json TEXT NOT NULL,
    source_title TEXT NOT NULL,
    source_url TEXT NOT NULL,
    source_focus TEXT NOT NULL,
    question_type TEXT NOT NULL
);
CREATE INDEX idx_questions_primary_topic ON questions(primary_topic);
CREATE INDEX idx_questions_normalized ON questions(normalized_question);
CREATE INDEX idx_questions_source ON questions(source_title);
CREATE TABLE question_topics (
    question_id TEXT NOT NULL REFERENCES questions(id),
    topic TEXT NOT NULL,
    PRIMARY KEY(question_id, topic)
);
CREATE INDEX idx_question_topics_topic ON question_topics(topic);
CREATE TABLE question_ancestors (
    question_id TEXT NOT NULL REFERENCES questions(id),
    ancestor TEXT NOT NULL,
    PRIMARY KEY(question_id, ancestor)
);
CREATE INDEX idx_question_ancestors_ancestor ON question_ancestors(ancestor);
CREATE VIRTUAL TABLE question_fts USING fts5(
    question,
    primary_topic,
    topics,
    source_focus,
    content=''
);
"""


def build_catalog(path: Path, documents: Sequence[QuestionDocument]) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA)
        for document in documents:
            connection.execute(
                """
                INSERT INTO questions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.id,
                    document.vector_row,
                    json.dumps(document.raw, ensure_ascii=False, sort_keys=True),
                    document.question,
                    document.answer,
                    document.normalized_question,
                    document.primary_topic,
                    json.dumps(document.seniority),
                    document.source_title,
                    document.source_url,
                    document.source_focus,
                    document.question_type.value,
                ),
            )
            connection.executemany(
                "INSERT INTO question_topics(question_id, topic) VALUES (?, ?)",
                [(document.id, topic) for topic in dict.fromkeys(document.topics)],
            )
            connection.executemany(
                "INSERT INTO question_ancestors(question_id, ancestor) VALUES (?, ?)",
                [(document.id, value) for value in dict.fromkeys(document.ancestors)],
            )
            connection.execute(
                "INSERT INTO question_fts(rowid, question, primary_topic, topics, source_focus) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    document.vector_row + 1,
                    document.question,
                    " ".join((document.primary_topic, *document.topic_labels)),
                    " ".join((*document.topics, *document.topic_labels)),
                    document.source_focus,
                ),
            )
        connection.commit()
    finally:
        connection.close()


class SearchCatalog:
    def __init__(self, path: Path, *, read_only: bool = True) -> None:
        uri = f"file:{path.as_posix()}?mode=ro" if read_only else str(path)
        self.connection = sqlite3.connect(uri, uri=read_only, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row

    def close(self) -> None:
        self.connection.close()

    @property
    def count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM questions").fetchone()[0])

    def documents(self) -> list[QuestionDocument]:
        rows = self.connection.execute(
            "SELECT vector_row, raw_json FROM questions ORDER BY vector_row"
        ).fetchall()
        return [QuestionDocument.from_row(row) for row in rows]

    def lexical_search(
        self, text: str, limit: int, *, seniority: str | None = None
    ) -> list[SearchHit]:
        query = fts_query(text)
        if not query:
            return []
        seniority_clause = (
            "AND EXISTS (SELECT 1 FROM json_each(q.seniority_json) "
            "WHERE json_each.value = ?)"
            if seniority is not None
            else ""
        )
        parameters: list[object] = [query]
        if seniority is not None:
            parameters.append(seniority)
        parameters.append(limit)
        rows = self.connection.execute(
            f"""
            SELECT q.id, bm25(question_fts, 5.0, 4.0, 3.0, 1.0) AS score
            FROM question_fts
            JOIN questions q ON q.vector_row = question_fts.rowid - 1
            WHERE question_fts MATCH ?
            {seniority_clause}
            ORDER BY score, q.id
            LIMIT ?
            """,
            parameters,
        ).fetchall()
        return [SearchHit(str(row["id"]), -float(row["score"])) for row in rows]

    def metadata_search(
        self,
        weighted_topics: Mapping[str, float],
        fallback_ancestors: Mapping[str, float],
        limit: int,
        *,
        seniority: str | None = None,
    ) -> list[SearchHit]:
        scores: dict[str, float] = {}
        seniority_clause = (
            "AND EXISTS (SELECT 1 FROM json_each(q.seniority_json) "
            "WHERE json_each.value = ?)"
            if seniority is not None
            else ""
        )
        topics = list(weighted_topics)
        if topics:
            placeholders = ",".join("?" for _ in topics)
            parameters: list[object] = [*topics]
            if seniority is not None:
                parameters.append(seniority)
            rows = self.connection.execute(
                f"""
                SELECT q.id, q.primary_topic, qt.topic
                FROM questions q JOIN question_topics qt ON qt.question_id = q.id
                WHERE qt.topic IN ({placeholders})
                {seniority_clause}
                """,
                parameters,
            ).fetchall()
            for row in rows:
                topic = str(row["topic"])
                multiplier = 1.0 if row["primary_topic"] == topic else 0.85
                scores[str(row["id"])] = max(
                    scores.get(str(row["id"]), 0.0),
                    weighted_topics[topic] * multiplier,
                )
        ancestors = list(fallback_ancestors)
        if ancestors:
            placeholders = ",".join("?" for _ in ancestors)
            parameters = [*ancestors]
            if seniority is not None:
                parameters.append(seniority)
            rows = self.connection.execute(
                f"SELECT qa.question_id, qa.ancestor FROM question_ancestors qa "
                f"JOIN questions q ON q.id = qa.question_id "
                f"WHERE qa.ancestor IN ({placeholders}) {seniority_clause}",
                parameters,
            ).fetchall()
            for row in rows:
                identifier = str(row["question_id"])
                score = fallback_ancestors[str(row["ancestor"])]
                scores[identifier] = max(scores.get(identifier, 0.0), score)
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
        return [SearchHit(identifier, score) for identifier, score in ordered]

    def integrity(self) -> dict[str, int]:
        row = self.connection.execute(
            """
            SELECT COUNT(*) AS records, COUNT(DISTINCT vector_row) AS vector_rows,
                   MIN(vector_row) AS min_row, MAX(vector_row) AS max_row
            FROM questions
            """
        ).fetchone()
        return {key: int(row[key] or 0) for key in row.keys()}


__all__ = ["SearchCatalog", "build_catalog"]
