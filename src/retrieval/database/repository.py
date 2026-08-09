from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from retrieval.database.collections import QUESTION_VECTOR


@dataclass(frozen=True, slots=True)
class RepositoryHit:
    id: str
    question: str
    answer: str
    primary_topic: str
    topics: tuple[str, ...]
    seniority: tuple[str, ...]
    source_title: str
    source_url: str
    section: str
    score: float


class QuestionRepository:
    QUERY_PROPERTIES = (
        "question^4",
        "primary_topic^3",
        "topics^3",
        "topic_labels^2",
        "source_focus^1",
        "ancestors^1",
    )
    RETURN_PROPERTIES = (
        "question_id",
        "question",
        "answer",
        "primary_topic",
        "topics",
        "seniority",
        "source_title",
        "source_url",
        "section",
    )

    def __init__(self, client: Any, collection_name: str) -> None:
        self.collection_name = collection_name
        self.collection = client.collections.use(collection_name)

    def hybrid_search(
        self,
        *,
        query: str,
        vector: list[float],
        seniority: str | None,
        limit: int,
        alpha: float,
    ) -> list[RepositoryHit]:
        from weaviate.classes.query import Filter, HybridFusion, MetadataQuery

        filters = (
            Filter.by_property("seniority").contains_any([seniority])
            if seniority is not None
            else None
        )
        response = self.collection.query.hybrid(
            query=query,
            vector=vector,
            target_vector=QUESTION_VECTOR,
            alpha=alpha,
            fusion_type=HybridFusion.RELATIVE_SCORE,
            query_properties=list(self.QUERY_PROPERTIES),
            filters=filters,
            limit=limit,
            return_properties=list(self.RETURN_PROPERTIES),
            return_metadata=MetadataQuery(score=True),
        )
        hits: list[RepositoryHit] = []
        for value in response.objects:
            properties = value.properties
            hits.append(
                RepositoryHit(
                    id=str(properties["question_id"]),
                    question=str(properties["question"]),
                    answer=str(properties["answer"]),
                    primary_topic=str(properties["primary_topic"]),
                    topics=tuple(str(item) for item in properties.get("topics") or []),
                    seniority=tuple(
                        str(item) for item in properties.get("seniority") or []
                    ),
                    source_title=str(properties.get("source_title") or ""),
                    source_url=str(properties.get("source_url") or ""),
                    section=str(properties.get("section") or ""),
                    score=float(value.metadata.score or 0.0),
                )
            )
        return hits


__all__ = ["QuestionRepository", "RepositoryHit"]
