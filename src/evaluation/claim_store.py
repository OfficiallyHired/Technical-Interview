"""Weaviate-backed storage for decomposed ground-truth claims.

Replaces the in-process dict that used to cache decompositions. That dict was
per-process, died with the worker, and grew without bound because every
candidate answer was cached alongside every ground truth. Claims live in
Weaviate now: shared across workers, surviving restarts, and inspectable.

Lookups are point reads on a deterministic UUID derived from the same key the
old dict used, so a hit costs one keyed fetch rather than a search.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from core.config import RetrievalSettings
from core.schemas.evaluation_models import Claim
from evaluation.logger import get_logger

logger = get_logger(__name__)

CLAIM_NAMESPACE = uuid.UUID("6f1d0f6a-9a4b-5c2e-8d33-1b7c9e5a4f20")
CLAIM_SCHEMA_VERSION = "ground-truth-claims-v1"


def claim_key(ground_truth: str, question: str | None = None) -> str:
    """Identity of one decomposition.

    Deliberately the same material the in-memory cache hashed, so behaviour is
    unchanged by the move to Weaviate.
    """
    return hashlib.sha256(f"{question or ''}\0{ground_truth}".encode()).hexdigest()


def claim_uuid(key: str) -> uuid.UUID:
    return uuid.uuid5(CLAIM_NAMESPACE, key)


class ClaimStore:
    """Read/write decomposed ground-truth claims in Weaviate."""

    def __init__(self, client: Any, settings: RetrievalSettings | None = None) -> None:
        self.client = client
        self.settings = settings or RetrievalSettings()
        self.name = self.settings.claims_collection

    def ensure_collection(self) -> Any:
        if self.client.collections.exists(self.name):
            return self.client.collections.use(self.name)
        from weaviate.classes.config import DataType, Property, Tokenization

        return self.client.collections.create(
            name=self.name,
            # No vector: every access is a keyed point read, never a similarity
            # search, so an index here would be dead weight.
            vector_config=None,
            properties=[
                Property(
                    name="claim_key",
                    data_type=DataType.TEXT,
                    tokenization=Tokenization.FIELD,
                    index_filterable=True,
                    index_searchable=False,
                ),
                Property(
                    name="question",
                    data_type=DataType.TEXT,
                    index_filterable=False,
                    index_searchable=False,
                ),
                Property(
                    name="ground_truth",
                    data_type=DataType.TEXT,
                    index_filterable=False,
                    index_searchable=False,
                ),
                Property(
                    name="claims_json",
                    data_type=DataType.TEXT,
                    index_filterable=False,
                    index_searchable=False,
                ),
                Property(
                    name="claim_count",
                    data_type=DataType.INT,
                    index_filterable=True,
                    index_searchable=False,
                ),
                Property(
                    name="model",
                    data_type=DataType.TEXT,
                    tokenization=Tokenization.FIELD,
                    index_filterable=True,
                    index_searchable=False,
                ),
                Property(
                    name="prompt_version",
                    data_type=DataType.TEXT,
                    tokenization=Tokenization.FIELD,
                    index_filterable=True,
                    index_searchable=False,
                ),
                Property(
                    name="schema_version",
                    data_type=DataType.TEXT,
                    tokenization=Tokenization.FIELD,
                    index_filterable=True,
                    index_searchable=False,
                ),
                Property(
                    name="created_at",
                    data_type=DataType.TEXT,
                    index_filterable=False,
                    index_searchable=False,
                ),
            ],
        )

    def get(self, key: str) -> list[Claim] | None:
        """Return stored claims for this key, or None when absent or unreadable.

        A malformed row is treated as a miss rather than an error: the caller
        can always regenerate, and failing an interview turn over a corrupt
        cache row would be the wrong trade.
        """
        collection = self.ensure_collection()
        stored = collection.query.fetch_object_by_id(claim_uuid(key))
        if stored is None:
            return None
        payload = stored.properties.get("claims_json")
        if not isinstance(payload, str):
            return None
        try:
            return [Claim(**item) for item in json.loads(payload)]
        except (json.JSONDecodeError, TypeError, ValueError):
            logger.info("Discarding unreadable claim row for key %s", key[:12])
            return None

    def put(
        self,
        key: str,
        claims: list[Claim],
        *,
        ground_truth: str,
        question: str | None = None,
        model: str = "",
        prompt_version: str = "",
    ) -> None:
        collection = self.ensure_collection()
        properties = {
            "claim_key": key,
            "question": question or "",
            "ground_truth": ground_truth,
            "claims_json": json.dumps(
                [claim.model_dump() for claim in claims], ensure_ascii=False
            ),
            "claim_count": len(claims),
            "model": model,
            "prompt_version": prompt_version,
            "schema_version": CLAIM_SCHEMA_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
        }
        identifier = claim_uuid(key)
        # Deterministic UUID means a re-decomposition overwrites its own row
        # instead of accumulating duplicates.
        if collection.data.exists(identifier):
            collection.data.replace(uuid=identifier, properties=properties)
        else:
            collection.data.insert(uuid=identifier, properties=properties)

    def put_many(self, entries: Iterable[dict[str, Any]]) -> int:
        """Bulk-load decompositions that already exist, e.g. the ones the question
        bank ships in its `claims` field. Skips rows already present so a re-run
        is cheap and idempotent."""
        collection = self.ensure_collection()
        written = 0
        with collection.batch.fixed_size(batch_size=100) as batch:
            for entry in entries:
                ground_truth = str(entry["ground_truth"])
                question = entry.get("question") or ""
                key = claim_key(ground_truth, entry.get("key_question"))
                identifier = claim_uuid(key)
                if collection.data.exists(identifier):
                    continue
                claims = [
                    item if isinstance(item, Claim) else Claim(**item)
                    for item in entry["claims"]
                ]
                batch.add_object(
                    uuid=identifier,
                    properties={
                        "claim_key": key,
                        "question": question,
                        "ground_truth": ground_truth,
                        "claims_json": json.dumps(
                            [claim.model_dump() for claim in claims],
                            ensure_ascii=False,
                        ),
                        "claim_count": len(claims),
                        "model": str(entry.get("model") or ""),
                        "prompt_version": str(entry.get("prompt_version") or ""),
                        "schema_version": CLAIM_SCHEMA_VERSION,
                        "created_at": datetime.now(UTC).isoformat(),
                    },
                )
                written += 1
        failures = list(collection.batch.failed_objects)
        if failures:
            raise RuntimeError(
                f"Claim seeding failed for {len(failures)} rows: {failures[0]}"
            )
        return written

    def count(self) -> int:
        collection = self.ensure_collection()
        return int(collection.aggregate.over_all(total_count=True).total_count)


__all__ = [
    "CLAIM_SCHEMA_VERSION",
    "ClaimStore",
    "claim_key",
    "claim_uuid",
]
