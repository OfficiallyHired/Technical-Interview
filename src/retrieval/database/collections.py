from __future__ import annotations

import hashlib
import re
import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from retrieval.core.config import RetrievalSettings
from retrieval.core.exceptions import IndexVerificationError
from retrieval.core.model_specs import EmbeddingModelSpec
from retrieval.indexing.loader import LoadedCorpus, QuestionRecord, canonical_json

QUESTION_SCHEMA_VERSION = "interview-questions-v1"
QUESTION_VECTOR = "question_embedding"
QUESTION_NAMESPACE = uuid.UUID("ed028e75-4d55-5d34-9033-5145d16dbdb8")
MANIFEST_NAMESPACE = uuid.UUID("9e70e92b-aa2d-512e-b01b-e1e84560eefb")
_GENERATION_NAME = re.compile(r"^InterviewQuestionsV1_[0-9a-f]{20}$")

QUESTION_PROPERTY_NAMES = {
    "question_id",
    "question",
    "answer",
    "primary_topic",
    "topics",
    "seniority",
    "ancestors",
    "topic_labels",
    "source_title",
    "source_url",
    "source_focus",
    "section",
    "source_files",
    "raw_json",
}


class GenerationManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    collection_name: str
    schema_version: str = QUESTION_SCHEMA_VERSION
    corpus_fingerprint: str
    record_count: int = Field(ge=1)
    model_spec: str
    model_id: str
    model_revision: str
    model_spec_fingerprint: str
    embedding_dimension: int = Field(gt=0)
    embedding_dtype: str = "float32"
    maximum_length: int = Field(gt=0)
    normalized: bool = True
    query_adapter_version: str
    query_prompt_hash: str
    document_template_version: str
    source_files: list[str]
    created_at: str
    benchmark_fingerprint: str = ""
    deployment_alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    activated_at: str = ""
    activation_override_reason: str = ""


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def question_uuid(question_id: str) -> uuid.UUID:
    return uuid.uuid5(QUESTION_NAMESPACE, question_id)


def manifest_uuid(collection_name: str) -> uuid.UUID:
    return uuid.uuid5(MANIFEST_NAMESPACE, collection_name)


def generation_digest(
    corpus: LoadedCorpus,
    spec: EmbeddingModelSpec,
    settings: RetrievalSettings,
) -> str:
    payload = {
        "schema_version": QUESTION_SCHEMA_VERSION,
        "corpus_fingerprint": corpus.fingerprint,
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "output_dimension": spec.output_dimension,
        "dtype": settings.embedding_dtype,
        "maximum_sequence_length": settings.max_sequence_length,
        "document_template_version": spec.document_template_version,
        "query_adapter_version": spec.adapter_version,
        "query_prompt_hash": spec.prompt_hash,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def generation_name(
    corpus: LoadedCorpus,
    spec: EmbeddingModelSpec,
    settings: RetrievalSettings,
) -> str:
    return f"InterviewQuestionsV1_{generation_digest(corpus, spec, settings)[:20]}"


def build_manifest(
    collection_name: str,
    corpus: LoadedCorpus,
    spec: EmbeddingModelSpec,
    settings: RetrievalSettings,
) -> GenerationManifest:
    return GenerationManifest(
        collection_name=collection_name,
        corpus_fingerprint=corpus.fingerprint,
        record_count=len(corpus.records),
        model_spec=spec.key,
        model_id=spec.model_id,
        model_revision=spec.revision,
        model_spec_fingerprint=spec.fingerprint,
        embedding_dimension=spec.output_dimension,
        embedding_dtype=settings.embedding_dtype,
        maximum_length=settings.max_sequence_length,
        query_adapter_version=spec.adapter_version,
        query_prompt_hash=spec.prompt_hash,
        document_template_version=spec.document_template_version,
        source_files=list(corpus.source_files),
        created_at=utc_now(),
    )


class QuestionCollectionManager:
    def __init__(self, client: Any, settings: RetrievalSettings) -> None:
        self.client = client
        self.settings = settings

    def ensure_manifest_collection(self) -> None:
        name = self.settings.generation_collection
        if self.client.collections.exists(name):
            return
        Configure, DataType, Property, Tokenization, _VectorDistances = (
            self._config_types()
        )
        properties = [
            Property(
                name="collection_name",
                data_type=DataType.TEXT,
                tokenization=Tokenization.FIELD,
                index_filterable=True,
                index_searchable=False,
            ),
            Property(
                name="manifest_json",
                data_type=DataType.TEXT,
                index_filterable=False,
                index_searchable=False,
            ),
        ]
        self.client.collections.create(
            name=name,
            vector_config=Configure.Vectors.self_provided(),
            properties=properties,
        )

    def create_question_collection(self, name: str) -> Any:
        if not _GENERATION_NAME.fullmatch(name):
            raise ValueError(f"Invalid generation collection name: {name}")
        Configure, DataType, Property, Tokenization, VectorDistances = (
            self._config_types()
        )
        searchable = [
            "question",
            "primary_topic",
            "topics",
            "topic_labels",
            "ancestors",
            "source_focus",
        ]
        properties = [
            Property(
                name="question_id",
                data_type=DataType.TEXT,
                tokenization=Tokenization.FIELD,
                index_filterable=True,
                index_searchable=False,
            ),
            Property(
                name="seniority",
                data_type=DataType.TEXT_ARRAY,
                tokenization=Tokenization.FIELD,
                index_filterable=True,
                index_searchable=False,
            ),
            Property(
                name="source_files",
                data_type=DataType.TEXT_ARRAY,
                tokenization=Tokenization.FIELD,
                index_filterable=True,
                index_searchable=False,
            ),
        ]
        array_fields = {"topics", "topic_labels", "ancestors"}
        for field in searchable:
            properties.append(
                Property(
                    name=field,
                    data_type=(
                        DataType.TEXT_ARRAY if field in array_fields else DataType.TEXT
                    ),
                    index_filterable=False,
                    index_searchable=True,
                )
            )
        for field in ("answer", "source_title", "source_url", "section", "raw_json"):
            properties.append(
                Property(
                    name=field,
                    data_type=DataType.TEXT,
                    index_filterable=False,
                    index_searchable=False,
                )
            )
        return self.client.collections.create(
            name=name,
            vector_config=[
                Configure.Vectors.self_provided(
                    name=QUESTION_VECTOR,
                    vector_index_config=Configure.VectorIndex.hnsw(
                        distance_metric=VectorDistances.COSINE
                    ),
                )
            ],
            properties=properties,
        )

    def collection_exists(self, name: str) -> bool:
        return bool(self.client.collections.exists(name))

    def delete_generation(self, name: str) -> None:
        if self.alias_target() == name:
            raise IndexVerificationError("Refusing to delete the active generation")
        if self.collection_exists(name):
            self.client.collections.delete(name)
        self.delete_manifest(name)

    def alias_target(self) -> str | None:
        value = self.client.alias.get(alias_name=self.settings.collection_alias)
        return None if value is None else str(value.collection)

    def activate(self, collection_name: str) -> None:
        current = self.alias_target()
        if current is None:
            self.client.alias.create(
                alias_name=self.settings.collection_alias,
                target_collection=collection_name,
            )
        elif current != collection_name:
            self.client.alias.update(
                alias_name=self.settings.collection_alias,
                new_target_collection=collection_name,
            )

    def write_manifest(self, manifest: GenerationManifest) -> None:
        self.ensure_manifest_collection()
        collection = self.client.collections.use(self.settings.generation_collection)
        collection.data.insert(
            uuid=manifest_uuid(manifest.collection_name),
            properties={
                "collection_name": manifest.collection_name,
                "manifest_json": manifest.model_dump_json(),
            },
        )

    def read_manifest(self, collection_name: str) -> GenerationManifest | None:
        if not self.client.collections.exists(self.settings.generation_collection):
            return None
        collection = self.client.collections.use(self.settings.generation_collection)
        result = collection.query.fetch_object_by_id(manifest_uuid(collection_name))
        if result is None:
            return None
        try:
            return GenerationManifest.model_validate_json(
                str(result.properties["manifest_json"])
            )
        except Exception as exc:
            raise IndexVerificationError(
                f"Manifest for {collection_name} is malformed"
            ) from exc

    def delete_manifest(self, collection_name: str) -> None:
        if self.client.collections.exists(self.settings.generation_collection):
            self.client.collections.use(
                self.settings.generation_collection
            ).data.delete_by_id(manifest_uuid(collection_name))

    def update_deployment(
        self,
        manifest: GenerationManifest,
        *,
        benchmark_fingerprint: str,
        alpha: float,
        override_reason: str = "",
    ) -> GenerationManifest:
        updated = manifest.model_copy(
            update={
                "benchmark_fingerprint": benchmark_fingerprint,
                "deployment_alpha": alpha,
                "activated_at": utc_now(),
                "activation_override_reason": override_reason,
            }
        )
        collection = self.client.collections.use(self.settings.generation_collection)
        collection.data.update(
            uuid=manifest_uuid(manifest.collection_name),
            properties={"manifest_json": updated.model_dump_json()},
        )
        return updated

    def verify_question_schema(self, collection_name: str) -> int:
        if not self.collection_exists(collection_name):
            raise IndexVerificationError(
                f"Collection does not exist: {collection_name}"
            )
        collection = self.client.collections.use(collection_name)
        config = collection.config.get()
        actual_properties = {str(prop.name) for prop in config.properties}
        if actual_properties != QUESTION_PROPERTY_NAMES:
            raise IndexVerificationError(
                f"Collection {collection_name} has an unexpected property schema"
            )
        vector_config = getattr(config, "vector_config", {})
        if QUESTION_VECTOR not in vector_config:
            raise IndexVerificationError(
                f"Collection {collection_name} lacks named vector {QUESTION_VECTOR}"
            )
        result = collection.aggregate.over_all(total_count=True)
        return int(result.total_count or 0)

    def verify_generation(
        self,
        collection_name: str,
        *,
        expected_spec: EmbeddingModelSpec | None = None,
        expected_corpus: LoadedCorpus | None = None,
    ) -> GenerationManifest:
        count = self.verify_question_schema(collection_name)
        manifest = self.read_manifest(collection_name)
        if manifest is None:
            raise IndexVerificationError(f"Manifest is missing for {collection_name}")
        if (
            manifest.collection_name != collection_name
            or manifest.record_count != count
        ):
            raise IndexVerificationError("Generation manifest/count mismatch")
        if manifest.schema_version != QUESTION_SCHEMA_VERSION:
            raise IndexVerificationError("Generation schema version mismatch")
        if expected_spec is not None and (
            manifest.model_id != expected_spec.model_id
            or manifest.model_revision != expected_spec.revision
            or manifest.embedding_dimension != expected_spec.output_dimension
            or manifest.model_spec_fingerprint != expected_spec.fingerprint
        ):
            raise IndexVerificationError(
                "Generation embedding model specification mismatch"
            )
        if expected_corpus is not None and (
            manifest.corpus_fingerprint != expected_corpus.fingerprint
            or manifest.record_count != len(expected_corpus.records)
        ):
            raise IndexVerificationError("Generation corpus fingerprint/count mismatch")
        return manifest

    @staticmethod
    def object_exists(collection: Any, record: QuestionRecord) -> bool:
        return collection.query.fetch_object_by_id(question_uuid(record.id)) is not None

    @staticmethod
    def benchmark_fingerprint(report: dict[str, Any]) -> str:
        payload = dict(report)
        payload.pop("report_fingerprint", None)
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()

    @staticmethod
    def _config_types() -> tuple[Any, Any, Any, Any, Any]:
        try:
            from weaviate.classes.config import (
                Configure,
                DataType,
                Property,
                Tokenization,
                VectorDistances,
            )
        except ImportError as exc:
            raise IndexVerificationError("weaviate-client is not installed") from exc
        return Configure, DataType, Property, Tokenization, VectorDistances


__all__ = [
    "QUESTION_PROPERTY_NAMES",
    "QUESTION_SCHEMA_VERSION",
    "QUESTION_VECTOR",
    "GenerationManifest",
    "QuestionCollectionManager",
    "build_manifest",
    "generation_digest",
    "generation_name",
    "manifest_uuid",
    "question_uuid",
]
