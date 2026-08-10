from __future__ import annotations

from collections.abc import Callable
from typing import Any

from retrieval.core.config import RetrievalSettings
from retrieval.core.exceptions import IndexVerificationError
from retrieval.core.model_specs import EmbeddingModelSpec, get_model_spec
from retrieval.database.collections import (
    QuestionCollectionManager,
    build_manifest,
    generation_name,
    question_uuid,
)
from retrieval.embedding.embeddings import LocalEmbeddingProvider
from retrieval.indexing.loader import QuestionBankLoader


class QuestionBankIndexer:
    def __init__(
        self,
        client: Any,
        settings: RetrievalSettings,
        *,
        loader: QuestionBankLoader | None = None,
        provider_factory: Callable[
            [EmbeddingModelSpec, RetrievalSettings], LocalEmbeddingProvider
        ] = LocalEmbeddingProvider,
    ) -> None:
        self.client = client
        self.settings = settings
        self.loader = loader or QuestionBankLoader(
            settings.corpus_path, settings.repository_root
        )
        self.provider_factory = provider_factory
        self.collections = QuestionCollectionManager(client, settings)

    def index(self, model_key: str) -> dict[str, Any]:
        corpus = self.loader.load()
        spec = get_model_spec(model_key)
        name = generation_name(corpus, spec, self.settings)
        if self.collections.collection_exists(name):
            try:
                manifest = self.collections.verify_generation(
                    name, expected_spec=spec, expected_corpus=corpus
                )
                return self._result(manifest, reused=True)
            except IndexVerificationError:
                if self.collections.alias_target() == name:
                    raise
                self.collections.delete_generation(name)

        provider = self.provider_factory(spec, self.settings)
        try:
            collection = self.collections.create_question_collection(name)
            with collection.batch.fixed_size(batch_size=100) as batch:
                for start in range(0, len(corpus.records), provider.batch_size):
                    records = corpus.records[start : start + provider.batch_size]
                    vectors = provider.encode_documents(
                        [record.question for record in records]
                    )
                    for record, vector in zip(records, vectors, strict=True):
                        batch.add_object(
                            uuid=question_uuid(record.id),
                            properties=record.properties(),
                            vector={"question_embedding": vector.tolist()},
                        )
                    if batch.number_errors:
                        raise IndexVerificationError(
                            f"Batch import reported {batch.number_errors} errors"
                        )
            failures = list(collection.batch.failed_objects)
            if failures:
                raise IndexVerificationError(
                    f"Question import failed for {len(failures)} objects: {failures[0]}"
                )
            count = self.collections.verify_question_schema(name)
            if count != len(corpus.records):
                raise IndexVerificationError(
                    f"Imported {count} objects; expected {len(corpus.records)}"
                )
            missing = [
                record.id
                for record in corpus.records
                if not self.collections.object_exists(collection, record)
            ]
            if missing:
                raise IndexVerificationError(
                    f"Generation is missing deterministic UUIDs for: {', '.join(missing[:5])}"
                )
            manifest = build_manifest(name, corpus, spec, self.settings)
            self.collections.write_manifest(manifest)
            verified = self.collections.verify_generation(
                name, expected_spec=spec, expected_corpus=corpus
            )
            return self._result(verified, reused=False)
        except BaseException:
            if (
                self.collections.collection_exists(name)
                and self.collections.alias_target() != name
            ):
                self.collections.delete_generation(name)
            raise
        finally:
            provider.close()

    @staticmethod
    def _result(manifest: Any, *, reused: bool) -> dict[str, Any]:
        return {
            "collection_name": manifest.collection_name,
            "corpus_fingerprint": manifest.corpus_fingerprint,
            "record_count": manifest.record_count,
            "model_spec": manifest.model_spec,
            "model_id": manifest.model_id,
            "model_revision": manifest.model_revision,
            "embedding_dimension": manifest.embedding_dimension,
            "reused": reused,
            "activated": False,
        }


__all__ = ["QuestionBankIndexer"]
