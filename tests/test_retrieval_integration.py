from __future__ import annotations

import os

import pytest


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_WEAVIATE_INTEGRATION") != "1",
    reason="Set RUN_WEAVIATE_INTEGRATION=1 after dependencies and binary are available",
)
def test_embedded_weaviate_native_smoke() -> None:
    import weaviate
    from weaviate.classes.config import Configure, DataType, Property

    client = weaviate.connect_to_embedded(version="1.38.3")
    try:
        name = "RetrievalIntegrationFixture"
        if client.collections.exists(name):
            client.collections.delete(name)
        collection = client.collections.create(
            name,
            vector_config=Configure.Vectors.self_provided(name="question_embedding"),
            properties=[Property(name="question", data_type=DataType.TEXT)],
        )
        collection.data.insert(
            properties={"question": "What is Python?"},
            vector={"question_embedding": [1.0, 0.0, 0.0]},
        )
        assert collection.aggregate.over_all(total_count=True).total_count == 1
    finally:
        client.close()
