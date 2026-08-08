from __future__ import annotations

from pathlib import Path

from retrieval.collections import generation_name, question_uuid
from retrieval.config import RetrievalSettings
from retrieval.loader import LoadedCorpus, QuestionRecord
from retrieval.model_specs import get_model_spec


def corpus() -> LoadedCorpus:
    record = QuestionRecord(
        id="one",
        question="What is Python?",
        answer="A language.",
        primary_topic="python",
        topics=("python",),
        seniority=("junior",),
        ancestors=(),
        topic_labels=(),
        source_title="",
        source_url="",
        source_focus="",
        section="",
        source_files=("questions.json",),
        raw={"id": "one"},
    )
    return LoadedCorpus((record,), "a" * 64, ("questions.json",))


def test_generation_is_deterministic_and_embedding_sensitive(tmp_path: Path) -> None:
    settings = RetrievalSettings(repository_root=tmp_path)
    snow = generation_name(corpus(), get_model_spec("snowflake-native"), settings)
    qwen = generation_name(corpus(), get_model_spec("qwen-native"), settings)
    qwen_768 = generation_name(corpus(), get_model_spec("qwen-768"), settings)
    assert snow.startswith("InterviewQuestionsV1_")
    assert snow != qwen != qwen_768
    assert len(snow) == len("InterviewQuestionsV1_") + 20
    assert question_uuid("one") == question_uuid("one")
    assert question_uuid("one") != question_uuid("two")
