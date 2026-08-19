from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableLambda

from core.schemas.evaluation_models import Claim
from evaluation.claims import decompose, decompose_dataset
from scripts.decompose_dataset import (
    DatasetItem,
    StartRateLimiter,
    append_checkpoint,
    build_rate_plan,
    checkpoint_header,
    load_checkpoint,
    load_dataset,
    process_item,
)


class FakeStructuredModel:
    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, *_args, **_kwargs):
        raise AssertionError("Only async structured invocation is expected")

    def with_structured_output(self, schema, **_kwargs):
        async def respond(_prompt):
            self.calls += 1
            return schema(claims=[Claim(id="c1", text="A fact")])

        return RunnableLambda(respond)


def rate_args(**overrides) -> argparse.Namespace:
    values = {
        "rate_tier": "free",
        "requests_per_minute": None,
        "input_tokens_per_minute": None,
        "output_tokens_per_minute": None,
        "rate_limit_headroom": 0.9,
        "max_output_tokens": 1200,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_directory_loader_accepts_ready_ds_answer_field(tmp_path: Path) -> None:
    (tmp_path / "b.json").write_text(
        json.dumps([{"id": "b", "question": "Q2", "answer": "A2"}]),
        encoding="utf-8",
    )
    (tmp_path / "a.json").write_text(
        json.dumps([{"id": "a", "question": "Q1", "answer": "A1"}]),
        encoding="utf-8",
    )

    items, sources = load_dataset(tmp_path)

    assert [item.payload["id"] for item in items] == ["a", "b"]
    assert [source["file"] for source in sources] == ["a.json", "b.json"]


def test_free_rate_plan_is_capped_by_worst_case_output_budget() -> None:
    item = DatasetItem(
        record_key="id:1",
        payload={"id": "1", "question": "Question", "answer": "Answer"},
        source_file="source.json",
        source_index=0,
    )

    plan = build_rate_plan(rate_args(), [item])

    assert plan.effective_requests_per_minute == 7
    assert plan.interval_seconds > 8.5
    assert plan.effective_requests_per_minute * plan.max_output_tokens <= 9_000


def test_decompose_dataset_reads_answer_and_cache_can_be_disabled() -> None:
    model = FakeStructuredModel()
    dataset = [{"id": "1", "question": "What?", "answer": "The answer."}]

    result = asyncio.run(decompose_dataset(dataset, llm=model, concurrency=1))
    asyncio.run(decompose("Same", model, use_cache=False))
    asyncio.run(decompose("Same", model, use_cache=False))

    assert result[0]["claims"] == [{"id": "c1", "text": "A fact"}]
    assert model.calls == 3


def test_process_item_checkpoints_success_and_resumes(
    tmp_path: Path, monkeypatch
) -> None:
    checkpoint = tmp_path / "results.checkpoint.jsonl"
    header = checkpoint_header(
        fingerprint="f" * 64, model="mercury-2", input_path=tmp_path
    )
    append_checkpoint(checkpoint, header)
    item = DatasetItem(
        record_key="id:1",
        payload={"id": "1", "question": "What?", "answer": "Answer."},
        source_file="source.json",
        source_index=0,
    )

    async def fake_decompose(*_args, **_kwargs):
        return [Claim(id="c1", text="Fact")]

    monkeypatch.setattr("scripts.decompose_dataset.decompose", fake_decompose)
    args = argparse.Namespace(
        max_retries=0,
        retry_base_delay=0.0,
        model="mercury-2",
    )
    status, _event = asyncio.run(
        process_item(
            item=item,
            llm=object(),
            limiter=StartRateLimiter(0.0),
            args=args,
            checkpoint_path=checkpoint,
        )
    )
    completed, failures = load_checkpoint(checkpoint, header)

    assert status == "completed"
    assert completed["id:1"]["claims"] == [{"id": "c1", "text": "Fact"}]
    assert failures == {}


def test_checkpoint_write_failure_does_not_repeat_successful_api_call(
    tmp_path: Path, monkeypatch
) -> None:
    calls = 0
    item = DatasetItem(
        record_key="id:1",
        payload={"id": "1", "question": "What?", "answer": "Answer."},
        source_file="source.json",
        source_index=0,
    )

    async def fake_decompose(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return [Claim(id="c1", text="Fact")]

    def failed_checkpoint(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("scripts.decompose_dataset.decompose", fake_decompose)
    monkeypatch.setattr(
        "scripts.decompose_dataset.append_checkpoint", failed_checkpoint
    )
    args = argparse.Namespace(
        max_retries=3,
        retry_base_delay=0.0,
        model="mercury-2",
    )

    with pytest.raises(OSError, match="disk full"):
        asyncio.run(
            process_item(
                item=item,
                llm=object(),
                limiter=StartRateLimiter(0.0),
                args=args,
                checkpoint_path=tmp_path / "checkpoint.jsonl",
            )
        )

    assert calls == 1
