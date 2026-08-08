from __future__ import annotations

import json
from pathlib import Path

import pytest

from retrieval.exceptions import CorpusValidationError
from retrieval.loader import QuestionBankLoader


def question(identifier: str, text: str = "What is Python?") -> dict[str, object]:
    return {
        "id": identifier,
        "question": text,
        "answer": "A language.",
        "primary_topic": "python",
        "topics": ["python"],
        "seniority": ["junior"],
        "source_title": None,
    }


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_loader_discovers_merges_and_fingerprints(tmp_path: Path) -> None:
    bank = tmp_path / "Ready DS"
    write(bank / "b.json", [question("two")])
    write(bank / "a.json", [question("one"), question("shared")])
    write(bank / "c.json", [question("shared")])
    corpus = QuestionBankLoader(bank, tmp_path).load()
    assert [record.id for record in corpus.records] == ["one", "shared", "two"]
    shared = next(record for record in corpus.records if record.id == "shared")
    assert shared.source_files == ("Ready DS/a.json", "Ready DS/c.json")
    assert shared.source_title == ""
    assert len(corpus.fingerprint) == 64


def test_formatting_does_not_change_fingerprint(tmp_path: Path) -> None:
    bank = tmp_path / "Ready DS"
    value = [question("one")]
    write(bank / "questions.json", value)
    first = QuestionBankLoader(bank, tmp_path).load().fingerprint
    (bank / "questions.json").write_text(
        json.dumps(value, indent=4, sort_keys=True), encoding="utf-8"
    )
    assert QuestionBankLoader(bank, tmp_path).load().fingerprint == first


def test_loader_rejects_conflicting_ids(tmp_path: Path) -> None:
    bank = tmp_path / "Ready DS"
    write(bank / "a.json", [question("same", "Question A")])
    write(bank / "b.json", [question("same", "Question B")])
    with pytest.raises(CorpusValidationError, match="Conflicting question ID"):
        QuestionBankLoader(bank, tmp_path).load()


@pytest.mark.parametrize(
    "payload",
    [
        {"not": "an array"},
        ["not an object"],
        [{"id": "missing-fields"}],
        [question("bad") | {"seniority": ["wizard"]}],
        [question("bad") | {"topics": "python"}],
    ],
)
def test_loader_rejects_malformed_corpus(tmp_path: Path, payload: object) -> None:
    bank = tmp_path / "Ready DS"
    write(bank / "questions.json", payload)
    with pytest.raises(CorpusValidationError):
        QuestionBankLoader(bank, tmp_path).load()
