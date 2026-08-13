from __future__ import annotations

import json

from core.schemas.evaluation_models import CriterionFeedback, EvaluationFeedback
from scripts import generate_feedback as script


def _feedback(summary: str) -> EvaluationFeedback:
    item = CriterionFeedback(summary=summary, improvement_actions=["Add one example."])
    return EvaluationFeedback(
        clarity=item,
        coherence=item,
        depth=item,
    )


def _payload() -> dict:
    return {
        "profile": 1,
        "eval_model": "existing-evaluator",
        "transcript": [
            {
                "question": "What is binary search?",
                "ground_truth": "It halves a sorted search interval.",
                "main_answer": "It repeatedly checks the middle.",
                "combined_answer": "It repeatedly checks the middle.",
                "final_scores": {
                    "correctness": {
                        "score": 5.0,
                        "reasoning": "The claim matched.",
                        "details": [],
                    },
                    "completeness": {
                        "score": 4.0,
                        "reasoning": "One reference detail was omitted.",
                        "details": [],
                    },
                    "clarity": {"score": 5.0, "reasoning": "Clear."},
                    "coherence": {"score": 5.0, "reasoning": "Coherent."},
                    "depth": {"score": 3.0, "reasoning": "Brief."},
                },
            }
        ],
    }


def test_cli_reads_simulation_and_writes_enriched_copy(tmp_path, monkeypatch) -> None:
    input_path = tmp_path / "1.json"
    output_path = tmp_path / "result.json"
    input_payload = _payload()
    input_path.write_text(json.dumps(input_payload), encoding="utf-8")

    resolved_model = object()
    seen_reports = []

    monkeypatch.setattr(
        script,
        "resolve_llm",
        lambda model, temperature: resolved_model,
    )

    async def fake_generate_feedback(report, llm):
        seen_reports.append(report)
        assert llm is resolved_model
        return _feedback("You explained the core idea clearly.")

    monkeypatch.setattr(script, "generate_feedback", fake_generate_feedback)

    result = script.main(
        [
            str(input_path),
            "--output",
            str(output_path),
            "--feedback-model",
            "mercury-2",
        ]
    )

    assert result == 0
    assert len(seen_reports) == 1
    assert seen_reports[0].answer == "It repeatedly checks the middle."
    assert json.loads(input_path.read_text(encoding="utf-8")) == input_payload

    written = json.loads(output_path.read_text(encoding="utf-8"))
    assert written["feedback_model"] == "mercury-2"
    assert written["eval_model"] == "existing-evaluator"
    assert written["transcript"][0]["final_scores"] == input_payload["transcript"][0][
        "final_scores"
    ]
    assert set(written["transcript"][0]["feedback"]) == {
        "clarity",
        "coherence",
        "depth",
    }
    assert written["transcript"][0]["feedback"]["clarity"] == {
        "status": "available",
        "summary": "You explained the core idea clearly.",
        "improvement_actions": ["Add one example."],
    }


def test_cli_refuses_to_overwrite_source_file(tmp_path, capsys) -> None:
    input_path = tmp_path / "1.json"
    input_path.write_text(json.dumps(_payload()), encoding="utf-8")

    result = script.main([str(input_path), "--output", str(input_path)])

    assert result == 2
    assert "output must differ from input" in capsys.readouterr().err


def test_cli_requires_overwrite_for_existing_output(tmp_path) -> None:
    input_path = tmp_path / "1.json"
    output_path = tmp_path / "result.json"
    input_path.write_text(json.dumps(_payload()), encoding="utf-8")
    output_path.write_text("existing", encoding="utf-8")

    result = script.main([str(input_path), "--output", str(output_path)])

    assert result == 1
    assert output_path.read_text(encoding="utf-8") == "existing"
