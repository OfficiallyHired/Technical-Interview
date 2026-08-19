"""Shared loader: logs + dataset join. Used by run_analysis.py and misclassification_v2.py."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data/experiment_logs/20260817_163404/runs.jsonl"
DATASET = ROOT / "data/evaluation_test.json"

TRACK = {"A0": "A", "A1": "A", "B0": "B", "B1": "B", "B2": "B", "B3": "B", "B4": "B"}
NAME = {
    "A0": "Rubric-Guided Production Baseline",
    "A1": "No-Rubric Direct Scoring",
    "B0": "Claim-Decomposition + LLM Intersect Baseline",
    "B1": "NLI Claim Verifier",
    "B2": "QA-Based Factuality (QAGS)",
    "B3": "BERTScore Embedding Overlap",
    "B4": "ROUGE-L Lexical Floor",
}
# cloud API vs local/deterministic — from model_name observed in the logs
CLOUD = {"A0", "A1", "B0"}


def label(mid: str) -> str:
    return f"{NAME[mid]} ({mid})"


def load() -> pd.DataFrame:
    df = pd.read_json(LOG, lines=True)
    df["track"] = df.method_id.map(TRACK)
    df["method_name"] = df.method_id.map(NAME)
    df["method_label"] = df.method_id.map(label)
    df["execution"] = df.method_id.map(lambda m: "cloud API" if m in CLOUD else "local/deterministic")

    answers = {}
    for q in json.loads(DATASET.read_text(encoding="utf-8")):
        for a in q["mock_answers"]:
            answers[f"{q['id']}/{a['id']}"] = {
                "answer_text": a["text"],
                "question": q["question"],
                "ground_truth": q["ground_truth"],
            }
    meta = pd.DataFrame.from_dict(answers, orient="index")
    df = df.join(meta, on="example_id")
    df["answer_chars"] = df.answer_text.str.len()
    df["answer_words"] = df.answer_text.str.split().str.len()
    return df
