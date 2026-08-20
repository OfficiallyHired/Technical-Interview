#!/usr/bin/env python3
"""CLI script to run a single evaluation. Usage:

    python scripts/run_eval.py \
        --question "What is X?" \
        --ground-truth "X is …" \
        --answer "X is …"

    python scripts/run_eval.py --file input.json
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Ensure the package is importable when running from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evaluation.evaluate import run_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a candidate answer.")
    parser.add_argument("--question", type=str, help="The question text.")
    parser.add_argument("--ground-truth", type=str, help="The reference answer.")
    parser.add_argument("--answer", type=str, help="The candidate answer.")
    parser.add_argument(
        "--file",
        type=str,
        help="Path to a JSON file with keys: question, ground_truth, answer.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Default model for all evaluation steps (e.g. gemini-flash-latest, gemini-1.5-pro).",
    )
    parser.add_argument(
        "--model-decomposing",
        type=str,
        default=None,
        help="Model for facts decomposing step.",
    )
    parser.add_argument(
        "--model-correctness-completeness",
        type=str,
        default=None,
        help="Model for claim verification (correctness and completeness).",
    )
    parser.add_argument(
        "--model-rubrics",
        type=str,
        default=None,
        help="Model for rubric criteria (clarity, depth, coherence).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for models (default: 0.0 for deterministic outputs).",
    )
    return parser.parse_args()


def load_from_file(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for key in ("question", "ground_truth", "answer"):
        if key not in data:
            raise KeyError(f"JSON file must contain key '{key}'")
    # run_evaluation names these main_question/combined_answer; the on-disk
    # fixture format is unchanged.
    return {
        "main_question": data["question"],
        "ground_truth": data["ground_truth"],
        "combined_answer": data["answer"],
    }


async def main() -> None:
    args = parse_args()

    if args.file:
        data = load_from_file(args.file)
    elif args.question and args.ground_truth and args.answer:
        data = {
            "main_question": args.question,
            "ground_truth": args.ground_truth,
            "combined_answer": args.answer,
        }
    else:
        print("Provide --question/--ground-truth/--answer, or --file.", file=sys.stderr)
        sys.exit(1)

    report = await run_evaluation(
        **data,
        llm=args.model,
        model_decomposing=args.model_decomposing,
        model_correctness_completeness=args.model_correctness_completeness,
        model_rubrics=args.model_rubrics,
        temperature=args.temperature,
    )

    # ── Pretty-print results ────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"Question:     {report.question[:80]}")
    print(f"Ground truth: {report.ground_truth[:80]}")
    print(f"Answer:       {report.answer[:80]}")
    print(f"{'=' * 60}\n")

    for criterion, result in report.results.items():
        print(f"-- {criterion} -- score: {result.score:.2f}")
        print(f"   {result.reasoning}\n")

    print(f"{'=' * 60}")
    print(f"Overall score: {report.overall():.2f}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    asyncio.run(main())
