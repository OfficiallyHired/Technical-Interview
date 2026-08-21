"""Remove flagged questions from the question bank.

Usage:
    uv run python scripts/qbank_clean.py \
        --input "data/AI_QA_DS/AI_QA/Ready DS/all_questions_answers_facts.json" \
        --flags data/qbank_flags.yaml \
        --output cleaned_question_bank.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--flags", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = json.loads(args.input.read_text(encoding="utf-8"))
    flags = yaml.safe_load(args.flags.read_text(encoding="utf-8"))
    remove_ids = set(flags.get("duplicates", [])) | set(flags.get("code_related", []))

    cleaned = [r for r in records if r["id"] not in remove_ids]

    args.output.write_text(
        json.dumps(cleaned, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"{len(records)} -> {len(cleaned)} records ({len(remove_ids)} removed) -> {args.output}"
    )


if __name__ == "__main__":
    main()
