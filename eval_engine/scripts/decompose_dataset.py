#!/usr/bin/env python3
"""CLI script to decompose ground-truth answers into factual claims across a dataset.

Usage:
    python scripts/decompose_dataset.py --input data/dummy_dataset.json --output data/decomposed_output.json -n 2
    python scripts/decompose_dataset.py -i dataset.json -o output.json --limit 10 --concurrency 5
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Ensure the package is importable when running from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from langchain_google_genai import ChatGoogleGenerativeAI
from eval_engine.claims import decompose_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decompose ground truth answers into factual claims for a dataset of questions."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        default="data/dummy_dataset.json",
        help="Path to input JSON dataset (array of items with 'question' and 'ground_truth').",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="data/decomposed_output.json",
        help="Path to output JSON file for decomposed dataset.",
    )
    parser.add_argument(
        "-s",
        "--offset",
        type=int,
        default=0,
        help="Start index/offset in the dataset (default: 0).",
    )
    parser.add_argument(
        "-n",
        "--limit",
        type=int,
        default=None,
        help="Limit execution to n questions from the dataset.",
    )
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=None,
        help="Process questions in batches of size b (o questions at a time) to respect API rate limits.",
    )
    parser.add_argument(
        "-d",
        "--delay",
        type=float,
        default=0.0,
        help="Delay in seconds between processing batches (default: 0.0).",
    )
    parser.add_argument(
        "-c",
        "--concurrency",
        type=int,
        default=5,
        help="Maximum concurrent LLM decomposition requests per batch (default: 5).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-flash-latest",
        help="LLM model to use for decomposition (default: gemini-flash-latest).",
    )
    return parser.parse_args()


def load_dataset(input_path: Path) -> list[dict]:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset file not found: '{input_path}'.\n"
            f"Please check the file path or try using the dummy dataset at 'data/dummy_dataset.json'."
        )
    
    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    elif isinstance(data, dict):
        for key in ("questions", "items", "data"):
            if key in data and isinstance(data[key], list):
                return data[key]
        raise ValueError("Input JSON object must contain an array under 'questions', 'items', or 'data'.")
    else:
        raise ValueError("Input JSON file must contain a JSON array or object.")


async def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    print(f"Loading dataset from: {input_path}")
    try:
        dataset = load_dataset(input_path)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    total_items = len(dataset)
    start_idx = max(0, args.offset)
    remaining_items = max(0, total_items - start_idx)
    target_count = min(args.limit, remaining_items) if args.limit is not None else remaining_items

    print(f"Dataset total size: {total_items} items.")
    print(f"Processing window: offset={start_idx}, target_count={target_count} items.")
    if args.batch_size:
        print(f"Batch settings: {args.batch_size} items per batch, {args.delay}s delay between batches.")
    print(f"Concurrency limit per batch: {args.concurrency}.")

    llm = ChatGoogleGenerativeAI(model=args.model, temperature=0)

    results = await decompose_dataset(
        dataset=dataset,
        llm=llm,
        offset=args.offset,
        limit=args.limit,
        batch_size=args.batch_size,
        delay=args.delay,
        concurrency=args.concurrency,
    )

    if output_path.parent:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSuccessfully decomposed {len(results)} items!")
    print(f"Saved results to: {output_path.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())
