import asyncio
import json
import re
import sys
from pathlib import Path

# Ensure src is in python path when running test.py directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eval_engine import ModelName, run_evaluation

# Path to pre-decomposed test dataset
DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "test_dataset.json"


def load_sample_item(path: Path, item_id: str = "q3") -> dict:
    """Load a specific question item with pre-decomposed claims from the test dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    with open(path, encoding="utf-8") as f:
        items = json.load(f)

    for item in items:
        if item.get("id") == item_id:
            return item
    return items[0]


async def run_eval_with_retry(**data) -> object:
    """Execute evaluation with retry on 429 rate limit errors using exponential backoff."""
    max_retries = 5
    for attempt in range(1, max_retries + 1):
        try:
            return await run_evaluation(**data)
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                wait_secs = 20 * attempt
                match = re.search(r"retry in (\d+(?:\.\d+)?)", err_str.lower())
                if match:
                    wait_secs = max(float(match.group(1)) + 5, wait_secs)
                print(f"[Rate Limit 429] Waiting {wait_secs:.1f}s before retry (attempt {attempt}/{max_retries})...")
                await asyncio.sleep(wait_secs)
            else:
                raise
    raise RuntimeError("Evaluation failed after max retries due to rate limits.")


async def main() -> None:
    # ── Load sample question with precomputed claims ─────────────────────
    item = load_sample_item(DATASET_PATH, item_id="q3")

    question = item["question"]
    ground_truth = item["ground_truth"]
    answer = item.get("mock_answer") or item.get("answer")
    precomputed_claims = item.get("claims")

    print(f"Loaded item '{item.get('id')}' with {len(precomputed_claims or [])} precomputed claims.")

    # ── Run evaluation with rate-limit retry support ─────────────────────
    report = await run_eval_with_retry(
        question=question,
        ground_truth=ground_truth,
        answer=answer,
        precomputed_claims=precomputed_claims,
        llm=ModelName.GEMINI_FLASH,
    )

    # ── Pretty-print results ────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Question:     {report.question[:80]}")
    print(f"Ground truth: {report.ground_truth[:80]}")
    print(f"Answer:       {report.answer[:80]}")
    print(f"Claims used:  {len(precomputed_claims or [])} (precomputed)")
    print(f"{'='*60}\n")

    for criterion, result in report.results.items():
        print(f"-- {criterion:<12} -- score: {result.score:.2f}")
        print(f"   {result.reasoning}\n")

    print(f"{'='*60}")
    print(f"Overall score: {report.overall():.2f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
