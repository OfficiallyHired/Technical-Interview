
import asyncio
import sys
from pathlib import Path

# Ensure src is in python path when running test.py directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eval_engine import ModelName, run_evaluation

data = {
    "question": "What is the difference between processes and threads?",
    "ground_truth": (
        "Processes are independent execution environments "
        "with their own separate virtual memory address spaces, "
        "file descriptors, and system resources. "
        "Threads are lightweight execution units within a single process that share memory, "
        "address space, and resources while maintaining individual stacks and registers."
    ),
    "answer": (
        "threads are parts of processes, process is a whole program running in background "
        "threads are small parts of process running in background"
    ),
}


async def main() -> None:
    report = await run_evaluation(
        **data,
        llm=ModelName.GEMINI_FLASH,
        model_decomposing=ModelName.GEMMA_4_31B,
        model_correctness_completeness=ModelName.GEMMA_4_26B,
        model_rubrics=ModelName.GEMINI_FLASH,
    )

    # ── Pretty-print results ────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Question:     {report.question[:80]}")
    print(f"Ground truth: {report.ground_truth[:80]}")
    print(f"Answer:       {report.answer[:80]}")
    print(f"{'='*60}\n")

    for criterion, result in report.results.items():
        print(f"-- {criterion} -- score: {result.score:.2f}")
        print(f"   {result.reasoning}\n")

    print(f"{'='*60}")
    print(f"Overall score: {report.overall():.2f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())

