import asyncio
import sys
import nltk
from pathlib import Path
import time

# Ensure we can import from src and eval_engine
repo_root = Path(__file__).resolve().parent
sys.path.insert(0, str(repo_root / "src"))

# Download NLTK data (retry loop to handle 429s)
def download_nltk_data():
    for attempt in range(3):
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('punkt_tab', quiet=True)
            print("NLTK data downloaded successfully.")
            return
        except Exception as e:
            print(f"Failed to download NLTK data (attempt {attempt+1}): {e}")
            time.sleep(2)

download_nltk_data()

from eval_engine.experiments.methods.track_b_rouge import RougeMethod
from eval_engine.experiments.methods.track_b_bertscore import BERTScoreMethod
from eval_engine.experiments.methods.track_a_no_rubric import NoRubricMethod

async def main():
    print("\n--- Running Evaluation Pipeline Test ---")
    
    question = "Explain how a hash table works."
    ground_truth = "A hash table is a data structure that maps keys to values using a hash function. It computes an index into an array of buckets or slots, from which the desired value can be found. It offers O(1) average time complexity for lookups, insertions, and deletions. Collisions are handled via chaining or open addressing."
    answer = "A hash table uses a hash function to map keys to values in an array. It's very fast, O(1) mostly. If two keys hash to the same spot, they just use a linked list at that spot to store both."
    
    methods = [
        RougeMethod(),
        BERTScoreMethod(),
        # NoRubricMethod(), # Uncomment to test LLM method (A1) using Inception API
    ]
    
    for method in methods:
        print(f"\nEvaluating with {method.method_id} ({method.__class__.__name__})...")
        criteria = ["correctness", "completeness"] if "B" in method.method_id else ["depth", "clarity", "coherence"]
        
        for criterion in criteria:
            try:
                res = await method.score(
                    question=question,
                    ground_truth=ground_truth,
                    answer=answer,
                    criterion=criterion
                )
                print(f"[{criterion.upper()}] Raw: {res.score_raw} | Normalized: {res.score_normalized}")
                print(f"  Latency: {res.latency_ms}ms")
                print(f"  Output: {res.raw_output}")
                if res.error:
                    print(f"  ERROR: {res.error}")
            except Exception as e:
                print(f"[{criterion.upper()}] Failed with exception: {e}")

if __name__ == "__main__":
    asyncio.run(main())
