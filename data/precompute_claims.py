import asyncio
import json
import logging
import sys
import time
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.evaluation.claims import decompose
from eval_engine.experiments.rate_limiter import RateLimiter, rate_limited_call
from eval_engine.experiments.methods.base import TokenHandler
from src.core.llm import resolve_resilient_llm

# Setup logging
log_file = repo_root / "data" / "decomposition.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

async def process_text(text: str, llm, rate_limiter: RateLimiter, label: str) -> tuple[list, dict]:
    if not text.strip():
        return [], {"latency_ms": 0, "prompt_tokens": 0, "completion_tokens": 0}
        
    cb = TokenHandler()
    llm_with_cb = llm.with_config({"callbacks": [cb]})
    
    start = time.perf_counter()
    
    async def _do_decompose():
        return await decompose(text, llm_with_cb)
        
    claims_objects, retries = await rate_limited_call(rate_limiter, _do_decompose)
    
    elapsed_ms = (time.perf_counter() - start) * 1000
    claims_list = [{"id": c.id, "text": c.text} for c in claims_objects]
    
    metrics = {
        "latency_ms": round(elapsed_ms, 2),
        "prompt_tokens": cb.prompt_tokens,
        "completion_tokens": cb.completion_tokens,
        "retries": retries
    }
    logger.info(f"Decomposed {label} -> {len(claims_list)} claims. Latency: {metrics['latency_ms']}ms, Tokens (in/out): {metrics['prompt_tokens']}/{metrics['completion_tokens']}")
    return claims_list, metrics

async def main():
    data_dir = repo_root / "data"
    input_file = data_dir / "evaluation_test.json"
    output_file = data_dir / "decomposed_dataset.json"
    
    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}")
        return
        
    with open(input_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)
        
    logger.info(f"Loaded {len(dataset)} examples from {input_file}")
    
    try:
        from dotenv import load_dotenv
        env_path = repo_root / "eval_engine" / ".env"
        if env_path.exists():
            load_dotenv(env_path, override=True)
    except ImportError:
        pass
        
    llm = resolve_resilient_llm("mercury-2")
    rate_limiter = RateLimiter("inception")
    
    # We stream as a JSON array by manually writing brackets and commas
    with open(output_file, "w", encoding="utf-8") as f_out:
        f_out.write("[\n")
        
        for i, example in enumerate(dataset):
            example_id = example["id"]
            logger.info(f"Processing example {i+1}/{len(dataset)}: {example_id}")
            
            # Decompose ground truth
            gt = example.get("ground_truth", "")
            gt_claims, gt_metrics = await process_text(
                gt, llm, rate_limiter, f"{example_id} [Ground Truth]"
            )
            example["ground_truth_claims"] = gt_claims
            example["ground_truth_decomposition_metrics"] = gt_metrics
            
            # Decompose candidate answers
            for ans in example.get("mock_answers", []):
                ans_text = ans.get("text", "")
                ans_claims, ans_metrics = await process_text(
                    ans_text, llm, rate_limiter, f"{example_id} [Mock Ans {ans.get('id')}]"
                )
                ans["answer_claims"] = ans_claims
                ans["decomposition_metrics"] = ans_metrics
                
            # Write to output file
            json_str = json.dumps(example, ensure_ascii=False)
            f_out.write("  " + json_str)
            if i < len(dataset) - 1:
                f_out.write(",\n")
            else:
                f_out.write("\n")
                
            f_out.flush() # Stream to disk
            
        f_out.write("]\n")
        
    logger.info(f"Successfully decomposed dataset and saved to {output_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    asyncio.run(main())
