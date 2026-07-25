# eval_engine

LLM-based answer evaluation that scores a candidate answer against a ground-truth
reference on **six criteria**:

| Criterion | What it measures |
|---|---|
| **Correctness** | Claim-level precision — what fraction of reference facts the answer gets right |
| **Completeness** | Claim-level recall — what fraction of reference facts the answer covers |
| **Clarity** | Wording quality, readability, absence of ambiguity |
| **Coherence** | Logical flow and structural organisation of ideas |
| **Depth** | Substantive insight beyond surface facts (why, implications, edge cases) |
| **Problem Solving** | Quality of the reasoning *process* (framing → approach → execution → verification) |

## Quick start

```bash
# Install (editable, with dev deps)
pip install -e ".[dev]"

# Run a single evaluation
python scripts/run_eval.py \
    --question "What is the time complexity of binary search?" \
    --ground-truth "O(log n) — it halves the sorted array each step." \
    --answer "Binary search is O(log n) because it divides the array in half."

# Or pass a JSON file
python scripts/run_eval.py --file examples/input.json
```

The JSON file should have three keys: `question`, `ground_truth`, `answer`.

## Running tests

```bash
# Unit tests only (no API key needed)
pytest tests/ -m "not integration"

# All tests including live-LLM integration tests
export ANTHROPIC_API_KEY="sk-..."
pytest tests/
```

## Architecture note

Correctness and completeness both start by decomposing the ground-truth answer into
atomic factual claims, then verifying each claim against the candidate answer. The
decomposition result is **cached in-process** (keyed on the SHA-256 hash of the
ground-truth text), so evaluating many candidate answers against the same reference
question does not re-pay the decomposition LLM cost — only the per-answer verification
call is repeated.
