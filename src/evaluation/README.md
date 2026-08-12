# eval_engine

LLM-based answer evaluation that scores a candidate answer against a ground-truth
reference on **five criteria**:

| Criterion | What it measures |
|---|---|
| **Correctness** | Claim-level precision — what fraction of reference facts the answer gets right |
| **Completeness** | Claim-level recall — what fraction of reference facts the answer covers |
| **Clarity** | Wording quality, readability, absence of ambiguity |
| **Coherence** | Logical flow and structural organisation of ideas |
| **Depth** | Substantive insight beyond surface facts (why, implications, edge cases) |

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

## Candidate feedback

After an interview question reaches its final answer, the dialogue orchestrator runs
three independent LangChain calls in parallel to produce candidate-facing feedback for
clarity, coherence, and depth. Correctness and completeness remain available as scores,
but do not produce candidate-facing feedback. Each feedback item contains a status, a
concise summary, and up to three improvement actions. A failed criterion call is marked
unavailable without discarding the scores or the other feedback items.

Feedback defaults to Inception's `mercury-2` model. Set the API key through the
environment or the repository `.env` file; credentials are never stored in reports:

```bash
INCEPTION_API_KEY="your-key"
python scripts/simulate_interviews.py --only 1 --feedback-model mercury-2
```

Feedback is stored under `feedback` in each finalized transcript record. Intermediate
answers that trigger another follow-up are scored but do not generate feedback.

To enrich an existing full-simulation JSON without rerunning retrieval or scoring:

```bash
python scripts/generate_feedback.py data/full_simulations/1.json
```

This preserves the input and writes `data/full_simulations/1_feedback.json`. Select a
different destination or question-level concurrency with:

```bash
python scripts/generate_feedback.py data/full_simulations/1.json \
  --output data/feedback/1.json \
  --feedback-model mercury-2 \
  --concurrency 2
```

Use `--overwrite` only when replacing an existing output file. The script never
overwrites its input file.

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
