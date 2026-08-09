# Technical Interview

The project builds a structured candidate profile from a CV and job description,
then retrieves seniority-appropriate interview questions for its ranked focus topics.

## Local retrieval on Ubuntu 24.04

Retrieval is a synchronous Python library and CLI. It does not expose FastAPI or any
other application endpoint. Embedded Weaviate owns the persistent question index,
while embeddings are computed locally on CPU.

Create the Linux environment:

```bash
uv sync --locked
```

Build the three comparison generations without changing the active alias:

```bash
uv run python -m retrieval index --model snowflake-native
uv run python -m retrieval index --model qwen-native
uv run python -m retrieval index --model qwen-768
uv run python -m retrieval verify --model snowflake-native
uv run python -m retrieval verify --model qwen-native
uv run python -m retrieval verify --model qwen-768
```

The pinned candidates are `Snowflake/snowflake-arctic-embed-m-v2.0` at 768
dimensions and `Qwen/Qwen3-Embedding-0.6B` at native 1,024 dimensions. The
`qwen-768` generation is an equal-width Matryoshka diagnostic. Documents never
receive query prompts; each model uses its frozen model-correct query adapter.

## Encoder comparison

Create `data/eval/retrieval/encoder_cases.json` with at least 60 focus queries
from at least 12 anonymized profiles. Complete profiles must belong wholly to
either the development or held-out test split.

Generate the blinded pool once:

```bash
uv run python -m retrieval prepare-encoder-judgments \
  --cases data/eval/retrieval/encoder_cases.json \
  --output data/eval/retrieval/encoder_judgments.json
```

Review every candidate with relevance 0–3, seniority appropriateness, and answer
usability. Independently review at least 20% of cases, record agreement, adjudicate
disagreements, and change the file status from `draft` to `adjudicated`.

Run the frozen benchmark and activate only its conclusive winner:

```bash
uv run python -m retrieval benchmark-encoders \
  --judgments data/eval/retrieval/encoder_judgments.json \
  --output data/eval/retrieval/encoder_benchmark.json
uv run python -m retrieval activate \
  --report data/eval/retrieval/encoder_benchmark.json
```

An inconclusive report does not move the alias. A deliberate override requires
`--force --model MODEL --reason TEXT` and is recorded in the generation manifest.

## Direct use

```python
from pathlib import Path

from core import CandidateProfile
from retrieval import RetrievalRuntime

profile = CandidateProfile.model_validate_json(
    Path("data/AI_QA_DS/yasen.json").read_text(encoding="utf-8")
)
with RetrievalRuntime() as runtime:
    first = runtime.retrieve(profile, limit=10)
    second = runtime.retrieve(profile, limit=5)
    status = runtime.status()
```

Equivalent CLI commands are:

```bash
uv run python -m retrieval status
uv run python -m retrieval verify
uv run python -m retrieval retrieve \
  --profile data/AI_QA_DS/yasen.json --limit 10
```

The first run requires network access for locked Python packages, the pinned
Embedded Weaviate binary, and both Hugging Face revisions. Later runs reuse local
files and the persistent `.weaviate/data` datastore.
