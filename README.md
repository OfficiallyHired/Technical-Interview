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

## Deployment

The container stack is two images built from one Dockerfile. `api` (target
`runtime`) serves FastAPI and deliberately ships neither the indexing CLI nor
the question bank; `seeder` (target `seeder`) is a run-to-completion companion
that adds both back and owns the content of the `weaviate-data` volume.

```bash
docker compose up -d --build
```

That is the whole first run. The api declares
`depends_on: seeder: condition: service_completed_successfully`, so the seeder
executes first and the api is only created once it exits 0:

```bash
python -m retrieval bootstrap --model snowflake-native --alpha 0.25
python -m retrieval seed-claims
```

`bootstrap` indexes the corpus and points the alias at it. It is idempotent --
once the alias resolves to a generation that verifies against the current
corpus and model spec it re-prints and exits without writing -- so leaving it
on the startup path costs ~15s per `up` and removes a manual step that a fresh
machine has no way to know about. Both commands are offline: indexing embeds
with the encoder baked into the image and the claims are already decomposed in
the corpus, so no LLM or embedding server needs to be reachable to seed.

To run the seeder by hand, against a stack that is already up:

```bash
docker compose stop api            # embedded Weaviate takes an exclusive lock
docker compose run --rm seeder
docker compose start api
```

`bootstrap` is not a way around the encoder gate. `activate` still requires a
benchmark report scored over adjudicated judgments, because that is a decision
between encoders. Bootstrap applies the decision already made for the single
encoder baked into the image, and records itself as such: the manifest carries
an empty `benchmark_fingerprint` and an activation override reason, so
`retrieval status` shows an unbenchmarked deployment for what it is. Bake a
second encoder (`--build-arg MODEL_SPECS="snowflake-native qwen-native"`) and
the comparison is a real choice again -- run the benchmark and `activate`.

### Merging into a monorepo

Compose namespaces named volumes by project, so `weaviate-data` under a
different project name is a different, empty volume -- the seeded one is not
inherited, and the api's healthcheck probes `/openapi.json`, which reports
healthy without ever touching Weaviate. A stack that seeds itself is what makes
that safe to ignore.

Prefer `include:` over copying the service definitions into the parent compose
file. Both `build.context` and the relative paths here resolve against the
directory of the file that declares them, which `include:` preserves and
copy-paste does not.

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
