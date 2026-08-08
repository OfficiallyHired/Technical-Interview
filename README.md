# Technical Interview

The project builds a structured candidate profile from a CV and job description,
then uses its ranked interview-focus topics as retrieval queries.

## Interview-question retrieval

`retrieval.search` is the independent Phase 2 runtime. It stores canonical
question records and FTS5 search data in SQLite, keeps normalized question
embeddings in a float32 matrix, performs exact semantic search, fuses metadata,
BM25, and dense rankings, and reranks the candidate pool with a local
cross-encoder. It does not share mutable state with `retrieval.dedup`.

Build and verify an immutable production generation:

```powershell
uv run python -m retrieval.search build `
  --input "data/AI_QA_DS/AI_QA/Ready DS/ai_interview_questions_production.json"
uv run python -m retrieval.search verify
uv run python -m retrieval.search status
```

The first build downloads
`sentence-transformers/multi-qa-mpnet-base-dot-v1`. The API startup also loads
`cross-encoder/ms-marco-MiniLM-L6-v2`. Both run locally on CPU afterward. A
build writes a checksummed generation beneath `retrieval_state/generations/`
and atomically publishes `CURRENT.json`; restart the API to load it.

The Phase 1 endpoint remains unchanged. Send the resulting profile to:

```text
POST /api/v1/interviews/retrieve
GET  /api/v1/interviews/status
```

The request body is `{"profile": <CandidateProfile>, "limit": 10}`. The
response contains verbatim questions and answers, topic coverage, source
provenance, deterministic selection explanations, and the corpus fingerprint.
If the index or models cannot load, only the retrieval endpoint returns 503;
profile parsing remains available.

Retrieval settings use the `RETRIEVAL_` environment prefix. Important overrides
include `RETRIEVAL_STATE_DIR`, `RETRIEVAL_MODEL_THREADS`,
`RETRIEVAL_ENABLE_RERANKER`, `RETRIEVAL_RERANK_CANDIDATES`, and the two model
names. Candidate generation retains 40 hits per retrieval channel; the CPU
production default reranks a stratified shortlist of six candidates per intent
to meet the measured warm latency target. Increase that setting only after
benchmarking the deployment CPU. Disable the reranker only when the offline
quality gate shows that it underperforms hybrid retrieval.

Evaluate human relevance judgments against all five retrieval modes:

```powershell
uv run python -m retrieval.search evaluate `
  --judgments path/to/retrieval_judgments.json
```

Each evaluation case points to a saved `CandidateProfile` and labels question
IDs per focus-topic position with relevance 0..3, seniority appropriateness,
and gap suitability. The report includes Recall@40, nDCG@10, and the configured
hybrid/reranker release gates.

## Question-bank deduplication

`retrieval.dedup` is an offline, human-reviewed preparation pipeline for the
interview-question bank. It keeps its SQLite catalog, embedding shards, USearch
index, review state, manifests, and exports under
`data/AI_QA_DS/AI_QA/dedup_state/`. The source question file is never rewritten.

Install the locked dependencies:

```powershell
uv sync
```

Initialize the current corpus:

```powershell
uv run python -m retrieval.dedup init `
  --input data/AI_QA_DS/AI_QA/interview_questions.json
```

The first run downloads `sentence-transformers/all-mpnet-base-v2`, encodes the
questions and answer prefixes on CPU, builds a local HNSW index, and creates a
calibration queue.

Start the reviewer:

```powershell
uv run python -m retrieval.dedup serve
```

Open <http://127.0.0.1:8765>, select **Calibration**, and label the queue. A
duplicate means that a strong answer to either question would substantially
answer the other. Use **Related** for questions about the same subject that test
different angles. You do not review the complete internal candidate pool. Label
until you have at least 20 **Duplicate** and 20 nonduplicate (**Related** or
**Distinct**) examples, then run `calibrate`. The initial visible queue contains
100 diverse examples and grows only if the classifier still lacks enough labels.

The reviewer also has a **Raw candidates** view for exploration. Its editable
thresholds cover question cosine, answer cosine, question lexical cosine, and
answer lexical cosine. Leave a threshold blank to disable it and combine enabled
thresholds with **AND** or **OR**. Raw filtering does not add pairs to the main
review queue.

Train the candidate classifier and continue with the main review:

```powershell
uv run python -m retrieval.dedup calibrate
uv run python -m retrieval.dedup serve
```

The main queue contains only pairs above the learned plausible-duplicate
threshold, plus deterministic exact-text collisions. It has no fixed 1,500-pair
minimum. The larger `raw_candidate_pairs_stored` count is an internal ANN/FTS
retrieval pool and is never a manual workload.

Resolve every pending or unsure review. If duplicate decisions form a cluster
with conflicting preferred records, use **Resolve clusters** in the reviewer.
Then finalize and verify:

```powershell
uv run python -m retrieval.dedup finalize
uv run python -m retrieval.dedup verify-index
uv run python -m retrieval.dedup status
```

Canonical JSON and JSONL files are written beneath `dedup_state/exports/`.
Removed records, decisions, cluster choices, and canonical mappings remain in
the per-batch audit files.

### Adding future batches

After the initial bank is committed:

```powershell
uv run python -m retrieval.dedup ingest --input path/to/new_questions.jsonl
uv run python -m retrieval.dedup serve --batch <batch-id>
uv run python -m retrieval.dedup finalize --batch <batch-id>
```

Only new-to-active and new-to-new comparisons are generated. Existing active
questions are not compared with one another again.

### Recovery and maintenance

```powershell
uv run python -m retrieval.dedup export
uv run python -m retrieval.dedup verify-index
uv run python -m retrieval.dedup rebuild-index
uv run python -m retrieval.dedup refresh-features
```

The SQLite catalog is authoritative. Every semantic-index file has a checksum
and catalog generation; ingestion and finalization stop if they disagree.
`rebuild-index` recreates the derived index from active catalog records and
stored or regenerated embeddings.

`refresh-features` recomputes inexpensive question/answer lexical features and
candidate ranking without downloading a model or regenerating embeddings. It is
used after a feature-schema upgrade; recalibrate afterward if a classifier
already existed.
