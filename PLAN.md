# Replace Retrieval and Deduplication with an Embedded Weaviate Library

## Decision and Scope

- Replace the current SQLite/NumPy/USearch retrieval and deduplication code with a small Embedded Weaviate retrieval stack.
- Run Weaviate Embedded as a child of the owning Python process on native Ubuntu 24.04 LTS. Embedded Weaviate supports Linux, persists its datastore between runs, exits with its owning client, and remains experimental; this is an appropriate local-library deployment, not the production topology. [Embedded Weaviate documentation](https://docs.weaviate.io/deploy/installation-guides/embedded)
- Compare two local CPU embedding candidates—`Snowflake/snowflake-arctic-embed-m-v2.0` and `Qwen/Qwen3-Embedding-0.6B`—using model-correct query preprocessing, normalized vectors, identical source records, and a held-out relevance evaluation. Do not choose or publish a default encoder until the comparison gate passes.
- Import every JSON array matching `data/AI_QA_DS/AI_QA/Ready DS/*.json`; that directory remains the authoritative, reconstructable source.
- Expose retrieval as a synchronous Python context-managed library plus CLI commands. Do not expose FastAPI, HTTP, or any other application endpoint.
- Removal of the old five-mode retrieval evaluator is intentional; replace it with the focused, reproducible two-encoder evaluation defined below.

## Verified Baseline

- Host: native x86-64 Ubuntu 24.04.3 LTS, not WSL2.
- Python: `.python-version` requests Python 3.12, which the project supports.
- The checked-in `uv.lock` is cross-platform, but the current ignored `.venv/` is a Windows virtual environment (`Scripts/python.exe`) and must be recreated for Linux before implementation validation.
- Current source files:
  - `ai_interview_questions_production.json`: 748 records.
  - `merged_questions_production.json`: 1,677 records.
  - Union: 2,425 records and 2,425 unique IDs; no duplicate IDs.
  - There are 2,424 unique question strings. Two different IDs contain the exact question “What is the Naive Bayes classifier and how does it work?” Both remain indexed because semantic and exact-text deduplication are out of scope.
- Every current record has nonblank `id`, `question`, `answer`, `primary_topic`, `topics`, and `seniority` values. All seven domain `SeniorityLevel` values occur in the corpus.

## Candidate Encoder Specifications

Implement an immutable `EmbeddingModelSpec` registry. Resolve and pin an exact Hugging Face revision for each model during implementation; never evaluate mutable `main` revisions. Store the full specification and revision in every generation manifest and benchmark report.

### Snowflake Arctic Embed M v2.0

- Model ID: `Snowflake/snowflake-arctic-embed-m-v2.0`.
- Native output: 768 dimensions; approximately 305M total parameters, 113M non-embedding parameters; up to 8,192-token context. The model also supports a 256-dimensional Matryoshka representation, but that compression experiment is not part of the primary comparison. [Snowflake model card](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0)
- Load through `SentenceTransformer(..., trust_remote_code=True, revision=<pinned-revision>)`. Pinning the revision is mandatory because remote model code executes locally.
- Encode document questions without a prompt. Encode queries with the model-defined `prompt_name="query"`, whose frozen prefix is `query: `. Explicitly L2-normalize after encoding. [Snowflake query configuration](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0/blob/main/config_sentence_transformers.json)

### Qwen3 Embedding 0.6B

- Model ID: `Qwen/Qwen3-Embedding-0.6B`.
- Native output: 1,024 dimensions; 0.6B parameters; up to 32K context; Matryoshka output from 32 through 1,024 dimensions. [Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B#model-overview)
- Require `transformers>=4.51.0` and load through `SentenceTransformer(..., revision=<pinned-revision>)` with left padding. Do not enable FlashAttention in the CPU comparison.
- Encode document questions without an instruction. Encode queries with this exact frozen English task instruction, using the model-card format: `Instruct: Given a candidate interview focus, retrieve technical interview questions that assess the requested topic at the requested seniority.\nQuery:{query}`. Explicitly L2-normalize after encoding. Qwen reports that query instructions normally improve retrieval and recommends task-specific English instructions. [Qwen usage guidance](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B#sentence-transformers-usage)

### Comparison configurations

- Primary, deployment-realistic comparison:
  - `snowflake-native`: Snowflake at 768 dimensions.
  - `qwen-native`: Qwen at 1,024 dimensions.
- Secondary, dimension-controlled diagnostic:
  - `snowflake-768`: identical to Snowflake native.
  - `qwen-768`: truncate Qwen’s Matryoshka vector to its first 768 dimensions, then L2-normalize.
- Use float32 inference and storage for both candidates during the first comparison. Do not quantize either model. Use a shared application maximum of 512 tokens because current documents are question text rather than long answers; record tokenizer-specific token counts and fail the evaluation if any query/question is truncated silently.
- Keep `cross-encoder/ettin-reranker-1b-v1` outside this comparison. A reranker would add a second model and obscure which embedding model caused the result.

## Dependencies and Repository Cleanup

1. Remove the disposable transferred Windows `.venv/` before dependency work; do not reuse it on Linux:

   ```bash
   rm -rf .venv
   ```

2. Update `pyproject.toml`, run `uv lock`, and then run `uv sync --locked` to create the Linux environment:
   - Add `weaviate-client==4.22.0`. [Python client v4.22.0 release](https://github.com/weaviate/weaviate-python-client/releases/tag/v4.22.0)
   - Configure Embedded Weaviate Database version `1.38.3`; this is a runtime binary version, not a second Python dependency. [Weaviate v1.38.3 release](https://github.com/weaviate/weaviate/releases/tag/v1.38.3)
   - Keep `sentence-transformers` and NumPy because the encoder adapters/evaluator and other project modules use them. Require `transformers>=4.51.0` for Qwen3 support and lock the resolved versions.
   - Remove `usearch` and `scikit-learn`; after the deduplication package is removed, neither is imported by runtime code.
   - Remove `fastapi`, `uvicorn[standard]`, and `python-multipart`; after deleting `src/api/` and the dedup review server, no remaining code imports them.
3. Remove `src/retrieval/search/`, `src/retrieval/dedup/`, `src/api/`, and their obsolete tests and server/CLI documentation. Remove `src/api` from the Hatch wheel package list. Preserve ignored SQLite, matrix, USearch, dedup-state, and retrieval-state artifacts on disk; do not delete user data.
4. Replace the obsolete PowerShell/API/SQLite/dedup sections in `README.md` with the Ubuntu library and CLI workflow described below.
5. Add `.weaviate/` to `.gitignore`. Use:
   - `.weaviate/bin/` for downloaded Embedded binaries.
   - `.weaviate/data/` for the persistent datastore.
   - `.weaviate/instance.lock` for a Linux process lock.
6. Document the new `RETRIEVAL_...` settings in `.env.example`, without adding secrets.

## Target Module Layout and Responsibilities

Rebuild `src/retrieval/` with these single-purpose modules. Keep `retrieval.pipeline` as a compatibility re-export if an existing direct Python caller still imports it.

- `config.py` — validated settings and repository-relative path resolution.
- `model_specs.py` — immutable Snowflake/Qwen specifications: model ID, pinned revision, native/evaluation dimensions, trust-remote-code policy, tokenizer padding, query formatting, maximum length, dtype, and prompt hash.
- `client.py` — `WeaviateClientManager`; acquires an exclusive `fcntl` lock, starts exactly one Embedded process, verifies readiness/version, exposes the synchronous v4 client, and always closes the client and releases the lock.
- `embeddings.py` — `LocalEmbeddingProvider`; loads one `EmbeddingModelSpec` on CPU, serializes model loading/inference with a lock, applies the model-specific query adapter, validates the configured output dimension, rejects zero/non-finite vectors, normalizes float32 output after any Matryoshka truncation, reports truncation/token counts, and exposes document/query batch methods.
- `loader.py` — `QuestionBankLoader`; discovers sorted `Ready DS/*.json` files, validates records, merges IDs deterministically, records source-file provenance, and computes the canonical corpus fingerprint.
- `collections.py` — `QuestionCollectionManager`; owns schema definitions, generation names, schema verification, generation manifests, alias inspection, and atomic alias creation/update.
- `indexer.py` — `QuestionBankIndexer`; creates a clean model-specific generation, embeds/imports in fixed batches, validates failures and counts, and writes the generation manifest. It never changes the active alias implicitly.
- `repository.py` — `QuestionRepository`; executes Weaviate hybrid queries against the stable alias and maps returned objects to internal question documents.
- `queries.py` — `ProfileQueryBuilder`; converts each ordered focus topic into a query intent without database concerns.
- `selector.py` — `QuestionSelector`; performs deterministic round-robin merging, response-ID deduplication, and matched-topic aggregation.
- `service.py` — `RetrievalService`; coordinates query construction, embeddings, repository calls, selection, status, and domain result models. It borrows dependencies and does not own process resources.
- `runtime.py` — `RetrievalRuntime`; the public synchronous context manager that acquires one `WeaviateClientManager`, verifies the active generation, loads/warms the embedding provider, constructs the service, and closes all owned resources on exit.
- `evaluation.py` — deterministic evaluation-case splitting, blind judgment-pool generation, exact-cosine and end-to-end evaluation, metric computation, profile-clustered paired bootstrap confidence intervals, resource measurement, report generation, and winner selection.
- `__main__.py` — `index`, `verify`, `status`, `retrieve`, `prepare-encoder-judgments`, `benchmark-encoders`, and `activate` CLI commands with nonzero exit codes and actionable errors.

Export `RetrievalRuntime`, `RetrievalResult`, `RetrievedQuestion`, and domain exceptions from `retrieval.__init__`. Update `src/retrieval/pipeline.py` to use the new ownership model. No retrieval component imports from `src/api`, FastAPI, or Starlette.

## Corpus Validation and Fingerprinting

- Discover files by sorted repository-relative path, require at least one file, require each file to contain a top-level JSON array, and require every element to be an object.
- Require nonblank `id`, `question`, `answer`, and `primary_topic`; require nonempty string lists for `topics` and `seniority`; validate every seniority value against `SeniorityLevel`. Validate optional list/string fields before coercion so malformed input fails loudly.
- Compare repeated IDs using canonical JSON of the complete source record:
  - Byte-for-byte formatting and object-key order do not matter.
  - Canonically identical records collapse into one question and aggregate their sorted repository-relative `source_files`.
  - Any content difference for the same ID aborts indexing and names the ID/files involved.
- Compute SHA-256 over canonical JSON containing the sorted, collapsed records and their sorted `source_files`. File formatting alone does not change the fingerprint; record content or provenance does.
- Define `QUESTION_SCHEMA_VERSION = "interview-questions-v1"`. Compute the generation digest from the schema version, corpus fingerprint, model ID, pinned model revision, output dimension, dtype, maximum sequence length, document-template version, query-adapter version, and exact query prompt hash. Any embedding-affecting change creates a different generation.

## Weaviate Collections and Generation Metadata

### Question generation collection

- Use a GraphQL-compatible deterministic name: `InterviewQuestionsV1_<first-20-hex-digest>`. Weaviate collection names must start with an uppercase letter and otherwise contain only letters, digits, or underscores. [Collection naming rules](https://docs.weaviate.io/weaviate/config-refs/collections#collection-names)
- Expose the active generation through the stable alias `InterviewQuestions`. Collection aliases are supported from Weaviate 1.32, and alias updates are atomic. [Collection aliases](https://docs.weaviate.io/weaviate/manage-collections/collection-aliases)
- Configure one named vector, `question_embedding`, with `Configure.Vectors.self_provided`, an HNSW index, and cosine distance. No Weaviate vectorizer or external inference module is used. [Self-provided named vectors](https://docs.weaviate.io/weaviate/manage-collections/vector-config#define-named-vectors)
- Use explicit properties and types:
  - Filterable identifiers/metadata: `question_id`, `seniority`, and `source_files`; use field tokenization for exact identifier/seniority matching.
  - Searchable text: `question`, `primary_topic`, `topics`, `topic_labels`, `ancestors`, and `source_focus`.
  - Returned but non-searchable text: `answer`, `source_title`, `source_url`, and `section`.
  - `raw_json`: canonical JSON text with searchable/filterable/range indexes disabled, preserving every original source field.
- Preserve empty optional strings consistently; do not stringify JSON null as the text `"null"`.
- Generate each object UUID with UUIDv5 from a fixed application namespace plus the source question ID. Never derive identity from mutable question text.

### Generation manifest collection

- Create one fixed collection named `InterviewQuestionGenerations`. Configure it for self-provided vectors, insert no vectors, and disable searchable indexes on its properties; it is queried only by deterministic object ID or filterable `collection_name`. This replaces the removed local retrieval manifest and keeps status/verification reconstructable from Weaviate itself.
- Store one manifest object per generation with deterministic UUID and these properties: `collection_name`, `schema_version`, `corpus_fingerprint`, `record_count`, model-spec key, model ID/revision, embedding dimension/dtype, maximum length, normalization flag, query-adapter version/prompt hash, document-template version, sorted `source_files`, `created_at`, and initially empty deployment fields (`benchmark_fingerprint`, `deployment_alpha`, `activated_at`, `activation_override_reason`).
- Write the manifest only after schema, batch failures, deterministic UUIDs, and object count have been verified. The active generation is determined exclusively by resolving the alias; stale manifests never become active implicitly.

## Safe and Idempotent Indexing

1. Acquire the exclusive instance lock and start Embedded Weaviate. A runtime or CLI process must fail clearly if another runtime/CLI process owns the datastore.
2. Load and validate all source files before creating or mutating collections.
3. Resolve the requested model-spec key and compute its expected generation name.
4. Handle reruns safely:
   - If the alias already targets that generation, run full verification and return a no-op success.
   - If a matching inactive collection and valid manifest already exist, verify and reuse it without re-embedding.
   - If the matching collection or manifest is incomplete/inconsistent and the collection is not any alias target, delete only that generated collection and replace its manifest during a clean rebuild.
   - Never delete or rebuild the current alias target automatically.
5. Create the new collection, embed document questions, and batch-import with the named vector and deterministic UUID. Use a collection-scoped fixed-size batch context, inspect its error count during import, and inspect `failed_objects` after the context exits. [Batch import error handling](https://docs.weaviate.io/weaviate/manage-objects/import#error-handling)
6. Verify zero failed objects, exact object count, expected UUID presence, schema/vector configuration, and manifest values.
7. `index` stops after producing a verified candidate generation. Only the explicit `activate` command may create the alias for the first winner or atomically update it after verifying the named generation and benchmark report. A failed build/evaluation must leave the previous alias unchanged.
8. Keep prior complete generations for rollback. Do not implement automatic pruning in this change.
9. Close the client in `finally` on every CLI path.

## Retrieval Behavior

- Build one intent per `CandidateProfile.interview_focus_topics` entry, preserving input order and priority. Query text includes the human focus topic, ontology node ID when present, matched job-requirement text when present, role title, and target seniority.
- Encode all intent texts as one local query batch, then issue one hybrid query per intent against the alias.
- Supply both the local query vector and `target_vector="question_embedding"`; a named-vector hybrid query must specify its target. Use explicit relative-score fusion and `alpha=0.65`. [Hybrid search with named vectors](https://docs.weaviate.io/weaviate/search/hybrid#named-vectors)
- Search these BM25 properties with explicit boosts so behavior is testable: `question^4`, `primary_topic^3`, `topics^3`, `topic_labels^2`, `source_focus^1`, and `ancestors^1`.
- When the profile has a target seniority, apply a `seniority` array `contains_any([target.value])` pre-filter. Do not silently fall back to other seniorities.
- Fetch `candidate_count` results per intent (default 40, clamped to at least the requested response limit), not merely the response limit.
- Merge intent result lists round-robin in focus order until the response limit is reached. Return each question ID once; if it appears for multiple intents, merge unique `matched_focus_topics` and `focus_sources` in focus order.
- Use Weaviate’s score only within each intent result list. Remove custom RRF, graph expansion, cross-encoder reranking, suitability scoring, and semantic duplicate suppression.
- Derive `covered_focus_topics` from selected questions and list every remaining requested focus in `uncovered_focus_topics`. An empty focus list returns an empty successful response.
- Build deterministic `selection_reason` text that does not claim reranking or semantic deduplication.

## Encoder Comparison Protocol

Public MTEB scores are background evidence only; they do not select the winner because this corpus, query construction, seniority filtering, hybrid fusion, and CPU hardware differ from public benchmarks.

### Evaluation set and blinded judgments

- Add a versioned `data/eval/retrieval/encoder_cases.json` manifest and anonymized saved profiles under `data/eval/retrieval/profiles/`. Each case references one profile, one focus-topic position, a stable query ID, and a fixed `dev` or `test` split. Keep this case manifest separate from model output and judgments.
- Include at least 60 focus-query cases from at least 12 profiles. Stratify by technical domain, focus source, and every target seniority used by the application; do not select a model from `yasen.json` or one role alone. Validate that stable query IDs are unique and that every referenced profile/focus exists.
- Split by complete profile—not by individual focus—using a fixed seed, with 40% development and 60% held-out test. Freeze the split, model revisions, adapters, Qwen instruction, corpus fingerprint, and scoring rules before inspecting test results.
- `prepare-encoder-judgments` validates the frozen cases and candidate generations, then creates a draft `data/eval/retrieval/encoder_judgments.json`. It refuses to overwrite an existing judgment file. The draft records schema/corpus/case/model-spec fingerprints but contains no model identity, rank, score, or retrieval mode next to candidates.
- Build each query's judgment pool from the deduplicated union of the top 40 results from:
  - Snowflake exact dense retrieval.
  - Qwen native exact dense retrieval.
  - Qwen-768 exact dense retrieval.
  - Snowflake and Qwen production hybrid retrieval at every predeclared alpha in `[0.25, 0.50, 0.65, 0.75, 1.00]`, so the later alpha search cannot benefit from unpooled results.
  - The shared BM25-only baseline.
- Deduplicate by question ID, then deterministically shuffle candidates with a recorded seed. Reviewers see the query intent and question/answer content but not source model, rank, score, or retrieval mode. Label each `(query, question)` with graded relevance `0..3`, seniority appropriateness, and answer usability. Preserve explicit `unjudged` rather than silently treating missing labels as relevant.
- Have a second reviewer independently label at least 20% of cases. Report weighted agreement and adjudicate disagreements before the test run. Model-generated labels may help create the pool but cannot be the final ground truth.
- Mark the file `adjudicated` only after every pooled candidate has a final label. `benchmark-encoders` rejects drafts, missing labels, changed fingerprints, and a case/pool regenerated after judgments were frozen.

### Stage A: embedding-only quality

- Cache each candidate’s normalized question vectors under an ignored, fingerprinted evaluation directory. Use exhaustive NumPy cosine/dot-product over all 2,425 questions; do not use HNSW, BM25, metadata boosts, reranking, or round-robin selection in this stage.
- Evaluate `snowflake-native` against `qwen-native` to compare each model’s best uncompressed configuration.
- Separately evaluate `snowflake-768` against `qwen-768` to isolate encoder quality at equal vector width and storage cost.
- Use the exact same base query text and question-only document text. Apply only each model’s frozen, documented query adapter; never add the query prompt to documents.

### Stage B: production-pipeline quality

- Build one verified Weaviate generation per evaluated configuration and query the concrete collection name, never the active alias.
- Run both models first with identical schema, filters, BM25 boosts, HNSW settings, candidate count, round-robin selector, and fixed `alpha=0.65`. This is the controlled end-to-end comparison.
- On the development split only, choose an alpha independently for each native model from the predeclared grid `[0.25, 0.50, 0.65, 0.75, 1.00]`. Lock the selected alpha and run the held-out test exactly once. Report the fixed-alpha and tuned-alpha results so tuning cannot hide encoder behavior.
- Include BM25-only (`alpha=0`) as a shared sanity baseline, not as an encoder candidate. If neither model beats BM25 meaningfully, do not declare an encoder winner until query construction or judgments are investigated.

### Quality metrics and uncertainty

- Primary selection metric: held-out, tuned-production `nDCG@10`, macro-averaged by focus query.
- Secondary metrics: dense-only `nDCG@10`, MRR@10, judged Recall@40, Precision@10, seniority-appropriate@10, usable-answer@10, unique questions, focus coverage, and zero-result rate.
- Use grades `0..3` directly for nDCG. For binary MRR, precision, and recall, define relevant as grade `>=2`; do not change this threshold after viewing results.
- Report each metric overall and by domain, seniority, focus source, and query-length bucket. Clearly mark Recall@40 as pool-relative because judgments come from pooled candidates.
- Use 10,000 paired cluster-bootstrap resamples with a fixed seed: resample complete profiles and carry all their focus-query IDs together. Report the 95% confidence interval for the paired Snowflake–Qwen delta without treating focuses from one profile as independent.

### Resource benchmark on the target Ubuntu host

- Run both models on the same i5-10300H CPU with eight threads, float32, no concurrent workload, no GPU/FlashAttention, cached model files, and the same frozen corpus/query set. Record the exact OS, Python, PyTorch, Transformers, Sentence Transformers, model revisions, and Weaviate versions.
- Put both models in evaluation mode and run under PyTorch inference mode with fixed seeds and deterministic preprocessing. Abort and report rather than silently changing dtype, thread count, sequence length, or model revision.
- Measure model download size separately but exclude download time from inference comparisons.
- Measure cold load/warmup time, peak RSS, corpus-embedding wall time and questions/second, index disk size, query-embedding latency, and complete retrieval latency. For latency, use two unmeasured warmups followed by at least 30 alternating runs per model; report median and p95. Record the per-model batch size and justify any difference needed to avoid memory failure.
- Run the native comparison first. Report the 768-dimensional diagnostic separately; do not mix Qwen-768 resource numbers with Qwen-native quality when selecting a winner.

### Winner rule and activation

1. A candidate is ineligible if it produces invalid dimensions/non-finite vectors, silently truncates current inputs, cannot complete within available memory, or fails generation verification.
2. Apply the BM25 sanity gate before comparing encoders: if neither native candidate exceeds BM25-only held-out `nDCG@10` by at least `0.01` with a paired 95% confidence interval excluding zero, return `inconclusive` and investigate the query construction/judgments.
3. Prefer a model on quality only when its primary held-out `nDCG@10` improves over the other by at least `0.01` and the paired 95% confidence interval excludes zero, with no critical domain/seniority subgroup regression greater than `0.03`. Predeclare critical subgroups in the case manifest and enforce this gate only for subgroups containing at least five held-out queries; report smaller groups as descriptive evidence.
4. If the inter-model quality difference is inconclusive or smaller than `0.01`, use deterministic efficiency tie-breakers in order: warm p95 end-to-end latency when the relative difference is at least 10%, then peak RSS when its relative difference is at least 10%, then index size when its relative difference is at least 10%. If no tie-breaker clears its threshold, return `inconclusive` instead of choosing arbitrarily.
5. Write the complete inputs, per-query metrics, aggregate metrics, confidence intervals, resource measurements, chosen alpha, and deterministic rule-selected winner (or `inconclusive`) to `data/eval/retrieval/encoder_benchmark.json` and a readable Markdown report. Benchmarking never activates a generation, so the report can be inspected before a separate activation command.
6. `activate` verifies that the report fingerprints match the current corpus/judgments/model specs and that the requested generation is the report’s winner, records the report fingerprint and selected alpha in that generation’s deployment fields, then atomically points `InterviewQuestions` at it. Manual override requires `--force --reason TEXT`, records the reason, and never rewrites the benchmark result.

## Programmatic Interface and Failure Semantics

- Provide no HTTP application, route, request wrapper, response status code, or server lifecycle.
- Keep `CandidateProfile` as the direct retrieval input. Replace HTTP-oriented `RetrievalRequest`/`RetrievalResponse` naming with Python domain models:
  - `RetrievalResult`: `corpus_generation`, `corpus_fingerprint`, questions, covered/uncovered focuses, and elapsed milliseconds.
  - `RetrievedQuestion`: the existing question/answer/topic/provenance fields.
  - `RetrievalStatus`: readiness, generation metadata, model identity, verification state, and detail.
- `RetrievalResult.corpus_generation` is the resolved generation collection name; `corpus_fingerprint` comes from its manifest.
- Public usage is explicit and context-managed so a long-running script can perform many retrievals without repeatedly starting Weaviate or reloading the model:

  ```python
  from pathlib import Path

  from core import CandidateProfile
  from retrieval import RetrievalRuntime

  profile = CandidateProfile.model_validate_json(
      Path("data/AI_QA_DS/yasen.json").read_text(encoding="utf-8")
  )
  with RetrievalRuntime() as runtime:
      result = runtime.retrieve(profile, limit=10)
      status = runtime.status()
  ```

- `RetrievalRuntime.__enter__` acquires the exclusive datastore lock, starts Embedded Weaviate, resolves and verifies the active alias/schema/manifest/count, loads the exact model spec/revision and deployment alpha recorded for that generation, and explicitly loads/warms the otherwise-lazy embedding provider. `__exit__` closes the client and releases the lock even after exceptions.
- `RetrievalRuntime.retrieve` rejects use before enter or after close, validates `1 <= limit <= MAX_LIMIT`, and returns `RetrievalResult`.
- Status resolves the alias to a concrete collection, loads the matching manifest, verifies schema/vector configuration/count, and sets `ready=true` only when all checks pass. A later model/query failure is cached in runtime health so subsequent status calls report `ready=false`.
- Expose typed domain exceptions such as `RetrievalUnavailableError`, `IndexVerificationError`, `CorpusValidationError`, and `EmbeddingError`. The library preserves exception chaining; the CLI catches these exceptions, prints a concise safe message to stderr, and exits nonzero.

## CLI and Configuration

Commands:

```bash
uv run python -m retrieval index --model snowflake-native
uv run python -m retrieval index --model qwen-native
uv run python -m retrieval index --model qwen-768
uv run python -m retrieval prepare-encoder-judgments \
  --cases data/eval/retrieval/encoder_cases.json \
  --output data/eval/retrieval/encoder_judgments.json
uv run python -m retrieval benchmark-encoders \
  --judgments data/eval/retrieval/encoder_judgments.json \
  --output data/eval/retrieval/encoder_benchmark.json
uv run python -m retrieval activate \
  --report data/eval/retrieval/encoder_benchmark.json
uv run python -m retrieval verify
uv run python -m retrieval status
uv run python -m retrieval retrieve --profile data/AI_QA_DS/yasen.json --limit 10
```

- `index --model MODEL_SPEC` builds or reuses a deterministic candidate generation without moving the active alias.
- `prepare-encoder-judgments` produces the deterministic blind review draft from the frozen case manifest and all predeclared retrieval configurations. It refuses to overwrite existing judgments and never moves the alias.
- `benchmark-encoders` requires the candidate generations, validates all fingerprints, performs the frozen evaluation, and writes atomic JSON/Markdown reports with the rule-selected winner or `inconclusive`. It never moves the alias.
- `activate --report REPORT` activates only the report-selected winner and its chosen alpha. It refuses an `inconclusive` report unless an explicit `--force --model MODEL_SPEC --reason TEXT` override is supplied and recorded.
- `verify` checks the active alias by default; `verify --model MODEL_SPEC` checks an inactive candidate generation. Both validate Embedded health, manifest, exact schema/vector config, object count, pinned model identity, query adapter, and any benchmark/activation metadata without loading model weights.
- `status` prints `RetrievalStatus` as JSON and exits nonzero when not ready.
- `retrieve` validates a saved `CandidateProfile`, opens one `RetrievalRuntime`, writes `RetrievalResult` as JSON to stdout (or `--output PATH`), and exits nonzero on validation/runtime failure. Logs and errors go to stderr so stdout remains machine-readable.

Settings use the existing `RETRIEVAL_` prefix:

- `WEAVIATE_VERSION=1.38.3`
- `WEAVIATE_BINARY_PATH=.weaviate/bin`
- `WEAVIATE_DATA_PATH=.weaviate/data`
- `WEAVIATE_HTTP_PORT=8079` and `WEAVIATE_GRPC_PORT=50050` for the private loopback connection between the Python client and its Embedded child process; these do not expose an application API.
- `COLLECTION_ALIAS=InterviewQuestions`
- `GENERATION_COLLECTION=InterviewQuestionGenerations`
- `QUESTION_BANK_DIR=data/AI_QA_DS/AI_QA/Ready DS`
- Pinned Snowflake and Qwen revisions live in `model_specs.py`; startup fails if either remains unpinned or if a downloaded revision differs.
- `MAX_SEQUENCE_LENGTH=512`, `EMBEDDING_DTYPE=float32`, `SNOWFLAKE_BATCH_SIZE=32`, and `QWEN_BATCH_SIZE=8` are the initial CPU benchmark settings; reduce only on measured memory failure and record the change.
- `HYBRID_ALPHA=0.65` is used only for the controlled comparison. After activation, runtime uses the winner’s report-selected `deployment_alpha` from its generation manifest.
- `CANDIDATE_COUNT=40`
- `DEFAULT_LIMIT=10`, `MAX_LIMIT=30`, and `MODEL_THREADS=8`

Resolve relative paths from the repository root, validate ranges/ports/names at settings construction, and pass explicit connection/query/insert timeouts. First use requires network access to download Python packages, the pinned Linux Weaviate binary from GitHub, and the embedding model from Hugging Face; subsequent use is local.

## Test Plan

### Unit and contract tests

- Loader: sorted discovery, empty/malformed inputs, required/optional field validation, all 2,425 current IDs, stable canonical fingerprint, identical-ID collapse with provenance aggregation, conflicting-ID rejection, and preservation of the known same-question/different-ID pair.
- Model specs/embeddings: pinned-revision enforcement, Snowflake remote-code policy and `query: ` adapter, Qwen detailed instruction and left padding, documents without prompts, native 768/1,024 shapes, Qwen 768 truncation-before-normalization, 512-token truncation detection, float32/unit norms, zero/non-finite rejection, batching, and inference locking using fake models.
- Collections/indexer: exact schema, model/prompt/revision-sensitive generation names, separate 768/1,024 generations, UUID stability, fixed batch vectors, failed-import handling, count/manifest verification, no implicit alias movement, successful no-op rerun, safe incomplete-generation rebuild, and preservation of old generations.
- Repository/query builder: provided query vector, named-vector target, explicit fusion/alpha/property boosts, seniority filter, candidate count, field mapping, requirement text, ontology ID, and source ordering using fake Weaviate interfaces.
- Selector/service: deterministic round-robin, unique response IDs, merged topic/source attribution, response limit, covered/uncovered topics, empty focuses, response status metadata, and safe error mapping.
- Evaluation: case/judgment schema and fingerprints, profile-grouped dev/test split, blind-pool deduplication and deterministic shuffle, all-alpha pool coverage, draft/adjudicated gates, exact dense rankings, fixed/tuned hybrid runs, known-value nDCG/MRR/precision/recall tests, profile-clustered paired bootstrap intervals, subgroup reports, resource summaries, BM25/winner/tie/ineligible rules, fingerprint mismatch rejection, and force-override recording.
- Runtime: resolve the active manifest’s exact model spec/alpha, enter/exit ownership, one model warmup, repeated retrieval in one context, use-before-enter/use-after-close rejection, cleanup after exceptions, cached unhealthy state, typed domain exceptions, and exclusive-lock conflicts.
- CLI: `index`, candidate/active `verify`, `prepare-encoder-judgments`, `benchmark-encoders`, `activate`, `status`, and `retrieve`; valid JSON on stdout, errors/logs on stderr, no-overwrite judgment preparation, atomic reports, optional output file, validation failures, and nonzero exit codes. Assert that no FastAPI/Starlette application or route remains.

### Opt-in native Linux integration test

- Mark `integration` and skip unless `RUN_WEAVIATE_INTEGRATION=1`.
- Use unique temporary binary/data paths and free private loopback transport ports so the test never touches `.weaviate/` or production-like local state.
- Start the pinned Embedded version, create supplied-vector fixtures at 768 and 1,024 dimensions, verify separate manifests/counts, activate one alias target, run a filtered named-vector hybrid query, switch to the other verified generation, and close/reopen to prove persistence.
- Test exclusive-lock rejection with a second manager.

## Ubuntu 24.04 Implementation and Acceptance Order

1. Recreate the Linux `.venv`, remove the server dependencies, add Weaviate/required Transformers support, regenerate `uv.lock`, and run `uv sync`.
2. Resolve/pin both Hugging Face revisions and implement immutable model specs, query adapters, client ownership/locking, loader, and embedding provider.
3. Implement collection schema, expanded generation manifest, model-specific safe indexer, and candidate verification.
4. Implement query builder, repository, selector, service, and context-managed `RetrievalRuntime`.
5. Implement the case/judgment schemas, blind pool generator, exact evaluator, production evaluator, resource harness, report format, winner rule, and guarded activation.
6. Delete `src/api/`, remove it from packaging, and update README, `.env.example`, and `.gitignore` for library/CLI-only use.
7. Replace obsolete tests, then run fast checks:

   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run mypy src main.py
   uv run pytest
   ```

8. Run the opt-in Embedded integration test.
9. Ensure no other retrieval runtime/CLI owns the datastore, then build and verify all comparison generations against exactly 2,425 question objects:

   ```bash
   uv run python -m retrieval index --model snowflake-native
   uv run python -m retrieval index --model qwen-native
   uv run python -m retrieval index --model qwen-768
   uv run python -m retrieval verify --model snowflake-native
   uv run python -m retrieval verify --model qwen-native
   uv run python -m retrieval verify --model qwen-768
   ```

10. Freeze `encoder_cases.json`, run `prepare-encoder-judgments` once, complete the blinded human review and second-review sample, adjudicate disagreements, mark the judgments complete, and freeze their fingerprints before any benchmark reads held-out labels.
11. Run `benchmark-encoders`, inspect the JSON/Markdown report, and apply the BM25 gate and winner rule. If the outcome is `inconclusive`, stop without changing the alias unless a documented force decision is intentionally made.
12. Activate the conclusive winner, run `verify` and `status`, then run `retrieve` for `data/AI_QA_DS/yasen.json` with limit 10. Confirm unique seniority-appropriate questions, answers, focus attribution, winning model ID/revision/dimension, chosen alpha, fingerprints, valid stdout JSON, and clean shutdown.
13. Run the documented Python context-manager example with at least two retrieval calls in one runtime, then start a new process and rerun `status`/`retrieve` to verify persistent datastore reuse and clean Embedded shutdown.

## Non-Goals and Follow-up Risks

- No production claim: Embedded Weaviate is experimental and single-process. A later standalone Weaviate or Weaviate Cloud deployment should replace `WeaviateClientManager`; service/repository/indexing contracts remain unchanged.
- No application HTTP server or endpoint, semantic or exact-question deduplication, human review UI, classifier, clustering, cross-encoder reranker during encoder selection, automatic old-generation pruning, or concurrent runtime/indexing support.
- Do not select a winner from vendor benchmarks, one profile, visual inspection of a few results, or an unblinded test set. The committed relevance judgments and held-out protocol are the quality authority.
- `cross-encoder/ettin-reranker-1b-v1` remains an optional later second-stage experiment applied on top of the selected encoder; it is not an embedding model and never replaces the winner in the generation’s named-vector schema.
- Quantization and Snowflake/Qwen 256-dimensional compression are follow-up efficiency experiments after the full-quality winner is established.
