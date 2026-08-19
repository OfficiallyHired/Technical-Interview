# Question-bank preprocessing and deduplication

This package builds reproducible deduplication experiments without modifying the
source datasets or activating a new retrieval corpus. Automatic merging is limited
to the conservative exact key. Every semantic merge requires a final human
`DUPLICATE` decision.

## Main workflow

Run commands from the repository root with the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml prepare
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml run exact
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml run fuzzy
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml run tfidf-word
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml run tfidf-char
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml run tfidf-combined
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml run embedding-minilm
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml run embedding-mpnet
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml run embedding-snowflake
```

The Windows environment uses the official CUDA 13.0 PyTorch wheel. Verify the
environment before starting the cross-encoder:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

`torch.cuda.is_available()` must print `True`. The configured top 50 contributes
at most 333,100 directed per-question selections for the current 6,662 records;
deduplication makes the selected pair IDs unique. Guarded and multi-method pairs
are retained as safety additions, so the final shortlist can be larger.

Pass the resulting `pair_evidence.jsonl` files to `benchmark --evidence ...`.
This creates a deterministic 1,200-pair informative pool instead of taking a large
uniform random sample. The configured strata are 100 exact controls, 200
multi-method high-consensus pairs, 150 semantic-only nominations, 150 lexical-only
nominations, 250 guarded hard negatives, 250 boundary/disagreement pairs sampled
across retrieval-strength bands, and 100 uniform controls from outside the candidate
pool. Selection is balanced across rationale, topic, and source buckets, and each
record can occur in at most five benchmark pairs.

The benchmark ID fingerprints the selection-policy version, evidence-file hashes,
selection configuration, dataset, and selected pool. Changing evidence or selection
logic therefore creates a separate immutable benchmark. `selection_reason` is kept
in the benchmark catalog for analysis but is not exposed in blinded review queues.
Use `review-init` to create a reviewer's editable draft, fill every label and
timestamp, then use `review-submit` to validate and freeze the annotation. Submitted
files cannot be overwritten. All guarded and boundary/disagreement pairs are double
reviewed; the configured fraction is double reviewed in every other stratum.

For normal review, use the local blinded browser interface instead of editing JSONL:

```powershell
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml review-ui <batch-id> <reviewer-id>
```

The interface binds only to `127.0.0.1`, opens the two questions and answers side by
side, and saves every decision atomically to the existing reviewer draft. Keyboard
shortcuts are `1` for duplicate/keep A, `2` for duplicate/keep B, `N` for not a
duplicate, `U` for uncertain, and the arrow keys for navigation. The submit button
is enabled only when every pair is labeled and asks for confirmation before writing
the immutable final annotation. Use `--port <port>` if 8765 is busy, or
`--no-browser` when the browser should not open automatically.

Use `adjudication-queue`, `adjudication-init`, and `adjudication-submit` for
disagreements or uncertain decisions. Once every benchmark pair has a final binary
label, `freeze-benchmark` writes immutable gold labels. `evaluate` tunes thresholds
on development components and evaluates the selected threshold once on held-out
components.

The same browser interface is available for final adjudication:

```powershell
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml adjudication-ui <adjudication-id> <adjudicator-id>
```

Adjudication is binary: it accepts only duplicate (with a preferred question) or
not duplicate.

## Time-limited development calibration

When the full 1,200-pair review is not currently possible, derive a separate
calibration from the immutable benchmark:

```powershell
$benchmark = 'data\deduplication\benchmarks\<benchmark-id>'
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml calibration $benchmark
```

This copies only the source benchmark's existing development split into
`data/deduplication/calibrations/<calibration-id>/pool.jsonl`. It never writes to
the source benchmark. With the current benchmark, the calibration contains 483
pairs. Reviewer 1 receives all 483 pairs; reviewer 2 receives a deterministic
100-pair audit balanced between guarded hard negatives and boundary disagreements.
The generated queues remain blinded and use new calibration-specific batch IDs.

If the independent 100-pair audit is deliberately skipped, do not copy reviewer 1's
answers into a reviewer-2 file. Resolve any `UNCERTAIN` primary labels in one combined
adjudication queue instead:

```powershell
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml calibration-adjudication-queue $calibration --annotations <all-reviewer-1-final-files>
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml adjudication-ui <calibration-id> adjudicator-01
```

After all primary labels, audit labels, and required adjudications are complete,
freeze only the calibration:

```powershell
$calibration = 'data\deduplication\calibrations\<calibration-id>'
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml freeze-calibration $calibration --annotations <all-final-annotation-files> --adjudication <all-adjudication-files>
```

When the audit was intentionally skipped, add `--waive-second-review`. The frozen
manifest records that the calibration is single-reviewed, identifies the waived
reviewer, and records how many assigned audit reviews were waived. This permits
development calibration but is not evidence of independent reviewer agreement.

This writes `calibration_gold.jsonl`, not the benchmark's `gold.jsonl`. Calibrate a
score without exposing or fabricating test metrics:

```powershell
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml evaluate-calibration --evidence <pair-evidence.jsonl> --gold "$calibration\calibration_gold.jsonl" --score-feature <feature-name>
```

Calibration chooses a conservative development operating point but cannot support
a final held-out performance claim. `evaluate` rejects development-only gold; the
original test pairs remain available for later completion through the unchanged
1,200-pair benchmark. Semantic scores remain review prioritization only, and every
semantic merge still requires a resolved human decision.

The cross-encoder command accepts the evidence files used for reciprocal-rank fusion.
Pass `--pairs <benchmark>/pool.jsonl` so every benchmark pair is scored in addition
to the top-50-per-question shortlist. The configured `cuda` device is mandatory: the
command fails instead of silently falling back to CPU when CUDA is unavailable.
Scoring uses small GPU batches and immutable 5,000-pair cache shards, so interrupted
runs can reuse completed chunks. On the configured 4 GB GPU, reduce
`cross_encoder_batch_size` below 8 if CUDA reports an out-of-memory error.

## Review-file rule

Review queues are intentionally self-contained and blind. They contain stable pair
and record keys plus the two questions and answers. They do not expose generators,
scores, thresholds, predictions, benchmark split, or source identity. Machine
evidence remains in `pair_evidence.jsonl`; reviewer annotations and adjudication are
separate immutable authorities.

## Publication

`finalize` begins with exact groups and accepts semantic edges only from resolved
human decisions. Supply all experiment evidence with `--evidence` and the benchmark
pool or gold file with `--pair-catalog` so reviewed negative edges can block unsafe
closure. The command writes a separate processed version with provenance and
`activation_status: NOT_ACTIVE`. It never changes the configured `Ready DS` corpus.

For an exact-only baseline:

```powershell
.\.venv\Scripts\python.exe -m question_bank --config configs\question_bank_dedup.yaml finalize --dataset-version exact-only-v1
```

Every artifact is UTF-8, schema-versioned, newline-terminated, fingerprinted, and
written atomically. Existing finalized review, adjudication, and publication files
are never replaced.
