# Method Legend

**Naming convention used in every report in this analysis:** methods are referred to as
**Descriptive Name (ID, judge/model: `model_name`)** on first mention, and by short descriptive
form afterwards (e.g. "the no-rubric method (A1)"). A bare ID is never used alone.

## Provenance note

`eval_methods_experiment_plan.md` **does not exist anywhere in this repo** (searched by name and by
glob). Every description below is therefore **inferred from the method implementation source**
in [eval_engine/experiments/methods/](eval_engine/experiments/methods/) — module docstrings, the
scoring code, and the `intermediate` payload shape actually observed in the logs — not from a plan
document. Model names are verbatim from the `model_name` field of the log records.

Model version strings are from the run manifest
[data/experiment_logs/20260817_163404/manifest.json](data/experiment_logs/20260817_163404/manifest.json).

---

## Track A — rubric-style 0/1–5 LLM scoring (criteria: depth, coherence, clarity)

### Rubric-Guided Production Baseline (A0, judge: `mercury-2`)

The production evaluator, called unmodified via `build_combined_rubric_chain()`
([src/evaluation/chains.py:39](src/evaluation/chains.py#L39)). One structured-output call scores all
three criteria at once against per-criterion YAML anchor rubrics loaded from
[src/core/eval_rubrics/](src/core/eval_rubrics/). The system prompt supplies the full anchor ladder
for each criterion, instructs the judge to reason step-by-step in a `reasoning` field before
committing to a score, forbids cross-criterion bleed ("a poorly worded answer can still have perfect
depth"), and explicitly instructs it not to let answer length influence the score. **Its scale is
0–5, not 1–5**: every rubric defines level `0` as "non-answer, refusal, admission of ignorance, or
empty text". `intermediate` carries `all_scores` — the score *and* the written reasoning for all
three criteria, so a single record contains the judge's justification for the other two criteria too.
Source: [track_a_baseline.py](eval_engine/experiments/methods/track_a_baseline.py).

### No-Rubric Direct Scoring (A1, judge: `mercury-2`)

The cheapest ablation of A0: same judge model, same criterion name, same reference answer in the
prompt, but the entire rubric is stripped. The system message is one sentence — *"Score the candidate
answer on '{criterion}' from 1 to 5. Provide a one-sentence justification."* — plus one
criterion-specific clause. **Its scale is 1–5**, so unlike the rubric baseline it has no way to
express "this is a non-answer"; its floor is 1 (0.2 normalized). One call per criterion, so three
calls per example versus A0's one. `intermediate` is just `{"prompt_type": "no_rubric_direct"}`.
Source: [track_a_no_rubric.py](eval_engine/experiments/methods/track_a_no_rubric.py).

### Methods present in the codebase but **absent from these logs**

`A2` G-Eval self-generated evaluation steps, `A3` self-consistency ensemble (N=5 @ temp 0.7), and
`A4` cross-model judge swap (qwen2.5:7b) are all implemented under
[eval_engine/experiments/methods/](eval_engine/experiments/methods/) but produced **zero records** in
the log file. No number in any report in this analysis covers them.

---

## Track B — claim / similarity scoring (criteria: correctness, completeness)

### Claim-Decomposition + LLM Intersect Baseline (B0, judge: `mercury-2`)

The production Track-B pipeline as-is: an LLM decomposes both the reference and the candidate answer
into atomic claims, a second LLM call (`intersect()`) labels every candidate claim `matched`,
`contradicted`, `irrelevant`, or `unverified`, and the score is pure arithmetic over those counts —
no LLM ever emits a score. Correctness = precision over `matched / (matched + contradicted)`;
**`irrelevant` and `unverified` claims are excluded from both numerator and denominator** under the
default `UNVERIFIED_COUNTS_AS_INCORRECT = False`
([src/evaluation/chains.py:73](src/evaluation/chains.py#L73)). That exclusion is the single most
consequential design decision in Track B and is analysed in the spot-check section.
Rescaled ×5, then normalized 0–5 → 0–1. `intermediate` carries `gt_claims`, `answer_claims`, and
per-claim `assessments`. Source: [track_b_baseline.py](eval_engine/experiments/methods/track_b_baseline.py).

### NLI Claim Verifier (B1, model: `cross-encoder/nli-deberta-v3-base`)

Keeps B0's LLM claim-decomposition step but replaces the LLM `intersect()` with a pretrained NLI
cross-encoder that classifies each candidate claim against each ground-truth claim as
entailment / contradiction / neutral, at an entailment threshold of 0.7 and a contradiction threshold
of 0.5. The counts then feed the same arithmetic as B0. Local model, no cloud call for the verify
step (the decomposition step still uses the cloud LLM, which is why its latency is not trivial).
`intermediate` adds explicit `matched` / `contradicted` / `irrelevant` / `unverified` counts alongside
the claim lists. Source: [track_b_nli.py](eval_engine/experiments/methods/track_b_nli.py).

### QA-Based Factuality (B2, models: `t5-base-qg-hl + roberta-base-squad2`)

A QAGS / QuestEval-style pipeline. A T5 question-generation model writes one question per
ground-truth claim; a RoBERTa extractive QA model answers each question twice — once against the
reference, once against the candidate — and the two answers are compared by **token-level set F1**
(`_f1_token_overlap`, [track_b_qa_factuality.py:26](eval_engine/experiments/methods/track_b_qa_factuality.py#L26)).
Agreement rate → correctness, answerable-from-candidate rate → completeness. `intermediate` is by far
the deepest schema in the logs: `gt_claims` plus a `qa_results` list holding, per claim, the generated
question, both model answers with confidence, the F1, and the `agrees` boolean.

### BERTScore Embedding Overlap (B3, model: `bert-score/D:/models/roberta-base-squad2`)

Token-level contextual-embedding greedy matching between candidate and reference, precision →
correctness, recall → completeness, ×5 then normalized. **Configuration discrepancy worth flagging:**
the module docstring says the backbone is `roberta-large`, but the `model_type` recorded in every
single `intermediate` payload is `D:/models/roberta-base-squad2` — a SQuAD-finetuned QA checkpoint,
not a general encoder — and it is run with `rescale_with_baseline=False` and a hardcoded
`num_layers=12`. Every BERTScore number below describes *that* configuration, not the documented one.
Source: [track_b_bertscore.py](eval_engine/experiments/methods/track_b_bertscore.py).

### ROUGE-L Lexical Floor (B4, model: `rouge-score/rougeL`)

The deliberate floor baseline: pure ROUGE-L longest-common-subsequence overlap with stemming, no
model of any kind. Precision → correctness, recall → completeness, ×5 then normalized. Included so
every other method can be asked "do you beat string matching?".
Source: [track_b_rouge.py](eval_engine/experiments/methods/track_b_rouge.py).

---

## Scale summary (this matters for the binary rule in report 2)

| Method | Output scale actually observed | Distinct values | Can reach normalized 1.0? |
|---|---|---|---|
| Rubric-Guided Production Baseline (A0) | integers 0–5 | 6 | yes — 154 / 603 rows |
| No-Rubric Direct Scoring (A1) | integers 1–5 | 5 | yes — 34 / 603 rows |
| Claim-Decomposition Baseline (B0) | continuous 0.0–5.0 | 38 | yes — 160 / 402 rows |
| NLI Claim Verifier (B1) | continuous 0.0–5.0 | 36 | yes — 26 / 282 rows |
| QA-Based Factuality (B2) | continuous 0.0–5.0 | 37 | yes — 12 / 239 rows |
| BERTScore Embedding Overlap (B3) | continuous **3.50–4.87** | 270 | **no — 0 / 281 rows** |
| ROUGE-L Lexical Floor (B4) | continuous **0.11–4.14** | 193 | **no — 0 / 280 rows** |

All methods normalize with the same `(raw - 0) / (5 - 0)` transform
([base.py:`normalize_score`](eval_engine/experiments/methods/base.py)), so `score_normalized` is
directly comparable across methods and `score_raw = 5 × score_normalized` throughout.
