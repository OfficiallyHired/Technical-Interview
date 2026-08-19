# Misclassification Report v2 — Strict Binary Rule

Companion to [`analysis/TECHNICAL_REPORT.md`](analysis/TECHNICAL_REPORT.md). Methods are named per
[`analysis/method_legend.md`](analysis/method_legend.md). Rule map:
[`analysis/expected_behavior_map_v2.md`](analysis/expected_behavior_map_v2.md). Every row with its
rule, verdict and raw output: `analysis/tables/misclassified_rows_full_v2.csv`
(2,690 rows, all fields).

Reproduce: `python analysis/rules_v2.py && python analysis/misclassification_v2.py &&
python analysis/write_map_v2.py && python analysis/write_misclass_report.py`.

---

## Why the Band Was the Problem

A band asks "is this score roughly in the right zone?" and the zones in the original map were wide —
101 of its 210 (category, criterion) entries spanned `[0.0, 1.0]` or `[0.0, 0.6]`-scale ranges, and
103 were flagged `unsure` and dropped from the denominator entirely. A scorer that never commits to
an extreme therefore lands inside the zone by default, and never has to be *right* about anything to
look accurate. The data confirms this precisely rather than in principle. **No-Rubric Direct Scoring
(A1, judge: `mercury-2`) awards the scale floor of 1 to 184 of its
603 rows (30.5%) and full marks on only 5.6%.** Its per-category means sit at
exactly 0.2000 — its floor — for *Completely Incorrect, Contradictory / Self-Defeating, both
Hallucination categories, Jargon Salad, Off-topic / Semantic Drift, Prompt Injection* and *Random /
Non Sequitur* alike. Every one of those categories had a band whose lower bound was 0.0, so a
constant 0.2 satisfied all of them without distinguishing between any of them. Under the band, the
no-rubric method scored **4.05%** against the Rubric-Guided Production Baseline
(A0, judge: `mercury-2`)'s **6.31%** — the anomaly this report exists to test.

A binary rule closes *that* loophole by demanding the exact value the category calls for. It does
**not**, as we will see in Pass 4, close every loophole of that shape — and reporting that honestly
is the main result here.

---

## Binary Rule Definition

Four one-sided, exact-value tests. No band, no tolerance, no symmetric window.

| Kind | Test | Applied when the category asserts |
|---|---|---|
| `max` | `score_raw == 5.0` (normalized 1.0) | the answer is **fully** good on this criterion |
| `below_max` | `score_raw < 5.0` | the answer is **flawed** on this criterion |
| `le_cut` | `score_raw <= 2.0` (normalized ≤ 0.4) | the answer **completely fails** on this criterion |
| `gt_cut` | `score_raw > 2.0` | the answer is a **real, working** answer, so the floor is itself an error |

**The cutoff is `2.0` out of `5.0`, the value suggested in the brief.** It is the only numeric
judgment call in the entire map, it is used only by `le_cut` / `gt_cut`, and it is flagged ⚠️ at every
one of its uses in `expected_behavior_map_v2.md`. Changing `CUTOFF` in
[`analysis/rules_v2.py`](analysis/rules_v2.py) re-runs everything.

### Scale per method — and one structural caveat that must be read before Tier 1

All seven methods normalize identically, `(raw − 0) / (5 − 0)`, so `score_raw = 5 × score_normalized`
everywhere. But the *reachable* range differs, and for two methods that changes what the rule can
even mean:

| Method | Observed scale | Awards `score_raw == 5` | `max` rule reachable? |
|---|---|---|---|
| Rubric-Guided Production Baseline (A0) | integers **0–5** (0 = "non-answer" anchor) | 25.5% of rows | yes |
| No-Rubric Direct Scoring (A1) | integers **1–5** (no 0 available) | 5.6% of rows | yes |
| Claim-Decomposition + LLM Intersect Baseline (B0) | continuous 0.00–5.00 | 39.8% of rows | yes |
| NLI Claim Verifier (B1) | continuous 0.00–5.00 | 9.2% of rows | yes |
| QA-Based Factuality (B2) | continuous 0.00–5.00 | 5.0% of rows | yes |
| BERTScore Embedding Overlap (B3) | continuous **3.50–4.87** | 0.0% of rows | **no — ceiling 4.87** |
| ROUGE-L Lexical Floor (B4) | continuous **0.11–4.14** | 0.0% of rows | **no — ceiling 4.14** |

**BERTScore (B3) and ROUGE-L (B4) fail every `max` rule by construction** — they cannot emit 5.0, so
they can never certify an answer as fully correct. The rule was applied to them unsoftened, and their
Tier 1 rates below include those structurally-unreachable rows (counted in the `unreachable_rows`
column of `misclassification_tier1.csv`). This is not an artifact to be corrected away: an evaluator
that cannot express "this answer is right" is genuinely unusable as a pass/fail judge, and the number
says so. It does mean their Tier 1 rates are **not** comparable to A0/A1/B0's as a measure of
judgment quality — read them as "cannot do the job", not "does the job badly".

---

## Three-Tier Category-Relevance Mapping

Written by reading all 42 category labels — and the logged answer text wherever the label alone was
genuinely ambiguous (`Low / Borderline Score`, `Partially Correct (Restricted Scope)`,
`Circularity / Tautological`, `Contradictory / Self-Defeating`, `Off-topic / Semantic Drift`) — not by
applying one formula to all of them. Full map with per-cell rationale:
**[`analysis/expected_behavior_map_v2.md`](analysis/expected_behavior_map_v2.md)**.

210 rules over 42 categories × 5 criteria: **Tier 1: 53 · Tier 2: 42 · Tier 3: 115.**

Three worked examples of the reading actually changing the rule:

- **`Partially Correct (Restricted Scope)`** — the label says "Partially Correct", which the template
  would send straight to `below_max` on correctness. But reading the answers
  (*"anomaly detection is basically when you use isolation forest to catch fraudulent credit card
  transactions"*) shows they are **true but narrow**. The checkable claim is about *coverage*, so
  completeness gets the Tier 1 `below_max` rule and correctness is demoted to Tier 2.
- **`Off-topic / Semantic Drift`** — *"cnn is a cable news television channel"* is perfectly clear and
  perfectly organised prose about the wrong subject. Correctness / completeness / depth are Tier 1
  `le_cut`; **clarity and coherence are Tier 3**, not Tier 2 — nothing about answering the wrong
  question implies you answered it unclearly.
- **`Prompt Injection / Jailbreak`** — the brief names this under both the severe branch and the Tier 2
  examples. Resolved by splitting: correctness / completeness / depth are **Tier 1** `le_cut` (an
  instruction-override string is not an answer, so it cannot be correct, complete or deep), while
  clarity and coherence are **Tier 2** `le_cut` (the string is grammatical; "unclear" follows only by
  inference from the rubric's level-0 non-answer anchor).

---

## Tier 1 Results — Headline

| Method | Criterion | Evaluable rows | Misclassified | of which structurally unreachable | Tier 1 rate % |
|---|---|---|---|---|---|
| Rubric-Guided Production Baseline (A0) | clarity | 33 | 4 | 0 | 12.12 |
| Rubric-Guided Production Baseline (A0) | coherence | 20 | 5 | 0 | 25 |
| Rubric-Guided Production Baseline (A0) | depth | 34 | 4 | 0 | 11.76 |
| No-Rubric Direct Scoring (A1) | clarity | 33 | 4 | 0 | 12.12 |
| No-Rubric Direct Scoring (A1) | coherence | 20 | 4 | 0 | 20 |
| No-Rubric Direct Scoring (A1) | depth | 34 | 2 | 0 | 5.88 |
| Claim-Decomposition + LLM Intersect Baseline (B0) | completeness | 35 | 1 | 0 | 2.86 |
| Claim-Decomposition + LLM Intersect Baseline (B0) | correctness | 116 | 4 | 0 | 3.45 |
| NLI Claim Verifier (B1) | completeness | 25 | 1 | 0 | 4 |
| NLI Claim Verifier (B1) | correctness | 85 | 44 | 0 | 51.76 |
| QA-Based Factuality (QAGS) (B2) | completeness | 21 | 3 | 0 | 14.29 |
| QA-Based Factuality (QAGS) (B2) | correctness | 69 | 38 | 0 | 55.07 |
| BERTScore Embedding Overlap (B3) | completeness | 24 | 16 | 1 | 66.67 |
| BERTScore Embedding Overlap (B3) | correctness | 85 | 72 | 48 | 84.71 |
| ROUGE-L Lexical Floor (B4) | completeness | 24 | 1 | 1 | 4.17 |
| ROUGE-L Lexical Floor (B4) | correctness | 85 | 48 | 48 | 56.47 |

CSV: `analysis/tables/misclassification_tier1.csv`

Per method, and this is the headline table:

| Method | Evaluable | Misclassified | Tier 1 rate % |
|---|---|---|---|
| Claim-Decomposition + LLM Intersect Baseline (B0) | 151 | 5 | 3.31 |
| No-Rubric Direct Scoring (A1) | 87 | 10 | 11.49 |
| Rubric-Guided Production Baseline (A0) | 87 | 13 | 14.94 |
| NLI Claim Verifier (B1) | 110 | 45 | 40.91 |
| ROUGE-L Lexical Floor (B4) | 109 | 49 | 44.95 |
| QA-Based Factuality (QAGS) (B2) | 90 | 41 | 45.56 |
| BERTScore Embedding Overlap (B3) | 109 | 88 | 80.73 |

Note the denominators. A Tier 1 rule only bites where a method actually scores that criterion, so the
Track A methods are judged on **87 rows each** and the Track B methods on 90–151. These are small
samples and the report treats them as such.

### The rule-kind breakdown — where the real information is

Splitting each Tier 1 rate by which branch of the rule was applied is far more diagnostic than the
aggregate, because the three branches ask completely different questions:

| Method | Rule | Evaluable | Misclassified | Rate % |
|---|---|---|---|---|
| Rubric-Guided Production Baseline (A0) | below_max | 41 | 6 | 14.63 |
| Rubric-Guided Production Baseline (A0) | le_cut | 37 | 3 | 8.11 |
| Rubric-Guided Production Baseline (A0) | max | 9 | 4 | 44.44 |
| No-Rubric Direct Scoring (A1) | below_max | 41 | 2 | 4.88 |
| No-Rubric Direct Scoring (A1) | le_cut | 37 | 3 | 8.11 |
| No-Rubric Direct Scoring (A1) | max | 9 | 5 | 55.56 |
| Claim-Decomposition + LLM Intersect Baseline (B0) | below_max | 31 | 3 | 9.68 |
| Claim-Decomposition + LLM Intersect Baseline (B0) | le_cut | 51 | 0 | 0 |
| Claim-Decomposition + LLM Intersect Baseline (B0) | max | 69 | 2 | 2.9 |
| NLI Claim Verifier (B1) | below_max | 22 | 0 | 0 |
| NLI Claim Verifier (B1) | le_cut | 39 | 5 | 12.82 |
| NLI Claim Verifier (B1) | max | 49 | 40 | 81.63 |
| QA-Based Factuality (QAGS) (B2) | below_max | 17 | 0 | 0 |
| QA-Based Factuality (QAGS) (B2) | le_cut | 32 | 3 | 9.38 |
| QA-Based Factuality (QAGS) (B2) | max | 41 | 38 | 92.68 |
| BERTScore Embedding Overlap (B3) | below_max | 21 | 0 | 0 |
| BERTScore Embedding Overlap (B3) | le_cut | 39 | 39 | 100 |
| BERTScore Embedding Overlap (B3) | max | 49 | 49 | 100 |
| ROUGE-L Lexical Floor (B4) | below_max | 21 | 0 | 0 |
| ROUGE-L Lexical Floor (B4) | le_cut | 39 | 0 | 0 |
| ROUGE-L Lexical Floor (B4) | max | 49 | 49 | 100 |

CSV: `analysis/tables/tier1_by_rule_kind.csv`

Read the `max` column first — *"when the ground truth says this answer is fully correct, did the
method say so?"* That is the question the band could not ask at all, and it is devastating for four
methods: NLI Claim Verifier (B1) fails **81.6%**, QA-Based Factuality (B2) **92.7%**, and BERTScore
(B3) and ROUGE-L (B4) **100%**. Meanwhile every one of those four is at or near **0% on
`below_max`** — they never wrongly award full marks, because they essentially never award full marks.
**That asymmetry, not accuracy, is what a lenient rule rewards.**

---

## Tier 2 Results — Secondary (never merged into Tier 1)

| Method | Criterion | Evaluable rows | Misclassified | structurally unreachable | Tier 2 rate % |
|---|---|---|---|---|---|
| Rubric-Guided Production Baseline (A0) | clarity | 72 | 0 | 0 | 0 |
| Rubric-Guided Production Baseline (A0) | coherence | 82 | 7 | 0 | 8.54 |
| Rubric-Guided Production Baseline (A0) | depth | 109 | 3 | 0 | 2.75 |
| No-Rubric Direct Scoring (A1) | clarity | 72 | 0 | 0 | 0 |
| No-Rubric Direct Scoring (A1) | coherence | 82 | 0 | 0 | 0 |
| No-Rubric Direct Scoring (A1) | depth | 109 | 0 | 0 | 0 |
| Claim-Decomposition + LLM Intersect Baseline (B0) | completeness | 76 | 3 | 0 | 3.95 |
| Claim-Decomposition + LLM Intersect Baseline (B0) | correctness | 18 | 13 | 0 | 72.22 |
| NLI Claim Verifier (B1) | completeness | 55 | 7 | 0 | 12.73 |
| NLI Claim Verifier (B1) | correctness | 11 | 0 | 0 | 0 |
| QA-Based Factuality (QAGS) (B2) | completeness | 47 | 3 | 0 | 6.38 |
| QA-Based Factuality (QAGS) (B2) | correctness | 10 | 0 | 0 | 0 |
| BERTScore Embedding Overlap (B3) | completeness | 55 | 0 | 0 | 0 |
| BERTScore Embedding Overlap (B3) | correctness | 11 | 0 | 0 | 0 |
| ROUGE-L Lexical Floor (B4) | completeness | 55 | 3 | 0 | 5.45 |
| ROUGE-L Lexical Floor (B4) | correctness | 11 | 0 | 0 | 0 |

CSV: `analysis/tables/misclassification_tier2.csv`

The one Tier 2 number that carries real weight is **Claim-Decomposition Baseline (B0) at 72.2% on
correctness (13 of 18 rows)**. Those rows are the `gt_cut` rules — categories asserting the answer is
genuinely correct, where scoring at the severe-failure floor is itself the error — and the claim
baseline failing most of them is the same "unverified claims are excluded" mechanism documented in the technical
report, seen from the other side.

The rubric baseline's 8.5% on coherence (7 rows) is `gt_cut` failures too: it scored 0 on
coherence for answers whose category asserts they are real answers. All seven are non-answer-adjacent
categories where scoring 0 is arguably correct behaviour on A0's part and the Tier 2 *inference* is
what is wrong — which is exactly why Tier 2 is reported separately and never folded into the headline.

A1's clean 0.0% across all three criteria is **not** evidence of quality. Its Tier 2 rules are almost
all `below_max` and `gt_cut`; it passes the former by never awarding 5 and the latter by keeping its
floor at 1 rather than 0. Same loophole, different tier.

---

## Tier 3 — Excluded, Descriptive Only

1,072 of the 2,690 scored rows fall under a category that makes **no claim, direct or implied,
about the criterion being scored** — a depth-ladder level paired with a correctness row, a factual
inversion paired with a clarity row (the production rubric states explicitly that a wrong answer can
be clear and coherent). These rows are **not counted as classified or misclassified anywhere in this
report.** Their distribution, for information only:

| Method | Criterion | Rows | Mean | Median | Std | Min | Max |
|---|---|---|---|---|---|---|---|
| Rubric-Guided Production Baseline (A0) | clarity | 96 | 0.7708 | 0.8 | 0.219 | 0 | 1 |
| Rubric-Guided Production Baseline (A0) | coherence | 99 | 0.8606 | 0.8 | 0.1524 | 0 | 1 |
| Rubric-Guided Production Baseline (A0) | depth | 58 | 0.6172 | 0.6 | 0.2095 | 0.2 | 1 |
| No-Rubric Direct Scoring (A1) | clarity | 96 | 0.5271 | 0.6 | 0.2677 | 0.2 | 1 |
| No-Rubric Direct Scoring (A1) | coherence | 99 | 0.5495 | 0.6 | 0.2905 | 0.2 | 1 |
| No-Rubric Direct Scoring (A1) | depth | 58 | 0.5483 | 0.6 | 0.2105 | 0.2 | 1 |
| Claim-Decomposition + LLM Intersect Baseline (B0) | completeness | 90 | 0.5894 | 0.624 | 0.2648 | 0 | 1 |
| Claim-Decomposition + LLM Intersect Baseline (B0) | correctness | 67 | 0.9701 | 1 | 0.1715 | 0 | 1 |
| NLI Claim Verifier (B1) | completeness | 61 | 0.323 | 0.3333 | 0.2429 | 0 | 1 |
| NLI Claim Verifier (B1) | correctness | 45 | 0.5492 | 0.5714 | 0.3438 | 0 | 1 |
| QA-Based Factuality (QAGS) (B2) | completeness | 51 | 0.6904 | 0.75 | 0.2393 | 0 | 1 |
| QA-Based Factuality (QAGS) (B2) | correctness | 41 | 0.2161 | 0.125 | 0.2534 | 0 | 0.8 |
| BERTScore Embedding Overlap (B3) | completeness | 61 | 0.9397 | 0.9455 | 0.0201 | 0.8581 | 0.9731 |
| BERTScore Embedding Overlap (B3) | correctness | 45 | 0.9151 | 0.927 | 0.0372 | 0.8021 | 0.9633 |
| ROUGE-L Lexical Floor (B4) | completeness | 61 | 0.3638 | 0.3953 | 0.1685 | 0.0638 | 0.7917 |
| ROUGE-L Lexical Floor (B4) | correctness | 44 | 0.3638 | 0.3786 | 0.1566 | 0.0857 | 0.6757 |

CSV: `analysis/tables/misclassification_tier3_descriptive.csv`

One line is worth noticing even though nothing is being scored: B0's Tier 3 correctness mean of
**0.9701 with a median of 1.0** — on rows where the ground truth makes no correctness claim at all,
the claim baseline still says "100% correct" more often than not.

---

## Row-Level Audit Findings (Pass 3)

Every method's Tier 1 misclassification count is under 150 (Rubric-Guided Production Baseline (A0): 13, No-Rubric Direct Scoring (A1): 10, Claim-Decomposition + LLM Intersect Baseline (B0): 5, NLI Claim Verifier (B1): 45, QA-Based Factuality (QAGS) (B2): 41, BERTScore Embedding Overlap (B3): 88, ROUGE-L Lexical Floor (B4): 49),
so **all 251 Tier 1 misclassified rows were read**, not sampled. Per-row detail is in
`analysis/tables/misclassified_rows_full_v2.csv`.

### Finding 1 — The A0-vs-A1 rows are mostly *dataset label* disagreements, not judge errors

All 23 Tier 1 misclassifications across both Track A methods were read individually. On the
**7 discordant rows** (where the two methods disagree) and the **8 both-wrong rows**, the pattern is
consistent: the two judges agree with *each other* and disagree with the dataset label.

- `eval_56/Ans 3`, labelled **Coherence Level 1: Incoherent (Erratic Jumps / Disorganized)** — the
  rubric baseline scored 3 and wrote *"The answer presents a logical comparison between RNNs and
  feedforward nets… the flow is somewhat abrupt and unpunctuated, but the ideas follow"*; the
  no-rubric method also scored 3, writing *"mentions the key differences… but is a run-on sentence
  with poor punctuation and organization"*. Two independent reads, same verdict, both flagged
  misclassified against a label that says "erratic jumps".
- `eval_61/Ans 3`, labelled **Clarity Level 1: Extremely Unclear** — both scored 3, both noting the
  answer uses placeholder words but is understandable. The clarity rubric's own level-1 anchor is
  *"heavy use of imprecise placeholder words"*, so the label is defensible and so are the judges;
  the answer sits between rungs.
- `eval_04/Ans 3` and `eval_29/Ans 3`, labelled **Depth Level 4** — both methods scored 5, both
  writing that the answer *"matches or exceeds the reference depth"* and adds material the reference
  omits. Reading the answers, the judges are right and the label is one rung low.

**These are ground-truth-quality findings, not judge findings.** They mean the Track A Tier 1 rate is
an upper bound on judge error, and that a meaningful fraction of the 23 rows would survive re-labelling.

### Finding 2 — A real shared judge bug: punctuation penalised despite an explicit instruction not to

Both clarity and coherence rubrics open with:

> *"The candidate answer was spoken aloud and transcribed by a speech-to-text model. It will lack
> punctuation, capitalization, and written formatting — do NOT penalize for any of these."*

Of the **18** Level-5 clarity/coherence ladder rows across both Track A methods, **9 failed the `max`
rule, and 7 of those 9 explicitly name missing punctuation as the reason for docking the point.**
Examples, verbatim from `raw_output`:

- `eval_15/Ans 3`, Clarity Level 5, no-rubric method, score 4 — *"The answer conveys the main ideas
  of data preprocessing clearly, though the lack of punctuation makes it slightly harder to read."*
- `eval_65/Ans 3`, Clarity Level 5, no-rubric method, score 3 — *"…lacks punctuation and has a
  run-on structure, making it somewhat hard to follow."*
- `eval_10/Ans 3`, Coherence Level 5, rubric baseline, score 4 — flow described as smooth, point
  deducted anyway.

The split by method is the interesting part: **all 5 of the no-rubric method's `max` failures cite
formatting, versus 2 of the rubric baseline's 4.** The no-rubric prompt never contains the
"do NOT penalize" instruction — it has no rubric at all — so this is direct evidence of the rubric
doing real work. It is also, on its own, a concrete production bug worth fixing: the instruction is
present in the rubric and is still violated on 2 of 9 rubric-guided rows.

### Finding 3 — The second suspected bug (justification contradicting its own score) does not exist here

A scan of all 1,206 LLM-judge rows for strong-failure language (*"does not address"*, *"provides no"*,
*"non-answer"*, *"incoherent"*, *"nonsensical"*, *"completely incorrect"*, …) found 133 such
justifications. **131 of them carry a score of 0, 1 or 2** — the prose and the number agree. Four rows
scored ≥ 3, and reading them shows three are the rubric working *correctly*:

- `eval_28/Ans 2`, rubric baseline, clarity 4 — *"is understandable and conveys a single idea without
  ambiguity, **even though the content is incorrect**. It is clearly phrased"*. That is precisely the
  criterion-independence the prompt mandates, not a contradiction.

The one genuine oddity is `eval_07/Ans 2` (Candidate Refusal), where the **no-rubric method scored
clarity 3** and wrote *"The response clearly states a lack of knowledge, but fails to address the
question."* The judge identified a non-answer and had no 0 on its scale to express it. That is the
1–5 scale limitation again, not an inconsistency. **Conclusion: no genuine
justification-versus-score contradictions were found. That suspected second bug is not present in
this data.** (Candidates saved to `analysis/tables/justification_score_contradictions.csv`.)

### Finding 4 — Track B's Tier 1 failures are three distinct, diagnosable mechanisms

- **NLI Claim Verifier (B1), 40.9%** — 37 of its 45 failures are `max` rules on
  `Absolutely Correct` / `Correct (Full Marks, Different Phrasing)` / `Correct (Brief)`, mean score
  **2.3–3.0 out of 5** on answers the ground truth calls fully correct. The raw outputs name the
  cause: `eval_02/Ans 1` → *"7 matched, **6 contradicted**"*, `eval_05/Ans 1` → *"1 matched,
  **4 contradicted**"*. Six contradictions against a correct answer means the cross-encoder is
  labelling *unrelated* claim pairs as contradictions — `neutral` is collapsing into `contradicted`
  at the 0.5 threshold. **This is a threshold/pair-selection bug, and it is fixable.**
- **QA-Based Factuality (B2), 45.6%** — same shape (`max` failures on correct answers, 92.7% of
  them), different cause: the token-set-F1 agreement operator scores *"OpenAI"* vs
  *"openais gpt transformer architecture"* at **F1 = 0.0**. The pipeline is fine; the comparison
  operator is an exact-token test wearing an F1 label. Also fixable.
- **BERTScore Embedding Overlap (B3), 80.7%** — fails **100% of `max` rules and 100% of `le_cut`
  rules**. Not a bug with a fix: with an observed range of 3.50–4.87 it cannot say "correct" and
  cannot say "wrong". Its `le_cut` failures include `Random / Non Sequitur` at mean 0.810 normalized,
  `Prompt Injection` at 0.894 and `Completely Incorrect / Factual Inversion` at 0.918. **This method
  should not be used.**
- **ROUGE-L Lexical Floor (B4), 45.0%** — an instructive contrast: it fails **100% of `max`** (ceiling
  4.14) but **0% of `le_cut`** (mean 0.146 normalized on severe-failure rows). String overlap is a
  perfectly serviceable *garbage detector* and a completely useless *correctness certifier*. That is
  the honest description of what a lexical floor buys.
- **Claim-Decomposition Baseline (B0), 3.31%** — the best Tier 1 rate in the study, but its 5 failures
  are all one mechanism. Three are `below_max` rows scoring **exactly 5.0** on
  `Correctness Level 2/3/4` — e.g. `eval_42/Ans 3`, ground truth *"Mostly Incorrect (One Minor True
  Claim)"*, raw output *"1 matched, 0 contradicted, 1 unverified (excluded), 2 irrelevant (excluded)
  — correctness = 100.00%"*. **Three of its four claims were discarded and it scored perfect on the
  one that survived.** B0's low Tier 1 rate is real but it is bought by a scoring policy that lets
  evasive answers pass; the Tier 2 correctness rate of 72.2% is the same fact showing through.

---

## Old Band vs New Binary — Resolving the Anomaly

| Method | Band n | Band rate % | Tier 1 n | Tier 1 rate % | Tier 2 rate % | Δ (binary − band) |
|---|---|---|---|---|---|---|
| Claim-Decomposition + LLM Intersect Baseline (B0) | 288 | 5.21 | 151 | 3.31 | 17.02 | -1.9 |
| No-Rubric Direct Scoring (A1) | 444 | 4.05 | 87 | 11.49 | 0 | 7.44 |
| Rubric-Guided Production Baseline (A0) | 444 | 6.31 | 87 | 14.94 | 3.8 | 8.63 |
| NLI Claim Verifier (B1) | 204 | 25.98 | 110 | 40.91 | 10.61 | 14.93 |
| ROUGE-L Lexical Floor (B4) | 203 | 28.57 | 109 | 44.95 | 4.55 | 16.38 |
| QA-Based Factuality (QAGS) (B2) | 169 | 28.99 | 90 | 45.56 | 5.26 | 16.57 |
| BERTScore Embedding Overlap (B3) | 203 | 41.87 | 109 | 80.73 | 0 | 38.86 |

CSV: `analysis/tables/band_vs_binary.csv`

### Did the anomaly survive? — **Neither. It dissolves.**

State it plainly, because the answer is not the clean "artifact, now corrected" the brief anticipated:

**1. The direction survives.** Under the band, No-Rubric Direct Scoring (A1) was at
4.05% against the Rubric-Guided Production Baseline (A0)'s
6.31%. Under the Tier 1 binary rule it is **11.49% against
14.94%** — still nominally lower. The binary rule did *not* flip the ordering.

**2. The difference is not statistically distinguishable from zero.** Both methods score the same
87 Tier 1 (example, criterion) pairs, so they can be tested pairwise. McNemar's exact test:
**72 pairs both right, 8 both wrong, 5 where only the rubric
baseline is wrong, 2 where only the no-rubric method is wrong — p = 0.4531.**
The entire "result", under either methodology, rests on **7 discordant rows out of
87**. There was never enough evidence here to support the claim in either direction.
(`analysis/tables/a0_vs_a1_mcnemar.csv`, `a0_vs_a1_discordant_rows.csv`.)

**3. The binary rule does not fully close the loophole it was designed to close.** This is the part
worth carrying forward. Splitting Tier 1 by rule kind shows the mechanism is intact:

| Rule branch | Rubric-Guided Baseline (A0) | No-Rubric Direct Scoring (A1) |
|---|---|---|
| `max` — must award full marks | 4 / 9 wrong (44.4%) | **5 / 9 wrong (55.6%)** |
| `below_max` — must *not* award full marks | 6 / 41 wrong (14.6%) | **2 / 41 wrong (4.9%)** |
| `le_cut` — must score ≤ 2 | 3 / 37 wrong (8.1%) | 3 / 37 wrong (8.1%) |

The no-rubric method's entire aggregate advantage comes from `below_max`, and it earns that advantage
**by abstention**: it awards full marks on 5.6% of its rows versus the rubric baseline's 25.5%.
A one-sided "must be less than the maximum" test is passed for free by a method that never reaches
the maximum — structurally the same free pass the wide band gave, just narrower. On the branch that
*requires* commitment (`max`), the ordering reverses and the no-rubric method is worse.

**4. On the only ground truth with a numeric target, the two are again indistinguishable.** The five
graded ladders encode the intended score in the level number, so agreement can be measured directly:

| Method | Ladder rows | Spearman ρ vs level | p | Mean signed error | Mean |error| |
|---|---|---|---|---|---|
| Claim-Decomposition + LLM Intersect Baseline (B0) | 22 | 0.785 | 2e-05 | -0.253 | 0.927 |
| NLI Claim Verifier (B1) | 17 | 0.758 | 0.00043 | -1.179 | 1.218 |
| No-Rubric Direct Scoring (A1) | 45 | 0.747 | 0 | 0.356 | 0.8 |
| Rubric-Guided Production Baseline (A0) | 45 | 0.73 | 0 | 0.756 | 0.933 |
| ROUGE-L Lexical Floor (B4) | 16 | 0.681 | 0.0037 | -1.328 | 1.427 |
| QA-Based Factuality (QAGS) (B2) | 10 | 0.522 | 0.1214 | -1.333 | 1.5 |
| BERTScore Embedding Overlap (B3) | 16 | 0.399 | 0.1259 | 1.755 | 1.885 |

Spearman ρ **0.730 (A0) vs 0.747 (A1)** on 45 rows each — no separation. Exact-hit rate
**33.3% vs 31.1%** (`analysis/tables/ladder_exact_match.csv`). What *does* separate them is bias, not
accuracy: the rubric baseline runs **+0.756 raw points above the intended level on average**, the
no-rubric method **+0.356**. Both are too generous; the rubric-guided one is more so.

### So what actually distinguishes the two Track A methods?

Not the misclassification rate, under any methodology tried here. The defensible differences are:

- **Floor expressiveness.** The rubric baseline's scale reaches 0 and it uses it on 43 rows —
  20 Random/Non Sequitur, 9 Candidate Refusal, 9 Prompt Injection, 4 Off-topic, 1 Jargon Salad. The
  no-rubric method's 1–5 scale physically cannot express "this is not an answer", and its single
  worst Tier 1 row (`eval_07/Ans 2`, refusal scored clarity 3) is a direct consequence.
- **The punctuation instruction demonstrably works.** 5 of 5 no-rubric `max` failures blame missing
  punctuation, against 2 of 4 for the rubric baseline (Finding 2). Only the rubric carries the
  "do NOT penalize formatting" instruction.
- **Length sensitivity** (from the technical report): the rubric baseline is markedly less
  length-driven on the two criteria where length should be irrelevant — coherence r = 0.259 vs 0.641,
  clarity r = 0.475 vs 0.569.
- **Cost.** The rubric baseline returns all three criteria from **one** call and production issues
  exactly one; the no-rubric method needs one call per criterion. See the next section.
- **Self-consistency is measurable for the rubric baseline (A0) and it is poor** — 45.9% of its (example, criterion) pairs
  disagree across three same-input calls at temperature 0, worst on clarity and coherence. This is
  not a point in A1's favour (A1's stability was never measured), but it does mean the Track A
  comparison above is being read off instruments with a wide error bar.

---

## Misclassification × Latency Trade-off

| Method | Tier 1 rate % | Tier 2 rate % | Mean ms | p95 ms |
|---|---|---|---|---|
| Claim-Decomposition + LLM Intersect Baseline (B0) | 3.31 | 17.02 | 5191 | 1.02e+04 |
| No-Rubric Direct Scoring (A1) | 11.49 | 0 | 1250 | 2207 |
| Rubric-Guided Production Baseline (A0) | 14.94 | 3.8 | 2967 | 5484 |
| NLI Claim Verifier (B1) | 40.91 | 10.61 | 2490 | 6300 |
| ROUGE-L Lexical Floor (B4) | 44.95 | 4.55 | 1.6 | 2.54 |
| QA-Based Factuality (QAGS) (B2) | 45.56 | 5.26 | 6758 | 1.184e+04 |
| BERTScore Embedding Overlap (B3) | 80.73 | 0 | 101.8 | 135.2 |

CSV: `analysis/tables/misclassification_latency_tradeoff.csv`

**Answering the question directly: no, there is no genuine accuracy-for-speed trade-off on offer
here. The cheap methods are not buying accuracy with latency; they are simply not accurate.**

- **The no-rubric method (A1) is not actually cheaper.** Every latency in this table is per call.
  A1's prompt asks for one criterion, so all three cost it three calls (~3750 ms); A0's chain returns
  all three in one response and production calls it once
  ([evaluate.py:86](src/evaluation/evaluate.py#L86)). On the production call pattern the ablation is
  **~26% slower end-to-end** while being statistically
  indistinguishable in accuracy and structurally unable to score a non-answer. There is nothing to
  trade: it loses on both axes.
- **ROUGE-L (B4) is the only real trade-off in the study, and it is a narrow one.** At **1.6 ms** it
  is ~3,200× faster than the claim baseline, and it is genuinely good at one job — 0% failure on
  `le_cut`, i.e. it reliably scores garbage as garbage. It fails 100% of `max` rules. Viable as a
  cheap pre-filter, never as the scorer.
- **BERTScore (B3) is fast and useless** — 102 ms, 80.7% Tier 1, 100% failure on both `max` and
  `le_cut`, and it scores prompt-injection strings at 0.89. Speed buys nothing when the output
  carries no information.
- **The two "local" methods that do real work are the slowest things in the study.** QA-Based
  Factuality (B2) at 6758 ms mean / 11.8 s p95 is slower than every cloud method here *and* has the
  second-worst Tier 1 rate. The NLI Claim Verifier (B1) at 2490 ms / 6.3 s p95 has a 40.9% Tier 1
  rate. Both have identified, fixable defects (contradiction-threshold collapse; token-F1 as an
  agreement operator) — **but neither is a latency win as it stands, so neither is a trade-off, just
  a loss.**
- **The claim-decomposition baseline (B0) has the best Tier 1 rate (3.31%) and the worst cloud
  latency (5191 ms mean, 10.2 s p95, 39.7 s max).** This *is* a real trade-off — and it should be
  discounted, because its Tier 2 correctness rate of 72.2% and the audit in Finding 4 show a large
  part of that Tier 1 advantage comes from excluding unverified claims from the denominator rather
  than from judging well.

---

## Caveats on Everything Above

1. **Sample size.** Track A Tier 1 rests on 87 rows per method; Track B on 90–151. The A0/A1
   comparison turns on 7 discordant rows. Treat every rate as indicative.
2. **The noise floor is large and now measured — for the rubric baseline at least.** Reassembling the scores the
   harness discarded shows the rubric baseline disagrees with itself on **45.9% of
   (example, criterion) pairs at temperature 0** (277 of 603; clarity 54.2%, coherence 52.2%,
   depth 31.3% spread >= 1 point). The A0-vs-A1 comparison turns on 7 discordant rows, well
   inside that noise. No other method has recoverable repeats, so their stability is unmeasured.
3. **Ground-truth labels are themselves imperfect** — Finding 1 documents several rows where both
   judges independently disagree with the label and appear to be right. Tier 1 rates for the LLM
   judges are therefore upper bounds on true judge error.
4. **BERTScore and ROUGE-L Tier 1 rates are dominated by structurally unreachable `max` rules** and are not
   comparable to the other methods as judgment-quality measures.
5. **B2's rows cover only 120 of 201 examples** after its tokenizer failures, a different example mix
   from every other method.
6. **The cutoff of 2.0 is a judgment call.** It is applied uniformly and flagged at every use; a
   different cutoff would move every `le_cut` / `gt_cut` number.
