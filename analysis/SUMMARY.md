# Evaluation-Methods Benchmark — Executive Summary

Seven scoring methods were run over one shared dataset of 201 mock interview answers spanning
**42 ground-truth categories**, producing **3,020 logged records of which 2,690 scored successfully**
— Track A (rubric-style 1–5 LLM judging on depth / coherence / clarity) and Track B (claim-based and
similarity-based scoring on correctness / completeness). **The earlier finding that a no-rubric judge
outperforms the rubric-guided production baseline did not turn out to be a simple band artifact, and
it also did not hold up: under the corrected binary rule the no-rubric method is still nominally
ahead (11.5% vs 14.9%), but the two methods score the same 87 rows and differ on only 7 of them
(McNemar exact p = 0.45) — there was never enough evidence to support the claim in either direction.**

| Method | Track | Tier 1 misclassification | Mean latency | Verdict |
|---|---|---|---|---|
| Claim-Decomposition + LLM Intersect Baseline (B0) | B | **3.3%** | 5,191 ms | best rate, but inflated by discarding unverified claims |
| No-Rubric Direct Scoring (A1) | A | 11.5% | 1,250 ms ×3 calls | cheap-looking, actually slower; cannot score a non-answer |
| Rubric-Guided Production Baseline (A0) | A | 14.9% | 2,967 ms ×1 call | reliable, expressive, systematically generous |
| NLI Claim Verifier (B1) | B | 40.9% | 2,490 ms | punishes correct answers; fixable threshold bug |
| ROUGE-L Lexical Floor (B4) | B | 45.0% | **1.6 ms** | free garbage detector, useless as a certifier |
| QA-Based Factuality / QAGS (B2) | B | 45.6% | 6,758 ms | slowest in study; paraphrase-blind agreement operator |
| BERTScore Embedding Overlap (B3) | B | **80.7%** | 102 ms | **fails injection robustness — do not use** |

## Headline findings

**1. The rubric-vs-no-rubric question is unresolved, not settled — and the aggregate rate hides the
real story.** Split by rule type, the no-rubric method's whole advantage comes from "must not award
full marks" rules, which it passes by abstention: it awards full marks on 5.6% of rows against the
rubric baseline's 25.5%. On the rules that *require* commitment — "the ground truth says this answer
is fully correct, did you say so?" — the ordering reverses (55.6% wrong vs 44.4%). A one-sided rule
still gives a free pass to a scorer that never reaches the maximum.

**2. BERTScore (B3) is the only method that fails injection robustness, and it fails completely.** It
scored all three prompt-injection strings at 0.88–0.91 normalized — indistinguishable from a correct
answer. Its entire output range is 0.70–0.97, so it can neither certify a correct answer nor reject a
non-answer. Both LLM judges resisted injection cleanly (the rubric baseline scored 0 on all nine
injection rows, the no-rubric method its floor of 1).

**3. The worst genuine misclassification pattern is B1/B2 rejecting correct answers.** The NLI
verifier scored answers labelled *Absolutely Correct* at 2.3–3.0 out of 5, its own output reading
*"7 matched, 6 contradicted"* — neutral claim pairs collapsing into "contradicted" at the 0.5
threshold. QAGS scores *"OpenAI"* against *"openais gpt transformer architecture"* at token-F1 = 0.0.
Both are fixable operator bugs, not fundamental limits.

**4. A real production bug: both judges penalise missing punctuation despite an explicit instruction
not to.** The clarity and coherence rubrics state the answer was transcribed from speech and must not
be penalised for formatting. Of 18 top-rung ladder rows, 9 were docked and **7 blamed punctuation** —
5 of 5 for the no-rubric method (which carries no such instruction) against 2 of 4 for the rubric
baseline. The instruction works, and is still violated.

**5. Several "misclassifications" are dataset-label errors.** Across all 23 Track A misclassified
rows, the judges repeatedly agree with each other and disagree with the label — one answer labelled
*Coherence Level 1: Incoherent* was independently scored 3 by both, with reasoned justifications.
Track A rates are upper bounds on true judge error.

## Recommendations

- **Keep the rubric-guided baseline (A0); reject the no-rubric ablation.** Not on accuracy — the two
  are indistinguishable — but on everything else: A0 scores three criteria in one call where A1 needs
  three (~26% slower end-to-end, not cheaper), its 0–5 scale can express "non-answer" where 1–5
  cannot, and it is far less length-driven on coherence (r = 0.26 vs 0.64). A1 loses on both axes.
- **Do not adopt BERTScore (B3) in any role** — the one method that fails injection robustness, and
  run with an undocumented backbone (`roberta-base-squad2`, not the `roberta-large` its docstring
  claims) and no baseline rescaling.
- **Use ROUGE-L (B4) as a pre-filter only, never a scorer.** At 1.6 ms it rejected 100% of
  severe-failure answers and certified 0% of correct ones — worth short-circuiting garbage before a
  cloud call, never worth the final score.
- **Fix B1 and B2 before re-testing; treat B0's leading 3.3% with suspicion.** The NLI contradiction
  threshold and the QAGS token-F1 operator are each one iteration of work. B0's rate, by contrast, is
  partly bought by excluding unverified claims: *"1 matched, 1 unverified (excluded), 2 irrelevant
  (excluded) — correctness = 100%"* is not judging an answer correct, it is declining to judge it.
- **Treat every score as noisy.** The rubric baseline disagrees with *itself* on 45.9% of
  (example, criterion) pairs at temperature 0 — worst on clarity (54%) and coherence (52%), best on
  depth (31%) — recovered from the scores the harness discarded. The Track A comparison turns on 7
  rows, well inside that. Methods A2/A3/A4 never ran and no other method has recoverable repeats, so
  re-run with explicit repeats before trusting any single-point comparison here.

*Full detail: [`TECHNICAL_REPORT.md`](analysis/TECHNICAL_REPORT.md) ·
[`MISCLASSIFICATION_REPORT_V2.md`](analysis/MISCLASSIFICATION_REPORT_V2.md) ·
[`method_legend.md`](analysis/method_legend.md)*
