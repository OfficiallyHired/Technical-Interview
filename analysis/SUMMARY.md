# Evaluation Methods Benchmark Summary

This report evaluates Track A methods (assessing depth, coherence, and clarity against the A0 rubric baseline) and Track B methods (assessing correctness and completeness against the B0 claim-based baseline) across 3,216 evaluation records covering 42 distinct answer categories.

### Method Performance Overview

| method_id | track | headline verdict | misclassification rate | notable risk |
|-----------|-------|------------------|------------------------|--------------|
| **A1** | A | Highly reliable, faster | **2.3%** | 0.2 scoring floor for non-answers |
| **A0 (Base)** | A | Reliable baseline | **5.0%** | Forgives very poorly phrased answers |
| **B0 (Base)** | B | Reliable baseline | **4.9%** | Strong length bias (r=0.55); drops unverified claims |
| **B1** | B | Moderately degraded | **18.8%** | False negatives on correct answers |
| **B4** | B | Strict lexical matching | **28.1%** | Heavily penalizes correct paraphrasing |
| **B2** | B | Overly harsh QA matching | **31.6%** | Hallucinates QA matches on off-topic text |
| **B3** | B | Non-discriminative | **41.7%** | Fails on prompt injections (max score 0.91) |

### Headline Findings

*   **A1 is a superior replacement for A0**: The no-rubric LLM judge (A1) improved upon the baseline's misclassification rate (2.3% vs 5.0%) while operating ~2.6x faster, making it highly viable for production. 
*   **Deterministic methods fail on paraphrasing**: All local Track B methods (B1–B4) showed massive degradation compared to the LLM baseline. Their primary failure pattern (139 instances) was severely under-scoring factually correct answers that used different phrasing than the ground truth.
*   **BERTScore (B3) is broken for factuality**: B3 fails to distinguish fact from fiction, assigning scores >0.81 to prompt injections, random gibberish, and complete factual inversions simply due to baseline vocabulary overlap.
*   **B0 has a dangerous denominator flaw**: While generally reliable, the B0 claim-verification pipeline drops "unverified" claims from its scoring denominator. This allowed a mostly-incorrect answer containing only a single minor true claim to erroneously score 100% correctness.

### Recommendations

*   **Adopt A1 (No-Rubric Judge)**: Replace A0 with A1 to reduce latency and cost, but modify the A1 prompt to explicitly anchor a 0/5 score for non-answers to fix the observed 0.2 scoring floor.
*   **Retain B0 but patch scoring logic**: Keep B0 as the Track B baseline, but update its aggregator to penalize (rather than exclude) unverified or irrelevant claims. 
*   **Deprecate B3 (BERTScore) entirely**: Remove B3 from the correctness/completeness evaluation suite due to its critical vulnerability to prompt injections and adversarial content.
*   **Investigate B0 length bias**: Conduct a follow-up review on B0's strong correlation between candidate length and score (Pearson r=0.55) to ensure it is legitimately rewarding exhaustive detail rather than artificially boosting verbose candidates.
