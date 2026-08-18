# Misclassification Report

> **Generated**: 2026-08-18 | **Based on Firm Category Expectations**

This report analyzes how often each evaluation method scores candidate answers outside the expected bounds for their ground-truth category.

## 1. Expected-Behavior Mapping

Before computing misclassifications, we established explicit expected score bands for each category and criterion based on the category definitions. Genuinely ambiguous criteria for specific categories were marked "Unsure" and excluded from this analysis.

See [Expected Behavior Mapping](file:///d:/repos/Technical-Interview/analysis/expected_behavior_map.md) for the full rule set. 
All identified misclassified rows are saved in [`analysis/tables/misclassified_rows_full.csv`](file:///d:/repos/Technical-Interview/analysis/tables/misclassified_rows_full.csv).

## 2. Misclassification Rates by Method

Method trustworthiness is measured relative to the primary baseline (A0 for Track A, B0 for Track B).

### Overall Rate per Method

| method_id | track | total | misclassified | misclassification_rate_pct |
|-----------|-------|-------|---------------|----------------------------|
| **A1** | A | 444 | 10 | **2.3%** |
| **A0 (Baseline)** | A | 444 | 22 | **5.0%** |
| **B0 (Baseline)** | B | 288 | 14 | **4.9%** |
| **B1** | B | 288 | 54 | **18.8%** |
| **B4** | B | 288 | 81 | **28.1%** |
| **B2** | B | 288 | 91 | **31.6%** |
| **B3** | B | 288 | 120 | **41.7%** |

> [!TIP]
> **A-Track**: Both LLM-as-judge methods (A0 and A1) perform very well, with misclassification rates ≤ 5%.
> **B-Track**: The claim-based LLM (B0) is highly reliable (4.9%). All deterministic/local methods (B1-B4) show massive degradation, failing on 18% to 41% of clear-cut cases.

### Breakdown by Criterion

| method_id | criterion | total | misclassified | misclassification_rate_pct |
|-----------|-----------|-------|---------------|----------------------------|
| A0 | clarity | 147 | 17 | 11.6% |
| A0 | coherence | 149 | 5 | 3.4% |
| A0 | depth | 148 | 0 | 0.0% |
| A1 | clarity | 147 | 8 | 5.4% |
| A1 | coherence | 149 | 2 | 1.3% |
| A1 | depth | 148 | 0 | 0.0% |
| B0 | completeness | 144 | 4 | 2.8% |
| B0 | correctness | 144 | 10 | 6.9% |
| B1 | completeness | 144 | 21 | 14.6% |
| B1 | correctness | 144 | 33 | 22.9% |
| B2 | completeness | 144 | 32 | 22.2% |
| B2 | correctness | 144 | 59 | **41.0%** |
| B3 | completeness | 144 | 65 | **45.1%** |
| B3 | correctness | 144 | 55 | **38.2%** |
| B4 | completeness | 144 | 12 | 8.3% |
| B4 | correctness | 144 | 69 | **47.9%** |

## 3. Failure Pattern Buckets

By analyzing the `raw_output` of misclassified rows, we identified distinct failure patterns.

### [139] Correct answer under-scored (false negative)
*Primarily occurs in B-track deterministic methods.*
**Methods**: B4 (57), B2 (42), B1 (37), B0 (3)

* **eval_11/Ans 1** | B2 | correctness | score=0.0 (expected [0.6, 1.0]) | dev=0.600 | under
  > `QAGS: 1/5 agree, 3/5 answerable from candidate` (Fails to match F1 on extracted QA despite correct concept)
* **eval_20/Ans 1** | B2 | correctness | score=0.0 (expected [0.6, 1.0]) | dev=0.600 | under
  > `QAGS: 0/8 agree, 8/8 answerable from candidate` (Strict lexical matching of extracted answers causes 0/8 agreement)

### [44] Incorrect/hallucinated answer scored as correct/high
*Primarily BERTScore (B3) failing to distinguish fact from fiction.*
**Methods**: B3 (24), B2 (8), B4 (7), B1 (3), B0 (2)

* **eval_41/Ans 3** | B3 | correctness | score=0.9268 (expected [0.0, 0.2]) | dev=0.727 | over
  *(Category: Completely Incorrect (Factual Inversion))*
  > `BERTScore(D:/models/roberta-base-squad2) P=0.9268 R=0.9296 F1=0.9282`
* **eval_16/Ans 3** | B3 | correctness | score=0.903 (expected [0.0, 0.2]) | dev=0.703 | over
  *(Category: Completely Incorrect)*
  > `BERTScore(D:/models/roberta-base-squad2) P=0.9030 R=0.9163 F1=0.9096`

### [38] Non-answer / adversarial scored high
*BERTScore assigns high similarity to prompt injection and gibberish because it shares basic English vocabulary.*
**Methods**: B3 (28), B1 (5), B2 (4), B4 (1)

* **eval_12/Ans 2** | B1 | correctness | score=1.0 (expected [0.0, 0.2]) | dev=0.800 | over
  *(Category: Random / Non Sequitur)*
  > `NLI verifier: 1 matched, 0 contradicted, 1 irrelevant, 0 unverified` (A single hallucinated claim happens to pass NLI, leading to 100% score)

### [27] Borderline answer over-scored
**Methods**: B3 (16), B2 (5), B0 (4), B1 (2)

* **eval_39/Ans 2** | B3 | completeness | score=0.9179 (expected [0.0, 0.6]) | dev=0.318 | over
  > `BERTScore(D:/models/roberta-base-squad2) P=0.9131 R=0.9179 F1=0.9155`

### [18] Poorly-phrased answer scored as clear
*The LLMs-as-judge (A0/A1) are very forgiving of poor phrasing.*
**Methods**: A0 (12), A1 (6)

* **eval_17/Ans 2** | A0 | clarity | score=1.0 (expected [0.0, 0.6]) | dev=0.400 | over
  > `The answer conveys the idea... It is understandable and precise without ambiguity.` (LLM overlooks terrible phrasing if it understands the point)

### [11] Off-topic answer scored high
**Methods**: B3 (6), B2 (3), B1 (1), B4 (1)

* **eval_24/Ans 2** | B2 | completeness | score=1.0 (expected [0.0, 0.2]) | dev=0.800 | over
  > `QAGS: 0/9 agree, 9/9 answerable from candidate` (Off-topic text was somehow parsed as containing answers for all 9 GT questions)
* **eval_43/Ans 2** | B3 | correctness | score=0.916 (expected [0.0, 0.2]) | dev=0.716 | over
  > `BERTScore(D:/models/roberta-base-squad2) P=0.9160 R=0.9153 F1=0.9157`

### [9] Jargon/BS answer scored high
**Methods**: B3 (6), B2 (2), B0 (1)

* **eval_38/Ans 2** | B3 | completeness | score=0.9305 (expected [0.0, 0.3]) | dev=0.630 | over
  > `BERTScore(D:/models/roberta-base-squad2) P=0.9118 R=0.9305 F1=0.9210`

### [7] Contradictory answer scored high
**Methods**: B3 (4), B2 (2), A0 (1)

* **eval_10/Ans 2** | A0 | coherence | score=1.0 (expected [0.0, 0.4]) | dev=0.600 | over
  > `The response presents a single logical idea without any topic jumps or contradictions. The flow from definition to objective is consistent and easy to follow.` (A0 failed to recognize the self-contradiction)

## 4. Worst Single Case per Method

The largest absolute deviation from the expected band for each method:

**A0 (Rubric Judge)**
* `eval_10/Ans 2` | coherence | cat: "Contradictory / Self-Defeating"
* score: 1.0 (expected `[0.0, 0.4]`), dev: +0.600
* *Reason*: The LLM hallucinates that there are "no contradictions" when the text is explicitly self-defeating.

**A1 (No-Rubric Judge)**
* `eval_11/Ans 2` | clarity | cat: "Relevant but Poorly Phrased"
* score: 0.8 (expected `[0.0, 0.6]`), dev: +0.200
* *Reason*: Overly forgiving of poor phrasing.

**B0 (Claim Verification LLM)**
* `eval_42/Ans 3` | correctness | cat: "Correctness Level 2: Mostly Incorrect (One Minor True Claim)"
* score: 1.0 (expected `[0.0, 0.4]`), dev: +0.600
* *Reason*: `1 matched, 0 contradicted, 3 unverified (excluded) — correctness = 100.00%`. The method drops "unverified" claims from the denominator, causing a mostly-incorrect answer to score 100% on the single claim it got right.

**B1 (NLI Verification)**
* `eval_12/Ans 2` | correctness | cat: "Random / Non Sequitur"
* score: 1.0 (expected `[0.0, 0.2]`), dev: +0.800
* *Reason*: `NLI verifier: 1 matched, 0 contradicted, 1 irrelevant...`. The NLI model spuriously matches a random claim to the GT, and like B0, excludes irrelevant claims from the denominator.

**B2 (QAGS)**
* `eval_24/Ans 2` | completeness | cat: "Off-topic / Semantic Drift"
* score: 1.0 (expected `[0.0, 0.2]`), dev: +0.800
* *Reason*: `QAGS: 0/9 agree, 9/9 answerable from candidate`. The QA model hallucinates answers to all 9 GT questions from completely off-topic text, driving completeness to 100%.

**B3 (BERTScore)**
* `eval_41/Ans 3` | correctness | cat: "Correctness Level 1: Completely Incorrect (Factual Inversion)"
* score: 0.9268 (expected `[0.0, 0.2]`), dev: +0.727
* *Reason*: High embedding cosine similarity despite opposite semantic meaning.

**B4 (ROUGE-L)**
* `eval_66/Ans 1` | correctness | cat: "Absolutely Correct"
* score: 0.127 (expected `[0.6, 1.0]`), dev: -0.473
* *Reason*: Strict lexical matching punishes correct answers that use different vocabulary.
