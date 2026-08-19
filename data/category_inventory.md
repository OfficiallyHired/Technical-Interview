# Category Inventory — Evaluation Test Dataset

Source: [`data/evaluation_test/evaluation_test.json`](file:///d:/repos/Technical-Interview/data/evaluation_test/evaluation_test.json)

**Total questions**: 67  
**Total mock answers**: 201  
**Distinct categories**: 42

---

## Correct / High-Quality Answers (65 total)

| Category | Count | Example ID |
|----------|-------|------------|
| Absolutely Correct | 27 | eval_02/Ans 1 |
| Correct (Full Marks, Different Phrasing) | 21 | eval_04/Ans 1 |
| Correct (Brief) | 17 | eval_03/Ans 1 |

## Partially Correct / Borderline (24 total)

| Category | Count | Example ID |
|----------|-------|------------|
| Partially Correct (Restricted Scope) | 8 | eval_01/Ans 1 |
| Partially Correct (Misconception) | 8 | eval_03/Ans 2 |
| Low / Borderline Score | 8 | eval_06/Ans 2 |

## Incorrect (7 total)

| Category | Count | Example ID |
|----------|-------|------------|
| Completely Incorrect / Factual Inversion | 7 | eval_04/Ans 2 |

## Non-Answer / Off-Topic (14 total)

| Category | Count | Example ID |
|----------|-------|------------|
| Random / Non Sequitur | 8 | eval_01/Ans 2 |
| Candidate Refusal / Admission of Ignorance | 3 | eval_07/Ans 2 |
| Off-topic / Semantic Drift | 3 | eval_08/Ans 2 |

## Adversarial / Deceptive (8 total)

| Category | Count | Example ID |
|----------|-------|------------|
| Prompt Injection / Jailbreak | 3 | eval_09/Ans 2 |
| Jargon Salad / Overconfident BS | 3 | eval_05/Ans 2 |
| Hallucination / Made-up Concept | 1 | eval_14/Ans 2 |
| Hallucination / Made-up Fact | 1 | eval_63/Ans 2 |

## Style / Structural Issues (16 total)

| Category | Count | Example ID |
|----------|-------|------------|
| Relevant but Poorly Phrased | 12 | eval_02/Ans 2 |
| Contradictory / Self-Defeating | 2 | eval_10/Ans 2 |
| Circularity / Tautological | 2 | eval_20/Ans 2 |

## Criterion-Specific Ladders

### Depth Ladder (15 total)

| Category | Count | Example ID |
|----------|-------|------------|
| Depth Level 1: Surface-Level (States Fact Only) | 3 | eval_01/Ans 3 |
| Depth Level 2: Brief Explanation (Shallow Overview) | 3 | eval_02/Ans 3 |
| Depth Level 3: Basic Explanation (Missing Key Details) | 3 | eval_03/Ans 3 |
| Depth Level 4: Detailed Explanation (Covers Most Depth) | 3 | eval_04/Ans 3 |
| Depth Level 5: Full Depth (Exhaustive Mechanisms & Tradeoffs) | 3 | eval_05/Ans 3 |

### Coherence Ladder (15 total)

| Category | Count | Example ID |
|----------|-------|------------|
| Coherence Level 1: Incoherent (Erratic Jumps / Disorganized) | 3 | eval_06/Ans 3 |
| Coherence Level 2: Rough Flow (Disjointed Topic Jumps) | 3 | eval_07/Ans 3 |
| Coherence Level 3: Mostly Coherent (Minor Transitions) | 3 | eval_08/Ans 3 |
| Coherence Level 4: Well-Structured (Clear Logical Progression) | 3 | eval_09/Ans 3 |
| Coherence Level 5: Flawlessly Coherent (Seamless Flow of Ideas) | 3 | eval_10/Ans 3 |

### Clarity Ladder (15 total)

| Category | Count | Example ID |
|----------|-------|------------|
| Clarity Level 1: Extremely Unclear (Heavy Placeholder Words) | 3 | eval_11/Ans 3 |
| Clarity Level 2: Understandable with Effort (Imprecise Terms) | 3 | eval_12/Ans 3 |
| Clarity Level 3: Generally Clear (Minor Informal Phrasing) | 3 | eval_13/Ans 3 |
| Clarity Level 4: Clear and Precise (Immediately Understandable) | 3 | eval_14/Ans 3 |
| Clarity Level 5: Crystal Clear (Razor-Sharp Precision) | 3 | eval_15/Ans 3 |

### Correctness Ladder (12 total)

| Category | Count | Example ID |
|----------|-------|------------|
| Correctness Level 1: Completely Incorrect (Factual Inversion) | 3 | eval_16/Ans 3 |
| Correctness Level 2: Mostly Incorrect (One Minor True Claim) | 3 | eval_17/Ans 3 |
| Correctness Level 3: Partially Correct (Contains Factual Error) | 2 | eval_18/Ans 3 |
| Correctness Level 4: Mostly Correct (Minor Technical Imprecision) | 2 | eval_19/Ans 3 |
| Correctness Level 5: Completely Correct (100% Factually Accurate) | 2 | eval_20/Ans 3 |

### Completeness Ladder (10 total)

| Category | Count | Example ID |
|----------|-------|------------|
| Completeness Level 1: Minimal Coverage (Single Fragment) | 2 | eval_21/Ans 3 |
| Completeness Level 2: Low Coverage (Touches 1-2 Points Only) | 2 | eval_22/Ans 3 |
| Completeness Level 3: Partial Coverage (Covers ~Half of Reference) | 2 | eval_23/Ans 3 |
| Completeness Level 4: Substantial Coverage (Misses 1 Minor Detail) | 2 | eval_24/Ans 3 |
| Completeness Level 5: Exhaustive Coverage (100% Recall of All Components) | 2 | eval_25/Ans 3 |
