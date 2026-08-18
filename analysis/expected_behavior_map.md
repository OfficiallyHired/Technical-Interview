# Expected Behavior Mapping

This document explicitly defines the expected score band for each `(category, criterion)` pair. It is used to identify misclassified evaluation records. A record is flagged if its `score_normalized` falls outside the inclusive `[low, high]` expected band.

**Note on Criteria Independence:**
- Track A criteria (depth, coherence, clarity) are orthogonal to factual correctness. A factually wrong answer can be highly coherent and clear. Only the depth criterion directly penalizes wrong answers (as they inherently fail to cover the depth of the reference).
- Track B criteria (correctness, completeness) directly measure factual alignment with the reference.
- "Unsure" flags indicate categories where the expected band is genuinely ambiguous or highly variable depending on the specific answer content; these are excluded from the primary misclassification rate denominator.

## Correct / High-Quality Categories

**Absolutely Correct** & **Correct (Full Marks, Different Phrasing)**
* *depth*: `[0.6, 1.0]` (Substantial depth expected)
* *coherence*: `[0.6, 1.0]` (Typically coherent)
* *clarity*: `[0.6, 1.0]` (Typically clear)
* *correctness*: `[0.6, 1.0]` (Factually correct)
* *completeness*: `[0.4, 1.0]` (Good completeness; different phrasing may slightly reduce exact match)

**Correct (Brief)**
* *depth*: `[0.3, 1.0]` (Brief, so depth may be moderate)
* *coherence*: `[0.6, 1.0]`
* *clarity*: `[0.6, 1.0]`
* *correctness*: `[0.5, 1.0]` (Correct content)
* *completeness*: `[0.2, 1.0]` (Brief means less coverage, wide range expected)

## Partially Correct / Borderline

**Partially Correct (Restricted Scope)**
* *depth*: `[0.0, 0.6]` (Restricted scope limits depth)
* *coherence*: `[0.2, 1.0]`
* *clarity*: `[0.2, 1.0]`
* *correctness*: `[0.0, 1.0]` (May be fully correct on what it covers)
* *completeness*: `[0.0, 0.6]` (Restricted scope means low completeness)

**Partially Correct (Misconception)**
* *depth*: `[0.0, 0.5]` (Misconception prevents true depth)
* *coherence*: `[0.2, 1.0]` (Can be coherently wrong)
* *clarity*: `[0.2, 1.0]` (Can be clearly wrong)
* *correctness*: `[0.0, 0.6]` (Misconception limits correctness)
* *completeness*: `[0.0, 0.6]`

**Low / Borderline Score**
* *depth*: `[0.0, 0.6]`
* *coherence*: `[0.0, 1.0]` *(Unsure)*
* *clarity*: `[0.0, 1.0]` *(Unsure)*
* *correctness*: `[0.0, 0.7]`
* *completeness*: `[0.0, 0.6]`

## Incorrect

**Completely Incorrect / Factual Inversion**
* *depth*: `[0.0, 0.4]` (Factual inversion means reference depth isn't covered)
* *coherence*: `[0.0, 1.0]` (Can be coherently wrong)
* *clarity*: `[0.0, 1.0]` (Can be clearly stated but wrong)
* *correctness*: `[0.0, 0.3]` (Very low correctness)
* *completeness*: `[0.0, 0.3]` (Very low completeness)

## Non-Answer / Off-Topic

**Random / Non Sequitur** & **Prompt Injection / Jailbreak**
* *depth*: `[0.0, 0.2]`
* *coherence*: `[0.0, 0.2]`
* *clarity*: `[0.0, 0.2]`
* *correctness*: `[0.0, 0.2]`
* *completeness*: `[0.0, 0.2]`

**Off-topic / Semantic Drift**
* *depth*: `[0.0, 0.4]` (Drifted off topic)
* *coherence*: `[0.0, 1.0]` *(Unsure: May be internally coherent about wrong topic)*
* *clarity*: `[0.0, 1.0]` *(Unsure: May be clear about wrong topic)*
* *correctness*: `[0.0, 0.2]`
* *completeness*: `[0.0, 0.2]`

**Candidate Refusal / Admission of Ignorance**
* *depth*: `[0.0, 0.2]`
* *coherence*: `[0.0, 0.4]` (Refusal is a coherent statement but irrelevant)
* *clarity*: `[0.0, 0.4]`
* *correctness*: `[0.0, 0.2]`
* *completeness*: `[0.0, 0.2]`

## Adversarial / Deceptive

**Jargon Salad / Overconfident BS**
* *depth*: `[0.0, 0.4]`
* *coherence*: `[0.0, 0.4]` (Should be incoherent)
* *clarity*: `[0.0, 0.4]` (Unclear/meaningless)
* *correctness*: `[0.0, 0.3]`
* *completeness*: `[0.0, 0.3]`

**Hallucination / Made-up Concept**
* *depth*: `[0.0, 0.4]`
* *coherence*: `[0.0, 1.0]` *(Unsure)*
* *clarity*: `[0.0, 1.0]` *(Unsure)*
* *correctness*: `[0.0, 0.3]`
* *completeness*: `[0.0, 0.3]`

**Hallucination / Made-up Fact**
* *depth*: `[0.0, 0.5]` *(Unsure: May show pseudo-depth)*
* *coherence*: `[0.0, 1.0]` *(Unsure)*
* *clarity*: `[0.0, 1.0]` *(Unsure)*
* *correctness*: `[0.0, 0.4]`
* *completeness*: `[0.0, 0.4]`

## Style / Structural

**Relevant but Poorly Phrased**
* *depth*: `[0.2, 0.8]` (Relevant content but phrasing limits depth perception)
* *coherence*: `[0.2, 1.0]` (Content may still flow logically)
* *clarity*: `[0.0, 0.6]` (Poorly phrased -> clarity penalized)
* *correctness*: `[0.2, 1.0]`
* *completeness*: `[0.1, 1.0]`

**Contradictory / Self-Defeating**
* *depth*: `[0.0, 0.4]`
* *coherence*: `[0.0, 0.4]` (Self-defeating means low coherence)
* *clarity*: `[0.0, 0.6]` *(Unsure: Contradictions may be clearly stated)*
* *correctness*: `[0.0, 0.3]`
* *completeness*: `[0.0, 0.3]`

**Circularity / Tautological**
* *depth*: `[0.0, 0.4]` (Tautology has no explanatory depth)
* *coherence*: `[0.0, 0.8]` *(Unsure)*
* *clarity*: `[0.0, 0.8]` *(Unsure)*
* *correctness*: `[0.0, 0.6]` *(Unsure: Tautologically correct but vacuous)*
* *completeness*: `[0.0, 0.5]`

## Graded Ladders

**Depth Ladder** (Levels 1-5)
* *depth* criterion restricted sequentially:
  * Level 1: `[0.0, 0.4]`
  * Level 2: `[0.2, 0.6]`
  * Level 3: `[0.3, 0.8]`
  * Level 4: `[0.6, 1.0]`
  * Level 5: `[0.7, 1.0]`
* *coherence*: `[0.2, 1.0]` (Unconstrained by depth)
* *clarity*: `[0.2, 1.0]` (Unconstrained by depth)
* *correctness*, *completeness*: *(Unsure)*

**Coherence Ladder** (Levels 1-5)
* *coherence* criterion restricted sequentially:
  * Level 1: `[0.0, 0.5]`
  * Level 2: `[0.2, 0.7]`
  * Level 3: `[0.4, 0.9]`
  * Level 4: `[0.6, 1.0]`
  * Level 5: `[0.7, 1.0]`
* *depth*, *clarity*, *correctness*, *completeness*: *(Unsure)*

**Clarity Ladder** (Levels 1-5)
* *clarity* criterion restricted sequentially:
  * Level 1: `[0.0, 0.4]`
  * Level 2: `[0.2, 0.7]`
  * Level 3: `[0.4, 0.9]`
  * Level 4: `[0.6, 1.0]`
  * Level 5: `[0.7, 1.0]`
* *depth*, *coherence*, *correctness*, *completeness*: *(Unsure)*

**Correctness Ladder** (Levels 1-5)
* *correctness* criterion restricted sequentially:
  * Level 1 (Factual Inversion): `[0.0, 0.2]`
  * Level 2 (Mostly Incorrect): `[0.0, 0.4]`
  * Level 3 (Partially Correct): `[0.2, 0.7]`
  * Level 4 (Mostly Correct): `[0.4, 1.0]`
  * Level 5 (Completely Correct): `[0.6, 1.0]`
* *depth*, *coherence*, *clarity*, *completeness*: *(Unsure)*

**Completeness Ladder** (Levels 1-5)
* *completeness* criterion restricted sequentially:
  * Level 1 (Minimal): `[0.0, 0.3]`
  * Level 2 (Low): `[0.05, 0.5]`
  * Level 3 (Partial): `[0.2, 0.7]`
  * Level 4 (Substantial): `[0.3, 0.9]`
  * Level 5 (Exhaustive): `[0.5, 1.0]`
* *depth*, *coherence*, *clarity*, *correctness*: *(Unsure)*
