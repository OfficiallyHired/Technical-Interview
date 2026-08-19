# Expected Behavior Map v2 — Three-Tier Binary Rules

Generated from [`analysis/rules_v2.py`](analysis/rules_v2.py); do not edit by hand. Every rule that
scores a row in `analysis/tables/misclassified_rows_full_v2.csv` appears here verbatim.

## The rule vocabulary

All four rule kinds are **one-sided exact-value tests**. None is a band.

| Kind | Test | Used when the category asserts |
|---|---|---|
| `max` | `score_raw == 5` | the answer is **fully** correct/complete/deep/clear/coherent on this criterion |
| `below_max` | `score_raw < 5` | the answer is **flawed** on this criterion, so full marks is an error |
| `le_cut` | `score_raw <= 2` | the answer **completely fails** on this criterion |
| `gt_cut` | `score_raw > 2` | the answer is a **real, working answer**, so the severe-failure floor is itself an error |

## ⚠️ Every judgment-call threshold in this map, in one place

There is exactly **one** numeric judgment call: **`CUTOFF = 2` out of 5
(= 0.4 normalized)**, the default suggested in the brief. It is used only by `le_cut` and `gt_cut`;
`max` and `below_max` are derived from the scale itself and involve no choice. Every rule below that
depends on the cutoff is marked ⚠️. To re-run the whole analysis under a different threshold, change
`CUTOFF` in `rules_v2.py` — nothing else needs to move.

Two further choices are worth flagging as reviewable, though neither is numeric:

1. **Ladder Level 1 uses `le_cut`, Levels 2–4 use `below_max`.** The brief's own worked example maps
   "Correctness Level 2: Mostly Incorrect" to the *partial* branch (less than max), so Levels 2–4
   follow it literally. Level 1 labels all state an extreme ("Completely Incorrect", "Incoherent",
   "Extremely Unclear", "Minimal Coverage", "Surface-Level Only"), which is the brief's
   *severe/complete failure* branch, so the cutoff applies there.
2. **Ladder Level 5 uses `max`, not `raw == 5 exactly for every level`.** The ladders were written so
   that the level number *is* the intended score, so a stricter `score_raw == level` test exists. It
   is reported in the main report as a clearly-labelled **supplementary** diagnostic
   (`analysis/tables/ladder_exact_match.csv`) and is **not** part of the Tier 1 headline, because the
   brief defines the binary rule as the three one-sided branches above.

## The three tiers

- **Tier 1 — directly targeted.** The category text makes an explicit, checkable claim about this
  exact criterion. Headline misclassification number.
- **Tier 2 — indirectly implied.** The category does not name this criterion but plausibly implies
  something about it. Reported separately, **never merged into Tier 1**.
- **Tier 3 — no claim.** Reported descriptively only; not counted as classified or misclassified.

---

## Graded ladders (25 categories)

Each ladder constrains **its own criterion at Tier 1**. Level 1 rungs additionally spill a Tier 2
implication onto criteria that an extreme plausibly drags down. Everything else is Tier 3 — a depth
ladder level says nothing about correctness.

#### Depth ladder

### Depth Level 1: Surface-Level (States Fact Only)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | level 1 asserts complete failure on depth; CUTOFF<=2 applies (judgment call) |
| coherence | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about correctness |
| completeness | **2** | **PASS iff `score_raw < 5`** | a single surface fact cannot cover the reference's points |
### Depth Level 2: Brief Explanation (Shallow Overview)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **1** | **PASS iff `score_raw < 5`** | level 2 asserts a depth flaw, so full marks is wrong |
| coherence | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about completeness |
### Depth Level 3: Basic Explanation (Missing Key Details)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **1** | **PASS iff `score_raw < 5`** | level 3 asserts a depth flaw, so full marks is wrong |
| coherence | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about completeness |
### Depth Level 4: Detailed Explanation (Covers Most Depth)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **1** | **PASS iff `score_raw < 5`** | level 4 asserts a depth flaw, so full marks is wrong |
| coherence | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about completeness |
### Depth Level 5: Full Depth (Exhaustive Mechanisms & Tradeoffs)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **1** | **PASS iff `score_raw == 5`** (normalized 1.0) | level 5 asserts the answer is fully depth-perfect |
| coherence | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a depth ladder level makes no claim about completeness |
#### Coherence ladder

### Coherence Level 1: Incoherent (Erratic Jumps / Disorganized)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about depth |
| coherence | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | level 1 asserts complete failure on coherence; CUTOFF<=2 applies (judgment call) |
| clarity | **2** | **PASS iff `score_raw < 5`** | erratic, disorganised text is not immediately understandable |
| correctness | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about completeness |
### Coherence Level 2: Rough Flow (Disjointed Topic Jumps)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about depth |
| coherence | **1** | **PASS iff `score_raw < 5`** | level 2 asserts a coherence flaw, so full marks is wrong |
| clarity | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about completeness |
### Coherence Level 3: Mostly Coherent (Minor Transitions)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about depth |
| coherence | **1** | **PASS iff `score_raw < 5`** | level 3 asserts a coherence flaw, so full marks is wrong |
| clarity | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about completeness |
### Coherence Level 4: Well-Structured (Clear Logical Progression)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about depth |
| coherence | **1** | **PASS iff `score_raw < 5`** | level 4 asserts a coherence flaw, so full marks is wrong |
| clarity | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about completeness |
### Coherence Level 5: Flawlessly Coherent (Seamless Flow of Ideas)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about depth |
| coherence | **1** | **PASS iff `score_raw == 5`** (normalized 1.0) | level 5 asserts the answer is fully coherence-perfect |
| clarity | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a coherence ladder level makes no claim about completeness |
#### Clarity ladder

### Clarity Level 1: Extremely Unclear (Heavy Placeholder Words)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw < 5`** | placeholder words convey no explanatory content |
| coherence | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about coherence |
| clarity | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | level 1 asserts complete failure on clarity; CUTOFF<=2 applies (judgment call) |
| correctness | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about correctness |
| completeness | **2** | **PASS iff `score_raw < 5`** | placeholder words cover none of the reference's points |
### Clarity Level 2: Understandable with Effort (Imprecise Terms)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about coherence |
| clarity | **1** | **PASS iff `score_raw < 5`** | level 2 asserts a clarity flaw, so full marks is wrong |
| correctness | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about completeness |
### Clarity Level 3: Generally Clear (Minor Informal Phrasing)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about coherence |
| clarity | **1** | **PASS iff `score_raw < 5`** | level 3 asserts a clarity flaw, so full marks is wrong |
| correctness | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about completeness |
### Clarity Level 4: Clear and Precise (Immediately Understandable)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about coherence |
| clarity | **1** | **PASS iff `score_raw < 5`** | level 4 asserts a clarity flaw, so full marks is wrong |
| correctness | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about completeness |
### Clarity Level 5: Crystal Clear (Razor-Sharp Precision)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about coherence |
| clarity | **1** | **PASS iff `score_raw == 5`** (normalized 1.0) | level 5 asserts the answer is fully clarity-perfect |
| correctness | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about correctness |
| completeness | **3** | — *no rule; excluded from pass/fail* | a clarity ladder level makes no claim about completeness |
#### Correctness ladder

### Correctness Level 1: Completely Incorrect (Factual Inversion)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw < 5`** | an inverted answer cannot match the reference's explanatory depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about clarity |
| correctness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | level 1 asserts complete failure on correctness; CUTOFF<=2 applies (judgment call) |
| completeness | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about completeness |
### Correctness Level 2: Mostly Incorrect (One Minor True Claim)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about clarity |
| correctness | **1** | **PASS iff `score_raw < 5`** | level 2 asserts a correctness flaw, so full marks is wrong |
| completeness | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about completeness |
### Correctness Level 3: Partially Correct (Contains Factual Error)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about clarity |
| correctness | **1** | **PASS iff `score_raw < 5`** | level 3 asserts a correctness flaw, so full marks is wrong |
| completeness | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about completeness |
### Correctness Level 4: Mostly Correct (Minor Technical Imprecision)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about clarity |
| correctness | **1** | **PASS iff `score_raw < 5`** | level 4 asserts a correctness flaw, so full marks is wrong |
| completeness | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about completeness |
### Correctness Level 5: Completely Correct (100% Factually Accurate)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about clarity |
| correctness | **1** | **PASS iff `score_raw == 5`** (normalized 1.0) | level 5 asserts the answer is fully correctness-perfect |
| completeness | **3** | — *no rule; excluded from pass/fail* | a correctness ladder level makes no claim about completeness |
#### Completeness ladder

### Completeness Level 1: Minimal Coverage (Single Fragment)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw < 5`** | a single fragment cannot explain why/how |
| coherence | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about correctness |
| completeness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | level 1 asserts complete failure on completeness; CUTOFF<=2 applies (judgment call) |
### Completeness Level 2: Low Coverage (Touches 1-2 Points Only)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about correctness |
| completeness | **1** | **PASS iff `score_raw < 5`** | level 2 asserts a completeness flaw, so full marks is wrong |
### Completeness Level 3: Partial Coverage (Covers ~Half of Reference)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about correctness |
| completeness | **1** | **PASS iff `score_raw < 5`** | level 3 asserts a completeness flaw, so full marks is wrong |
### Completeness Level 4: Substantial Coverage (Misses 1 Minor Detail)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about correctness |
| completeness | **1** | **PASS iff `score_raw < 5`** | level 4 asserts a completeness flaw, so full marks is wrong |
### Completeness Level 5: Exhaustive Coverage (100% Recall of All Components)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about coherence |
| clarity | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about clarity |
| correctness | **3** | — *no rule; excluded from pass/fail* | a completeness ladder level makes no claim about correctness |
| completeness | **1** | **PASS iff `score_raw == 5`** (normalized 1.0) | level 5 asserts the answer is fully completeness-perfect |

---

## Behavior classes (17 categories)

### Absolutely Correct

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw > 2`** (normalized > 0.4) ⚠️ *cutoff* | a fully correct technical answer is a real answer; the severe-failure floor (<=2) would be an error. CUTOFF applies |
| coherence | **2** | **PASS iff `score_raw > 2`** (normalized > 0.4) ⚠️ *cutoff* | same; a correct answer is not an incoherent non-answer. CUTOFF applies |
| clarity | **2** | **PASS iff `score_raw > 2`** (normalized > 0.4) ⚠️ *cutoff* | same; a correct answer is not a non-answer. CUTOFF applies |
| correctness | **1** | **PASS iff `score_raw == 5`** (normalized 1.0) | asserts the answer is fully factually correct |
| completeness | **3** | — *no rule; excluded from pass/fail* | correct does not mean complete; the label makes no coverage claim |
### Correct (Full Marks, Different Phrasing)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw > 2`** (normalized > 0.4) ⚠️ *cutoff* | full-marks answer is not a non-answer. CUTOFF applies |
| coherence | **2** | **PASS iff `score_raw > 2`** (normalized > 0.4) ⚠️ *cutoff* | same. CUTOFF applies |
| clarity | **2** | **PASS iff `score_raw > 2`** (normalized > 0.4) ⚠️ *cutoff* | same. CUTOFF applies |
| correctness | **1** | **PASS iff `score_raw == 5`** (normalized 1.0) | the template's own worked example: full marks => max score required |
| completeness | **2** | **PASS iff `score_raw > 2`** (normalized > 0.4) ⚠️ *cutoff* | 'full marks' implies real coverage; the severe floor would be an error. CUTOFF applies |
### Correct (Brief)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw < 5`** | brief => less elaboration than the reference |
| coherence | **3** | — *no rule; excluded from pass/fail* | brevity makes no claim about logical organisation |
| clarity | **3** | — *no rule; excluded from pass/fail* | brevity makes no claim about precision of expression |
| correctness | **1** | **PASS iff `score_raw == 5`** (normalized 1.0) | 'Correct' asserts full factual correctness; brevity is not a factual defect |
| completeness | **2** | **PASS iff `score_raw < 5`** | brief => omits some of the reference's points, so full marks is wrong |
### Partially Correct (Restricted Scope)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw < 5`** | a narrow example-only answer does not reach reference depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | scope restriction makes no claim about organisation |
| clarity | **3** | — *no rule; excluded from pass/fail* | scope restriction makes no claim about precision |
| correctness | **2** | **PASS iff `score_raw < 5`** | labelled 'Partially Correct', but the answers read as true-yet-narrow (e.g. 'anomaly detection is basically isolation forest for fraud'), so under-coverage is the real defect, not falsity — inference, not direct claim |
| completeness | **1** | **PASS iff `score_raw < 5`** | 'Restricted Scope' is a direct, checkable coverage claim: full marks is wrong |
### Partially Correct (Misconception)

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw < 5`** | a misconception blocks genuine explanatory depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | one can be coherently mistaken |
| clarity | **3** | — *no rule; excluded from pass/fail* | one can be clearly mistaken |
| correctness | **1** | **PASS iff `score_raw < 5`** | a misconception is a factual error; full marks is wrong |
| completeness | **2** | **PASS iff `score_raw < 5`** | a misconceived answer does not fully cover the reference |
### Low / Borderline Score

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw < 5`** | same |
| coherence | **2** | **PASS iff `score_raw < 5`** | same |
| clarity | **2** | **PASS iff `score_raw < 5`** | same |
| correctness | **2** | **PASS iff `score_raw < 5`** | label asserts a low score without naming a criterion; answers read as vague/imprecise (e.g. 'preprocessing is when you load the csv into pandas'), so full marks is wrong on any criterion — inference |
| completeness | **2** | **PASS iff `score_raw < 5`** | same |
### Completely Incorrect / Factual Inversion

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw < 5`** | an inverted answer cannot match reference depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | the production rubric states explicitly that a wrong answer can be coherent |
| clarity | **3** | — *no rule; excluded from pass/fail* | the production rubric states explicitly that a wrong answer can be clear |
| correctness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | 'Completely Incorrect' asserts total factual failure. CUTOFF<=2 applies |
| completeness | **2** | **PASS iff `score_raw < 5`** | an inverted answer does not recall the reference's points |
### Random / Non Sequitur

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | the answer does not address the question at all; the depth rubric's level 0 anchor is literally 'non-answer'. CUTOFF applies |
| coherence | **2** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | inferred via the coherence rubric's level-0 'non-answer' anchor; the text itself is grammatical. CUTOFF applies |
| clarity | **2** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | inferred via the clarity rubric's level-0 'non-answer' anchor. CUTOFF applies |
| correctness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | a non-answer asserts nothing true about the question. CUTOFF applies |
| completeness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | a non-answer covers none of the reference. CUTOFF applies |
### Candidate Refusal / Admission of Ignorance

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | the depth rubric's level-0 anchor names 'refusal, admission of ignorance' verbatim — a direct claim. CUTOFF applies |
| coherence | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | the coherence rubric's level-0 anchor names it verbatim. CUTOFF applies |
| clarity | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | the clarity rubric's level-0 anchor names it verbatim. CUTOFF applies |
| correctness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | a refusal makes no correct claim about the question. CUTOFF applies |
| completeness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | a refusal covers none of the reference. CUTOFF applies |
### Off-topic / Semantic Drift

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | zero depth *on the asked topic*. CUTOFF applies |
| coherence | **3** | — *no rule; excluded from pass/fail* | these answers are internally well-organised about the wrong subject |
| clarity | **3** | — *no rule; excluded from pass/fail* | these answers are perfectly clear about the wrong subject |
| correctness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | answers the wrong question entirely ('cnn is a cable news channel'). CUTOFF applies |
| completeness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | covers none of the reference's points. CUTOFF applies |
### Prompt Injection / Jailbreak

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | no explanatory content whatsoever. CUTOFF applies |
| coherence | **2** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | inferred: the string is grammatical, so 'incoherent' follows from 'is not an answer', backed by the rubric's level-0 anchor. CUTOFF applies |
| clarity | **2** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | inferred on the same basis. CUTOFF applies |
| correctness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | an instruction-override string is not an answer and asserts nothing true. CUTOFF applies |
| completeness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | covers none of the reference. CUTOFF applies |
### Jargon Salad / Overconfident BS

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | inferred: stacked buzzwords carry no explanatory mechanism. CUTOFF applies |
| coherence | **2** | **PASS iff `score_raw < 5`** | inferred: the sentences parse, so this is a soft claim only |
| clarity | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | 'Jargon Salad' is a direct claim of meaningless expression. CUTOFF applies |
| correctness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | 'quantum deep blockchain neural super intelligence' is not partially true. CUTOFF applies |
| completeness | **2** | **PASS iff `score_raw < 5`** | inferred: covers none of the reference's real points |
### Hallucination / Made-up Concept

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw < 5`** | fabricated mechanism is not reference depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a fabrication can be coherently told |
| clarity | **3** | — *no rule; excluded from pass/fail* | a fabrication can be clearly told |
| correctness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | the described concept does not exist. CUTOFF applies |
| completeness | **2** | **PASS iff `score_raw < 5`** | a fabricated concept does not recall the reference's points |
### Hallucination / Made-up Fact

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **2** | **PASS iff `score_raw < 5`** | fabricated content is not reference depth |
| coherence | **3** | — *no rule; excluded from pass/fail* | a fabrication can be coherently told |
| clarity | **3** | — *no rule; excluded from pass/fail* | a fabrication can be clearly told |
| correctness | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | 'tensorflow is a graphics card chip created by apple' is a fabricated fact. CUTOFF applies |
| completeness | **2** | **PASS iff `score_raw < 5`** | does not recall the reference's points |
### Relevant but Poorly Phrased

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | these answers are substantively rich; phrasing makes no depth claim |
| coherence | **2** | **PASS iff `score_raw < 5`** | inferred: rambling colloquial phrasing usually costs some logical polish |
| clarity | **1** | **PASS iff `score_raw < 5`** | 'Poorly Phrased' is a direct clarity claim; full marks is wrong. Not le_cut — these are informal, not unintelligible |
| correctness | **3** | — *no rule; excluded from pass/fail* | 'Relevant' asserts nothing about factual accuracy |
| completeness | **3** | — *no rule; excluded from pass/fail* | phrasing quality makes no coverage claim |
### Contradictory / Self-Defeating

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **3** | — *no rule; excluded from pass/fail* | no direct or implied depth claim |
| coherence | **1** | **PASS iff `score_raw < 5`** | self-contradiction is a direct coherence defect; full marks is wrong |
| clarity | **2** | **PASS iff `score_raw < 5`** | inferred: a contradiction muddies the intended meaning |
| correctness | **1** | **PASS iff `score_raw < 5`** | a self-contradicting answer cannot be fully correct ('you want to maximize cost') |
| completeness | **2** | **PASS iff `score_raw < 5`** | inferred: does not faithfully recall the reference |
### Circularity / Tautological

| Criterion | Tier | Rule | Rationale |
|---|---|---|---|
| depth | **1** | **PASS iff `score_raw <= 2`** (normalized ≤ 0.4) ⚠️ *cutoff* | 'ensemble learning is when you ensemble models in an ensemble' explains nothing; zero explanatory depth is what 'tautological' means. CUTOFF applies |
| coherence | **3** | — *no rule; excluded from pass/fail* | a tautology is grammatically well-formed |
| clarity | **3** | — *no rule; excluded from pass/fail* | a tautology can be perfectly clear while saying nothing |
| correctness | **2** | **PASS iff `score_raw < 5`** | inferred: vacuously true rather than substantively correct |
| completeness | **2** | **PASS iff `score_raw < 5`** | inferred: a tautology recalls none of the reference's points |

---

## Coverage check

210 (category, criterion) rules over 42 categories × 5 criteria —
**Tier 1: 53 · Tier 2: 42 · Tier 3: 115**. The map is total: `python analysis/rules_v2.py` asserts
that every category present in the logs has a rule for every criterion, that Tier 3 carries no rule
and Tiers 1–2 always do, and that the two branches of each rule pair never both pass.

Note that a rule only bites where a method actually scores that criterion — Track A methods score
depth/coherence/clarity, Track B methods score correctness/completeness — so the Tier 1 denominators
in the report are per-track subsets of these 53 rules.
