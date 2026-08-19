# Prompt Fixes Derived from the A0 / B0 Error Audit

Every error the production rubric-guided judge (**Rubric-Guided Production Baseline, A0**, judge
`mercury-2`) and the production claim pipeline (**Claim-Decomposition + LLM Intersect Baseline, B0**)
made on the evaluation set, with the remedy applied to each. Guarded by
[`tests/test_rubric_fixes.py`](tests/test_rubric_fixes.py).

## How "edge case" was decided — not by eye

The harness calls A0 once per criterion, and A0's chain returns **all three** criteria every time,
discarding two. `intermediate.all_scores` therefore holds **three independent scores per
(example, criterion) at temperature 0**. Each error was replayed against all three calls:

- **fails 3 / 3 → systematic.** The prompt reliably produces it → **revise the instructions.**
- **fails 1–2 / 3 → noise or a genuine boundary case** → candidate for a **few-shot demonstration**.

This matters because A0's self-consistency is poor: it disagrees with itself on **45.9%** of pairs
(`analysis/tables/self_consistency_a0.csv`). Without this check, ~2 of the 13 errors would have been
"fixed" with a demonstration of what is really coin-flip noise.

## Verdict per criterion

| Criterion | Tier-1 errors | Reproducible (3/3) | Diagnosis | Remedy |
|---|---|---|---|---|
| clarity | 4 | 1 | placeholder rule loses to recoverable meaning; formatting penalty persists; L4/L5 boundary unresolved | instructions ×2 **+ 1 demonstration** |
| coherence | 5 | 5 | scores topic order not logical validity; will not award 5 | instructions ×2 |
| depth | 4 | 3 | **judge is correct, labels are wrong** | none |
| correctness | 4 | n/a | false claims parked in `unverified`/`irrelevant`, excluded from denominator | instructions **+ 1 demonstration** |
| completeness | 1 | n/a | **judge is correct, label is wrong** | none |

---

## clarity — 2 instruction revisions + 1 demonstration

**Systematic (3/3): `eval_61/Ans 3`**, category *Clarity Level 1: Extremely Unclear (Heavy Placeholder
Words)*, scored **3, 3, 3**. The answer is *"supervised learning is that setup where you have the
thing with the answers and you give it stuff with the tags"*. The level-1 anchor already names
"thing" and "stuff", and the judge's own reasoning names them too — then scores 3 because *"the core
concept is understandable"*. The judge was trading placeholder density against its own ability to
reconstruct the meaning. → **instruction:** placeholder density decides score 1 regardless of whether
meaning is recoverable; "being able to reconstruct the candidate's meaning is your competence, not
their clarity".

**Persistent instruction violation: `eval_15/Ans 3` (1/3), `eval_65/Ans 3` (2/3)**, both *Clarity
Level 5*, docked to 4 with reasoning explicitly citing *"despite lack of punctuation"*. The rubric
already said not to penalise formatting. Individually these sit at the noise boundary, but the
pattern is real across both Track A methods: **7 of the 9 docked top-rung rows blame formatting**
(5/5 for the no-rubric method, which has no such instruction; 2/4 for A0). → **instruction:** made
enforceable rather than declarative — do not mention punctuation in reasoning at all, and if
formatting is the only thing between the answer and a higher score, award the higher score.

**Edge case (2/3): `eval_64/Ans 3`**, *Clarity Level 4*, scored **5, 4, 5** — a genuine
boundary. → **demonstration:** a contrastive pair added to `clarity.yaml`, `eval_64/Ans 3` at 4
against `eval_15/Ans 3` at 5, both equally unpunctuated so the only difference on show is precision
of reference.

## coherence — 2 instruction revisions, no demonstrations

All five errors reproduced 3/3, so none qualified as an edge case. Coherence is also the worst
criterion in the study (rank agreement ρ = 0.547; ladder means nearly flat at L1→3.0 … L5→4.33).

**Scores topic order, not logical validity.** `eval_31/Ans 3` (**4, 4, 3**) and `eval_56/Ans 3`
(**3, 3, 3**), both *Coherence Level 1: Incoherent*. Both answers are true facts joined by invalid
connectives — *"leaf wise tree growth happens **because** memory is low"*, *"rnns process sequence
data **because** feedback loops pass hidden state vectors **then** feedforward networks have no
memory"*. The judge read the topic sequence and called it *"a coherent progression of ideas"*.
→ **instruction:** inspect every connective; a list of true facts welded together with invalid
connectives scores 1–2; correct topics in a sensible order is necessary but nowhere near sufficient.

**Will not award 5.** `eval_10/Ans 3` and `eval_35/Ans 3` (**4, 4, 4** each), both *Coherence Level
5*, with reasoning that is a verbatim description of the level-5 anchor — *"the flow is smooth and
each point builds on the previous one"*, *"ideas flow naturally without jumps"* — and a score of 4.
(`eval_58/Ans 3`, *Level 3* scored **5, 5, 5**, is the same compression from the other end.)
→ **instruction:** if you cannot name a specific rough transition, topic jump or invalid connective,
it is a 5; that exact wording describes a 5, not a 4.

## depth — no change; the labels are wrong, not the judge

All four errors are `below_max` violations: the judge awarded 5 where the label says Level 3 or 4.
Three reproduce 3/3 (`eval_04`, `eval_29`, `eval_54`), one is noise (`eval_03`: **5, 3, 4**).

Checking each against its reference answer, the answers **cover every reference point and add
material beyond it** — `eval_04/Ans 3` adds the bias²+variance+irreducible-noise decomposition,
`eval_29/Ans 3` adds Manhattan distance, feature scaling and inference cost, `eval_54/Ans 3` adds
cold-start handling. The depth rubric states: *"Matching reference depth IS full depth (score 5)"*.
**The judge is applying the rubric correctly and the dataset labels are one rung low.**

No change was made. Depth also has the best rank agreement of the three (ρ = 0.914) and the best
self-consistency (68.7% unanimous). Editing it to force these rows down would have meant contradicting
a deliberate existing rule in order to fit three mislabelled examples.

## correctness — 1 instruction revision + 1 demonstration

**Systematic, and the highest-severity bug found: false claims are excluded from the denominator.**
Correctness = `matched / (matched + contradicted)`; `unverified` and `irrelevant` are dropped
([chains.py:73](src/evaluation/chains.py#L73)). The intersect prompt defined every category *relative
to the reference*, with no channel for "this claim is simply false", so a false claim the reference
happens not to mention landed in `unverified` and vanished.

| Example | Label | Claim that vanished | Filed as | Score |
|---|---|---|---|---|
| `eval_18/Ans 3` | Correctness Level 3 | "Deep learning algorithms do not use gradient descent or backpropagation" | `unverified` | **5.00** |
| `eval_19/Ans 3` | Correctness Level 4 | "PCA only works on strictly categorical features" | `unverified` | **5.00** |
| `eval_42/Ans 3` | Correctness Level 2 | "artificial neurons physically produce biological neurotransmitters… to generate biological consciousness" | `unverified` + `irrelevant` | **5.00** |

Each scored **100% correctness on a factually wrong answer**. The prompt's own worked example made it
worse: *"Turmeric boosts brain function"* → `unverified` taught the rule using a claim that is merely
unconfirmed, never showing the false case. → **instruction:** falsehood overrides reference silence —
a claim contradicting well-established knowledge is `contradicted` even when no reference claim
addresses it (`matched_reference_claim_id` null); off-topic **and** false is `contradicted`, not
`irrelevant`; `irrelevant` is reserved for off-topic but true. The three rows above are included as
worked examples, and the turmeric example now states explicitly that it is *plausible*.

**Edge case: `eval_16/Ans 1`**, *Correct (Brief)*, scored 3.33. The decomposer split *"traditional
programming takes handcrafted rules **and data** to generate answers"* into a standalone claim
*"Traditional programming uses data to generate answers"*, which intersect then marked
`contradicted`. The candidate was right; the decomposition produced a fragment and the fragment was
punished. → **demonstration:** `contradicted` means asserting the **opposite** of a reference claim;
a claim stating *less* than one is a decomposition fragment → `matched`, or `unverified` if
uncovered.

## completeness — no change; the label is wrong

The single error, `eval_50/Ans 3`, is labelled *Completeness Level 5: Exhaustive Coverage (100%
Recall)* and scored 3.89 (7 of 9 reference claims). The two it missed are real: the reference asserts
*"seamless CUDA acceleration"* and *"easy debugging"*, and the answer mentions neither. **B0's 77.78%
is correct and the label is wrong.** No prompt change.

---

## What to watch on the next run

- The placeholder rule is the least certain fix. Its level-1 anchor *already* named "thing" and
  "stuff" and the judge overrode it 3/3 anyway; an instruction restating the same idea may not be
  enough, and this may need to become a demonstration.
- Six of these eleven remedies target clarity and coherence — the two criteria with the worst
  self-consistency (54% and 52% of pairs disagreeing at temperature 0). **Re-measure with explicit
  repeats**, because a single-run comparison cannot resolve improvements smaller than that noise.
- Depth and completeness need **dataset** fixes, not prompt fixes: `eval_04`, `eval_29`, `eval_54`
  are labelled one depth rung low, and `eval_50/Ans 3` is not exhaustive.
