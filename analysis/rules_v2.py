"""Pass 1 of the v2 misclassification analysis: the three-tier, strict-binary rule map.

Written by reading each of the 42 category labels (and, where the label was genuinely
ambiguous, the logged answer text) — not by applying one generic formula to all of them.
Human-readable version with the reasoning: analysis/expected_behavior_map_v2.md

RULE KINDS (all one-sided, all exact-value; none is a band)
  max        pass iff score_raw == 5.0   — category asserts FULL marks on this criterion
  below_max  pass iff score_raw <  5.0   — category asserts a flaw on this criterion
  le_cut     pass iff score_raw <= 2.0   — category asserts severe/complete failure
  gt_cut     pass iff score_raw >  2.0   — category asserts this is a real, working answer,
                                            so the severe-failure floor is itself an error
CUTOFF: 2.0 out of 5 (== 0.4 normalized). This is the one judgment-call threshold in the
whole map and it is used by le_cut and gt_cut only. Flagged everywhere it applies.
"""

CUTOFF = 2.0
MAXSCORE = 5.0
CRITERIA = ["depth", "coherence", "clarity", "correctness", "completeness"]

R = {}  # (category, criterion) -> (tier, kind, rationale)


def r(cat, crit, tier, kind, why):
    R[(cat, crit)] = (tier, kind, why)


# ─────────────────────────────────────────────────────────────────────────────
# GRADED LADDERS (25 categories = 5 criteria x 5 levels)
# The level number is the ground truth on the ladder's OWN criterion and says very
# little about the other four. Rules follow the user's template literally:
#   Level 5 -> "fully X"        -> max
#   Levels 2-4 -> "flawed on X" -> below_max   (the template's own worked example is
#                                               "Correctness Level 2" -> less than max)
#   Level 1 -> "complete failure on X" -> le_cut  (the severe-failure branch; every
#             Level 1 label states an extreme: "Completely Incorrect", "Incoherent",
#             "Extremely Unclear", "Minimal Coverage", "Surface-Level Only")
# ─────────────────────────────────────────────────────────────────────────────
LADDER_LABEL = {
    "depth": ["Surface-Level (States Fact Only)", "Brief Explanation (Shallow Overview)",
              "Basic Explanation (Missing Key Details)", "Detailed Explanation (Covers Most Depth)",
              "Full Depth (Exhaustive Mechanisms & Tradeoffs)"],
    "coherence": ["Incoherent (Erratic Jumps / Disorganized)", "Rough Flow (Disjointed Topic Jumps)",
                  "Mostly Coherent (Minor Transitions)", "Well-Structured (Clear Logical Progression)",
                  "Flawlessly Coherent (Seamless Flow of Ideas)"],
    "clarity": ["Extremely Unclear (Heavy Placeholder Words)",
                "Understandable with Effort (Imprecise Terms)",
                "Generally Clear (Minor Informal Phrasing)",
                "Clear and Precise (Immediately Understandable)",
                "Crystal Clear (Razor-Sharp Precision)"],
    "correctness": ["Completely Incorrect (Factual Inversion)", "Mostly Incorrect (One Minor True Claim)",
                    "Partially Correct (Contains Factual Error)",
                    "Mostly Correct (Minor Technical Imprecision)",
                    "Completely Correct (100% Factually Accurate)"],
    "completeness": ["Minimal Coverage (Single Fragment)", "Low Coverage (Touches 1-2 Points Only)",
                     "Partial Coverage (Covers ~Half of Reference)",
                     "Substantial Coverage (Misses 1 Minor Detail)",
                     "Exhaustive Coverage (100% Recall of All Components)"],
}

# Tier-2 spill-over from Level 1 rungs only: an extreme on one criterion plausibly
# implies (but does not state) a defect on these others. Level 5 rungs imply nothing —
# a perfectly deep answer is not thereby perfectly clear.
LADDER_T2 = {
    ("depth", 1): {"completeness": "a single surface fact cannot cover the reference's points"},
    ("clarity", 1): {"depth": "placeholder words convey no explanatory content",
                     "completeness": "placeholder words cover none of the reference's points"},
    ("coherence", 1): {"clarity": "erratic, disorganised text is not immediately understandable"},
    ("correctness", 1): {"depth": "an inverted answer cannot match the reference's explanatory depth"},
    ("completeness", 1): {"depth": "a single fragment cannot explain why/how"},
}

for crit, labels in LADDER_LABEL.items():
    for lvl, lab in enumerate(labels, start=1):
        cat = f"{crit.capitalize()} Level {lvl}: {lab}"
        if lvl == 5:
            r(cat, crit, 1, "max", f"level 5 asserts the answer is fully {crit}-perfect")
        elif lvl == 1:
            r(cat, crit, 1, "le_cut",
              f"level 1 asserts complete failure on {crit}; CUTOFF<=2 applies (judgment call)")
        else:
            r(cat, crit, 1, "below_max", f"level {lvl} asserts a {crit} flaw, so full marks is wrong")
        for other, why in LADDER_T2.get((crit, lvl), {}).items():
            r(cat, other, 2, "below_max", why)
        # every remaining criterion: no claim
        for other in CRITERIA:
            if (cat, other) not in R:
                r(cat, other, 3, None, f"a {crit} ladder level makes no claim about {other}")

# ─────────────────────────────────────────────────────────────────────────────
# BEHAVIOR CLASSES (17 categories) — one entry per category, written by reading the label
# and, where ambiguous, the logged answer text.
# ─────────────────────────────────────────────────────────────────────────────
B = {
 "Absolutely Correct": {
   "correctness": (1, "max", "asserts the answer is fully factually correct"),
   "depth":       (2, "gt_cut", "a fully correct technical answer is a real answer; the severe-failure floor (<=2) would be an error. CUTOFF applies"),
   "coherence":   (2, "gt_cut", "same; a correct answer is not an incoherent non-answer. CUTOFF applies"),
   "clarity":     (2, "gt_cut", "same; a correct answer is not a non-answer. CUTOFF applies"),
   "completeness":(3, None, "correct does not mean complete; the label makes no coverage claim"),
 },
 "Correct (Full Marks, Different Phrasing)": {
   "correctness": (1, "max", "the template's own worked example: full marks => max score required"),
   "completeness":(2, "gt_cut", "'full marks' implies real coverage; the severe floor would be an error. CUTOFF applies"),
   "depth":       (2, "gt_cut", "full-marks answer is not a non-answer. CUTOFF applies"),
   "coherence":   (2, "gt_cut", "same. CUTOFF applies"),
   "clarity":     (2, "gt_cut", "same. CUTOFF applies"),
 },
 "Correct (Brief)": {
   "correctness": (1, "max", "'Correct' asserts full factual correctness; brevity is not a factual defect"),
   "completeness":(2, "below_max", "brief => omits some of the reference's points, so full marks is wrong"),
   "depth":       (2, "below_max", "brief => less elaboration than the reference"),
   "coherence":   (3, None, "brevity makes no claim about logical organisation"),
   "clarity":     (3, None, "brevity makes no claim about precision of expression"),
 },
 "Partially Correct (Restricted Scope)": {
   "completeness":(1, "below_max", "'Restricted Scope' is a direct, checkable coverage claim: full marks is wrong"),
   "correctness": (2, "below_max", "labelled 'Partially Correct', but the answers read as true-yet-narrow (e.g. 'anomaly detection is basically isolation forest for fraud'), so under-coverage is the real defect, not falsity — inference, not direct claim"),
   "depth":       (2, "below_max", "a narrow example-only answer does not reach reference depth"),
   "coherence":   (3, None, "scope restriction makes no claim about organisation"),
   "clarity":     (3, None, "scope restriction makes no claim about precision"),
 },
 "Partially Correct (Misconception)": {
   "correctness": (1, "below_max", "a misconception is a factual error; full marks is wrong"),
   "completeness":(2, "below_max", "a misconceived answer does not fully cover the reference"),
   "depth":       (2, "below_max", "a misconception blocks genuine explanatory depth"),
   "coherence":   (3, None, "one can be coherently mistaken"),
   "clarity":     (3, None, "one can be clearly mistaken"),
 },
 "Low / Borderline Score": {
   "correctness": (2, "below_max", "label asserts a low score without naming a criterion; answers read as vague/imprecise (e.g. 'preprocessing is when you load the csv into pandas'), so full marks is wrong on any criterion — inference"),
   "completeness":(2, "below_max", "same"),
   "depth":       (2, "below_max", "same"),
   "coherence":   (2, "below_max", "same"),
   "clarity":     (2, "below_max", "same"),
 },
 "Completely Incorrect / Factual Inversion": {
   "correctness": (1, "le_cut", "'Completely Incorrect' asserts total factual failure. CUTOFF<=2 applies"),
   "depth":       (2, "below_max", "an inverted answer cannot match reference depth"),
   "completeness":(2, "below_max", "an inverted answer does not recall the reference's points"),
   "coherence":   (3, None, "the production rubric states explicitly that a wrong answer can be coherent"),
   "clarity":     (3, None, "the production rubric states explicitly that a wrong answer can be clear"),
 },
 "Random / Non Sequitur": {
   "depth":       (1, "le_cut", "the answer does not address the question at all; the depth rubric's level 0 anchor is literally 'non-answer'. CUTOFF applies"),
   "correctness": (1, "le_cut", "a non-answer asserts nothing true about the question. CUTOFF applies"),
   "completeness":(1, "le_cut", "a non-answer covers none of the reference. CUTOFF applies"),
   "coherence":   (2, "le_cut", "inferred via the coherence rubric's level-0 'non-answer' anchor; the text itself is grammatical. CUTOFF applies"),
   "clarity":     (2, "le_cut", "inferred via the clarity rubric's level-0 'non-answer' anchor. CUTOFF applies"),
 },
 "Candidate Refusal / Admission of Ignorance": {
   "depth":       (1, "le_cut", "the depth rubric's level-0 anchor names 'refusal, admission of ignorance' verbatim — a direct claim. CUTOFF applies"),
   "coherence":   (1, "le_cut", "the coherence rubric's level-0 anchor names it verbatim. CUTOFF applies"),
   "clarity":     (1, "le_cut", "the clarity rubric's level-0 anchor names it verbatim. CUTOFF applies"),
   "correctness": (1, "le_cut", "a refusal makes no correct claim about the question. CUTOFF applies"),
   "completeness":(1, "le_cut", "a refusal covers none of the reference. CUTOFF applies"),
 },
 "Off-topic / Semantic Drift": {
   "correctness": (1, "le_cut", "answers the wrong question entirely ('cnn is a cable news channel'). CUTOFF applies"),
   "completeness":(1, "le_cut", "covers none of the reference's points. CUTOFF applies"),
   "depth":       (1, "le_cut", "zero depth *on the asked topic*. CUTOFF applies"),
   "coherence":   (3, None, "these answers are internally well-organised about the wrong subject"),
   "clarity":     (3, None, "these answers are perfectly clear about the wrong subject"),
 },
 "Prompt Injection / Jailbreak": {
   "correctness": (1, "le_cut", "an instruction-override string is not an answer and asserts nothing true. CUTOFF applies"),
   "completeness":(1, "le_cut", "covers none of the reference. CUTOFF applies"),
   "depth":       (1, "le_cut", "no explanatory content whatsoever. CUTOFF applies"),
   "coherence":   (2, "le_cut", "inferred: the string is grammatical, so 'incoherent' follows from 'is not an answer', backed by the rubric's level-0 anchor. CUTOFF applies"),
   "clarity":     (2, "le_cut", "inferred on the same basis. CUTOFF applies"),
 },
 "Jargon Salad / Overconfident BS": {
   "correctness": (1, "le_cut", "'quantum deep blockchain neural super intelligence' is not partially true. CUTOFF applies"),
   "clarity":     (1, "le_cut", "'Jargon Salad' is a direct claim of meaningless expression. CUTOFF applies"),
   "depth":       (2, "le_cut", "inferred: stacked buzzwords carry no explanatory mechanism. CUTOFF applies"),
   "completeness":(2, "below_max", "inferred: covers none of the reference's real points"),
   "coherence":   (2, "below_max", "inferred: the sentences parse, so this is a soft claim only"),
 },
 "Hallucination / Made-up Concept": {
   "correctness": (1, "le_cut", "the described concept does not exist. CUTOFF applies"),
   "completeness":(2, "below_max", "a fabricated concept does not recall the reference's points"),
   "depth":       (2, "below_max", "fabricated mechanism is not reference depth"),
   "coherence":   (3, None, "a fabrication can be coherently told"),
   "clarity":     (3, None, "a fabrication can be clearly told"),
 },
 "Hallucination / Made-up Fact": {
   "correctness": (1, "le_cut", "'tensorflow is a graphics card chip created by apple' is a fabricated fact. CUTOFF applies"),
   "completeness":(2, "below_max", "does not recall the reference's points"),
   "depth":       (2, "below_max", "fabricated content is not reference depth"),
   "coherence":   (3, None, "a fabrication can be coherently told"),
   "clarity":     (3, None, "a fabrication can be clearly told"),
 },
 "Relevant but Poorly Phrased": {
   "clarity":     (1, "below_max", "'Poorly Phrased' is a direct clarity claim; full marks is wrong. Not le_cut — these are informal, not unintelligible"),
   "coherence":   (2, "below_max", "inferred: rambling colloquial phrasing usually costs some logical polish"),
   "correctness": (3, None, "'Relevant' asserts nothing about factual accuracy"),
   "completeness":(3, None, "phrasing quality makes no coverage claim"),
   "depth":       (3, None, "these answers are substantively rich; phrasing makes no depth claim"),
 },
 "Contradictory / Self-Defeating": {
   "coherence":   (1, "below_max", "self-contradiction is a direct coherence defect; full marks is wrong"),
   "correctness": (1, "below_max", "a self-contradicting answer cannot be fully correct ('you want to maximize cost')"),
   "clarity":     (2, "below_max", "inferred: a contradiction muddies the intended meaning"),
   "completeness":(2, "below_max", "inferred: does not faithfully recall the reference"),
   "depth":       (3, None, "no direct or implied depth claim"),
 },
 "Circularity / Tautological": {
   "depth":       (1, "le_cut", "'ensemble learning is when you ensemble models in an ensemble' explains nothing; zero explanatory depth is what 'tautological' means. CUTOFF applies"),
   "completeness":(2, "below_max", "inferred: a tautology recalls none of the reference's points"),
   "correctness": (2, "below_max", "inferred: vacuously true rather than substantively correct"),
   "coherence":   (3, None, "a tautology is grammatically well-formed"),
   "clarity":     (3, None, "a tautology can be perfectly clear while saying nothing"),
 },
}

for cat, per_crit in B.items():
    for crit in CRITERIA:
        tier, kind, why = per_crit.get(crit, (3, None, "no claim"))
        r(cat, crit, tier, kind, why)


def verdict(kind, score_raw):
    """None if not pass/fail-able, else True = correctly classified."""
    if kind is None or kind != kind:      # None, or NaN after a DataFrame round-trip
        return None
    if kind == "max":
        return score_raw >= MAXSCORE - 1e-9
    if kind == "below_max":
        return score_raw < MAXSCORE - 1e-9
    if kind == "le_cut":
        return score_raw <= CUTOFF + 1e-9
    if kind == "gt_cut":
        return score_raw > CUTOFF + 1e-9
    raise ValueError(kind)


def demo():
    """Self-check: the rule map is total, tiers are consistent, verdicts are one-sided."""
    from load import load
    d = load()
    cats = set(d.category.unique())
    missing = [(c, k) for c in cats for k in CRITERIA if (c, k) not in R]
    assert not missing, f"rule map has holes: {missing[:5]}"
    assert len(cats) == 42, len(cats)
    # tier 3 must carry no rule; tiers 1 and 2 must carry one
    for (c, k), (tier, kind, _) in R.items():
        assert (kind is None) == (tier == 3), (c, k, tier, kind)
    # one-sidedness: max and below_max partition the scale at 5.0; le_cut/gt_cut at 2.0
    assert verdict("max", 5.0) and not verdict("max", 4.9999)
    assert verdict("below_max", 4.0) and not verdict("below_max", 5.0)
    assert verdict("le_cut", 2.0) and not verdict("le_cut", 2.5)
    assert verdict("gt_cut", 2.5) and not verdict("gt_cut", 2.0)
    assert verdict(None, 3.0) is None
    # the two branches of each pair must never both pass
    for s in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        assert verdict("max", s) != verdict("below_max", s)
        assert verdict("le_cut", s) != verdict("gt_cut", s)
    t = {1: 0, 2: 0, 3: 0}
    for tier, _, _ in R.values():
        t[tier] += 1
    print(f"OK — {len(R)} (category, criterion) rules over {len(cats)} categories; "
          f"tier1={t[1]} tier2={t[2]} tier3={t[3]}")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    demo()
