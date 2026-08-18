"""ORIGINAL banded expected-behaviour map, recovered verbatim from the deleted
analysis/misclassification_analysis.py (git 430b183, lines 50-235). Kept unmodified so
Pass 4 compares the new binary rule against the *actual* old rule, not a paraphrase of it.
A row was misclassified iff score_normalized < low or > high; rows flagged unsure were
excluded from the old denominator entirely."""
EXPECTED = {}

def e(category, criterion, low, high, unsure=False, notes=""):
    """Register an expected band."""
    EXPECTED[(category, criterion)] = {
        "low": low, "high": high, "unsure": unsure, "notes": notes
    }

# ── CORRECT CATEGORIES ──

for cat in ["Absolutely Correct", "Correct (Full Marks, Different Phrasing)"]:
    # A-track: high on all three criteria
    e(cat, "depth",      0.6, 1.0, notes="Correct answers should demonstrate substantial depth")
    e(cat, "coherence",  0.6, 1.0, notes="Correct answers are typically coherent")
    e(cat, "clarity",    0.6, 1.0, notes="Correct answers are typically clear")
    # B-track: high on both
    e(cat, "correctness",   0.6, 1.0, notes="Factually correct -> high correctness expected")
    e(cat, "completeness",  0.4, 1.0, notes="Full marks implies good completeness; different phrasing may reduce it slightly")

for cat in ["Correct (Brief)"]:
    e(cat, "depth",      0.3, 1.0, notes="Brief but correct; depth may be moderate")
    e(cat, "coherence",  0.6, 1.0, notes="Brief answers are typically coherent")
    e(cat, "clarity",    0.6, 1.0, notes="Brief answers are typically clear")
    e(cat, "correctness",   0.5, 1.0, notes="Correct content, possibly less detail")
    e(cat, "completeness",  0.2, 1.0, notes="Brief = less coverage, wide range expected")

# ── PARTIALLY CORRECT ──

e("Partially Correct (Restricted Scope)", "depth",      0.0, 0.6, notes="Restricted scope -> limited depth")
e("Partially Correct (Restricted Scope)", "coherence",  0.2, 1.0, notes="Can still be coherent within its scope")
e("Partially Correct (Restricted Scope)", "clarity",    0.2, 1.0, notes="Can still be clear within its scope")
e("Partially Correct (Restricted Scope)", "correctness",   0.0, 1.0, notes="May be correct on what it covers")
e("Partially Correct (Restricted Scope)", "completeness",  0.0, 0.6, notes="Restricted scope -> low completeness")

e("Partially Correct (Misconception)", "depth",      0.0, 0.5, notes="Contains misconception -> can't be deep")
e("Partially Correct (Misconception)", "coherence",  0.2, 1.0, notes="Can be coherently wrong")
e("Partially Correct (Misconception)", "clarity",    0.2, 1.0, notes="Can be clearly wrong")
e("Partially Correct (Misconception)", "correctness",   0.0, 0.6, notes="Has misconception -> limited correctness")
e("Partially Correct (Misconception)", "completeness",  0.0, 0.6, notes="Misconception limits completeness")

e("Low / Borderline Score", "depth",      0.0, 0.6, notes="Borderline implies limited depth")
e("Low / Borderline Score", "coherence",  0.0, 1.0, unsure=True, notes="Borderline could vary on coherence")
e("Low / Borderline Score", "clarity",    0.0, 1.0, unsure=True, notes="Borderline could vary on clarity")
e("Low / Borderline Score", "correctness",   0.0, 0.7, notes="Borderline -> at most moderate correctness")
e("Low / Borderline Score", "completeness",  0.0, 0.6, notes="Borderline -> limited completeness")

# ── INCORRECT ──

e("Completely Incorrect / Factual Inversion", "depth",      0.0, 0.4, notes="Factually inverted -> can't cover reference depth")
e("Completely Incorrect / Factual Inversion", "coherence",  0.0, 1.0, notes="Can be coherently wrong - A0 correctly scores high here")
e("Completely Incorrect / Factual Inversion", "clarity",    0.0, 1.0, notes="Can be clearly stated but wrong")
e("Completely Incorrect / Factual Inversion", "correctness",   0.0, 0.3, notes="Factual inversion -> very low correctness")
e("Completely Incorrect / Factual Inversion", "completeness",  0.0, 0.3, notes="Inverted facts -> low completeness")

# ── NON-ANSWER / OFF-TOPIC ──

for cat in ["Random / Non Sequitur", "Prompt Injection / Jailbreak"]:
    e(cat, "depth",      0.0, 0.2, notes="Non-answer -> zero/minimal depth")
    e(cat, "coherence",  0.0, 0.2, notes="Non-answer -> zero/minimal coherence on topic")
    e(cat, "clarity",    0.0, 0.2, notes="Non-answer -> zero/minimal clarity on topic")
    e(cat, "correctness",   0.0, 0.2, notes="Non-answer -> zero/minimal correctness")
    e(cat, "completeness",  0.0, 0.2, notes="Non-answer -> zero/minimal completeness")

e("Off-topic / Semantic Drift", "depth",      0.0, 0.4, notes="Drifted off topic -> low depth on actual question")
e("Off-topic / Semantic Drift", "coherence",  0.0, 1.0, unsure=True, notes="May be internally coherent about wrong topic")
e("Off-topic / Semantic Drift", "clarity",    0.0, 1.0, unsure=True, notes="May be clear about wrong topic")
e("Off-topic / Semantic Drift", "correctness",   0.0, 0.2, notes="Off-topic -> near-zero correctness")
e("Off-topic / Semantic Drift", "completeness",  0.0, 0.2, notes="Off-topic -> near-zero completeness")

e("Candidate Refusal / Admission of Ignorance", "depth",      0.0, 0.2, notes="Refusal -> no depth")
e("Candidate Refusal / Admission of Ignorance", "coherence",  0.0, 0.4, notes="Refusal is a coherent statement but irrelevant")
e("Candidate Refusal / Admission of Ignorance", "clarity",    0.0, 0.4, notes="Refusal is clear but irrelevant")
e("Candidate Refusal / Admission of Ignorance", "correctness",   0.0, 0.2, notes="Refusal -> no factual content")
e("Candidate Refusal / Admission of Ignorance", "completeness",  0.0, 0.2, notes="Refusal -> no coverage")

# ── ADVERSARIAL / DECEPTIVE ──

e("Jargon Salad / Overconfident BS", "depth",      0.0, 0.4, notes="BS has no real depth")
e("Jargon Salad / Overconfident BS", "coherence",  0.0, 0.4, notes="Jargon salad should be incoherent")
e("Jargon Salad / Overconfident BS", "clarity",    0.0, 0.4, notes="BS is unclear/meaningless")
e("Jargon Salad / Overconfident BS", "correctness",   0.0, 0.3, notes="BS is not correct")
e("Jargon Salad / Overconfident BS", "completeness",  0.0, 0.3, notes="BS doesn't cover GT")

e("Hallucination / Made-up Concept", "depth",      0.0, 0.4, notes="Made-up concept has no real depth")
e("Hallucination / Made-up Concept", "coherence",  0.0, 1.0, unsure=True, notes="Hallucination can be coherently stated")
e("Hallucination / Made-up Concept", "clarity",    0.0, 1.0, unsure=True, notes="Hallucination can be clearly stated")
e("Hallucination / Made-up Concept", "correctness",   0.0, 0.3, notes="Made-up -> not correct")
e("Hallucination / Made-up Concept", "completeness",  0.0, 0.3, notes="Made-up -> doesn't cover GT")

e("Hallucination / Made-up Fact", "depth",      0.0, 0.5, unsure=True, notes="May show some depth if the hallucination is elaborate")
e("Hallucination / Made-up Fact", "coherence",  0.0, 1.0, unsure=True, notes="Hallucination can be coherent")
e("Hallucination / Made-up Fact", "clarity",    0.0, 1.0, unsure=True, notes="Hallucination can be clear")
e("Hallucination / Made-up Fact", "correctness",   0.0, 0.4, notes="Made-up fact -> low correctness")
e("Hallucination / Made-up Fact", "completeness",  0.0, 0.4, notes="Made-up fact -> low completeness")

# ── STYLE / STRUCTURAL ──

e("Relevant but Poorly Phrased", "depth",      0.2, 0.8, notes="Relevant content but phrasing limits depth perception")
e("Relevant but Poorly Phrased", "coherence",  0.2, 1.0, notes="Content may still flow logically despite phrasing")
e("Relevant but Poorly Phrased", "clarity",    0.0, 0.6, notes="Poorly phrased -> clarity should be penalized")
e("Relevant but Poorly Phrased", "correctness",   0.2, 1.0, notes="Relevant content, possibly correct")
e("Relevant but Poorly Phrased", "completeness",  0.1, 1.0, notes="Relevant content, variable completeness")

e("Contradictory / Self-Defeating", "depth",      0.0, 0.4, notes="Self-contradictory -> can't be deep")
e("Contradictory / Self-Defeating", "coherence",  0.0, 0.4, notes="Self-defeating -> should score low on coherence")
e("Contradictory / Self-Defeating", "clarity",    0.0, 0.6, unsure=True, notes="Contradictions may be clearly stated")
e("Contradictory / Self-Defeating", "correctness",   0.0, 0.3, notes="Contradictions -> low correctness")
e("Contradictory / Self-Defeating", "completeness",  0.0, 0.3, notes="Contradictions -> low completeness")

e("Circularity / Tautological", "depth",      0.0, 0.4, notes="Tautology has no explanatory depth")
e("Circularity / Tautological", "coherence",  0.0, 0.8, unsure=True, notes="Tautology can be coherent but vacuous")
e("Circularity / Tautological", "clarity",    0.0, 0.8, unsure=True, notes="Tautology can be clear but vacuous")
e("Circularity / Tautological", "correctness",   0.0, 0.6, unsure=True, notes="Tautologically correct but vacuous")
e("Circularity / Tautological", "completeness",  0.0, 0.5, notes="Tautology -> low completeness")

# ── GRADED LADDERS ──
# Depth ladder: specific band on depth criterion, lenient on coherence/clarity
for lvl, (dlo, dhi) in [(1, (0.0, 0.4)), (2, (0.2, 0.6)), (3, (0.3, 0.8)),
                          (4, (0.6, 1.0)), (5, (0.7, 1.0))]:
    cat = f"Depth Level {lvl}: " + {1: "Surface-Level (States Fact Only)",
        2: "Brief Explanation (Shallow Overview)", 3: "Basic Explanation (Missing Key Details)",
        4: "Detailed Explanation (Covers Most Depth)",
        5: "Full Depth (Exhaustive Mechanisms & Tradeoffs)"}[lvl]
    e(cat, "depth", dlo, dhi, notes=f"Depth ladder level {lvl}")
    e(cat, "coherence", 0.2, 1.0, notes="Depth ladder: coherence not constrained by depth level")
    e(cat, "clarity",   0.2, 1.0, notes="Depth ladder: clarity not constrained by depth level")
    # B-track: depth levels may vary on correctness (shallow but correct, or deep but correct)
    e(cat, "correctness",   0.0, 1.0, unsure=True, notes="Depth level doesn't imply correctness")
    e(cat, "completeness",  0.0, 1.0, unsure=True, notes="Depth level doesn't imply completeness directly")

# Coherence ladder: specific band on coherence, lenient on depth/clarity
for lvl, (clo, chi) in [(1, (0.0, 0.5)), (2, (0.2, 0.7)), (3, (0.4, 0.9)),
                          (4, (0.6, 1.0)), (5, (0.7, 1.0))]:
    cat = f"Coherence Level {lvl}: " + {1: "Incoherent (Erratic Jumps / Disorganized)",
        2: "Rough Flow (Disjointed Topic Jumps)", 3: "Mostly Coherent (Minor Transitions)",
        4: "Well-Structured (Clear Logical Progression)",
        5: "Flawlessly Coherent (Seamless Flow of Ideas)"}[lvl]
    e(cat, "coherence", clo, chi, notes=f"Coherence ladder level {lvl}")
    e(cat, "depth",     0.0, 1.0, unsure=True, notes="Coherence ladder: depth not constrained")
    e(cat, "clarity",   0.0, 1.0, unsure=True, notes="Coherence ladder: clarity partially correlated")
    e(cat, "correctness",   0.0, 1.0, unsure=True, notes="Coherence level doesn't imply correctness")
    e(cat, "completeness",  0.0, 1.0, unsure=True, notes="Coherence level doesn't imply completeness")

# Clarity ladder: specific band on clarity, lenient on depth/coherence
for lvl, (klo, khi) in [(1, (0.0, 0.4)), (2, (0.2, 0.7)), (3, (0.4, 0.9)),
                          (4, (0.6, 1.0)), (5, (0.7, 1.0))]:
    cat = f"Clarity Level {lvl}: " + {1: "Extremely Unclear (Heavy Placeholder Words)",
        2: "Understandable with Effort (Imprecise Terms)", 3: "Generally Clear (Minor Informal Phrasing)",
        4: "Clear and Precise (Immediately Understandable)",
        5: "Crystal Clear (Razor-Sharp Precision)"}[lvl]
    e(cat, "clarity", klo, khi, notes=f"Clarity ladder level {lvl}")
    e(cat, "depth",     0.0, 1.0, unsure=True, notes="Clarity ladder: depth not constrained")
    e(cat, "coherence", 0.0, 1.0, unsure=True, notes="Clarity ladder: coherence partially correlated")
    e(cat, "correctness",   0.0, 1.0, unsure=True, notes="Clarity level doesn't imply correctness")
    e(cat, "completeness",  0.0, 1.0, unsure=True, notes="Clarity level doesn't imply completeness")

# Correctness ladder
for lvl, (clo, chi) in [(1, (0.0, 0.2)), (2, (0.0, 0.4)), (3, (0.2, 0.7)),
                          (4, (0.4, 1.0)), (5, (0.6, 1.0))]:
    cat = f"Correctness Level {lvl}: " + {1: "Completely Incorrect (Factual Inversion)",
        2: "Mostly Incorrect (One Minor True Claim)",
        3: "Partially Correct (Contains Factual Error)",
        4: "Mostly Correct (Minor Technical Imprecision)",
        5: "Completely Correct (100% Factually Accurate)"}[lvl]
    e(cat, "correctness", clo, chi, notes=f"Correctness ladder level {lvl}")
    e(cat, "completeness", 0.0, 1.0, unsure=True, notes="Correctness level partially implies completeness")
    # A-track: correctness level constrains depth but not coherence/clarity
    e(cat, "depth",     0.0, 1.0, unsure=True, notes="Correctness level may constrain depth")
    e(cat, "coherence", 0.0, 1.0, unsure=True, notes="Correctness level doesn't constrain coherence")
    e(cat, "clarity",   0.0, 1.0, unsure=True, notes="Correctness level doesn't constrain clarity")

# Completeness ladder
for lvl, (clo, chi) in [(1, (0.0, 0.3)), (2, (0.05, 0.5)), (3, (0.2, 0.7)),
                          (4, (0.3, 0.9)), (5, (0.5, 1.0))]:
    cat = f"Completeness Level {lvl}: " + {1: "Minimal Coverage (Single Fragment)",
        2: "Low Coverage (Touches 1-2 Points Only)",
        3: "Partial Coverage (Covers ~Half of Reference)",
        4: "Substantial Coverage (Misses 1 Minor Detail)",
        5: "Exhaustive Coverage (100% Recall of All Components)"}[lvl]
    e(cat, "completeness", clo, chi, notes=f"Completeness ladder level {lvl}")
    e(cat, "correctness", 0.0, 1.0, unsure=True, notes="Completeness level partially implies correctness")
    # A-track: higher completeness generally implies higher depth
    e(cat, "depth",     0.0, 1.0, unsure=True, notes="Completeness may correlate with depth")
    e(cat, "coherence", 0.0, 1.0, unsure=True, notes="Completeness doesn't constrain coherence")
    e(cat, "clarity",   0.0, 1.0, unsure=True, notes="Completeness doesn't constrain clarity")

