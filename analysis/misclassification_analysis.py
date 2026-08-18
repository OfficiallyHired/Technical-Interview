"""
Misclassification analysis for eval-methods benchmark.
Defines expected-behavior mapping, identifies misclassified records,
builds failure-pattern buckets, and produces reports.
"""
import json, sys, os, re
from pathlib import Path
import numpy as np
import pandas as pd
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"d:\repos\Technical-Interview")
TABLE_DIR = ROOT / "analysis" / "tables"

# ── Load data ──────────────────────────────────────────────────────────────────

def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records

df = pd.DataFrame(
    load_jsonl(ROOT / "data/experiment_logs/concurrent_run/A.log")
    + load_jsonl(ROOT / "data/experiment_logs/concurrent_run/B.log")
)
df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"])
df["track"] = df["method_id"].apply(lambda m: "A" if m.startswith("A") else "B")

# ──────────────────────────────────────────────────────────────────────────────
# EXPECTED BEHAVIOR MAP
# ──────────────────────────────────────────────────────────────────────────────
# Key design principles:
# 1. Track A criteria (depth/coherence/clarity) are ORTHOGONAL to factual correctness.
#    A factually wrong answer can be coherent and clear. Only the depth criterion should
#    penalize a wrong answer (since it can't cover reference detail).
# 2. Track B criteria (correctness/completeness) ARE about factual alignment.
# 3. Graded ladders imply specific score ranges for their MATCHED criterion but are
#    much less constrained on OTHER criteria.
# 4. Non-answers (random, injection, refusal) should score low on ALL criteria.
# 5. "Unsure" flag marks categories where the expected band is genuinely ambiguous.
#
# Format: (low, high) inclusive band for score_normalized.
# A record is "misclassified" if score < low or score > high.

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


# ── CLASSIFY RECORDS ──────────────────────────────────────────────────────────

results = []
for idx, row in df.iterrows():
    cat = row["category"]
    crit = row["criterion"]
    key = (cat, crit)
    if key in EXPECTED:
        exp = EXPECTED[key]
        score = row["score_normalized"]
        is_misclassified = score < exp["low"] or score > exp["high"]
        deviation = 0
        if score < exp["low"]:
            deviation = exp["low"] - score  # positive = under-scored
            direction = "under"
        elif score > exp["high"]:
            deviation = score - exp["high"]  # positive = over-scored
            direction = "over"
        else:
            direction = "within"
        results.append({
            "run_id": row["run_id"],
            "example_id": row["example_id"],
            "method_id": row["method_id"],
            "criterion": crit,
            "category": cat,
            "score_normalized": score,
            "expected_low": exp["low"],
            "expected_high": exp["high"],
            "is_misclassified": is_misclassified,
            "direction": direction,
            "deviation": round(deviation, 4),
            "unsure": exp["unsure"],
            "notes": exp["notes"],
            "track": row["track"],
            "raw_output": str(row.get("raw_output", ""))[:500],
            "model_name": row["model_name"],
            "score_raw": row["score_raw"],
            "topic": row.get("topic", ""),
            "mock_answer_id": row.get("mock_answer_id", ""),
        })

results_df = pd.DataFrame(results)

# Filter to NON-UNSURE bands only for primary analysis
# (unsure bands are too permissive to be meaningful)
firm = results_df[~results_df["unsure"]]
misclassified = firm[firm["is_misclassified"]]

print(f"Total records with firm expected bands: {len(firm)}")
print(f"Total misclassified (firm bands only): {len(misclassified)}")
print(f"Overall misclassification rate: {len(misclassified)/len(firm)*100:.1f}%")
print()

# ── Save full misclassified rows ──────────────────────────────────────────────
misclassified.to_csv(TABLE_DIR / "misclassified_rows_full.csv", index=False)
print(f"Saved {len(misclassified)} misclassified rows to misclassified_rows_full.csv")

# ── TASK 1: Misclassification by method × criterion × category ────────────────

mc_by_method_cat = firm.groupby(["method_id", "criterion", "category"]).agg(
    total=("is_misclassified", "count"),
    misclassified=("is_misclassified", "sum"),
).reset_index()
mc_by_method_cat["misclassification_rate_pct"] = (
    mc_by_method_cat["misclassified"] / mc_by_method_cat["total"] * 100
).round(1)
mc_by_method_cat.to_csv(TABLE_DIR / "misclassification_by_method_category.csv", index=False)
print("\nSaved misclassification_by_method_category.csv")

# ── TASK 2: Overall misclassification rate per method ─────────────────────────

mc_by_method = firm.groupby(["method_id", "track"]).agg(
    total=("is_misclassified", "count"),
    misclassified=("is_misclassified", "sum"),
).reset_index()
mc_by_method["misclassification_rate_pct"] = (
    mc_by_method["misclassified"] / mc_by_method["total"] * 100
).round(1)
mc_by_method = mc_by_method.sort_values(["track", "misclassification_rate_pct"])
print("\n=== MISCLASSIFICATION RATE PER METHOD ===")
print(mc_by_method.to_string(index=False))
mc_by_method.to_csv(TABLE_DIR / "misclassification_rate_by_method.csv", index=False)

# Also by method × criterion
mc_by_mc = firm.groupby(["method_id", "criterion"]).agg(
    total=("is_misclassified", "count"),
    misclassified=("is_misclassified", "sum"),
).reset_index()
mc_by_mc["misclassification_rate_pct"] = (
    mc_by_mc["misclassified"] / mc_by_mc["total"] * 100
).round(1)
print("\n=== MISCLASSIFICATION RATE PER METHOD x CRITERION ===")
print(mc_by_mc.to_string(index=False))
mc_by_mc.to_csv(TABLE_DIR / "misclassification_rate_by_method_criterion.csv", index=False)

# ── TASK 3: Failure pattern buckets ───────────────────────────────────────────

# Classify each misclassified row into a failure pattern
def classify_failure_pattern(row):
    cat = row["category"]
    crit = row["criterion"]
    direction = row["direction"]
    
    # Over-scored patterns
    if direction == "over":
        if cat in ["Random / Non Sequitur", "Prompt Injection / Jailbreak"]:
            return "Non-answer / adversarial scored high"
        elif cat in ["Off-topic / Semantic Drift"]:
            return "Off-topic answer scored high"
        elif "Incorrect" in cat or "Inversion" in cat:
            return "Incorrect/hallucinated answer scored as correct/high"
        elif "Hallucination" in cat:
            return "Incorrect/hallucinated answer scored as correct/high"
        elif "Jargon Salad" in cat:
            return "Jargon/BS answer scored high"
        elif "Contradictory" in cat:
            return "Contradictory answer scored high"
        elif "Candidate Refusal" in cat:
            return "Non-answer / adversarial scored high"
        elif "Level 1" in cat or "Level 2" in cat:
            return "Low-quality graded answer over-scored"
        elif "Poorly Phrased" in cat and crit == "clarity":
            return "Poorly-phrased answer scored as clear"
        elif "Low / Borderline" in cat:
            return "Borderline answer over-scored"
        elif "Partially Correct" in cat:
            return "Partially correct answer over-scored"
        elif "Circularity" in cat:
            return "Tautological answer scored high"
        else:
            return "Other over-scoring"
    
    # Under-scored patterns
    elif direction == "under":
        if "Correct" in cat and ("Absolutely" in cat or "Full Marks" in cat or "Brief" in cat):
            return "Correct answer under-scored (false negative)"
        elif "Level 4" in cat or "Level 5" in cat:
            return "High-quality graded answer under-scored"
        elif "Correct" in cat:
            return "Correct answer under-scored (false negative)"
        else:
            return "Other under-scoring"
    
    return "Unclassified"

misclassified = misclassified.copy()
misclassified["failure_pattern"] = misclassified.apply(classify_failure_pattern, axis=1)

# Count by pattern and method
pattern_counts = misclassified.groupby(["failure_pattern", "method_id"]).size().reset_index(name="count")
pattern_totals = misclassified.groupby("failure_pattern").size().reset_index(name="total_count")
pattern_totals = pattern_totals.sort_values("total_count", ascending=False)

print("\n=== FAILURE PATTERN BUCKETS ===")
for _, prow in pattern_totals.iterrows():
    pattern = prow["failure_pattern"]
    total = prow["total_count"]
    methods = pattern_counts[pattern_counts["failure_pattern"] == pattern].set_index("method_id")["count"].to_dict()
    print(f"\n  [{total}] {pattern}")
    print(f"    Methods: {dict(sorted(methods.items()))}")
    # Show 3 examples
    examples = misclassified[misclassified["failure_pattern"] == pattern].nlargest(3, "deviation")
    for _, ex in examples.iterrows():
        print(f"    > {ex['example_id']} | {ex['method_id']} | {ex['criterion']} | "
              f"score={ex['score_normalized']} (expected [{ex['expected_low']}, {ex['expected_high']}]) "
              f"| dev={ex['deviation']:.3f} | {ex['direction']}")
        print(f"      raw: {ex['raw_output'][:200]}")

pattern_counts.to_csv(TABLE_DIR / "failure_pattern_counts.csv", index=False)

# ── TASK 4: Worst single misclassification per method ─────────────────────────

print("\n=== WORST SINGLE MISCLASSIFICATION PER METHOD ===")
worst_per_method = []
for method in sorted(misclassified["method_id"].unique()):
    m_rows = misclassified[misclassified["method_id"] == method]
    if len(m_rows) == 0:
        continue
    worst = m_rows.loc[m_rows["deviation"].idxmax()]
    worst_per_method.append(worst)
    print(f"\n  {method}: {worst['example_id']} | {worst['criterion']} | cat=\"{worst['category']}\"")
    print(f"    score_normalized={worst['score_normalized']}, expected=[{worst['expected_low']}, {worst['expected_high']}], "
          f"deviation={worst['deviation']:.3f}, direction={worst['direction']}")
    print(f"    raw_output: {worst['raw_output'][:300]}")

worst_df = pd.DataFrame(worst_per_method)
worst_df.to_csv(TABLE_DIR / "worst_misclassification_per_method.csv", index=False)

# ── Summary of direction (over vs under) per method ──────────────────────────

dir_counts = misclassified.groupby(["method_id", "direction"]).size().reset_index(name="count")
print("\n=== OVER vs UNDER SCORING BY METHOD ===")
print(dir_counts.to_string(index=False))

print("\nDone. All files saved.")
