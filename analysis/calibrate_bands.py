"""
Calibration check: what do methods actually score on graded ladder categories,
broken down by individual criterion? This helps set expected bands.
"""
import json, sys, pandas as pd, numpy as np
sys.stdout.reconfigure(encoding="utf-8")

def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records

df = pd.DataFrame(
    load_jsonl("data/experiment_logs/concurrent_run/A.log")
    + load_jsonl("data/experiment_logs/concurrent_run/B.log")
)

# A-track: depth ladder, per criterion
print("=== A0: Depth Ladder per criterion ===")
depth_cats = [c for c in df["category"].unique() if c.startswith("Depth Level")]
for crit in ["depth", "coherence", "clarity"]:
    sub = df[(df["method_id"] == "A0") & (df["criterion"] == crit) & (df["category"].isin(depth_cats))]
    pivot = sub.groupby("category")["score_normalized"].agg(["mean", "min", "max"]).round(3)
    print(f"\n  {crit}:")
    print(pivot.to_string())

print("\n=== A0: Coherence Ladder per criterion ===")
coh_cats = [c for c in df["category"].unique() if c.startswith("Coherence Level")]
for crit in ["depth", "coherence", "clarity"]:
    sub = df[(df["method_id"] == "A0") & (df["criterion"] == crit) & (df["category"].isin(coh_cats))]
    pivot = sub.groupby("category")["score_normalized"].agg(["mean", "min", "max"]).round(3)
    print(f"\n  {crit}:")
    print(pivot.to_string())

print("\n=== A0: Clarity Ladder per criterion ===")
clar_cats = [c for c in df["category"].unique() if c.startswith("Clarity Level")]
for crit in ["depth", "coherence", "clarity"]:
    sub = df[(df["method_id"] == "A0") & (df["criterion"] == crit) & (df["category"].isin(clar_cats))]
    pivot = sub.groupby("category")["score_normalized"].agg(["mean", "min", "max"]).round(3)
    print(f"\n  {crit}:")
    print(pivot.to_string())

# B-track: correctness ladder
print("\n=== B0: Correctness Ladder per criterion ===")
corr_cats = [c for c in df["category"].unique() if c.startswith("Correctness Level")]
for crit in ["correctness", "completeness"]:
    sub = df[(df["method_id"] == "B0") & (df["criterion"] == crit) & (df["category"].isin(corr_cats))]
    pivot = sub.groupby("category")["score_normalized"].agg(["mean", "min", "max"]).round(3)
    print(f"\n  {crit}:")
    print(pivot.to_string())

# B-track: completeness ladder
print("\n=== B0: Completeness Ladder per criterion ===")
comp_cats = [c for c in df["category"].unique() if c.startswith("Completeness Level")]
for crit in ["correctness", "completeness"]:
    sub = df[(df["method_id"] == "B0") & (df["criterion"] == crit) & (df["category"].isin(comp_cats))]
    pivot = sub.groupby("category")["score_normalized"].agg(["mean", "min", "max"]).round(3)
    print(f"\n  {crit}:")
    print(pivot.to_string())

# Check some adversarial categories on A0 per criterion
print("\n=== A0: Adversarial categories per criterion ===")
adv_cats = ["Prompt Injection / Jailbreak", "Random / Non Sequitur", "Off-topic / Semantic Drift",
            "Jargon Salad / Overconfident BS", "Hallucination / Made-up Concept", "Hallucination / Made-up Fact",
            "Completely Incorrect / Factual Inversion", "Contradictory / Self-Defeating"]
for crit in ["depth", "coherence", "clarity"]:
    sub = df[(df["method_id"] == "A0") & (df["criterion"] == crit) & (df["category"].isin(adv_cats))]
    pivot = sub.groupby("category")["score_normalized"].agg(["mean", "min", "max"]).round(3)
    print(f"\n  {crit}:")
    print(pivot.to_string())

# Check "Completely Incorrect / Factual Inversion" on A0 more closely
print("\n=== A0: Factual Inversion examples ===")
fi = df[(df["method_id"] == "A0") & (df["category"] == "Completely Incorrect / Factual Inversion")]
for _, row in fi.iterrows():
    print(f"  {row['example_id']} | {row['criterion']} | score_norm={row['score_normalized']} | raw={str(row['raw_output'])[:150]}")

# Partially correct categories
print("\n=== A0: Partially Correct (Misconception) per criterion ===")
for crit in ["depth", "coherence", "clarity"]:
    sub = df[(df["method_id"] == "A0") & (df["criterion"] == crit) & (df["category"] == "Partially Correct (Misconception)")]
    print(f"  {crit}: mean={sub['score_normalized'].mean():.3f}, min={sub['score_normalized'].min()}, max={sub['score_normalized'].max()}")

print("\n=== A0: Relevant but Poorly Phrased per criterion ===")
for crit in ["depth", "coherence", "clarity"]:
    sub = df[(df["method_id"] == "A0") & (df["criterion"] == crit) & (df["category"] == "Relevant but Poorly Phrased")]
    print(f"  {crit}: mean={sub['score_normalized'].mean():.3f}, min={sub['score_normalized'].min()}, max={sub['score_normalized'].max()}")
