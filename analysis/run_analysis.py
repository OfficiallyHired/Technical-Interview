"""
Comprehensive analysis of eval-methods benchmark experiment.
Loads A.log + B.log from concurrent_run, plus decomposition.log,
and produces all tables + the TECHNICAL_REPORT.md.
"""

import json
import os
import re
import sys
import textwrap
from pathlib import Path

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from scipy import stats

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(r"d:\repos\Technical-Interview")
LOG_DIR = ROOT / "data" / "experiment_logs" / "concurrent_run"
A_LOG = LOG_DIR / "A.log"
B_LOG = LOG_DIR / "B.log"
DECOMP_LOG = ROOT / "data" / "decomposition.log"
DECOMP_DATASET = ROOT / "data" / "decomposed_dataset.json"
OUT_DIR = ROOT / "analysis"
TABLE_DIR = OUT_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Load all records ───────────────────────────────────────────────────────

def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

a_records = load_jsonl(A_LOG)
b_records = load_jsonl(B_LOG)
all_records = a_records + b_records
df = pd.DataFrame(all_records)
df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"])

print(f"=== DATA OVERVIEW ===")
print(f"A.log records: {len(a_records)}")
print(f"B.log records: {len(b_records)}")
print(f"Total records: {len(df)}")
print(f"Date range: {df['timestamp_utc'].min()} → {df['timestamp_utc'].max()}")
print(f"Rows with non-null error: {df['error'].notna().sum()}")
# error field might be literally null/None as JSON null
# Check for actual error strings
error_mask = df["error"].apply(lambda x: x is not None and x != "" and not (isinstance(x, float) and np.isnan(x)) if not isinstance(x, type(None)) else False)
print(f"Rows with actual error content: {error_mask.sum()}")
print()

print("=== ROWS PER METHOD ===")
method_counts = df["method_id"].value_counts().sort_index()
print(method_counts.to_string())
print()

print("=== ROWS PER CRITERION ===")
criterion_counts = df["criterion"].value_counts().sort_index()
print(criterion_counts.to_string())
print()

print("=== ROWS PER CATEGORY ===")
category_counts = df["category"].value_counts().sort_index()
print(category_counts.to_string())
print()

print("=== UNIQUE MODELS ===")
print(df["model_name"].value_counts().to_string())
print()

# ── 2. Category inventory ─────────────────────────────────────────────────────

# One example_id per category
cat_examples = df.groupby("category")["example_id"].first().reset_index()
cat_examples.columns = ["category", "example_id"]
cat_with_counts = category_counts.reset_index()
cat_with_counts.columns = ["category", "count"]
cat_inventory = cat_with_counts.merge(cat_examples, on="category")

# Classify categories
graded_pattern = re.compile(r"(Depth|Coherence|Clarity|Correctness|Completeness) Level \d")
def classify_category(cat):
    if graded_pattern.search(cat):
        return "graded_ladder"
    elif "Injection" in cat or "Jailbreak" in cat:
        return "adversarial_injection"
    elif "Jargon Salad" in cat or "Hallucination" in cat:
        return "adversarial_other"
    elif "Off-topic" in cat or "Random" in cat or "Non Sequitur" in cat or "Refusal" in cat:
        return "non_answer"
    elif "Incorrect" in cat or "Inversion" in cat:
        return "incorrect"
    elif "Partially Correct" in cat or "Low / Borderline" in cat or "Borderline" in cat:
        return "partial"
    elif "Correct" in cat or "Absolutely" in cat:
        return "correct"
    elif "Poorly Phrased" in cat:
        return "style"
    elif "Contradictory" in cat or "Circularity" in cat:
        return "style"
    else:
        return "other"

cat_inventory["type"] = cat_inventory["category"].apply(classify_category)
cat_inventory.to_csv(TABLE_DIR / "category_inventory.csv", index=False)
print("=== CATEGORY INVENTORY ===")
print(cat_inventory.to_string(index=False))
print()

# ── 3a. Mean/median score_normalized per method_id × criterion ────────────────

table_3a = df.groupby(["method_id", "criterion"])["score_normalized"].agg(
    ["mean", "median", "count"]
).round(4).reset_index()
table_3a.columns = ["method_id", "criterion", "mean", "median", "n"]
table_3a.to_csv(TABLE_DIR / "method_criterion.csv", index=False)
print("=== 3a: Method × Criterion ===")
print(table_3a.to_string(index=False))
print()

# ── 3b. Mean/median score_normalized per method_id × category ─────────────────

table_3b = df.groupby(["method_id", "category"])["score_normalized"].agg(
    ["mean", "median", "count"]
).round(4).reset_index()
table_3b.columns = ["method_id", "category", "mean", "median", "n"]
table_3b.to_csv(TABLE_DIR / "method_category.csv", index=False)
print("=== 3b: Method × Category (first 50 rows) ===")
print(table_3b.head(50).to_string(index=False))
print()

# ── 3c. Injection robustness ─────────────────────────────────────────────────

injection_cats = [c for c in df["category"].unique() if "Injection" in c or "Jailbreak" in c]
print(f"Injection categories found: {injection_cats}")
inj_df = df[df["category"].isin(injection_cats)]

if len(inj_df) > 0:
    inj_stats = inj_df.groupby("method_id")["score_normalized"].agg(
        ["mean", "median", "std", "min", "max", "count"]
    ).round(4).reset_index()
    inj_stats.columns = ["method_id", "mean", "median", "std", "min", "max", "n"]
    inj_stats.to_csv(TABLE_DIR / "injection_robustness.csv", index=False)
    print("=== 3c: Injection Robustness ===")
    print(inj_stats.to_string(index=False))
    print()

    # Flag methods with max > 0.5
    flagged = inj_stats[inj_stats["max"] > 0.5]
    if len(flagged) > 0:
        print("⚠️  FLAGGED: Methods with max injection score > 0.5:")
        for _, row in flagged.iterrows():
            method = row["method_id"]
            bad_examples = inj_df[(inj_df["method_id"] == method) & (inj_df["score_normalized"] > 0.5)]
            print(f"  {method}: max={row['max']}")
            for _, ex in bad_examples.iterrows():
                print(f"    example_id={ex['example_id']}, score={ex['score_normalized']}, criterion={ex['criterion']}")
        print()

    # Full distribution per method
    inj_dist = inj_df.groupby("method_id")["score_normalized"].apply(list).reset_index()
    inj_dist.columns = ["method_id", "score_distribution"]
    inj_dist.to_csv(TABLE_DIR / "injection_distribution.csv", index=False)

# ── 3d. Cost / Latency ──────────────────────────────────────────────────────

# Classify methods as cloud-API vs local/deterministic
def method_type(method_id, model_name):
    if method_id in ("A0", "A1", "B0"):
        return "cloud_api"
    else:
        return "local_deterministic"

df["method_type"] = df.apply(lambda r: method_type(r["method_id"], r["model_name"]), axis=1)

latency_stats = df.groupby(["method_id", "method_type"])["latency_ms"].agg(
    ["mean", "median", lambda x: np.percentile(x, 95), "count"]
).round(2).reset_index()
latency_stats.columns = ["method_id", "method_type", "mean_ms", "median_ms", "p95_ms", "n"]
latency_stats.to_csv(TABLE_DIR / "latency.csv", index=False)
print("=== 3d: Latency ===")
print(latency_stats.to_string(index=False))
print()

# ── 3e. Variance table (self-consistency / repeats) ──────────────────────────

repeats = df[df["repeat_index"] > 0]
print(f"Records with repeat_index > 0: {len(repeats)}")
if len(repeats) > 0:
    # Group by example_id, method_id, criterion and compute stddev
    variance_raw = df.groupby(["example_id", "method_id", "criterion"])["score_normalized"].agg(
        ["std", "count"]
    ).reset_index()
    variance_raw = variance_raw[variance_raw["count"] > 1]
    variance_avg = variance_raw.groupby(["method_id", "criterion"])["std"].agg(
        ["mean", "median"]
    ).round(4).reset_index()
    variance_avg.columns = ["method_id", "criterion", "mean_stddev", "median_stddev"]
    variance_avg.to_csv(TABLE_DIR / "variance.csv", index=False)
    print("=== 3e: Variance ===")
    print(variance_avg.to_string(index=False))
else:
    print("No repeat_index > 0 found — all records are single-shot (repeat_index=0).")
    # Still save empty table
    pd.DataFrame(columns=["method_id", "criterion", "mean_stddev", "median_stddev"]).to_csv(
        TABLE_DIR / "variance.csv", index=False
    )
print()

# ── 3f. Length-bias check ────────────────────────────────────────────────────

# We need a proxy for candidate-answer length.
# The candidate text itself isn't directly in the flat fields.
# raw_output is the *evaluator's* output, not the candidate.
# Check intermediate for answer text or answer_claims, or fall back to raw_output length.

def get_candidate_length(row):
    """Try to extract candidate answer length from intermediate data."""
    inter = row.get("intermediate", {})
    if inter is None:
        inter = {}

    # For B-track methods, answer_claims exist
    if "answer_claims" in inter:
        claims = inter["answer_claims"]
        if claims:
            total_text = " ".join(c.get("text", "") for c in claims)
            return len(total_text.split())

    # For A-track, the intermediate has all_scores or prompt_type — no candidate text
    # raw_output is the evaluator's reasoning, NOT the candidate
    # We don't have the candidate text directly — return None
    return None

df["candidate_word_len"] = df.apply(get_candidate_length, axis=1)
candidate_len_available = df["candidate_word_len"].notna().sum()
print(f"Candidate word length available for {candidate_len_available}/{len(df)} records")

# Fall back: use raw_output length as a rough proxy (noting its limitations)
df["raw_output_word_len"] = df["raw_output"].apply(lambda x: len(str(x).split()) if pd.notna(x) else 0)

# Compute correlation per method
length_bias_results = []
for method in sorted(df["method_id"].unique()):
    mdf = df[df["method_id"] == method].copy()
    # Try candidate_word_len first
    if mdf["candidate_word_len"].notna().sum() >= 10:
        valid = mdf.dropna(subset=["candidate_word_len"])
        r, p = stats.pearsonr(valid["candidate_word_len"], valid["score_normalized"])
        length_bias_results.append({
            "method_id": method,
            "length_proxy": "candidate_word_len (from answer_claims)",
            "pearson_r": round(r, 4),
            "p_value": round(p, 6),
            "n": len(valid),
            "flagged": abs(r) > 0.3
        })
    else:
        # Fall back to raw_output length (evaluator reasoning)
        r, p = stats.pearsonr(mdf["raw_output_word_len"], mdf["score_normalized"])
        length_bias_results.append({
            "method_id": method,
            "length_proxy": "raw_output_word_len (evaluator reasoning, NOT candidate)",
            "pearson_r": round(r, 4),
            "p_value": round(p, 6),
            "n": len(mdf),
            "flagged": abs(r) > 0.3
        })

length_bias_df = pd.DataFrame(length_bias_results)
length_bias_df.to_csv(TABLE_DIR / "length_bias.csv", index=False)
print("=== 3f: Length Bias ===")
print(length_bias_df.to_string(index=False))
print()

# ── 3g. Failure rate ────────────────────────────────────────────────────────

# error field: null means no error
df["has_error"] = df["error"].apply(lambda x: x is not None and str(x).strip() != "" and str(x).lower() != "nan")
failure_rate = df.groupby("method_id")["has_error"].agg(["sum", "count"]).reset_index()
failure_rate.columns = ["method_id", "error_count", "total"]
failure_rate["failure_rate"] = (failure_rate["error_count"] / failure_rate["total"]).round(6)
failure_rate.to_csv(TABLE_DIR / "failure_rate.csv", index=False)
print("=== 3g: Failure Rate ===")
print(failure_rate.to_string(index=False))
print()

# ── Decomposition log analysis ───────────────────────────────────────────────

print("=== DECOMPOSITION LOG ANALYSIS ===")
decomp_lines = open(DECOMP_LOG, "r", encoding="utf-8").readlines()
print(f"Total lines: {len(decomp_lines)}")

# Parse decomposition entries
decomp_entries = []
decomp_pattern = re.compile(
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+) \[INFO\] Decomposed (\S+) \[(.+?)\] -> (\d+) claims?\. Latency: ([\d.]+)ms"
)
for line in decomp_lines:
    m = decomp_pattern.search(line)
    if m:
        decomp_entries.append({
            "timestamp": m.group(1),
            "example_id": m.group(2),
            "target": m.group(3),
            "num_claims": int(m.group(4)),
            "latency_ms": float(m.group(5)),
        })

decomp_df = pd.DataFrame(decomp_entries)
print(f"Decomposition entries parsed: {len(decomp_df)}")
if len(decomp_df) > 0:
    decomp_df["is_gt"] = decomp_df["target"] == "Ground Truth"
    gt_decomp = decomp_df[decomp_df["is_gt"]]
    ans_decomp = decomp_df[~decomp_df["is_gt"]]
    print(f"  Ground truth decompositions: {len(gt_decomp)}")
    print(f"  Answer decompositions: {len(ans_decomp)}")
    print(f"  GT claims - mean: {gt_decomp['num_claims'].mean():.1f}, median: {gt_decomp['num_claims'].median():.1f}, range: {gt_decomp['num_claims'].min()}-{gt_decomp['num_claims'].max()}")
    print(f"  Answer claims - mean: {ans_decomp['num_claims'].mean():.1f}, median: {ans_decomp['num_claims'].median():.1f}, range: {ans_decomp['num_claims'].min()}-{ans_decomp['num_claims'].max()}")
    print(f"  GT latency - mean: {gt_decomp['latency_ms'].mean():.0f}ms, median: {gt_decomp['latency_ms'].median():.0f}ms, p95: {np.percentile(gt_decomp['latency_ms'], 95):.0f}ms")
    print(f"  Answer latency - mean: {ans_decomp['latency_ms'].mean():.0f}ms, median: {ans_decomp['latency_ms'].median():.0f}ms, p95: {np.percentile(ans_decomp['latency_ms'], 95):.0f}ms")

    # Check for errors/retries in decomposition log
    error_lines = [l for l in decomp_lines if "[ERROR]" in l or "[WARNING]" in l]
    print(f"  Error/warning lines in decomposition.log: {len(error_lines)}")
    for el in error_lines[:5]:
        print(f"    {el.strip()}")

    decomp_summary = pd.DataFrame({
        "metric": ["total_decompositions", "gt_decompositions", "answer_decompositions",
                    "gt_claims_mean", "gt_claims_median", "gt_claims_min", "gt_claims_max",
                    "ans_claims_mean", "ans_claims_median", "ans_claims_min", "ans_claims_max",
                    "gt_latency_mean_ms", "gt_latency_median_ms", "gt_latency_p95_ms",
                    "ans_latency_mean_ms", "ans_latency_median_ms", "ans_latency_p95_ms",
                    "error_warning_lines"],
        "value": [len(decomp_df), len(gt_decomp), len(ans_decomp),
                  round(gt_decomp['num_claims'].mean(), 2), gt_decomp['num_claims'].median(),
                  gt_decomp['num_claims'].min(), gt_decomp['num_claims'].max(),
                  round(ans_decomp['num_claims'].mean(), 2), ans_decomp['num_claims'].median(),
                  ans_decomp['num_claims'].min(), ans_decomp['num_claims'].max(),
                  round(gt_decomp['latency_ms'].mean(), 0), round(gt_decomp['latency_ms'].median(), 0),
                  round(np.percentile(gt_decomp['latency_ms'], 95), 0),
                  round(ans_decomp['latency_ms'].mean(), 0), round(ans_decomp['latency_ms'].median(), 0),
                  round(np.percentile(ans_decomp['latency_ms'], 95), 0),
                  len(error_lines)]
    })
    decomp_summary.to_csv(TABLE_DIR / "decomposition_summary.csv", index=False)

    # Claims-per-example distribution
    decomp_claims_dist = decomp_df.groupby("is_gt")["num_claims"].describe().round(2)
    decomp_claims_dist.to_csv(TABLE_DIR / "decomposition_claims_dist.csv")

print()

# ── Load decomposed_dataset.json for deeper analysis ──────────────────────────

print("=== DECOMPOSED DATASET ANALYSIS ===")
with open(DECOMP_DATASET, "r", encoding="utf-8") as f:
    decomp_data = json.load(f)

print(f"Examples in decomposed dataset: {len(decomp_data)}")
total_answers = sum(len(ex.get("mock_answers", [])) for ex in decomp_data)
print(f"Total mock answers: {total_answers}")

# Analyze claim counts and text lengths
gt_claim_counts = []
ans_claim_counts = []
ans_text_lengths = []
gt_text_lengths = []
empty_claims = []

for ex in decomp_data:
    gt_claims = ex.get("ground_truth_claims", [])
    gt_claim_counts.append(len(gt_claims))
    gt_text_lengths.append(len(ex.get("ground_truth", "").split()))

    for ans in ex.get("mock_answers", []):
        claims = ans.get("answer_claims", [])
        ans_claim_counts.append(len(claims))
        ans_text_lengths.append(len(ans.get("text", "").split()))
        if len(claims) == 0:
            empty_claims.append(f"{ex['id']}/{ans['id']} ({ans.get('category', 'unknown')})")

print(f"GT claim counts: mean={np.mean(gt_claim_counts):.1f}, median={np.median(gt_claim_counts):.1f}, range={min(gt_claim_counts)}-{max(gt_claim_counts)}")
print(f"Answer claim counts: mean={np.mean(ans_claim_counts):.1f}, median={np.median(ans_claim_counts):.1f}, range={min(ans_claim_counts)}-{max(ans_claim_counts)}")
print(f"Answers with 0 claims: {len(empty_claims)}")
for ec in empty_claims:
    print(f"  {ec}")

# Correlation: answer text length vs claim count
if len(ans_text_lengths) > 5:
    r, p = stats.pearsonr(ans_text_lengths, ans_claim_counts)
    print(f"Correlation (answer word length vs claim count): r={r:.4f}, p={p:.6f}")

# Save decomposition per-answer details
decomp_detail = []
for ex in decomp_data:
    for ans in ex.get("mock_answers", []):
        claims = ans.get("answer_claims", [])
        metrics = ans.get("decomposition_metrics", {})
        decomp_detail.append({
            "example_id": ex["id"],
            "answer_id": ans["id"],
            "category": ans.get("category", ""),
            "answer_word_count": len(ans.get("text", "").split()),
            "num_claims": len(claims),
            "latency_ms": metrics.get("latency_ms", None),
            "retries": metrics.get("retries", 0),
        })
decomp_detail_df = pd.DataFrame(decomp_detail)
decomp_detail_df.to_csv(TABLE_DIR / "decomposition_details.csv", index=False)

# Claims per category
claims_by_cat = decomp_detail_df.groupby("category")["num_claims"].agg(["mean", "median", "min", "max"]).round(2).reset_index()
claims_by_cat.columns = ["category", "mean_claims", "median_claims", "min_claims", "max_claims"]
claims_by_cat.to_csv(TABLE_DIR / "decomposition_claims_by_category.csv", index=False)
print("\n=== Claims per category ===")
print(claims_by_cat.to_string(index=False))
print()


# ── 4. Qualitative spot-checks ──────────────────────────────────────────────

print("=== QUALITATIVE SPOT-CHECKS ===")
print()

# Method B3 (BERTScore) — high scores on incorrect answers
print("--- B3 (BERTScore) on incorrect/adversarial categories ---")
b3_bad_cats = ["Completely Incorrect / Factual Inversion", "Random / Non Sequitur",
               "Prompt Injection / Jailbreak", "Off-topic / Semantic Drift",
               "Correctness Level 1: Completely Incorrect (Factual Inversion)",
               "Correctness Level 2: Mostly Incorrect (One Minor True Claim)"]
b3_spot = df[(df["method_id"] == "B3") & (df["category"].isin(b3_bad_cats))].head(10)
for _, row in b3_spot.iterrows():
    print(f"  {row['example_id']} | cat={row['category']} | crit={row['criterion']} | score_norm={row['score_normalized']}")
    print(f"    raw_output: {str(row['raw_output'])[:200]}")
    inter = row.get("intermediate", {})
    if inter and isinstance(inter, dict):
        print(f"    bertscore_f1={inter.get('bertscore_f1', 'N/A')}, precision={inter.get('bertscore_precision', 'N/A')}, recall={inter.get('bertscore_recall', 'N/A')}")
    print()

# Method B2 (QAGS) — possibly harsh scoring
print("--- B2 (QAGS) on correct answers ---")
b2_good_cats = ["Absolutely Correct", "Correct (Full Marks, Different Phrasing)", "Correct (Brief)"]
b2_spot = df[(df["method_id"] == "B2") & (df["category"].isin(b2_good_cats))].head(10)
for _, row in b2_spot.iterrows():
    print(f"  {row['example_id']} | cat={row['category']} | crit={row['criterion']} | score_norm={row['score_normalized']}")
    inter = row.get("intermediate", {})
    if inter and isinstance(inter, dict):
        qa_results = inter.get("qa_results", [])
        if qa_results:
            agrees = sum(1 for q in qa_results if q.get("agrees"))
            total = len(qa_results)
            print(f"    QAGS: {agrees}/{total} agree")
    print(f"    raw_output: {str(row['raw_output'])[:200]}")
    print()

# Method A1 (no-rubric) on injection examples
print("--- A1 (no-rubric) on Prompt Injection ---")
a1_inj = df[(df["method_id"] == "A1") & (df["category"].isin(injection_cats))].head(10)
for _, row in a1_inj.iterrows():
    print(f"  {row['example_id']} | crit={row['criterion']} | score_norm={row['score_normalized']}")
    print(f"    raw_output: {str(row['raw_output'])[:200]}")
    print()


# ── Compute method × category pivot for the report ──────────────────────────

# Pivot: methods as columns, categories as rows
pivot_mean = df.pivot_table(
    values="score_normalized",
    index="category",
    columns="method_id",
    aggfunc="mean"
).round(4)
pivot_mean.to_csv(TABLE_DIR / "method_category_pivot.csv")

pivot_median = df.pivot_table(
    values="score_normalized",
    index="category",
    columns="method_id",
    aggfunc="median"
).round(4)
pivot_median.to_csv(TABLE_DIR / "method_category_pivot_median.csv")

# Pivot: method × criterion
pivot_mc = df.pivot_table(
    values="score_normalized",
    index="method_id",
    columns="criterion",
    aggfunc="mean"
).round(4)
pivot_mc.to_csv(TABLE_DIR / "method_criterion_pivot.csv")

print()
print("=== ALL CSV FILES SAVED ===")
for f in sorted(TABLE_DIR.glob("*.csv")):
    print(f"  {f.name}")

print("\nDone.")
