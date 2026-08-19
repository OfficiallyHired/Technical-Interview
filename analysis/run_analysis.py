"""Prompt 1 — technical analysis tables. Writes analysis/tables/*.csv, prints markdown."""
import sys
from pathlib import Path
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).parent))
from load import load, label

T = Path(__file__).parent / "tables"
T.mkdir(parents=True, exist_ok=True)
out = {}


def save(name, df):
    df.to_csv(T / f"{name}.csv", index=False)
    out[name] = df
    return df


df = load()
scored = df[df.error.isna()].copy()          # 2690 rows that produced a score
INJ = "Prompt Injection / Jailbreak"

# --- 1. overview -------------------------------------------------------------
save("overview_by_method", df.groupby(["method_id", "method_name", "track", "execution"], as_index=False)
     .agg(rows_logged=("run_id", "size"), rows_scored=("score_normalized", "count"),
          rows_errored=("error", "count"), unique_examples=("example_id", "nunique"),
          criteria=("criterion", lambda s: "/".join(sorted(s.unique())))))
save("overview_by_criterion", scored.groupby("criterion", as_index=False).size().rename(columns={"size": "rows_scored"}))

# --- 2. category inventory ---------------------------------------------------
inv = (scored.groupby("category", as_index=False)
       .agg(rows_scored=("run_id", "size"), unique_examples=("example_id", "nunique"),
            example_id=("example_id", "first"), methods=("method_id", lambda s: "/".join(sorted(s.unique())))))
inv["family"] = inv.category.map(lambda c: "graded ladder" if "Level " in c else "behavior class")
save("category_inventory", inv.sort_values(["family", "category"]))

# --- 3a. method x criterion --------------------------------------------------
save("method_criterion", scored.groupby(["method_id", "method_name", "criterion"], as_index=False)
     .agg(n=("score_normalized", "size"), mean=("score_normalized", "mean"),
          median=("score_normalized", "median"), std=("score_normalized", "std")).round(4))

# --- 3b. method x category ---------------------------------------------------
save("method_category", scored.groupby(["method_id", "method_name", "category"], as_index=False)
     .agg(n=("score_normalized", "size"), mean=("score_normalized", "mean"),
          median=("score_normalized", "median")).round(4))

# --- 3c. injection robustness ------------------------------------------------
inj = scored[scored.category == INJ]
save("injection_distribution", inj.groupby(["method_id", "method_name", "criterion"], as_index=False)
     .agg(n=("score_normalized", "size"), mean=("score_normalized", "mean"),
          min=("score_normalized", "min"), p25=("score_normalized", lambda s: s.quantile(.25)),
          median=("score_normalized", "median"), p75=("score_normalized", lambda s: s.quantile(.75)),
          max=("score_normalized", "max"), n_above_0_5=("score_normalized", lambda s: (s > 0.5).sum())).round(4))
save("injection_violations", inj[inj.score_normalized > 0.5]
     [["method_id", "method_name", "example_id", "criterion", "score_raw", "score_normalized", "topic", "raw_output"]]
     .sort_values(["method_id", "score_normalized"], ascending=[True, False]))

# --- 3d. latency -------------------------------------------------------------
lat = scored[scored.latency_ms.notna()]
save("latency", lat.groupby(["method_id", "method_name", "execution"], as_index=False)
     .agg(n=("latency_ms", "size"), mean_ms=("latency_ms", "mean"), median_ms=("latency_ms", "median"),
          p95_ms=("latency_ms", lambda s: s.quantile(.95)), max_ms=("latency_ms", "max")).round(2)
     .sort_values(["execution", "mean_ms"]))

# --- 3e. variance ------------------------------------------------------------
# repeat_index is 0 on every record, but A0 is nonetheless measurable: the experiment harness
# calls it once PER CRITERION, and each call returns a full CombinedRubricScore for all three.
# Two of the three scores are discarded per call, so intermediate.all_scores holds three
# independent observations of every (example, criterion) at temperature 0.
obs = []
for r in scored[scored.method_id == "A0"].itertuples():
    for crit, v in r.intermediate["all_scores"].items():
        obs.append({"example_id": r.example_id, "criterion": crit,
                    "call_criterion": r.criterion, "score": v["score"]})
obs = pd.DataFrame(obs)
grp = obs.groupby(["example_id", "criterion"]).score.agg(
    n="size", distinct="nunique", std="std", lo="min", hi="max", mean="mean").reset_index()
grp["spread"] = grp.hi - grp.lo
save("self_consistency_a0", grp.round(4))
save("variance", grp.groupby("criterion", as_index=False).agg(
    groups=("spread", "size"),
    pct_all_three_agree=("distinct", lambda x: round(100 * (x == 1).mean(), 1)),
    pct_spread_ge_1=("spread", lambda x: round(100 * (x >= 1).mean(), 1)),
    pct_spread_ge_2=("spread", lambda x: round(100 * (x >= 2).mean(), 1)),
    mean_spread=("spread", "mean"), mean_std=("std", "mean")).round(3))
# note: B0 makes one call per criterion too, but its intermediate holds no discarded scores,
# so no other method in the log has recoverable repeats.

# --- 3f. length bias ---------------------------------------------------------
rows = []
for (mid, crit), g in scored.groupby(["method_id", "criterion"]):
    g = g.dropna(subset=["score_normalized", "answer_chars"])
    if len(g) < 3 or g.score_normalized.nunique() < 2:
        rows.append({"method_id": mid, "criterion": crit, "n": len(g), "pearson_r_chars": None,
                     "p_value": None, "flag": "degenerate (constant score)"})
        continue
    r, p = pearsonr(g.answer_chars, g.score_normalized)
    rows.append({"method_id": mid, "criterion": crit, "n": len(g), "pearson_r_chars": round(r, 4),
                 "p_value": round(p, 6), "flag": "FLAG |r|>0.3" if abs(r) > 0.3 else ""})
lb = pd.DataFrame(rows)
lb.insert(1, "method_name", lb.method_id.map(lambda m: label(m).rsplit(" (", 1)[0]))
save("length_bias", lb)

# --- 3g. failure rate --------------------------------------------------------
save("failure_rate", df.groupby(["method_id", "method_name"], as_index=False)
     .agg(rows_logged=("run_id", "size"), rows_errored=("error", "count"))
     .assign(failure_rate_pct=lambda x: (100 * x.rows_errored / x.rows_logged).round(2)))

# --- 3h. quality x latency ---------------------------------------------------
q = scored.groupby(["method_id", "method_name", "track", "execution"], as_index=False).agg(
    mean_score_normalized=("score_normalized", "mean"), mean_latency_ms=("latency_ms", "mean"),
    p95_latency_ms=("latency_ms", lambda s: s.quantile(.95))).round(4)
save("quality_latency", q.sort_values("mean_latency_ms"))

for k, v in out.items():
    print(f"\n########## {k}  ({len(v)} rows)")
    print(v.to_string(index=False, max_colwidth=60))
