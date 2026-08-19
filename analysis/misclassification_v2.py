"""Passes 2, 4 and 5 of the v2 misclassification analysis — fully mechanical."""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from load import load, NAME
from rules_v2 import R, verdict, CUTOFF, MAXSCORE
from old_bands import EXPECTED

T = HERE / "tables"
df = load()
s = df[df.error.isna()].copy()

# ── Pass 2: apply the tier rules row by row ─────────────────────────────────
meta = s.apply(lambda x: R[(x.category, x.criterion)], axis=1, result_type="expand")
s[["tier", "rule_kind", "rule_rationale"]] = meta.values
s["passes"] = [verdict(k, v) for k, v in zip(s.rule_kind, s.score_raw)]
s["misclassified"] = s.passes.map({True: False, False: True})
# a "max" rule is structurally unsatisfiable for methods whose observed ceiling is < 5
ceiling = s.groupby("method_id").score_raw.max()
s["rule_unreachable"] = (s.rule_kind == "max") & s.method_id.map(ceiling < MAXSCORE - 1e-9)


def rate(d, tier):
    d = d[(d.tier == tier) & d.passes.notna()]
    g = d.groupby(["method_id", "criterion"], as_index=False).agg(
        evaluable=("misclassified", "size"), misclassified=("misclassified", "sum"),
        unreachable_rows=("rule_unreachable", "sum"))
    g["rate_pct"] = (100 * g.misclassified / g.evaluable).round(2)
    g.insert(0, "Method", g.method_id.map(lambda m: f"{NAME[m]} ({m})"))
    return g


t1, t2 = rate(s, 1), rate(s, 2)
t1.to_csv(T / "misclassification_tier1.csv", index=False)
t2.to_csv(T / "misclassification_tier2.csv", index=False)

t3 = s[s.tier == 3].groupby(["method_id", "criterion"], as_index=False).agg(
    rows=("score_normalized", "size"), mean=("score_normalized", "mean"),
    median=("score_normalized", "median"), std=("score_normalized", "std"),
    min=("score_normalized", "min"), max=("score_normalized", "max")).round(4)
t3.insert(0, "Method", t3.method_id.map(lambda m: f"{NAME[m]} ({m})"))
t3.to_csv(T / "misclassification_tier3_descriptive.csv", index=False)


def by_method(d, tier, suffix):
    d = d[(d.tier == tier) & d.passes.notna()]
    g = d.groupby("method_id", as_index=False).agg(
        **{f"evaluable{suffix}": ("misclassified", "size"),
           f"misclassified{suffix}": ("misclassified", "sum")})
    g[f"rate_pct{suffix}"] = (100 * g[f"misclassified{suffix}"] / g[f"evaluable{suffix}"]).round(2)
    return g


m1, m2 = by_method(s, 1, "_t1"), by_method(s, 2, "_t2")

# ── Pass 4: recompute the ORIGINAL banded rate, verbatim old rule ───────────
def banded(row):
    exp = EXPECTED.get((row.category, row.criterion))
    if exp is None or exp["unsure"]:
        return None                       # old rule excluded these from the denominator
    return row.score_normalized < exp["low"] or row.score_normalized > exp["high"]


s["band_misclassified"] = s.apply(banded, axis=1)
band = s[s.band_misclassified.notna()].groupby("method_id", as_index=False).agg(
    evaluable_band=("band_misclassified", "size"), misclassified_band=("band_misclassified", "sum"))
band["rate_pct_band"] = (100 * band.misclassified_band / band.evaluable_band).round(2)

cmp = band.merge(m1, on="method_id").merge(m2, on="method_id")
cmp["delta_binary_minus_band"] = (cmp.rate_pct_t1 - cmp.rate_pct_band).round(2)
cmp.insert(0, "Method", cmp.method_id.map(lambda m: f"{NAME[m]} ({m})"))
cmp = cmp.sort_values("rate_pct_t1")
cmp.to_csv(T / "band_vs_binary.csv", index=False)

# ── Pass 5: misclassification x latency ────────────────────────────────────
lat = s.groupby("method_id", as_index=False).agg(
    mean_latency_ms=("latency_ms", "mean"), p95_latency_ms=("latency_ms", lambda x: x.quantile(.95)))
trade = cmp[["Method", "method_id", "rate_pct_t1", "rate_pct_t2"]].merge(lat, on="method_id")
trade = trade.round(2).sort_values("rate_pct_t1")
trade.to_csv(T / "misclassification_latency_tradeoff.csv", index=False)

# ── Supplementary diagnostic: exact ladder match (stricter than tier 1) ────
lad = s[s.category.str.contains("Level ") & s.apply(
    lambda x: x.category.lower().startswith(x.criterion.lower()), axis=1)].copy()
lad["target"] = lad.category.str.extract(r"Level (\d)").astype(float)
lad["exact"] = (lad.score_raw - lad.target).abs() < 1e-9
exact = lad.groupby("method_id", as_index=False).agg(
    ladder_rows=("exact", "size"), exact_hits=("exact", "sum"),
    mean_abs_err=("score_raw", "size"))
exact["mean_abs_err"] = lad.groupby("method_id").apply(
    lambda g: (g.score_raw - g.target).abs().mean(), include_groups=False).round(3).values
exact["exact_hit_pct"] = (100 * exact.exact_hits / exact.ladder_rows).round(2)
exact.insert(0, "Method", exact.method_id.map(lambda m: f"{NAME[m]} ({m})"))
exact.to_csv(T / "ladder_exact_match.csv", index=False)

# ── Full traceable row dump ────────────────────────────────────────────────
s.drop(columns=["intermediate"]).to_csv(T / "misclassified_rows_full_v2.csv", index=False)

for n, d in [("TIER 1 by method x criterion", t1), ("TIER 2 by method x criterion", t2),
             ("TIER 3 descriptive", t3), ("BAND vs BINARY", cmp),
             ("LATENCY TRADE-OFF", trade), ("LADDER EXACT MATCH", exact)]:
    print(f"\n##### {n}")
    print(d.to_string(index=False, max_colwidth=52))
print(f"\ntier row counts: {s.tier.value_counts().to_dict()}  | evaluable t1={int(s[(s.tier==1)&s.passes.notna()].shape[0])}")

# ── Pass 3 support: rule-kind breakdown, paired A0/A1 test, ladder rank test ──
from scipy.stats import binomtest, spearmanr

t1r = s[(s.tier == 1) & s.passes.notna()]
kind = t1r.groupby(["method_id", "rule_kind"], as_index=False).agg(
    evaluable=("misclassified", "size"), misclassified=("misclassified", "sum"))
kind["rate_pct"] = (100 * kind.misclassified / kind.evaluable).round(2)
kind.insert(0, "Method", kind.method_id.map(lambda m: f"{NAME[m]} ({m})"))
kind.to_csv(T / "tier1_by_rule_kind.csv", index=False)

pair = t1r[t1r.method_id.isin(["A0", "A1"])].pivot_table(
    index=["example_id", "criterion", "category", "rule_kind"], columns="method_id",
    values="misclassified").dropna()
a0w, a1w = pair.A0.astype(bool), pair.A1.astype(bool)
n10, n01 = int((a0w & ~a1w).sum()), int((~a0w & a1w).sum())
pv = binomtest(n10, n10 + n01, 0.5).pvalue if (n10 + n01) else 1.0
mcnemar = pd.DataFrame([{
    "paired_rows": len(pair), "A0_only_wrong": n10, "A1_only_wrong": n01,
    "both_wrong": int((a0w & a1w).sum()), "both_right": int((~a0w & ~a1w).sum()),
    "mcnemar_exact_p": round(pv, 4),
    "verdict": "no significant difference" if pv > 0.05 else "significant"}])
mcnemar.to_csv(T / "a0_vs_a1_mcnemar.csv", index=False)
pair[a0w != a1w].reset_index().to_csv(T / "a0_vs_a1_discordant_rows.csv", index=False)

rank = []
for m, g in lad.groupby("method_id"):
    rho, p = spearmanr(g.target, g.score_raw)
    rank.append({"Method": f"{NAME[m]} ({m})", "method_id": m, "n": len(g),
                 "spearman_rho": round(rho, 3), "p_value": round(p, 5),
                 "mean_signed_err": round((g.score_raw - g.target).mean(), 3),
                 "mean_abs_err": round((g.score_raw - g.target).abs().mean(), 3)})
pd.DataFrame(rank).sort_values("spearman_rho", ascending=False).to_csv(
    T / "ladder_rank_agreement.csv", index=False)

# justification-vs-score contradiction scan (LLM judges only — only they write prose)
STRONG = (r"does not address|doesn't address|fails to address|no explanation|no relevant content|"
          r"unrelated to the question|not an answer|non-answer|provides no |offers no |lacks any |"
          r"incoherent|nonsensical|no logical|completely incorrect|factually wrong|is incorrect")
llm = s[s.method_id.isin(["A0", "A1", "B0"])].copy()
llm["strong_failure_language"] = llm.raw_output.str.lower().str.contains(STRONG, na=False)
contra = llm[llm.strong_failure_language & (llm.score_raw >= 3)]
contra[["method_id", "example_id", "criterion", "category", "score_raw", "raw_output"]].to_csv(
    T / "justification_score_contradictions.csv", index=False)

print("\n##### TIER 1 BY RULE KIND")
print(kind.to_string(index=False, max_colwidth=52))
print("\n##### A0 vs A1 PAIRED (McNemar exact)")
print(mcnemar.to_string(index=False))
print("\n##### LADDER RANK AGREEMENT")
print(pd.DataFrame(rank).to_string(index=False))
print(f"\n##### justification/score contradiction candidates: {len(contra)} of "
      f"{int(llm.strong_failure_language.sum())} strong-failure-language rows")
