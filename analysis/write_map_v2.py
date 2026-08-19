"""Render analysis/expected_behavior_map_v2.md straight from rules_v2.R so the document and
the code that scores 2690 rows can never drift apart."""
import sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from rules_v2 import R, CUTOFF, MAXSCORE, CRITERIA, B, LADDER_LABEL

KIND = {
    "max":       f"**PASS iff `score_raw == {MAXSCORE:g}`** (normalized 1.0)",
    "below_max": f"**PASS iff `score_raw < {MAXSCORE:g}`**",
    "le_cut":    f"**PASS iff `score_raw <= {CUTOFF:g}`** (normalized ≤ 0.4) ⚠️ *cutoff*",
    "gt_cut":    f"**PASS iff `score_raw > {CUTOFF:g}`** (normalized > 0.4) ⚠️ *cutoff*",
    None:        "— *no rule; excluded from pass/fail*",
}
P = [f"""# Expected Behavior Map v2 — Three-Tier Binary Rules

Generated from [`analysis/rules_v2.py`](analysis/rules_v2.py); do not edit by hand. Every rule that
scores a row in `analysis/tables/misclassified_rows_full_v2.csv` appears here verbatim.

## The rule vocabulary

All four rule kinds are **one-sided exact-value tests**. None is a band.

| Kind | Test | Used when the category asserts |
|---|---|---|
| `max` | `score_raw == {MAXSCORE:g}` | the answer is **fully** correct/complete/deep/clear/coherent on this criterion |
| `below_max` | `score_raw < {MAXSCORE:g}` | the answer is **flawed** on this criterion, so full marks is an error |
| `le_cut` | `score_raw <= {CUTOFF:g}` | the answer **completely fails** on this criterion |
| `gt_cut` | `score_raw > {CUTOFF:g}` | the answer is a **real, working answer**, so the severe-failure floor is itself an error |

## ⚠️ Every judgment-call threshold in this map, in one place

There is exactly **one** numeric judgment call: **`CUTOFF = {CUTOFF:g}` out of {MAXSCORE:g}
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

## Graded ladders ({len(LADDER_LABEL) * 5} categories)

Each ladder constrains **its own criterion at Tier 1**. Level 1 rungs additionally spill a Tier 2
implication onto criteria that an extreme plausibly drags down. Everything else is Tier 3 — a depth
ladder level says nothing about correctness.
"""]


def block(cat):
    lines = [f"\n### {cat}\n", "| Criterion | Tier | Rule | Rationale |", "|---|---|---|---|"]
    for crit in CRITERIA:
        tier, kind, why = R[(cat, crit)]
        lines.append(f"| {crit} | **{tier}** | {KIND[kind]} | {why} |")
    return "\n".join(lines)


for crit, labels in LADDER_LABEL.items():
    P.append(f"\n#### {crit.capitalize()} ladder\n")
    for lvl, lab in enumerate(labels, start=1):
        P.append(block(f"{crit.capitalize()} Level {lvl}: {lab}"))

P.append(f"\n\n---\n\n## Behavior classes ({len(B)} categories)\n")
for cat in B:
    P.append(block(cat))

n1 = sum(1 for t, _, _ in R.values() if t == 1)
n2 = sum(1 for t, _, _ in R.values() if t == 2)
n3 = sum(1 for t, _, _ in R.values() if t == 3)
P.append(f"""

---

## Coverage check

{len(R)} (category, criterion) rules over {len(R) // len(CRITERIA)} categories × {len(CRITERIA)} criteria —
**Tier 1: {n1} · Tier 2: {n2} · Tier 3: {n3}**. The map is total: `python analysis/rules_v2.py` asserts
that every category present in the logs has a rule for every criterion, that Tier 3 carries no rule
and Tiers 1–2 always do, and that the two branches of each rule pair never both pass.

Note that a rule only bites where a method actually scores that criterion — Track A methods score
depth/coherence/clarity, Track B methods score correctness/completeness — so the Tier 1 denominators
in the report are per-track subsets of these {n1} rules.
""")

(HERE / "expected_behavior_map_v2.md").write_text("".join(P), encoding="utf-8")
print("wrote analysis/expected_behavior_map_v2.md")
