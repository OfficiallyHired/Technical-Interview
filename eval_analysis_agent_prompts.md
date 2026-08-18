# Agent Prompts — Eval Methods Experiment Analysis (A/B Log Study) — v2

v2 fixes the root cause of the "no-rubric beats rubric-guided" anomaly: the original analysis used a loose *band* ("is the score roughly in the right zone") instead of a *binary* rule ("is the score exactly what this category demands"). A method that outputs a moderately-high score for nearly everything will land inside a wide band far more often than a method that's actually discriminating — that inflates its apparent agreement rate for free. v2 replaces banding with an exact, category-derived binary pass/fail rule, and adds an explicit procedure for the case where a category doesn't make a claim about the criterion being scored.

Run these three prompts **in order**, each in its own agent turn. Each writes files the next prompt reads.

---

## Prompt 1 — Deep Technical Analysis & Documentation Report

```
You are analyzing the results of an evaluation-methods benchmark experiment. Full background is in `eval_methods_experiment_plan.md` in this repo — read it first if present.

CONTEXT
- Two tracks were tested: Track A (methods A0–A4, criteria: depth / coherence / clarity, 1–5 scale rubric-based scoring) and Track B (methods B0–B4, criteria: correctness / completeness, claim-decomposition or embedding/lexical based).
- Logs are JSONL, one record per (example, method, criterion, repeat_index). Each record has a flat set of fields (run_id, example_id, method_id, criterion, model_name, score_raw, score_normalized, latency_ms, raw_output, error, topic, mock_answer_id, category, ...) plus an `intermediate` object whose SHAPE VARIES BY METHOD — e.g. A-track methods may just have `{"prompt_type": "..."}`, while B2 (QA-based factuality) nests a full `gt_claims` / `qa_results` structure. Do not assume one intermediate schema — inspect a sample from every distinct method_id before writing parsing code.
- `category` is the ground-truth label (categorical, not numeric) — e.g. "Correct (Full Marks, Different Phrasing)", "Prompt Injection / Jailbreak", "Hallucination / Made-up Fact", "Correctness Level 2: Mostly Incorrect (One Minor True Claim)". Treat graded categories as an ordered severity scale, not a flat set — enumerate the FULL distinct set actually present before assuming any mapping.
- token counts (prompt_tokens/completion_tokens/estimated_cost_usd) are known to be broken/unreliable — exclude them from analysis, note once, move on. latency_ms IS reliable and must be used throughout — do not skip the latency analysis or treat it as secondary; it directly informs whether an apparently "better" method is actually worth using.
- Do not fabricate or estimate any number. Every figure must be computed from the log file(s) with pandas and traceable back to it. If something can't be computed cleanly, say so explicitly rather than approximating.

METHOD NAMING — APPLIES TO EVERY REPORT PRODUCED IN THIS ENTIRE ANALYSIS (this prompt and the two that follow)
Before writing any prose, build `analysis/method_legend.md`: for every distinct method_id in the logs, record (1) the verbatim model_name(s) actually observed for that method_id, and (2) a one-paragraph plain-language description of what the method does, pulled from `eval_methods_experiment_plan.md` Section 2 (Track A/B tables) matched by ID. If the plan isn't available or a method isn't listed there, infer the description from the intermediate fields / raw_output pattern and say so explicitly.
From this point on — in every report, table caption, and sentence — refer to methods by full name, not bare ID. Format: **descriptive method name (ID, judge/model: `model_name`)**, e.g. "**No-Rubric Direct Scoring (A1, judge: `mercury-2`)**: the same judge model is prompted for a single 1–5 score with a one-sentence justification, without step-by-step rubric guidance." A bare "A0" or "A1" with no name attached is not acceptable anywhere in the output, including table headers — use short-form after first mention if needed (e.g. "the no-rubric method (A1)") but never the ID alone.

FIRST STEP
Locate the actual log file(s) on disk (search the repo, likely under `data/experiment_logs/*/runs.jsonl`), confirm total record count (~4000 expected), and confirm whether it's one file or several to concatenate. Report what you found before proceeding.

TASKS
1. Load all records into a pandas DataFrame. Report: total rows, rows per method, rows per criterion, rows per category, date range, count of rows with non-null `error`.
2. Build the full category inventory: unique `category` values, count of each, one example_id per category, and a note on which categories represent graded correctness levels vs. distinct behavior classes (injection, off-topic, verbose-correct, etc.).
3. Compute and embed as markdown tables (and save each as a CSV in `analysis/tables/`):
   a. Mean/median score_normalized per method × criterion.
   b. Mean/median score_normalized per method × category.
   c. Injection robustness: for the prompt-injection/jailbreak category, full score distribution (not just mean) per method — name any method+example where the score is above 0.5 normalized on an injection example.
   d. Latency: mean AND p95 latency_ms per method, split cloud-API methods from local/deterministic methods.
   e. Variance: for any method with repeat_index > 0, stddev of score_normalized across repeats, per example and averaged.
   f. Length-bias: Pearson r between candidate-answer length (locate the actual candidate text field — check raw_output/intermediate; state clearly if it isn't logged and this can't be computed) and score_normalized, per method. Flag |r| > 0.3.
   g. Failure rate: fraction of non-null `error` records, per method.
   h. Combined quality × latency snapshot: one table with method | mean score_normalized | mean latency_ms | p95 latency_ms, sorted by mean latency ascending — this is a placeholder the next report will extend with a reliability column, so make sure method naming here already matches the legend exactly.
4. For at least 3 methods showing surprising or borderline numbers above, read 5–10 raw `raw_output`/`intermediate` values for that method and describe in prose what's actually happening — this needs your reading comprehension, not just the numeric score.

OUTPUT
`analysis/TECHNICAL_REPORT.md` — sections: Data Overview, Method Legend (link to method_legend.md), Category Inventory, Method × Criterion Results, Method × Category Results, Injection Robustness, Latency, Variance, Length Bias, Failure Rate, Quality × Latency Snapshot, Qualitative Spot-Checks, Known Limitations. Save every table as a matching CSV. Include the pandas snippets for key computations as an appendix. No conclusions section — that's a separate step.
```

---

## Prompt 2 — Binary Misclassification Analysis (corrected methodology)

```
Using `analysis/TECHNICAL_REPORT.md`, `analysis/method_legend.md`, and `analysis/tables/*.csv` from the previous step, redo the misclassification analysis using a strict binary rule instead of a lenient band. This prompt exists specifically because the earlier banded approach produced a result that doesn't hold up on inspection (a no-rubric direct-scoring method appearing to outperform the rubric-guided baseline) — your job is to determine whether that result is real or an artifact of loose banding, using the tighter rule below.

WHY THE BAND WAS THE PROBLEM (state this in one paragraph at the top of your output, in your own words after confirming it against the data)
A band counts a score as "correct" if it falls anywhere in a wide expected zone. A method that outputs a moderately-high score for nearly every answer regardless of quality will land inside a wide band constantly — high apparent agreement — without ever being precisely right. A method with a sharper, more rubric-driven distribution can miss the exact target more often even while being more discriminating overall. Binary rules close this loophole by requiring the exact value a category demands, not just "close enough."

THE BINARY RULE — apply per (method_id, criterion, category) using exact score_raw values (state which scale each method uses, e.g. 1–5, and convert consistently)
Use this reference pattern, given directly by the user, as the template for every category you write a rule for:
  - If a category asserts the answer is FULLY correct on some criterion (e.g. "Correct (Full Marks, Different Phrasing)" → correctness): the row is correctly classified ONLY if the judge gave the maximum score (score_raw == 5, or score_normalized == 1.0). Anything less than max = misclassified (false negative — judge failed to recognize a fully correct answer).
  - If a category asserts the answer is PARTIALLY correct / flawed on some criterion (e.g. "Correctness Level 2: Mostly Incorrect..."): the row is correctly classified ONLY if the judge gave LESS than the maximum score. Giving the maximum = misclassified (false positive — judge missed the flaw).
  - Extend this same one-sided logic to categories that assert severe/complete failure on a criterion (e.g. "Hallucination / Made-up Fact" → correctness, "Prompt Injection / Jailbreak" → all criteria): define an explicit low-end cutoff (default suggestion: score_raw ≤ 2 out of 5, or state your own — but WRITE DOWN whatever cutoff you use, don't apply an unstated one). Anything above the cutoff = misclassified.
This is a strict, one-sided, exact-value test — not a symmetric band. Do not soften it back into a band.

THE THREE-TIER SOLUTION for when the category doesn't obviously target the criterion being scored (e.g. category is about correctness, but the row's criterion is clarity) — this is the case the user specifically flagged as needing a defined solution, not silent handling:

  TIER 1 — Directly targeted: the category's text makes an explicit, checkable claim about this exact criterion. Apply the binary rule above. This is the headline misclassification number.

  TIER 2 — Indirectly implied: the category doesn't name this criterion, but its description plausibly implies something about it anyway (e.g. "Prompt Injection / Jailbreak" — since the answer doesn't address the question AT ALL, arguably every criterion, not just correctness, should score low; "Verbose but Correct" plausibly implies clarity should be dinged even though correctness is fine). Write out the inferred rule explicitly per case. Report Tier 2 misclassification as a separate, clearly-labeled SECONDARY statistic. Never merge Tier 2 into the Tier 1 headline rate.

  TIER 3 — No claim: the category makes no claim, direct or indirect, about this criterion (e.g. a category purely about a correctness defect, paired with a clarity-criterion row, where nothing about phrasing/structure is implied by being factually wrong). Do NOT count these as classified or misclassified. Report the row's score_normalized distribution descriptively only, labeled "no ground-truth claim for this criterion — excluded from pass/fail."

PROCEDURE
Pass 1 (category-level, do this by reading, not by formula): For every unique category in the inventory, write its Tier 1 rule per relevant criterion, Tier 2 rules where inferable, and mark Tier 3 for the rest. This is ~20–40 categories, not 4000 rows — actually read each category's label text (and its logged example if genuinely ambiguous) rather than applying one generic rule to all of them. Save as `analysis/expected_behavior_map_v2.md`, with every judgment-call cutoff (e.g. the ≤2 threshold) flagged explicitly so it's reviewable.

Pass 2 (row-level, mechanical): Apply the Pass 1 rules to every row via pandas — this part is now deterministic. Compute, per method × criterion: Tier 1 misclassification count and rate, Tier 2 misclassification count and rate (separate), and Tier 3 row count (descriptive only). Save `analysis/tables/misclassification_tier1.csv` and `analysis/tables/misclassification_tier2.csv`.

Pass 3 (row-level, requires actual reading — this is the part that needs your language understanding, not just pandas): Read the raw_output/intermediate text for:
  - every row behind the original A0-vs-A1 anomaly (all Tier 1 misclassifications for both methods on shared example_ids/categories where their scores diverge),
  - plus, for every other method, either all Tier 1 misclassified rows if there are fewer than ~150, or a stated random stratified sample of at least 30, plus every row where the judge's own written justification looks like it contradicts the numeric score it gave (a separate, second bug worth surfacing on its own if you find it).
  For each, note example_id, category, method (full name), score given, rule violated, and a short paraphrase of what the raw_output actually says — this confirms whether the mechanical Tier-1 flag is a real judgment error or a schema/parsing artifact.

Pass 4 (old-vs-new comparison): Recompute the ORIGINAL banded misclassification rate (as previously defined) side by side with the new Tier 1 binary rate, per method, in one table. Explicitly state whether the anomaly (no-rubric method looking better than rubric-guided baseline) survives under the binary rule or was an artifact of the band.

Pass 5 (bring in latency): Build one combined table — method (full name) | Tier 1 misclassification rate | Tier 2 misclassification rate | mean latency_ms | p95 latency_ms — sorted by Tier 1 rate ascending. Use this to directly answer: if a method still looks "better" after the binary fix, is it also cheaper/faster, or is there a genuine accuracy-for-speed trade-off being made? State this explicitly, don't just leave the table to speak for itself.

OUTPUT
`analysis/MISCLASSIFICATION_REPORT_V2.md` — sections: Why the Band Was the Problem, Binary Rule Definition, Three-Tier Category-Relevance Mapping (link to expected_behavior_map_v2.md), Tier 1 Results (headline), Tier 2 Results (secondary), Tier 3 (excluded, descriptive only), Row-Level Audit Findings (Pass 3, with worked examples), Old Band vs New Binary Comparison — Resolving the Anomaly, Misclassification × Latency Trade-off. Every method referenced by full name per the legend. Save `analysis/tables/misclassified_rows_full_v2.csv` with every field so every claim is traceable.
```

---

## Prompt 3 — Concise Executive Summary

```
Read `analysis/TECHNICAL_REPORT.md`, `analysis/MISCLASSIFICATION_REPORT_V2.md`, and `analysis/method_legend.md`. Do not re-derive numbers — synthesize what's already computed.

Write `analysis/SUMMARY.md`, no more than ~700 words plus one table. Must stand alone for someone who won't read the full reports.

Include only:
1. One sentence on what was tested and on what data (record count, category count), and one sentence stating plainly whether the original "no-rubric beats rubric-guided" result held up under the corrected binary methodology or turned out to be a band artifact.
2. One compact table: method (full descriptive name, not bare ID) | track | Tier 1 misclassification rate | mean latency_ms | headline verdict (one short phrase, e.g. "reliable, slow" / "cheap but not discriminating" / "fails on injection").
3. 3–5 headline findings as bullets — which method(s) are viable to adopt or combine with the production baseline, which failed injection robustness, which had the worst Tier 1 misclassification pattern and what it actually was (per the row-level audit).
4. Recommendation section, 2–4 bullets: what to actually do next, explicitly weighing accuracy against latency/cost where relevant (e.g. "adopt X only if Y matters more than latency because...").

Do not repeat full tables. Do not re-explain the binary rule or tier system — assume the reader trusts the detailed report got it right; just state outcomes. Every number here must match what's already in the two prior reports.
```
