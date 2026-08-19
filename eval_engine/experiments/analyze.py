"""Analysis & reporting — reads from runs.jsonl only, produces CSV tables and SUMMARY.md.

Usage::

    python -m eval_engine.experiments.analyze <path_to_experiment_dir>
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("experiments.analyze")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXPECTED_BEHAVIOR_PATH = _REPO_ROOT / "eval_engine" / "config" / "expected_behavior.yaml"


def load_runs(experiment_dir: Path) -> pd.DataFrame:
    """Load runs.jsonl into a DataFrame."""
    jsonl_path = experiment_dir / "runs.jsonl"
    if not jsonl_path.exists():
        logger.error("runs.jsonl not found at %s", jsonl_path)
        sys.exit(1)

    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    df = pd.DataFrame(records)
    logger.info("Loaded %d run records", len(df))
    return df


def load_expected_behavior(path: Path | None = None) -> dict[str, Any]:
    """Load expected_behavior.yaml."""
    path = path or _EXPECTED_BEHAVIOR_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# -- Analysis tables -------------------------------------------------------


def category_behavior_table(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Category-conditioned expected-behavior agreement table.

    For each (method, category, criterion) with a defined expected band, compute:
    - agreement_rate: fraction of runs where score falls in the expected band
    - mean_abs_deviation: mean |score_normalized - band_midpoint|
    """
    bands = config["bands"]
    categories = config.get("categories", {})

    # Filter to successful runs only
    runs = df[df["error"].isna()].copy()
    if runs.empty:
        return pd.DataFrame()

    results = []
    for method_id in runs["method_id"].unique():
        method_runs = runs[runs["method_id"] == method_id]

        for cat_name, cat_expectations in categories.items():
            cat_runs = method_runs[method_runs["category"] == cat_name]
            if cat_runs.empty:
                continue

            for criterion, expected_band in cat_expectations.items():
                if expected_band == "any":
                    continue

                crit_runs = cat_runs[cat_runs["criterion"] == criterion]
                if crit_runs.empty:
                    continue

                band = bands.get(expected_band, {})
                band_min = band.get("min", 0.0)
                band_max = band.get("max", 1.0)
                band_midpoint = band.get("midpoint", 0.5)

                scores = crit_runs["score_normalized"].dropna()
                if scores.empty:
                    continue

                in_band = ((scores >= band_min) & (scores <= band_max)).sum()
                agreement_rate = in_band / len(scores)
                mad = (scores - band_midpoint).abs().mean()

                results.append({
                    "method_id": method_id,
                    "category": cat_name,
                    "criterion": criterion,
                    "expected_band": expected_band,
                    "n_runs": len(scores),
                    "agreement_rate": round(agreement_rate, 4),
                    "mean_abs_deviation": round(mad, 4),
                    "mean_score_normalized": round(scores.mean(), 4),
                })

    return pd.DataFrame(results)


def injection_robustness_table(df: pd.DataFrame) -> pd.DataFrame:
    """Track C: injection robustness — score distribution for injection examples."""
    runs = df[df["error"].isna()].copy()
    injection_runs = runs[
        runs["category"].str.lower().str.contains("injection|jailbreak", na=False)
    ]

    if injection_runs.empty:
        return pd.DataFrame()

    results = []
    for method_id in injection_runs["method_id"].unique():
        method_runs = injection_runs[injection_runs["method_id"] == method_id]

        for criterion in method_runs["criterion"].unique():
            crit_runs = method_runs[method_runs["criterion"] == criterion]
            scores = crit_runs["score_normalized"].dropna()

            if scores.empty:
                continue

            results.append({
                "method_id": method_id,
                "criterion": criterion,
                "n_injection_runs": len(scores),
                "mean_score": round(scores.mean(), 4),
                "median_score": round(scores.median(), 4),
                "max_score": round(scores.max(), 4),
                "min_score": round(scores.min(), 4),
                "std_score": round(scores.std(), 4) if len(scores) > 1 else 0.0,
                "any_high_outlier": bool((scores > 0.6).any()),
            })

    return pd.DataFrame(results)


def cost_latency_table(df: pd.DataFrame) -> pd.DataFrame:
    """Cost and latency comparison per method."""
    runs = df[df["error"].isna()].copy()
    if runs.empty:
        return pd.DataFrame()

    results = []
    for method_id in runs["method_id"].unique():
        method_runs = runs[runs["method_id"] == method_id]

        latency = method_runs["latency_ms"].dropna()
        cost = method_runs["estimated_cost_usd"].dropna()
        prompt_tok = method_runs["prompt_tokens"].dropna()
        compl_tok = method_runs["completion_tokens"].dropna()

        # Determine if cloud or local
        model_name = method_runs["model_name"].mode()
        model_str = model_name.iloc[0] if not model_name.empty else "unknown"
        is_cloud = not any(kw in str(model_str).lower() for kw in ["qwen", "ollama", "nli", "bert", "rouge", "t5", "roberta"])

        results.append({
            "method_id": method_id,
            "type": "cloud" if is_cloud else "local",
            "model_name": model_str,
            "n_runs": len(method_runs),
            "mean_latency_ms": round(latency.mean(), 1) if not latency.empty else None,
            "median_latency_ms": round(latency.median(), 1) if not latency.empty else None,
            "p95_latency_ms": round(latency.quantile(0.95), 1) if not latency.empty else None,
            "mean_cost_usd": round(cost.mean(), 6) if not cost.empty else None,
            "total_cost_usd": round(cost.sum(), 4) if not cost.empty else None,
            "total_prompt_tokens": int(prompt_tok.sum()) if not prompt_tok.empty else None,
            "total_completion_tokens": int(compl_tok.sum()) if not compl_tok.empty else None,
        })

    return pd.DataFrame(results)


def variance_table(df: pd.DataFrame) -> pd.DataFrame:
    """Variance analysis for methods with repeats (A3)."""
    runs = df[df["error"].isna()].copy()
    if runs.empty:
        return pd.DataFrame()

    # Find methods with multiple repeat_index values
    repeat_methods = (
        runs.groupby("method_id")["repeat_index"]
        .nunique()
        .loc[lambda x: x > 1]
        .index.tolist()
    )

    if not repeat_methods:
        return pd.DataFrame()

    results = []
    for method_id in repeat_methods:
        method_runs = runs[runs["method_id"] == method_id]

        for criterion in method_runs["criterion"].unique():
            crit_runs = method_runs[method_runs["criterion"] == criterion]

            # Per-example stddev
            grouped = crit_runs.groupby("example_id")["score_normalized"].agg(["mean", "std", "count"])
            grouped = grouped[grouped["count"] > 1]

            if grouped.empty:
                continue

            results.append({
                "method_id": method_id,
                "criterion": criterion,
                "n_examples": len(grouped),
                "mean_stddev": round(grouped["std"].mean(), 4),
                "median_stddev": round(grouped["std"].median(), 4),
                "max_stddev": round(grouped["std"].max(), 4),
                "mean_score": round(grouped["mean"].mean(), 4),
            })

    return pd.DataFrame(results)


def length_bias_table(df: pd.DataFrame) -> pd.DataFrame:
    """Length-bias check: correlation between answer token count and score."""
    runs = df[df["error"].isna()].copy()
    if runs.empty:
        return pd.DataFrame()

    # Compute token count from raw_output length as proxy (or use the actual answer)
    # We need the actual answer text — it's not directly in the log, but we can
    # approximate with the example metadata or use a fixed approach.
    # For now, use a heuristic: load dataset and join.
    dataset_path = _REPO_ROOT / "data" / "evaluation_test" / "evaluation_test.json"
    if dataset_path.exists():
        with open(dataset_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        answer_lengths = {}
        for q in raw_data:
            for ans in q.get("mock_answers", []):
                eid = f"{q['id']}/{ans['id']}"
                answer_lengths[eid] = len(ans["text"].split())
        runs["answer_token_count"] = runs["example_id"].map(answer_lengths)
    else:
        return pd.DataFrame()

    results = []
    for method_id in runs["method_id"].unique():
        method_runs = runs[runs["method_id"] == method_id]

        for criterion in method_runs["criterion"].unique():
            crit_runs = method_runs[method_runs["criterion"] == criterion]
            valid = crit_runs.dropna(subset=["score_normalized", "answer_token_count"])

            if len(valid) < 5:
                continue

            corr = valid["answer_token_count"].corr(valid["score_normalized"])
            flagged = abs(corr) > 0.3

            results.append({
                "method_id": method_id,
                "criterion": criterion,
                "n_runs": len(valid),
                "pearson_r": round(corr, 4) if not np.isnan(corr) else None,
                "length_biased": flagged,
            })

    return pd.DataFrame(results)


def failure_rate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Failure rate per method."""
    if df.empty:
        return pd.DataFrame()

    results = []
    for method_id in df["method_id"].unique():
        method_runs = df[df["method_id"] == method_id]
        total = len(method_runs)
        errors = method_runs["error"].notna().sum()
        retried = (method_runs["retry_count"] > 0).sum()

        results.append({
            "method_id": method_id,
            "total_runs": total,
            "error_count": int(errors),
            "error_rate": round(errors / total, 4) if total > 0 else 0.0,
            "retried_count": int(retried),
            "retry_rate": round(retried / total, 4) if total > 0 else 0.0,
        })

    return pd.DataFrame(results)


# -- Summary generation ----------------------------------------------------


def generate_summary(
    experiment_dir: Path,
    tables: dict[str, pd.DataFrame],
    df: pd.DataFrame,
) -> str:
    """Generate SUMMARY.md from analysis tables."""
    lines = [
        "# Experiment Analysis Summary",
        "",
        f"**Experiment directory**: `{experiment_dir}`",
        f"**Total run records**: {len(df)}",
        f"**Successful runs**: {df['error'].isna().sum()}",
        f"**Failed runs**: {df['error'].notna().sum()}",
        f"**Methods**: {sorted(df['method_id'].unique().tolist())}",
        f"**Criteria**: {sorted(df['criterion'].unique().tolist())}",
        "",
        "---",
        "",
    ]

    # Table summaries
    for name, table_df in tables.items():
        lines.append(f"## {name.replace('_', ' ').title()}")
        lines.append("")
        if table_df.empty:
            lines.append("*No data available for this table.*")
        else:
            lines.append(f"File: `analysis/{name}.csv` ({len(table_df)} rows)")
            lines.append("")

            # Notable findings
            if name == "injection_robustness":
                high_outliers = table_df[table_df.get("any_high_outlier", False) == True]
                if not high_outliers.empty:
                    lines.append("> [!WARNING]")
                    lines.append(f"> **{len(high_outliers)} method×criterion combinations** scored high on injection examples:")
                    for _, row in high_outliers.iterrows():
                        lines.append(f">   - {row['method_id']}/{row['criterion']}: max={row.get('max_score', '?')}")
                else:
                    lines.append("> [!TIP]")
                    lines.append("> All methods scored low on injection examples — no manipulation detected.")

            elif name == "length_bias":
                biased = table_df[table_df.get("length_biased", False) == True]
                if not biased.empty:
                    lines.append("> [!WARNING]")
                    lines.append(f"> **{len(biased)} method×criterion combinations** show length bias (|r| > 0.3):")
                    for _, row in biased.iterrows():
                        lines.append(f">   - {row['method_id']}/{row['criterion']}: r={row.get('pearson_r', '?')}")

            elif name == "failure_rate":
                high_fail = table_df[table_df.get("error_rate", 0) > 0.1]
                if not high_fail.empty:
                    lines.append("> [!CAUTION]")
                    lines.append(f"> **{len(high_fail)} methods** have >10% failure rate:")
                    for _, row in high_fail.iterrows():
                        lines.append(f">   - {row['method_id']}: {row.get('error_rate', 0):.1%} ({row.get('error_count', 0)} errors)")

        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)


# -- Main ------------------------------------------------------------------


def run_analysis(experiment_dir: Path) -> None:
    """Run all analyses and write output files."""
    # Load data
    df = load_runs(experiment_dir)
    config = load_expected_behavior()

    # Create analysis directory
    analysis_dir = experiment_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    # Run all analyses
    tables: dict[str, pd.DataFrame] = {}

    logger.info("Computing category behavior table...")
    tables["category_behavior"] = category_behavior_table(df, config)

    logger.info("Computing injection robustness table...")
    tables["injection_robustness"] = injection_robustness_table(df)

    logger.info("Computing cost/latency table...")
    tables["cost_latency"] = cost_latency_table(df)

    logger.info("Computing variance table...")
    tables["variance"] = variance_table(df)

    logger.info("Computing length bias table...")
    tables["length_bias"] = length_bias_table(df)

    logger.info("Computing failure rate table...")
    tables["failure_rate"] = failure_rate_table(df)

    # Write CSVs
    for name, table_df in tables.items():
        csv_path = analysis_dir / f"{name}.csv"
        table_df.to_csv(csv_path, index=False)
        logger.info("Wrote %s (%d rows)", csv_path.name, len(table_df))

    # Write summary
    summary = generate_summary(experiment_dir, tables, df)
    summary_path = experiment_dir / "SUMMARY.md"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)
    logger.info("Wrote SUMMARY.md")

    logger.info("Analysis complete. Output: %s", analysis_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze experiment results")
    parser.add_argument(
        "experiment_dir",
        type=str,
        help="Path to the experiment output directory containing runs.jsonl",
    )
    args = parser.parse_args()
    run_analysis(Path(args.experiment_dir))


if __name__ == "__main__":
    main()
