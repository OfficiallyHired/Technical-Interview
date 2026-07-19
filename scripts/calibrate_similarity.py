"""Derive the alignment scoring knobs from labelled requirement/skill pairs.

Embeds each labelled pair with the configured embedding backend, then reports the
similarity_floor, matched_threshold, partial_threshold and same_category_bonus that
best separate the labelled classes. Re-run this whenever embedding_model changes --
all four knobs are properties of the embedding model, not chosen values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.config import get_settings
from core.embeddings import build_embeddings
from core.schemas import MatchStatus

# (expected status, requirement text, "Skill: evidence" text)
LABELLED_PAIRS: list[tuple[MatchStatus, str, str]] = [
    # -- The skill genuinely evidences the requirement -----------------------
    (
        MatchStatus.MATCHED,
        "Experience training deep neural networks in PyTorch",
        "PyTorch: Trained transformer models in PyTorch for intent classification",
    ),
    (
        MatchStatus.MATCHED,
        "Solid Python engineering skills",
        "Python: Built a data pipeline processing 2M documents per day in Python",
    ),
    (
        MatchStatus.MATCHED,
        "Production experience deploying NLP models at scale",
        "MLOps: Deployed BERT to production serving live traffic at 2M docs/day",
    ),
    (
        MatchStatus.MATCHED,
        "Experience with containerisation using Docker",
        "Docker: Containerised the training and serving images",
    ),
    (
        MatchStatus.MATCHED,
        "Strong background in natural language processing",
        "NLP: Fine-tuned BERT for customer-support intent routing",
    ),
    (
        MatchStatus.MATCHED,
        "Experience with SQL databases",
        "SQL: Wrote analytical queries over a Postgres warehouse",
    ),
    (
        MatchStatus.MATCHED,
        "Experience fine-tuning large language models",
        "Transformers: Fine-tuned BERT and GPT-2 on in-house corpora",
    ),
    (
        MatchStatus.MATCHED,
        "Building recommender systems",
        "NumPy: Built a collaborative filtering recommender from scratch",
    ),
    # -- Adjacent: real overlap, not the same thing. Worth probing. ----------
    (
        MatchStatus.PARTIAL,
        "Experience with Kubernetes",
        "Docker: Containerised the training and serving images",
    ),
    (
        MatchStatus.PARTIAL,
        "Experience with Apache Spark and distributed data processing",
        "SQL: Wrote analytical queries over a Postgres warehouse",
    ),
    (
        MatchStatus.PARTIAL,
        "Experience serving models behind a REST API",
        "Docker: Containerised the training and serving images",
    ),
    # -- Genuine gaps: the CV says nothing about this ------------------------
    (
        MatchStatus.GAP,
        "Familiarity with Rust",
        "Python: Built a data pipeline processing 2M documents per day in Python",
    ),
    (
        MatchStatus.GAP,
        "Familiarity with Rust",
        "PyTorch: Trained transformer models in PyTorch for intent classification",
    ),
    (
        MatchStatus.GAP,
        "Experience with Kubernetes",
        "PyTorch: Trained transformer models in PyTorch for intent classification",
    ),
    (
        MatchStatus.GAP,
        "Experience with computer vision and image segmentation",
        "NLP: Fine-tuned BERT for customer-support intent routing",
    ),
    (
        MatchStatus.GAP,
        "Deep expertise in reinforcement learning",
        "scikit-learn: Trained gradient boosting models for churn prediction",
    ),
    (
        MatchStatus.GAP,
        "Experience managing and mentoring a team of engineers",
        "PyTorch: Trained transformer models in PyTorch for intent classification",
    ),
    (
        MatchStatus.GAP,
        "Experience with iOS development in Swift",
        "Python: Built a data pipeline processing 2M documents per day in Python",
    ),
    # Two same-category pairs the aligner got wrong on a real Laravel profile. Both
    # name a technology the CV never mentions, and both clear partial_threshold on
    # cosine alone -- the category they share is the only thing they have in common.
    (
        MatchStatus.GAP,
        "Familiarity with Docker",
        "MySQL: tool",
    ),
    (
        MatchStatus.GAP,
        "Solid PHP engineering skills",
        "SQL: developed robust database schema balancing normalization and targeted "
        "denormalization for performance.",
    ),
    # -- Corroborating evidence: projects and education ----------------------
    # These are longer, sentence-shaped strings rather than "Skill: quote", so they
    # are a different text distribution. The thresholds were calibrated on skills;
    # these pairs check that they still hold for the pool the aligner now searches.
    (
        MatchStatus.MATCHED,
        "A degree in computer science",
        "Education: BSc Computer Science, University of Damascus, 2021",
    ),
    (
        MatchStatus.MATCHED,
        "Experience building recommender systems",
        "Recommender system: Built a collaborative filtering engine from scratch in "
        "NumPy, including the matrix factorisation and evaluation harness.",
    ),
    (
        MatchStatus.GAP,
        "Publications at an ML venue",
        "Arabic NER tagger: Fine-tuned a multilingual transformer for named entity "
        "recognition in Arabic. Published the dataset and evaluation scripts.",
    ),
    (
        MatchStatus.GAP,
        "Experience mentoring junior engineers",
        "Recommender system: Built a collaborative filtering engine from scratch in "
        "NumPy, including the matrix factorisation and evaluation harness.",
    ),
    (
        MatchStatus.GAP,
        "Familiarity with Rust",
        "Education: BSc Computer Science, University of Damascus, 2021",
    ),
    # -- Noise: fixes the model's floor -------------------------------------
    (
        MatchStatus.GAP,
        "Familiarity with Rust",
        "Baking: I bake sourdough bread on weekends",
    ),
    (
        MatchStatus.GAP,
        "Experience training deep neural networks in PyTorch",
        "Baking: I bake sourdough bread on weekends",
    ),
    (
        MatchStatus.GAP,
        "Production experience deploying NLP models at scale",
        "Gardening: I grow tomatoes in my allotment",
    ),
    (
        MatchStatus.GAP,
        "Solid Python engineering skills",
        "Cycling: I commute by bicycle every day",
    ),
]


def load_pairs(path: Path) -> list[tuple[MatchStatus, str, str]]:
    pairs: list[tuple[MatchStatus, str, str]] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            row = json.loads(stripped)
            pairs.append(
                (MatchStatus(row["status"]), row["requirement"], row["evidence"])
            )
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            msg = f"{path}:{number}: {exc}"
            raise SystemExit(msg) from exc

    if not pairs:
        raise SystemExit(f"{path}: no labelled pairs found")
    return pairs


def dump_pairs(pairs: list[tuple[MatchStatus, str, str]]) -> None:
    for status, requirement, evidence in pairs:
        print(
            json.dumps(
                {
                    "status": status.value,
                    "requirement": requirement,
                    "evidence": evidence,
                }
            )
        )


def rescale(cosine: float, floor: float) -> float:
    return float(np.clip((cosine - floor) / (1.0 - floor), 0.0, 1.0))


def classify(value: float, matched: float, partial: float) -> MatchStatus:
    if value >= matched:
        return MatchStatus.MATCHED
    if value >= partial:
        return MatchStatus.PARTIAL
    return MatchStatus.GAP


def measure(
    pairs: list[tuple[MatchStatus, str, str]],
) -> list[tuple[MatchStatus, float, str, str]]:
    backend = build_embeddings(get_settings())
    texts = sorted({t for _, a, b in pairs for t in (a, b)})
    vectors = backend.embed_texts(texts)
    index = {t: i for i, t in enumerate(texts)}
    return [
        (expected, float(vectors[index[a]] @ vectors[index[b]]), a, b)
        for expected, a, b in pairs
    ]


def score_settings(
    measured: list[tuple[MatchStatus, float, str, str]],
    floor: float,
    matched: float,
    partial: float,
) -> int:
    """How many pairs land on their labelled status."""
    return sum(
        classify(rescale(cosine, floor), matched, partial) is expected
        for expected, cosine, _, _ in measured
    )


def max_margin_threshold(below: list[float], above: list[float]) -> float:
    return (max(below) + min(above)) / 2.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--pairs",
        type=Path,
        metavar="FILE.jsonl",
        help="labelled pairs to calibrate against (default: the built-in set)",
    )
    parser.add_argument(
        "--dump-pairs",
        action="store_true",
        help="print the built-in pairs as JSONL and exit, to seed --pairs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dump_pairs:
        dump_pairs(LABELLED_PAIRS)
        return

    pairs = load_pairs(args.pairs) if args.pairs else LABELLED_PAIRS
    source = str(args.pairs) if args.pairs else "built-in"

    measured = measure(pairs)
    by_status: dict[MatchStatus, list[float]] = {}
    for expected, cosine, _, _ in measured:
        by_status.setdefault(expected, []).append(cosine)

    # Every boundary below is a midpoint between two classes, so a missing class
    # would silently produce a threshold derived from nothing.
    missing = [
        status.value
        for status in (MatchStatus.MATCHED, MatchStatus.PARTIAL, MatchStatus.GAP)
        if not by_status.get(status)
    ]
    if missing:
        raise SystemExit(
            f"{source}: no pairs labelled {', '.join(missing)} -- "
            "all three statuses are needed to place the boundaries"
        )

    print(f"model: {get_settings().embedding_model}   pairs: {len(measured)}")
    print(f"labels: {source}\n")
    print("Raw cosine by labelled status")
    for status in (MatchStatus.MATCHED, MatchStatus.PARTIAL, MatchStatus.GAP):
        values = by_status.get(status, [])
        if values:
            print(
                f"  {status.value:8} n={len(values):2}  min={min(values):.3f}  "
                f"mean={np.mean(values):.3f}  max={max(values):.3f}"
            )


    raw_matched = max_margin_threshold(
        by_status[MatchStatus.PARTIAL], by_status[MatchStatus.MATCHED]
    )
    raw_partial = max_margin_threshold(
        by_status[MatchStatus.GAP], by_status[MatchStatus.PARTIAL]
    )
    print("\nRaw decision boundaries (max-margin midpoints)")
    print(
        f"  matched | partial  at cosine {raw_matched:.4f}  "
        f"(gap of {min(by_status[MatchStatus.MATCHED]) - max(by_status[MatchStatus.PARTIAL]):.4f})"
    )
    print(
        f"  partial | gap      at cosine {raw_partial:.4f}  "
        f"(gap of {min(by_status[MatchStatus.PARTIAL]) - max(by_status[MatchStatus.GAP]):.4f})"
    )

    floor = 0.75
    matched = rescale(raw_matched, floor)
    partial = rescale(raw_partial, floor)
    hits = score_settings(measured, floor, matched, partial)

    print("\nRecommended (floor fixed at the noise level, thresholds at max margin)")
    print(f"    similarity_floor  = {floor:.2f}")
    print(f"    matched_threshold = {matched:.2f}")
    print(f"    partial_threshold = {partial:.2f}")
    print(f"    -> {hits}/{len(measured)} correct")

    # The bonus must never promote a row across a class boundary on its own.
    headroom = partial - rescale(max(by_status[MatchStatus.GAP]), floor)
    print(f"\n  same_category_bonus must stay below {headroom:.3f}")
    print("  (the distance from the worst gap to the partial threshold, rescaled)")

    print("\nPer-pair result at those values (rescaled):")
    for expected, cosine, requirement, skill in measured:
        value = rescale(cosine, floor)
        got = classify(value, matched, partial)
        mark = "ok  " if got is expected else "MISS"
        print(
            f"  {mark} cos={cosine:.3f} -> {value:.3f}  "
            f"want={expected.value:8} got={got.value:8}  "
            f"{requirement[:38]:40} <- {skill.split(':')[0]}"
        )


if __name__ == "__main__":
    main()
