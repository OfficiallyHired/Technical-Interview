from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core import CandidateProfile
from retrieval import RetrievalRuntime
from retrieval.database.collections import QUESTION_VECTOR
from retrieval.core.config import RetrievalSettings
from retrieval.search.queries import ProfileQueryBuilder
from retrieval.database.repository import QuestionRepository


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the real retrieval pipeline and save an inspectable result."
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path("data/AI_QA_DS/yasen.json"),
        help="CandidateProfile JSON input.",
    )
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("retrieval_results.json"),
        help="Experiment JSON output path.",
    )
    return parser.parse_args()


def load_profile(path: Path) -> CandidateProfile:
    return CandidateProfile.model_validate_json(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    settings = RetrievalSettings()
    profile = load_profile(args.profile)
    intents = ProfileQueryBuilder().build(profile)

    # RetrievalRuntime owns both the embedding model and Embedded Weaviate client.
    # Leaving this block closes both resources, including when retrieval raises.
    with RetrievalRuntime(settings) as runtime:
        result = runtime.retrieve(profile, limit=args.limit)
        status = runtime.status()

    experiment: dict[str, Any] = {
        "schema_version": "manual-retrieval-experiment-v1",
        "experiment": f"manual-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        "created_at": datetime.now(UTC).isoformat(),
        "candidate": str(args.profile),
        "configuration": {
            "corpus_generation": status.corpus_generation,
            "corpus_fingerprint": status.corpus_fingerprint,
            "model_spec": status.model_spec,
            "embedding_model": status.embedding_model,
            "model_revision": status.model_revision,
            "embedding_dimension": status.embedding_dimension,
            "vector_name": QUESTION_VECTOR,
            "vector_distance_metric": "cosine",
            "retrieval_method": "weaviate_hybrid",
            "fusion": "relative_score",
            "alpha": status.deployment_alpha,
            "query_properties": list(QuestionRepository.QUERY_PROPERTIES),
            "candidate_count_per_intent": max(
                settings.candidate_count, args.limit
            ),
            "final_limit": args.limit,
            "selection": "focus-order round_robin_with_exact_id_deduplication",
        },
        "queries": [
            {
                "position": intent.position,
                "focus_topic": intent.focus_topic,
                "node_id": intent.node_id,
                "source": intent.source.value,
                "priority": intent.priority,
                "query": intent.query,
                "target_seniority": (
                    intent.target_seniority.value
                    if intent.target_seniority is not None
                    else None
                ),
                "applied_filter": (
                    {
                        "property": "seniority",
                        "operator": "contains_any",
                        "values": [intent.target_seniority.value],
                    }
                    if intent.target_seniority is not None
                    else None
                ),
            }
            for intent in intents
        ],
        "score_availability": {
            "hybrid_score": True,
            "vector_similarity": False,
            "vector_distance": False,
            "bm25_score": False,
            "reranker_score": False,
            "explain_score": False,
            "note": (
                "RetrievedQuestion.score is Weaviate's relative-score-fusion score "
                "from the per-intent candidate list that supplied the selected hit. "
                "The final list is round-robin, not globally sorted by this score, and "
                "scores from different intents are not directly comparable."
            ),
        },
        "results": [
            {
                "rank": question.rank,
                "question_id": question.id,
                "question": question.question,
                "answer": question.answer,
                "primary_topic": question.primary_topic,
                "topics": question.topics,
                "seniority": [level.value for level in question.seniority],
                "matched_focus_topics": question.matched_focus_topics,
                "focus_sources": [source.value for source in question.focus_sources],
                "hybrid_score": question.score,
                "selection_reason": question.selection_reason,
                "source": {
                    "title": question.source_title,
                    "url": question.source_url,
                    "section": question.section,
                },
            }
            for question in result.questions
        ],
        "summary": {
            "retrieval_time_ms": result.retrieval_time_ms,
            "covered_focus_topics": result.covered_focus_topics,
            "uncovered_focus_topics": result.uncovered_focus_topics,
            "result_count": len(result.questions),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(experiment, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"Saved {len(result.questions)} retrieval results to "
        f"{args.output.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
