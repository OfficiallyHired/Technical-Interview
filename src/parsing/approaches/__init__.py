from parsing.approaches.base import Approach, ApproachResult, ScoredApproach
from parsing.approaches.bm25 import BM25Approach
from parsing.approaches.embedding import DocumentEmbeddingApproach, EmbeddingApproach
from parsing.approaches.fuzzy import FuzzyApproach
from parsing.approaches.keyword import KeywordApproach
from parsing.approaches.llm_judge import LLMJudgeApproach
from parsing.approaches.ontology import OntologyApproach

# The registry the evaluation harness iterates, ordered weakest to strongest so the
# comparison table reads as an argument rather than an alphabetical list.
#
# Threshold defaults on the scored approaches are placeholders. Reporting any of them at
# a hand-picked cut point would be a strawman, so scripts/evaluate.py --sweep replaces
# them with each approach's own optimum before the comparison is drawn.
APPROACHES: dict[str, Approach] = {
    "keyword": KeywordApproach(),
    "fuzzy": FuzzyApproach(),
    "bm25": BM25Approach(),
    "embedding": EmbeddingApproach(),
    "embedding_document": DocumentEmbeddingApproach(),
    "llm_judge": LLMJudgeApproach(),
    "ontology": OntologyApproach(),
}

# Approaches that reach the network on a cache miss. The harness runs everything else by
# default so a routine regression check stays offline, free and reproducible; these join
# in only when asked for explicitly.
NETWORKED = frozenset({"embedding", "embedding_document", "llm_judge"})

# Approaches that return a score but no per-requirement verdicts, so they cannot enter a
# confusion matrix and are reported through the ranking-only path instead.
RANKING_ONLY = frozenset({"embedding_document"})

__all__ = [
    "APPROACHES",
    "NETWORKED",
    "RANKING_ONLY",
    "Approach",
    "ApproachResult",
    "BM25Approach",
    "DocumentEmbeddingApproach",
    "EmbeddingApproach",
    "FuzzyApproach",
    "KeywordApproach",
    "LLMJudgeApproach",
    "OntologyApproach",
    "ScoredApproach",
]
