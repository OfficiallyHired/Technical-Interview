from parsing.approaches.base import Approach, ApproachResult, ScoredApproach
from parsing.approaches.bm25 import BM25Approach
from parsing.approaches.embedding import EmbeddingApproach
from parsing.approaches.fuzzy import FuzzyApproach
from parsing.approaches.keyword import KeywordApproach
from parsing.approaches.llm_judge import LLMJudgeApproach
from parsing.approaches.ontology import OntologyApproach

APPROACHES: dict[str, Approach] = {
    "keyword": KeywordApproach(),
    "fuzzy": FuzzyApproach(),
    "bm25": BM25Approach(),
    "embedding": EmbeddingApproach(),
    "llm_judge": LLMJudgeApproach(),
    "ontology": OntologyApproach(),
}

NETWORKED = frozenset({"embedding", "llm_judge"})

RANKING_ONLY = frozenset({"embedding_document"})

__all__ = [
    "APPROACHES",
    "NETWORKED",
    "RANKING_ONLY",
    "Approach",
    "ApproachResult",
    "BM25Approach",
    "EmbeddingApproach",
    "FuzzyApproach",
    "KeywordApproach",
    "LLMJudgeApproach",
    "OntologyApproach",
    "ScoredApproach",
]
