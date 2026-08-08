from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_CORPUS = REPO_ROOT / "data" / "AI_QA_DS" / "AI_QA" / "interview_questions.json"
DEFAULT_STATE_DIR = REPO_ROOT / "data" / "AI_QA_DS" / "AI_QA" / "dedup_state"


@dataclass(frozen=True, slots=True)
class DedupPaths:
    root: Path = DEFAULT_STATE_DIR

    @property
    def catalog(self) -> Path:
        return self.root / "catalog.sqlite3"

    @property
    def semantic_index(self) -> Path:
        return self.root / "questions.usearch"

    @property
    def index_manifest(self) -> Path:
        return self.root / "manifests" / "index.json"

    @property
    def embeddings(self) -> Path:
        return self.root / "embeddings"

    @property
    def reviews(self) -> Path:
        return self.root / "reviews"

    @property
    def exports(self) -> Path:
        return self.root / "exports"

    @property
    def manifests(self) -> Path:
        return self.root / "manifests"

    @property
    def classifier(self) -> Path:
        return self.root / "manifests" / "duplicate_classifier.joblib"

    @property
    def classifier_manifest(self) -> Path:
        return self.root / "manifests" / "classifier.json"

    def create(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for path in (
            self.embeddings,
            self.reviews,
            self.exports,
            self.manifests,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True, slots=True)
class DedupConfig:
    model_name: str = "sentence-transformers/all-mpnet-base-v2"
    preprocessing_version: str = "dedup-v1"
    embedding_dimension: int = 768
    embedding_batch_size: int = 32
    answer_prefix_chars: int = 1_000
    semantic_neighbours: int = 50
    lexical_neighbours: int = 25
    index_connectivity: int = 32
    index_expansion_add: int = 200
    index_expansion_search: int = 128
    # These are queue sizes for humans, not limits on the internal ANN pool.
    initial_review_target: int = 100
    calibration_initial_size: int = 100
    calibration_extension_size: int = 50
    calibration_max_size: int = 500
    min_calibration_class: int = 20
    target_duplicate_recall: float = 0.98
    verification_recall: float = 0.98
    verification_queries: int = 200
    retrain_label_increment: int = 50


FEATURE_NAMES = (
    "question_cosine",
    "answer_cosine",
    "question_lexical_similarity",
    "answer_lexical_similarity",
    "token_jaccard",
    "primary_topic_same",
    "topic_jaccard",
    "ancestor_jaccard",
    "same_source",
    "question_length_ratio",
)
