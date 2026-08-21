from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.schemas import MatchStatus
from core.schemas.constants import MAX_IMPLICATION_CLOSURE, REPO_ROOT

_COLLECTION_NAME = re.compile(r"^[A-Z][A-Za-z0-9_]*$")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    gemini_api_key: SecretStr | None = Field(
        default=None,
        description="Gemini API key, read from GEMINI_API_KEY. Required only when "
        "llm_provider or embedding_provider is 'google_genai'. The default stack is "
        "fully local, so it is unset by default.",
    )
    llm_provider: str = Field(
        default="inception",
        description="Primary chat provider id. 'inception' routes to the hosted "
        "Inception API (mercury-2), 'openai' to a local OpenAI-compatible server "
        "(llama.cpp) at llm_base_url, 'google_genai' to the hosted Gemini API.",
    )
    llm_model: str = Field(
        default="mercury-2",
        description="Primary chat model used for every structured call. Defaults to "
        "mercury-2 on the Inception provider; on 'openai' it is the model id the local "
        "server advertises.",
    )
    llm_base_url: str = Field(
        default="",
        description="Base URL of the OpenAI-compatible chat server. Used only when "
        "llm_provider is 'openai'.",
    )
    fallback_llm_provider: str = Field(
        default="openai",
        description="Provider for the local fallback model, used automatically when the "
        "primary chat model fails. Empty string disables the fallback.",
    )
    fallback_llm_model: str = Field(
        default="qwen2.5-7b-instruct",
        description="Fallback chat model id served by the local OpenAI-compatible server.",
    )
    fallback_llm_base_url: str = Field(
        default="http://127.0.0.1:8080/v1",
        description="Base URL of the local OpenAI-compatible fallback server (llama.cpp).",
    )
    vision_llm_provider: str = Field(
        default="google_genai",
        description="Provider used to auto-route multimodal/vision tasks (e.g. scanned "
        "CVs) when the primary chat provider has no vision support.",
    )
    vision_llm_model: str = Field(
        default="gemini-1.5-flash",
        description="Vision-capable chat model used for multimodal auto-routing.",
    )
    embedding_provider: str = Field(
        default="google_genai",
        description="Provider backing the resolver's embeddings: 'openai' for a local "
        "OpenAI-compatible server at embedding_base_url, 'google_genai' for Gemini.",
    )
    embedding_model: str = Field(
        default="gemini-embedding-001",
        description="Embedding model backing the resolver's fallback path.",
    )
    embedding_base_url: str = Field(
        default="",
        description="Base URL of the OpenAI-compatible embedding server. Used only "
        "when embedding_provider is 'openai'.",
    )
    embedding_fallback_base_url: str = Field(
        default="http://127.0.0.1:8081/v1",
        description="OpenAI-compatible embedding server used as a standby when the "
        "hosted provider fails (quota, outage, network). Empty disables the fallback "
        "and lets the failure propagate.",
    )
    embedding_fallback_model: str = Field(
        default="qwen3-embedding",
        description="Model id for the standby server. Also the cache slug for vectors "
        "it produces, which is what keeps them out of the hosted model's cache: the "
        "two live in different vector spaces and must never be compared.",
    )
    embedding_batch_size: int = Field(
        default=100,
        ge=1,
        description="Texts per embedding request. Hosted free tiers meter per content, "
        "not per call: Gemini's free tier allows 100 embed_content requests a minute, "
        "so a 186-node ontology exceeds it in one shot. Each batch that succeeds is "
        "cached before the next is attempted, so a quota failure never discards work "
        "already paid for.",
    )
    embedding_batch_pause: float = Field(
        default=0.0,
        ge=0.0,
        description="Seconds to wait between embedding batches. 0 for a local server. "
        "Set to 60 against a per-minute quota so consecutive batches land in separate "
        "windows.",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature. 0.0 -- these are extraction calls, not "
        "creative ones, and they must be reproducible.",
    )
    root_path: str = Field(
        default="",
        validation_alias=AliasChoices("TECHNICAL_ROOT_PATH", "ROOT_PATH"),
        description="FastAPI root path. Set to the subpath the API is mounted at when "
        "behind a reverse proxy. Empty string for direct access.",
    )
    target_topics: list[str] = Field(
        default_factory=lambda: [
            "machine learning",
            "deep learning",
            "natural language processing",
            "computer vision",
            "MLOps",
        ],
        description="Domains the CV analyzer extracts skills for, rendered into the CV "
        "prompt as a comma-separated list. Must stay in step with ontology_packs: the "
        "analyzer and the skill graph have to agree on what counts as in-domain, or the "
        "analyzer extracts skills the graph cannot resolve and every row falls through "
        "to the capped text fallback. Override with a JSON array: "
        "TARGET_TOPICS='[\"data engineering\"]'.",
    )

    @field_validator("target_topics")
    @classmethod
    def _topics_not_empty(cls, topics: list[str]) -> list[str]:
        cleaned = [topic.strip() for topic in topics if topic.strip()]
        if not cleaned:
            msg = "target_topics must contain at least one non-blank topic"
            raise ValueError(msg)
        return cleaned

    ontology_packs: list[str] = Field(
        default_factory=lambda: ["core", "mldl", "cso", "genai"],
        description="Ontology packs to load from src/knowledge/data/, merged into one "
        "graph. Should move in lockstep with target_topics.",
    )
    enable_embedding_resolution: bool = Field(
        default=True,
        description="Allow the resolver to fall back to cosine when no alias matches. "
        "False makes skill resolution -- and therefore the whole alignment stage -- "
        "fully deterministic with zero embedding calls, at the cost of missing surface "
        "forms the ontology has no alias for.",
    )
    resolver_accept_threshold: float = Field(
        default=0.62,
        ge=0.0,
        le=1.0,
        description="Raw cosine a node must reach before the embedding fallback will "
        "claim it. A property of the embedding model, not a preference: recalibrate "
        "whenever embedding_model changes.",
    )
    resolver_margin: float = Field(
        default=0.04,
        ge=0.0,
        le=1.0,
        description="Required gap between the best and second-best node before the "
        "embedding fallback accepts. The primary anti-false-positive guard: an absolute "
        "threshold says little when every pair of English strings scores ~0.7+, whereas "
        "the margin asks whether the embedder actually discriminated.",
    )
    resolver_cross_category_penalty: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Added to the required threshold when the best node's category "
        "disagrees with the category the caller expected.",
    )
    node_embedding_cache_dir: Path = Field(
        default=REPO_ROOT / "src" / "knowledge" / "data" / "embeddings",
        description="Where the precomputed node vector cache (.npz) is written. Not "
        "committed: the filename carries the embedding model and a hash of the "
        "ontology, so a stale cache is regenerated rather than silently misused.",
    )
    inference_max_hops: int = Field(
        default=3,
        ge=1,
        description="How far implication is followed from an explicitly held skill.",
    )
    inference_matched_max_hops: int = Field(
        default=1,
        ge=0,
        description="Beyond this many hops an inferred skill can only reach PARTIAL. A "
        "candidate whose only ML is one fine-tuning script should not come out MATCHED "
        "on 'strong ML fundamentals'.",
    )
    inference_hop_decay: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description="Per-hop confidence multiplier for inferred skills. Affects "
        "reporting and topic ordering only -- status comes from graph position and hop "
        "count, never from a confidence threshold.",
    )
    generalization_max_fanout: int = Field(
        default=MAX_IMPLICATION_CLOSURE,
        ge=0,
        description="Largest descendant count an ancestor may have and still lend "
        "PARTIAL to a requirement below it. Holding a parent with a handful of children "
        "is a real hint about each; holding a field-level node is not. 'machine "
        "learning' sits above 121 of 189 nodes, so without this bound writing those two "
        "words on a CV earns a partial on two thirds of every ML requirement there is. "
        "Shares its default with MAX_IMPLICATION_CLOSURE: that constant bounds how far "
        "implication travels up, this bounds how far generality reaches down, and the "
        "downward direction is the weaker inference of the two.",
    )
    must_have_requires_explicit: bool = Field(
        default=True,
        description="Forbid PREREQ_IMPLIED evidence from reaching MATCHED on a "
        "must-have. PyTorch entails Python but says nothing about whether the candidate "
        "writes decent Python. Deliberately does not apply to SPECIALIZATION.",
    )
    min_ontology_coverage: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Fraction of a JD's requirements the graph must recognise before a "
        "score is reported at all. Below it the alignment comes back with "
        "overall_score=None and a scope_note. A pastry-chef JD scores 0 against every "
        "ML CV, which reads as 'assessed and unqualified' when the honest answer is "
        "'outside what this system can assess'. Set to 0.0 to always report a number.",
    )
    unresolved_status_ceiling: MatchStatus = Field(
        default=MatchStatus.PARTIAL,
        description="Best status the text fallback may award a requirement the ontology "
        "does not recognise. PARTIAL means an unknown term costs an interview question "
        "rather than a fabricated match; GAP is the strict setting.",
    )
    must_have_multiplier: float = Field(
        default=2.0,
        ge=1.0,
        description="Weight multiplier applied to must-have requirements when scoring.",
    )
    screening_min_score: float = Field(
        default=50.0,
        ge=0.0,
        le=100.0,
        description="Overall alignment score a candidate must reach to advance to the "
        "interview. Below it, the profile is screened out (REJECT). Does not apply when the "
        "role is out of scope and overall_score is None -- that is UNASSESSABLE, not reject.",
    )
    screening_min_must_have_coverage: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Fraction of must-have requirements that must be MATCHED to advance. "
        "Partials do not count, so this is strict -- calibrate against real screens. A JD "
        "with no must-haves passes this trivially and is never rejected for it.",
    )
    duration_partial_ratio: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Fraction of a demanded tenure that still counts as PARTIAL. 3 "
        "years against a 5-year requirement is 0.6 -- short, but close enough to be "
        "worth an interview rather than an automatic no.",
    )
    max_focus_topics: int = Field(
        default=10,
        ge=2,
        description="Maximum number of interview topics handed to Phase 2.",
    )
    interview_question_count: int = Field(
        default=3,
        ge=1,
        description="How many questions to randomly sample from the retrieved pool for a "
        "live interview session. Kept small (3) for the timed demo/defense; the full "
        "retrieved set is still delivered to the webhook/frontend, only the session is "
        "capped. If the pool holds fewer, every retrieved question is used.",
    )
    short_text_min_chars: int = Field(
        default=600,
        ge=0,
        description="Extracted CV text shorter than this is flagged suspicious (likely "
        "a scanned PDF) and triggers the multimodal fallback.",
    )
    max_retries: int = Field(
        default=3,
        ge=1,
        description="Total gateway attempts per structured call, including the first.",
    )
    retry_base_delay: float = Field(
        default=1.0,
        ge=0.0,
        description="Base seconds for exponential backoff: delay = base * 2**(n-1).",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


class RetrievalSettings(BaseSettings):
    """Phase-2 retrieval configuration. Kept a separate settings class from the
    general `Settings` above: it has its own RETRIEVAL_ env prefix and validators."""

    model_config = SettingsConfigDict(
        env_prefix="RETRIEVAL_",
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    repository_root: Path = REPO_ROOT
    weaviate_version: str = "1.38.3"
    weaviate_binary_path: Path = Path(".weaviate/bin")
    weaviate_data_path: Path = Path(".weaviate/data")
    instance_lock_path: Path = Path(".weaviate/instance.lock")
    evaluation_cache_path: Path = Path("data/eval/retrieval/cache")
    weaviate_http_port: int = Field(default=8079, ge=1, le=65535)
    weaviate_grpc_port: int = Field(default=50050, ge=1, le=65535)
    collection_alias: str = "InterviewQuestions"
    generation_collection: str = "InterviewQuestionGenerations"
    claims_collection: str = "GroundTruthClaims"
    claim_store_enabled: bool = Field(
        default=True,
        description="Read/write decomposed ground-truth claims in Weaviate. "
        "Set RETRIEVAL_CLAIM_STORE_ENABLED=false for unit tests and offline "
        "tools, which must not start the embedded server or write into the "
        "real store just because they exercised decompose().",
    )
    question_bank_dir: Path = Path("data/AI_QA_DS/AI_QA/Ready DS")
    max_sequence_length: int = Field(default=512, ge=32)
    embedding_dtype: str = "float32"
    snowflake_batch_size: int = Field(default=32, ge=1)
    qwen_batch_size: int = Field(default=8, ge=1)
    hybrid_alpha: float = Field(default=0.65, ge=0.0, le=1.0)
    candidate_count: int = Field(default=40, ge=1)
    default_limit: int = Field(default=10, ge=1, le=30)
    max_limit: int = Field(default=30, ge=1, le=100)
    model_threads: int = Field(default=8, ge=1)
    connect_timeout_seconds: int = Field(default=30, ge=1)
    query_timeout_seconds: int = Field(default=60, ge=1)
    insert_timeout_seconds: int = Field(default=180, ge=1)

    @model_validator(mode="after")
    def validate_settings(self) -> RetrievalSettings:
        if self.weaviate_http_port == self.weaviate_grpc_port:
            raise ValueError("Weaviate HTTP and gRPC ports must differ")
        if self.default_limit > self.max_limit:
            raise ValueError("default_limit cannot exceed max_limit")
        for value in (
            self.collection_alias,
            self.generation_collection,
            self.claims_collection,
        ):
            if not _COLLECTION_NAME.fullmatch(value):
                raise ValueError(f"Invalid Weaviate collection name: {value}")
        if self.embedding_dtype != "float32":
            raise ValueError("The encoder comparison requires float32")
        return self

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else (self.repository_root / path).resolve()

    @property
    def binary_path(self) -> Path:
        return self.resolve(self.weaviate_binary_path)

    @property
    def data_path(self) -> Path:
        return self.resolve(self.weaviate_data_path)

    @property
    def lock_path(self) -> Path:
        return self.resolve(self.instance_lock_path)

    @property
    def corpus_path(self) -> Path:
        return self.resolve(self.question_bank_dir)

    @property
    def evaluation_cache_dir(self) -> Path:
        return self.resolve(self.evaluation_cache_path)
