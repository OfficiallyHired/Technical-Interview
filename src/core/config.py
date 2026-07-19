from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.schemas import MatchStatus

_REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # -- Provider -----------------------------------------------------------
    gemini_api_key: SecretStr | None = Field(
        default=None,
        description="Gemini API key, read from GEMINI_API_KEY. Optional: required only "
        "when llm_provider or embedding_provider is 'google_genai'. The default stack "
        "is fully local, so it is unset by default.",
    )
    llm_provider: str = Field(
        default="openai",
        description="LangChain provider id. 'openai' routes to a local "
        "OpenAI-compatible server (llama.cpp) at llm_base_url; 'google_genai' uses the "
        "hosted Gemini API.",
    )
    llm_model: str = Field(
        default="gemma-4-12B-agentic",
        description="Chat model used for all three structured calls. For the 'openai' "
        "provider this is the model id the local server advertises.",
    )
    llm_base_url: str = Field(
        default="http://127.0.0.1:8080/v1",
        description="Base URL of the OpenAI-compatible chat server. Used only when "
        "llm_provider is 'openai'.",
    )
    embedding_provider: str = Field(
        default="openai",
        description="Provider backing the aligner's embeddings: 'openai' for a local "
        "OpenAI-compatible server at embedding_base_url, 'google_genai' for Gemini.",
    )
    embedding_model: str = Field(
        default="nomic-embed-text-v1.5",
        description="Embedding model backing the deterministic aligner.",
    )
    embedding_base_url: str = Field(
        default="http://127.0.0.1:8081/v1",
        description="Base URL of the OpenAI-compatible embedding server. Used only "
        "when embedding_provider is 'openai'.",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature. 0.0 -- these are extraction calls, not "
        "creative ones, and we want them reproducible.",
    )

    # -- Domain (read by parsing.prompts) -----------------------------------
    target_topics: list[str] = Field(
        default_factory=lambda: [
            "machine learning",
            "deep learning",
            "natural language processing",
            "computer vision",
            "MLOps",
        ],
        description="Domains the CV analyzer extracts skills for, rendered into the "
        "CV prompt as a comma-separated list. Must stay in step with ontology_packs: "
        "the analyzer and the skill graph have to agree on what counts as in-domain, "
        "or the analyzer extracts skills the graph cannot resolve and every row falls "
        "through to the capped text fallback. Override from the environment with a "
        "JSON array: TARGET_TOPICS='[\"data engineering\"]'.",
    )

    @field_validator("target_topics")
    @classmethod
    def _topics_not_empty(cls, topics: list[str]) -> list[str]:
        """An empty topic list would tell the model to scope skills to nothing."""
        cleaned = [topic.strip() for topic in topics if topic.strip()]
        if not cleaned:
            msg = "target_topics must contain at least one non-blank topic"
            raise ValueError(msg)
        return cleaned

    # -- Scoring knobs (read by parsing.alignment) --------------------------
    similarity_floor: float = Field(
        default=0.75,
        ge=0.0,
        lt=1.0,
        description="Cosine below which two texts carry no signal. "
        "gemini-embedding-001 scores ~0.73 between *any* two English strings, so raw "
        "cosine spans roughly [0.73, 0.91] rather than [0, 1]. Similarity is rescaled "
        "(cos - floor) / (1 - floor) before thresholding, which puts the thresholds "
        "and the category bonus on a scale where they mean something. 0.0 disables "
        "rescaling and is what the formula unit tests use.",
    )
    matched_threshold: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description="Rescaled similarity at or above which a requirement is MATCHED. "
        "Max-margin midpoint between labelled matches and adjacent skills.",
    )
    partial_threshold: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Rescaled similarity at or above which a requirement is PARTIAL. "
        "Max-margin midpoint between adjacent skills and genuine gaps.",
    )
    same_category_bonus: float = Field(
        default=0.015,
        ge=0.0,
        le=1.0,
        description="Additive bonus (on the rescaled scale) when a skill and a "
        "requirement share a category. Tie-breaks toward compatible categories "
        "without hard-filtering cross-category matches. Deliberately smaller than the "
        "gap between the worst labelled miss and partial_threshold (~0.019), so it can "
        "only order near-ties -- never promote a row across a class boundary alone.",
    )
    must_have_multiplier: float = Field(
        default=2.0,
        ge=1.0,
        description="Weight multiplier applied to must-have requirements when scoring.",
    )
    duration_partial_ratio: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Fraction of a demanded tenure that still counts as PARTIAL. "
        "3 years against a 5-year requirement is 0.6 -- short, but close enough to be "
        "worth an interview rather than an automatic no.",
    )
    short_text_min_chars: int = Field(
        default=600,
        ge=0,
        description="Extracted CV text shorter than this is flagged suspicious "
        "(likely a scanned PDF) and triggers the multimodal fallback.",
    )

    # -- Match verification (read by parsing.verification) -------------------
    enable_match_verification: bool = Field(
        default=True,
        description="Ask the LLM to re-check borderline MATCHED rows and demote the "
        "ones whose evidence does not actually satisfy the requirement. This is the "
        "only place an LLM may influence a status, and it may only ever demote. "
        "False makes the whole pipeline deterministic and removes one LLM call per "
        "verified row -- which is what the test suite runs with.",
    )
    verification_band_ceiling: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Only MATCHED rows *below* this rescaled similarity are "
        "verified; stronger matches are trusted and skipped to save a call. Measured "
        "true matches span 0.32-0.63, so 0.55 exempts only the clearest few -- "
        "expect roughly one extra LLM call per matched row. 0.0 disables the pass "
        "as surely as enable_match_verification=False.",
    )

    # -- Alignment engine selection (read by parsing.pipeline) ---------------
    alignment_engine: Literal["embedding", "graph"] = Field(
        default="embedding",
        description="Which scorer decides requirement statuses. 'embedding' is the "
        "original cosine scorer plus its LLM verification pass; 'graph' is the "
        "deterministic ontology engine. Both are live during the migration so their "
        "outputs can be diffed on real inputs before the default flips; this flag and "
        "the embedding engine are deleted once it has.",
    )
    unresolved_status_ceiling: MatchStatus = Field(
        default=MatchStatus.PARTIAL,
        description="Best status the text fallback may award a requirement the "
        "ontology does not recognise. PARTIAL means an unknown term costs an "
        "interview question rather than a fabricated match; GAP is the strict setting, "
        "which scores unknown terms as missing outright.",
    )

    # -- Skill ontology + resolver (read by knowledge.*) ---------------------
    ontology_packs: list[str] = Field(
        default_factory=lambda: ["core", "mldl"],
        description="Ontology packs to load from src/knowledge/data/, merged into one "
        "graph. Should move in lockstep with target_topics: an ML/DL graph gives ~0% "
        "coverage on a backend JD, which silently routes every requirement to the "
        "degraded text-fallback path.",
    )
    enable_embedding_resolution: bool = Field(
        default=True,
        description="Allow the resolver to fall back to cosine when no alias matches. "
        "False makes skill resolution -- and therefore the whole alignment stage -- "
        "100% deterministic with zero embedding calls, at the cost of missing surface "
        "forms the ontology has no alias for.",
    )
    resolver_accept_threshold: float = Field(
        default=0.62,
        ge=0.0,
        le=1.0,
        description="Raw cosine a node must reach before the embedding fallback will "
        "claim it. Property of the embedding model, not a preference -- recalibrate "
        "with scripts/calibrate_resolver.py whenever embedding_model changes.",
    )
    resolver_margin: float = Field(
        default=0.04,
        ge=0.0,
        le=1.0,
        description="Required gap between the best and second-best node before the "
        "embedding fallback accepts. This is the primary anti-false-positive guard: "
        "an absolute threshold alone says little when every pair of English strings "
        "scores ~0.7+, whereas the margin asks whether the embedder actually "
        "discriminated. If it did not, refuse and let the term go unresolved.",
    )
    resolver_cross_category_penalty: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Added to the required threshold when the best node's category "
        "disagrees with the category the caller expected. Replaces the old "
        "same_category_bonus and points the right way: category agreement gates "
        "acceptance rather than handing out free score.",
    )
    inference_max_hops: int = Field(
        default=3,
        ge=1,
        description="How far implication is followed from an explicitly held skill. "
        "Bounds the closure alongside the loader's hard cap; long chains carry little "
        "signal and mostly inflate breadth.",
    )
    inference_matched_max_hops: int = Field(
        default=1,
        ge=0,
        description="Beyond this many hops an inferred skill can only reach PARTIAL. "
        "A deliberate hedge: 'fine-tuned BERT' => NLP => ML is a sound chain, but a "
        "candidate whose only ML is one fine-tuning script should not come out MATCHED "
        "on 'strong ML fundamentals'.",
    )
    inference_hop_decay: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description="Per-hop confidence multiplier for inferred skills. Affects "
        "reporting and topic ordering only -- status comes from graph position and "
        "hop count, never from a confidence threshold.",
    )
    must_have_requires_explicit: bool = Field(
        default=True,
        description="Forbid PREREQ_IMPLIED evidence from reaching MATCHED on a "
        "must-have. PyTorch entails Python, but says nothing about whether the "
        "candidate writes decent Python -- and must-haves are exactly what an "
        "interview should probe. Deliberately does NOT apply to SPECIALIZATION: "
        "holding Pandas really does satisfy a data-analysis must-have.",
    )
    node_embedding_cache_dir: Path = Field(
        default=_REPO_ROOT / "src" / "knowledge" / "data" / "embeddings",
        description="Where the precomputed node vector cache (.npz) is written. Not "
        "committed: the filename carries the embedding model and a hash of the "
        "ontology, so a stale cache is regenerated rather than silently misused.",
    )

    # -- Retry knobs (read by core.llm) -------------------------------------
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

    @model_validator(mode="after")
    def _thresholds_ordered(self) -> Self:
        """A partial band above the matched band would make PARTIAL unreachable."""
        if self.partial_threshold > self.matched_threshold:
            msg = (
                f"partial_threshold ({self.partial_threshold}) must be <= "
                f"matched_threshold ({self.matched_threshold})"
            )
            raise ValueError(msg)
        return self

    # -- Max Number Of Topics to Focus On -------------------------------------
    max_focus_topics: int = Field(
        default=10,
        ge=2,
        description="The Max Number Of Interview Topics To Focus On",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
