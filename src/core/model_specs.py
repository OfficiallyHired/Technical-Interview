from __future__ import annotations  # noqa: EXE002

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any

_PINNED_REVISION = re.compile(r"^[0-9a-f]{7,40}$")
QWEN_TASK = (
    "Given a candidate interview focus, retrieve technical interview questions "
    "that assess the requested topic at the requested seniority."
)


@dataclass(frozen=True, slots=True)
class EmbeddingModelSpec:
    key: str
    model_id: str
    revision: str
    native_dimension: int
    output_dimension: int
    batch_size_setting: str
    trust_remote_code: bool = False
    padding_side: str = "right"
    # Overrides merged into the model's HF config at load time. Snowflake's GTE code
    # defaults use_memory_efficient_attention=true, which hard-requires xformers; we
    # disable it so it falls back to PyTorch SDPA on CPU. Excluded from the fingerprint
    # (see fingerprint) because it swaps kernels, not the produced vectors.
    config_overrides: tuple[tuple[str, Any], ...] = ()
    query_prefix: str = ""
    query_template: str = "{query}"
    adapter_version: str = "query-adapter-v1"
    document_template_version: str = "question-only-v1"

    def __post_init__(self) -> None:
        if not _PINNED_REVISION.fullmatch(self.revision):
            raise ValueError(f"{self.key} must use an immutable commit revision")
        if not 1 <= self.output_dimension <= self.native_dimension:
            raise ValueError(f"Invalid output dimension for {self.key}")
        if self.padding_side not in {"left", "right"}:
            raise ValueError(f"Invalid tokenizer padding side for {self.key}")

    def format_query(self, query: str) -> str:
        return self.query_prefix + self.query_template.format(query=query)

    @property
    def query_prompt(self) -> str:
        return self.query_prefix + self.query_template.replace("{query}", "")

    @property
    def prompt_hash(self) -> str:
        return hashlib.sha256(self.query_prompt.encode("utf-8")).hexdigest()

    @property
    def fingerprint(self) -> str:
        fields = asdict(self)
        # config_overrides selects execution kernels (e.g. the attention impl) that do
        # not change the produced vectors, so they stay out of the identity that guards
        # index compatibility -- otherwise a kernel swap would force a needless reindex.
        fields.pop("config_overrides", None)
        payload = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


SNOWFLAKE_NATIVE = EmbeddingModelSpec(
    key="snowflake-native",
    model_id="Snowflake/snowflake-arctic-embed-m-v2.0",
    revision="95c2741",
    native_dimension=768,
    output_dimension=768,
    batch_size_setting="snowflake_batch_size",
    trust_remote_code=True,
    config_overrides=(
        ("use_memory_efficient_attention", False),
        ("unpad_inputs", False),
    ),
    query_prefix="query: ",
)
QWEN_NATIVE = EmbeddingModelSpec(
    key="qwen-native",
    model_id="Qwen/Qwen3-Embedding-0.6B",
    revision="97b0c61",
    native_dimension=1024,
    output_dimension=1024,
    batch_size_setting="qwen_batch_size",
    padding_side="left",
    query_template=f"Instruct: {QWEN_TASK}\nQuery:{{query}}",
)

MODEL_SPECS = {spec.key: spec for spec in (SNOWFLAKE_NATIVE, QWEN_NATIVE)}
MODEL_ALIASES = {"snowflake-768": "snowflake-native"}


def get_model_spec(key: str) -> EmbeddingModelSpec:
    resolved = MODEL_ALIASES.get(key, key)
    try:
        return MODEL_SPECS[resolved]
    except KeyError as exc:
        choices = ", ".join(sorted((*MODEL_SPECS, *MODEL_ALIASES)))
        raise ValueError(
            f"Unknown model spec {key!r}; choose one of: {choices}"
        ) from exc


def model_specs_fingerprint() -> str:
    payload = "\n".join(MODEL_SPECS[key].fingerprint for key in sorted(MODEL_SPECS))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


__all__ = [
    "MODEL_SPECS",
    "QWEN_NATIVE",
    "SNOWFLAKE_NATIVE",
    "EmbeddingModelSpec",
    "get_model_spec",
    "model_specs_fingerprint",
]
