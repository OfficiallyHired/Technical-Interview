from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Schema(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="ignore",
        validate_assignment=True,
        use_enum_values=False,
    )


class LLMResponse(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")


class OntologyModel(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        frozen=True,
    )


__all__ = ["LLMResponse", "OntologyModel", "Schema"]
