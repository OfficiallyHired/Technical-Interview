from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    computed_field,
    field_serializer,
    model_serializer,
)

from core.schemas.base import LLMResponse, Schema
from core.schemas.cv import SkillEvidence
from core.schemas.enums import MatchEvidenceKind, MatchStatus, ResolutionMethod
from core.schemas.inference import RequirementVerdict, explain_evidence
from core.schemas.jd import JDRequirement


class NarrativeResponse(LLMResponse):
    strengths: list[str] = Field(
        default_factory=list,
        description=(
            "Where the candidate strongly meets the role, in plain language, drawn "
            "from matched rows only. Name the requirement and the matching skill. "
            "One item per strength."
        ),
    )
    gaps: list[str] = Field(
        default_factory=list,
        description=(
            "Where the candidate falls short, drawn from gap rows first and then "
            "partial rows. Lead with must-have gaps. One item per gap."
        ),
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description=(
            "What the interview should probe and why the table warrants it. Concrete "
            "topics, not advice to the candidate. One item per recommendation."
        ),
    )


class MatchProvenance(Schema):
    kind: MatchEvidenceKind = Field(
        default=MatchEvidenceKind.NONE,
        description="The relationship that decided this row.",
    )
    requirement_node: str | None = Field(
        default=None,
        description="Ontology node the requirement resolved to, or null if unresolved.",
    )
    evidence_node: str | None = Field(
        default=None,
        description="Ontology node from the candidate's profile that satisfied it.",
    )
    path: list[str] = Field(
        default_factory=list,
        description="Node ids from the evidence to the requirement, inclusive of both.",
    )
    hops: int = Field(
        default=0,
        ge=0,
        description="Edges traversed. 0 means the skill was listed outright.",
    )
    resolution_method: ResolutionMethod = Field(
        default=ResolutionMethod.UNRESOLVED,
        description="How the requirement text was mapped onto a node.",
    )
    resolution_score: float | None = Field(
        default=None,
        description="Cosine achieved, when resolution_method is EMBEDDING.",
    )
    note: str = Field(
        default="",
        description="Free-text elaboration, e.g. why a fallback row was decided as it was.",
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def explanation(self) -> str:
        return explain_evidence(
            self.kind, self.evidence_node, self.path, self.hops, self.note
        )

    @field_serializer("resolution_score")
    def _round_resolution_score(self, value: float | None) -> float | None:
        return None if value is None else round(value, 3)


class RequirementMatch(Schema):
    requirement: JDRequirement = Field(
        description="The JD requirement being evaluated.",
    )
    matched_evidence: SkillEvidence | None = Field(
        default=None,
        description="The listed CV skill behind this row, when one can be named. Null "
        "for gaps, and also when the evidence came from a project technology or an "
        "inference chain rather than a listed skill.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "How much weight the evidence carries, 0..1. Its meaning depends on "
            "provenance.kind: EXPLICIT is depth-derived, inferred kinds decay per hop, "
            "DURATION is a years ratio, TEXT_FALLBACK is a raw cosine. Status is never "
            "derived from this value -- it comes from graph position."
        ),
    )
    provenance: MatchProvenance = Field(
        default_factory=MatchProvenance,
        description="The reasoning behind `status`, auditable against the ontology.",
    )
    status: MatchStatus = Field(
        description="matched, partial, or gap -- decided by graph position, not by a "
        "similarity threshold.",
    )

    @field_serializer("confidence")
    def _round_confidence(self, value: float) -> float:
        return round(value, 3)


class AlignmentAnalysis(Schema):
    matches: list[RequirementMatch] = Field(
        default_factory=list,
        description="Per-requirement match rows underpinning the score.",
    )
    overall_score: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description=(
            "Weighted alignment score 0..100, computed deterministically (must-haves "
            "weighted above nice-to-haves). Do not invent this value. Null when the "
            "role fell below min_ontology_coverage: a score of 0 would read as "
            "'assessed and unqualified' when the truth is 'outside what this system "
            "can assess'. Read scope_note before reporting the absence."
        ),
    )
    scope_note: str | None = Field(
        default=None,
        description="Set when the role is outside the graph's domain and no score is "
        "reported. Null means the score stands on its own.",
    )
    must_have_coverage: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction (0..1) of must-have requirements classified as matched.",
    )
    nice_to_have_coverage: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Fraction (0..1) of nice-to-have requirements classified as matched.",
    )
    strengths: list[str] = Field(
        default_factory=list,
        description="Where the candidate strongly meets the role, in plain language.",
    )
    gaps: list[str] = Field(
        default_factory=list,
        description="Where the candidate falls short of the role's requirements.",
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description="Concrete suggestions for where the interview should focus.",
    )
    seniority_note: str | None = Field(
        default=None,
        description="Deterministic remark when the candidate's level differs from the "
        "one the role asks for. Computed from the two seniority signals, never guessed.",
    )
    ontology_coverage: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of requirements the skill graph recognised. When this is low the "
            "graph is not doing the work, the capped text fallback is."
        ),
    )

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """Round the scores to three decimals and drop the note fields when they are
        null -- a null seniority_note or scope_note is noise in the output, not signal.
        Serialization only; the raw values stay full-precision for the decisions built
        on them (e.g. screening thresholds)."""
        data = dict(handler(self))
        for key in (
            "overall_score",
            "must_have_coverage",
            "nice_to_have_coverage",
            "ontology_coverage",
        ):
            value = data.get(key)
            if isinstance(value, float):
                data[key] = round(value, 3)
        for key in ("seniority_note", "scope_note"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


@dataclass(frozen=True)
class ScoreTable:
    matches: list[RequirementMatch]
    overall_score: float
    must_have_coverage: float
    nice_to_have_coverage: float
    unresolved_requirements: tuple[str, ...] = ()
    unresolved_cv_skills: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraphAlignment:
    table: ScoreTable
    verdicts: Mapping[str, RequirementVerdict] = field(default_factory=dict)
    unresolved_requirements: tuple[str, ...] = ()
    unresolved_cv_skills: tuple[str, ...] = ()

    @property
    def ontology_coverage(self) -> float:
        total = len(self.table.matches)
        if total == 0:
            return 1.0
        return (total - len(self.unresolved_requirements)) / total


__all__ = [
    "AlignmentAnalysis",
    "GraphAlignment",
    "MatchProvenance",
    "NarrativeResponse",
    "RequirementMatch",
    "ScoreTable",
]
