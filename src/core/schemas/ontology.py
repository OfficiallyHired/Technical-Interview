from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from pydantic import ConfigDict, Field, field_validator, model_validator

from core.schemas.base import OntologyModel
from core.schemas.constants import NODE_ID_PATTERN
from core.schemas.enums import EdgeKind, SkillCategory

NodeId = str


@dataclass(frozen=True, slots=True)
class ImplicationPath:
    target: NodeId
    hops: int
    path: tuple[NodeId, ...]
    kinds: tuple[EdgeKind, ...]

    @property
    def dominant_kind(self) -> EdgeKind:
        return (
            EdgeKind.PREREQ
            if all(kind is EdgeKind.PREREQ for kind in self.kinds)
            else EdgeKind.BROADER
        )


class OntologyNode(OntologyModel):
    id: str = Field(
        description="Stable slug, never renamed. Referenced by edges and by "
        "MatchProvenance in API responses."
    )
    label: str = Field(min_length=1, description="Canonical human-readable name.")
    category: SkillCategory
    aliases: list[str] = Field(
        default_factory=list,
        description="Surface forms the resolver should map to this node. This list is "
        "the primary accuracy lever: when resolution quality is poor the fix is more "
        "aliases, never a lower similarity threshold.",
    )
    definition: str = Field(
        min_length=1,
        description="One sentence. Embedded as '{label}: {definition}' for the "
        "resolver's fallback path, so it must describe the skill rather than "
        "restate the label.",
    )

    @field_validator("id")
    @classmethod
    def _slug_shaped(cls, node_id: str) -> str:
        if not NODE_ID_PATTERN.match(node_id):
            msg = (
                f"node id {node_id!r} must be a lowercase underscore slug "
                f"matching {NODE_ID_PATTERN.pattern}"
            )
            raise ValueError(msg)
        return node_id

    @field_validator("aliases")
    @classmethod
    def _aliases_non_blank(cls, aliases: list[str]) -> list[str]:
        cleaned = [alias.strip() for alias in aliases if alias.strip()]
        if len(set(cleaned)) != len(cleaned):
            msg = f"duplicate aliases within one node: {cleaned}"
            raise ValueError(msg)
        return cleaned


class OntologyEdge(OntologyModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        frozen=True,
        populate_by_name=True,
    )
    from_id: str = Field(alias="from")
    to_id: str = Field(alias="to")
    kind: EdgeKind
    note: str = Field(
        default="",
        description="One sentence justifying the edge. Mandatory on hard edges -- it "
        "is the review artifact, not documentation. An edge whose author cannot "
        "justify it in one sentence is an edge that should not exist.",
    )

    @model_validator(mode="after")
    def _hard_edges_are_justified(self) -> Self:
        if self.kind.is_hard and not self.note:
            msg = (
                f"{self.kind.value} edge {self.from_id} -> {self.to_id} needs a `note` "
                f"justifying it; hard edges are closed over transitively and a wrong "
                f"one is systematically wrong for every candidate in that subtree"
            )
            raise ValueError(msg)
        if self.from_id == self.to_id:
            msg = f"self-edge on {self.from_id!r}"
            raise ValueError(msg)
        return self


class OntologyPack(OntologyModel):
    version: int = Field(ge=1)
    pack: str = Field(min_length=1, description="Pack name, e.g. 'core' or 'mldl'.")
    nodes: list[OntologyNode] = Field(default_factory=list)
    edges: list[OntologyEdge] = Field(default_factory=list)


__all__ = [
    "ImplicationPath",
    "NodeId",
    "OntologyEdge",
    "OntologyNode",
    "OntologyPack",
]
