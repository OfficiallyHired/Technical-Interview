"""On-disk format of a curated skill ontology pack.

This module owns the YAML contract and nothing else: field shape, per-record
validation, and the vocabulary of edge kinds. Whole-graph invariants (acyclicity,
alias uniqueness, closure caps) belong to `loader.py`, which is the only place that
can see every pack at once.

The models here are deliberately *not* exported through `core` -- the API contract
must not learn the ontology's internal vocabulary.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core import SkillCategory

# Node ids are slugs, referenced by edges and by MatchProvenance in API responses.
# They are permanent: renaming one silently invalidates every golden test and every
# stored profile that quoted it.
NODE_ID_PATTERN = re.compile(r"^[a-z0-9]+(_[a-z0-9]+)*$")


class EdgeKind(str, Enum):
    """How an edge may be traversed.

    PREREQ and BROADER are *hard* implications: closed over transitively, because
    "PyTorch requires Python" and "PyTorch is a kind of deep learning framework" both
    chain soundly. ENHANCES and CO_OCCURS are *soft*: traversed exactly one hop and
    never closed over. Association is not transitive -- closing over it would connect
    everything to everything within two hops and quietly inflate every score.
    """

    PREREQ = "prereq"
    BROADER = "broader"
    ENHANCES = "enhances"
    CO_OCCURS = "co_occurs"

    @property
    def is_hard(self) -> bool:
        return self in _HARD_KINDS


_HARD_KINDS: frozenset[EdgeKind] = frozenset({EdgeKind.PREREQ, EdgeKind.BROADER})


class _OntologyModel(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",  # a typo'd key in the YAML is an authoring bug, not a comment
        frozen=True,
    )


class OntologyNode(_OntologyModel):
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
    tags: list[str] = Field(default_factory=list)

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


class OntologyEdge(_OntologyModel):
    """A directed relationship, always pointing specific/dependent -> general.

    `pytorch --prereq--> python` reads "PyTorch requires Python". That direction is
    chosen because it is the one that reads correctly in YAML at authoring time, which
    is where the human errors happen. See `graph.py` for what it implies downstream.
    """

    from_id: str = Field(alias="from")
    to_id: str = Field(alias="to")
    kind: EdgeKind
    note: str = Field(
        default="",
        description="One sentence justifying the edge. Mandatory on hard edges -- it "
        "is the review artifact, not documentation. An edge whose author cannot "
        "justify it in one sentence is an edge that should not exist.",
    )

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        frozen=True,
        populate_by_name=True,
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


class OntologyPack(_OntologyModel):
    """One YAML file. Packs are merged by the loader into a single SkillGraph."""

    version: int = Field(ge=1)
    pack: str = Field(min_length=1, description="Pack name, e.g. 'core' or 'mldl'.")
    nodes: list[OntologyNode] = Field(default_factory=list)
    edges: list[OntologyEdge] = Field(default_factory=list)


__all__ = [
    "NODE_ID_PATTERN",
    "EdgeKind",
    "OntologyEdge",
    "OntologyNode",
    "OntologyPack",
]
