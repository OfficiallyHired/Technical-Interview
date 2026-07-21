from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from core.schemas.enums import (
    EdgeKind,
    MatchEvidenceKind,
    MatchStatus,
    ResolutionMethod,
    SkillDepth,
)
from core.schemas.ontology import NodeId


@dataclass(frozen=True, slots=True)
class Resolution:
    surface: str
    node_id: NodeId | None
    method: ResolutionMethod
    score: float | None = None
    runner_up: NodeId | None = None

    @property
    def resolved(self) -> bool:
        return self.node_id is not None


@dataclass(frozen=True, slots=True)
class SkillClaim:
    node_id: NodeId
    depth: SkillDepth = SkillDepth.HANDS_ON
    claimed_only: bool = False

    @property
    def demonstrated(self) -> bool:
        return not self.claimed_only and self.depth is not SkillDepth.MENTIONED


@dataclass(frozen=True, slots=True)
class HeldSkill:
    node_id: NodeId
    confidence: float
    demonstrated: bool
    source_node: NodeId
    hops: int
    path: tuple[NodeId, ...]
    kinds: tuple[EdgeKind, ...]

    @property
    def is_explicit(self) -> bool:
        return self.hops == 0

    @property
    def evidence_kind(self) -> MatchEvidenceKind:
        if self.is_explicit:
            return MatchEvidenceKind.EXPLICIT
        if all(kind is EdgeKind.PREREQ for kind in self.kinds):
            return MatchEvidenceKind.PREREQ_IMPLIED
        if all(kind is EdgeKind.BROADER for kind in self.kinds):
            return MatchEvidenceKind.SPECIALIZATION
        return MatchEvidenceKind.BROADER_IMPLIED


@dataclass(frozen=True)
class HeldSkills:
    explicit: Mapping[NodeId, HeldSkill]
    inferred: Mapping[NodeId, HeldSkill]

    def get(self, node_id: NodeId) -> HeldSkill | None:
        return self.explicit.get(node_id) or self.inferred.get(node_id)

    def __contains__(self, node_id: object) -> bool:
        return node_id in self.explicit or node_id in self.inferred

    @property
    def node_ids(self) -> frozenset[NodeId]:
        return frozenset(self.explicit) | frozenset(self.inferred)


@dataclass(frozen=True, slots=True)
class RequirementVerdict:
    status: MatchStatus
    kind: MatchEvidenceKind
    evidence_node: NodeId | None = None
    path: tuple[NodeId, ...] = ()
    hops: int = 0
    confidence: float = 0.0

    @property
    def explanation(self) -> str:
        if self.evidence_node is None:
            return "no related skill in the candidate's profile"
        chain = " -> ".join(self.path) if self.path else self.evidence_node
        return f"{chain} ({self.kind.value}, {self.hops} hop(s))"


__all__ = [
    "HeldSkill",
    "HeldSkills",
    "RequirementVerdict",
    "Resolution",
    "SkillClaim",
]
