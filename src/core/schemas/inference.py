from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from core.schemas.enums import (
    EdgeKind,
    MatchEvidenceKind,
    MatchStatus,
    ResolutionMethod,
    SkillDepth,
)
from core.schemas.ontology import NodeId

NO_EVIDENCE_EXPLANATION = "no related skill in the candidate's profile"
DURATION_EXPLANATION = (
    "scored from stated years of experience, not from the skill graph"
)
TEXT_FALLBACK_EXPLANATION = (
    "decided from the CV text; the ontology does not recognise this term"
)


def explain_evidence(
    kind: MatchEvidenceKind,
    evidence_node: NodeId | None,
    path: Sequence[NodeId],
    hops: int,
    note: str = "",
) -> str:
    if kind is MatchEvidenceKind.DURATION:
        return note or DURATION_EXPLANATION
    if kind is MatchEvidenceKind.TEXT_FALLBACK:
        return note or TEXT_FALLBACK_EXPLANATION
    if evidence_node is None:
        return NO_EVIDENCE_EXPLANATION
    chain = " -> ".join(path) if path else evidence_node
    rendered = f"{chain} ({kind.value}, {hops} hop(s))"
    return f"{rendered}; {note}" if note else rendered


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
        return explain_evidence(self.kind, self.evidence_node, self.path, self.hops)


__all__ = [
    "HeldSkill",
    "HeldSkills",
    "RequirementVerdict",
    "Resolution",
    "SkillClaim",
    "explain_evidence",
]
