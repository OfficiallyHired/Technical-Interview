"""Deterministic inference: what a candidate holds, and whether it satisfies a need.

Two steps, both pure functions of graph position. No thresholds decide status; no LLM
is consulted; the same inputs always produce the same table.

1. `build_held_skills` expands explicitly listed skills into everything they entail,
   by transitive closure over hard edges. Listing PyTorch entails Python.

2. `classify_requirement` asks where a required node sits relative to that held set,
   and reports both the answer and the path that produced it.

THE ASYMMETRY
-------------
Everything here turns on one fact, and it cuts in exactly one direction::

    holding a SPECIALIZATION satisfies a requirement
        Pandas         satisfies "data analysis"          -> MATCHED

    holding a GENERALIZATION does not
        "machine learning" does not satisfy "reinforcement learning" -> PARTIAL

Cosine similarity cannot express that difference -- it is symmetric, and both pairs
look equally "related" to it. That is the whole reason this module exists, and why the
old scorer needed an LLM guardrail to clean up after it.

Note that both directions come out of `implied_by`, distinguished by which edges the
path used. `specializations_of` is the same relation viewed from the other end; it is
not used for classification precisely because it flattens `prereq` and `broader`
together, and the difference between "requires" and "is a kind of" is what separates
MATCHED from PARTIAL here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from core import MatchEvidenceKind, MatchStatus, Settings, SkillDepth, get_settings
from knowledge.graph import ImplicationPath, NodeId, SkillGraph
from knowledge.ontology_schema import EdgeKind
from logs.logger import get_logger

logger = get_logger("ontology")

# How much an explicit claim is worth before hop decay. Frozen in code rather than
# exposed as config: these are semantics (what the depth levels mean), not tuning.
_DEPTH_CONFIDENCE: dict[SkillDepth, float] = {
    SkillDepth.EXPERT_SIGNAL: 1.0,
    SkillDepth.HANDS_ON: 0.9,
    SkillDepth.MENTIONED: 0.6,
}
_CLAIMED_ONLY_CONFIDENCE = 0.6


@dataclass(frozen=True, slots=True)
class SkillClaim:
    """One resolved CV skill. Decoupled from CVAnalysis so this layer stays pure."""

    node_id: NodeId
    depth: SkillDepth = SkillDepth.HANDS_ON
    claimed_only: bool = False

    @property
    def demonstrated(self) -> bool:
        """Backed by evidence, rather than merely listed.

        Same rule the old scorer used in `classify_against_skill`: a skill with no
        evidence snippet, or mentioned only in passing, caps out at PARTIAL. Keeping it
        is what stops a candidate from subsuming a whole subtree by listing its root.
        """
        return not self.claimed_only and self.depth is not SkillDepth.MENTIONED


@dataclass(frozen=True, slots=True)
class HeldSkill:
    """A node the candidate holds, explicitly or by entailment."""

    node_id: NodeId
    confidence: float
    demonstrated: bool
    source_node: NodeId  # equals node_id when explicit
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
    """Everything the candidate holds, keyed by node."""

    explicit: Mapping[NodeId, HeldSkill]
    inferred: Mapping[NodeId, HeldSkill]

    def get(self, node_id: NodeId) -> HeldSkill | None:
        """Explicit wins over inferred -- a listed skill is stronger evidence."""
        return self.explicit.get(node_id) or self.inferred.get(node_id)

    def __contains__(self, node_id: object) -> bool:
        return node_id in self.explicit or node_id in self.inferred

    @property
    def node_ids(self) -> frozenset[NodeId]:
        return frozenset(self.explicit) | frozenset(self.inferred)


def _confidence(claim: SkillClaim) -> float:
    if claim.claimed_only:
        return _CLAIMED_ONLY_CONFIDENCE
    return _DEPTH_CONFIDENCE.get(claim.depth, _CLAIMED_ONLY_CONFIDENCE)


def build_held_skills(
    graph: SkillGraph,
    claims: list[SkillClaim],
    settings: Settings | None = None,
) -> HeldSkills:
    """Expand explicit claims into their transitive closure over hard edges."""
    settings = settings or get_settings()

    explicit: dict[NodeId, HeldSkill] = {}
    for claim in claims:
        if claim.node_id not in graph:
            continue
        base = _confidence(claim)
        existing = explicit.get(claim.node_id)
        # The same node can be claimed twice (a skill and a project technology). Keep
        # the stronger evidence rather than whichever happened to be resolved last.
        if existing is None or base > existing.confidence:
            explicit[claim.node_id] = HeldSkill(
                node_id=claim.node_id,
                confidence=base,
                demonstrated=claim.demonstrated,
                source_node=claim.node_id,
                hops=0,
                path=(claim.node_id,),
                kinds=(),
            )

    inferred: dict[NodeId, HeldSkill] = {}
    for source in explicit.values():
        reached: dict[NodeId, ImplicationPath] = graph.implied_by(
            source.node_id, max_hops=settings.inference_max_hops
        )
        for node_id, reach in reached.items():
            if node_id in explicit:
                continue  # an explicit claim is never downgraded to an inference
            confidence = source.confidence * (
                settings.inference_hop_decay**reach.hops
            )
            candidate = HeldSkill(
                node_id=node_id,
                confidence=confidence,
                demonstrated=source.demonstrated,
                source_node=source.node_id,
                hops=reach.hops,
                path=reach.path,
                kinds=reach.kinds,
            )
            incumbent = inferred.get(node_id)
            if incumbent is None or _prefer(candidate, incumbent):
                inferred[node_id] = candidate

    logger.info(
        "held skills: explicit=%d inferred=%d", len(explicit), len(inferred)
    )
    return HeldSkills(explicit=explicit, inferred=inferred)


def _prefer(candidate: HeldSkill, incumbent: HeldSkill) -> bool:
    """Prefer demonstrated evidence, then higher confidence, then a shorter path.

    Deterministic and total, so the winner never depends on iteration order -- which
    would make provenance differ between runs on identical input.
    """
    return (
        candidate.demonstrated,
        candidate.confidence,
        -candidate.hops,
        candidate.source_node,
    ) > (
        incumbent.demonstrated,
        incumbent.confidence,
        -incumbent.hops,
        incumbent.source_node,
    )


@dataclass(frozen=True, slots=True)
class RequirementVerdict:
    """A status with the reasoning attached. Every field is reconstructible by hand."""

    status: MatchStatus
    kind: MatchEvidenceKind
    evidence_node: NodeId | None = None
    path: tuple[NodeId, ...] = ()
    hops: int = 0
    confidence: float = 0.0

    @property
    def explanation(self) -> str:
        """One line a human can check against the ontology, for logs and prompts."""
        if self.evidence_node is None:
            return "no related skill in the candidate's profile"
        chain = " -> ".join(self.path) if self.path else self.evidence_node
        return f"{chain} ({self.kind.value}, {self.hops} hop(s))"


def classify_requirement(
    graph: SkillGraph,
    held: HeldSkills,
    requirement_node: NodeId,
    *,
    must_have: bool = False,
    settings: Settings | None = None,
) -> RequirementVerdict:
    """Decide MATCHED / PARTIAL / GAP for one resolved requirement.

    Checked strongest-first, and the first rule that fires wins.
    """
    settings = settings or get_settings()

    if requirement_node not in graph:
        return RequirementVerdict(MatchStatus.GAP, MatchEvidenceKind.NONE)

    # 1. Listed outright.
    direct = held.explicit.get(requirement_node)
    if direct is not None:
        status = MatchStatus.MATCHED if direct.demonstrated else MatchStatus.PARTIAL
        return RequirementVerdict(
            status=status,
            kind=MatchEvidenceKind.EXPLICIT,
            evidence_node=direct.node_id,
            path=direct.path,
            hops=0,
            confidence=direct.confidence,
        )

    # 2. Entailed by something listed -- either a specialization of the requirement
    #    (Pandas => data analysis) or a prerequisite of it (PyTorch => Python).
    entailed = held.inferred.get(requirement_node)
    if entailed is not None:
        return _classify_entailed(entailed, must_have=must_have, settings=settings)

    # 3. The candidate holds a generalization: they have the parent concept but not
    #    the specific skill. Worth an interview question, never a match.
    for parent in graph.implied_by(requirement_node):
        if parent in held.explicit:
            source = held.explicit[parent]
            return RequirementVerdict(
                status=MatchStatus.PARTIAL,
                kind=MatchEvidenceKind.GENERALIZATION,
                evidence_node=parent,
                path=(parent, requirement_node),
                hops=1,
                confidence=source.confidence * settings.inference_hop_decay,
            )

    # 4. An adjacent skill only. One hop, never closed over, never better than PARTIAL.
    for neighbour in sorted(graph.associates_of(requirement_node)):
        if neighbour in held.explicit:
            source = held.explicit[neighbour]
            return RequirementVerdict(
                status=MatchStatus.PARTIAL,
                kind=MatchEvidenceKind.ASSOCIATED,
                evidence_node=neighbour,
                path=(neighbour, requirement_node),
                hops=1,
                confidence=source.confidence * settings.inference_hop_decay,
            )

    return RequirementVerdict(MatchStatus.GAP, MatchEvidenceKind.NONE)


def _classify_entailed(
    entailed: HeldSkill, *, must_have: bool, settings: Settings
) -> RequirementVerdict:
    kind = entailed.evidence_kind
    status = MatchStatus.MATCHED

    if not entailed.demonstrated:
        # Subsuming a subtree by listing an unevidenced root is exactly the overreach
        # this system exists to catch.
        status = MatchStatus.PARTIAL
    elif entailed.hops > settings.inference_matched_max_hops:
        status = MatchStatus.PARTIAL
    elif kind is MatchEvidenceKind.BROADER_IMPLIED:
        # A mixed prereq/broader chain is a weaker claim than either pure form.
        status = MatchStatus.PARTIAL
    elif (
        kind is MatchEvidenceKind.PREREQ_IMPLIED
        and must_have
        and settings.must_have_requires_explicit
    ):
        # Entailment proves the skill was used, not that it was used well. For a
        # must-have that distinction is the interview. Deliberately not applied to
        # SPECIALIZATION, which is a genuinely sufficient demonstration.
        status = MatchStatus.PARTIAL

    return RequirementVerdict(
        status=status,
        kind=kind,
        evidence_node=entailed.source_node,
        path=entailed.path,
        hops=entailed.hops,
        confidence=entailed.confidence,
    )


__all__ = [
    "HeldSkill",
    "HeldSkills",
    "RequirementVerdict",
    "SkillClaim",
    "build_held_skills",
    "classify_requirement",
]
