from __future__ import annotations


from core.schemas.constants import (
    CLAIMED_ONLY_CONFIDENCE,
    DEPTH_CONFIDENCE,
)
from core import (
    HeldSkill,
    HeldSkills,
    ImplicationPath,
    MatchEvidenceKind,
    MatchStatus,
    NodeId,
    RequirementVerdict,
    Settings,
    SkillClaim,
    get_settings,
)
from knowledge.graph import SkillGraph
from logs.logger import get_logger

logger = get_logger("ontology")


def _confidence(claim: SkillClaim) -> float:
    if claim.claimed_only:
        return CLAIMED_ONLY_CONFIDENCE
    return DEPTH_CONFIDENCE.get(claim.depth, CLAIMED_ONLY_CONFIDENCE)


def build_held_skills(
    graph: SkillGraph,
    claims: list[SkillClaim],
    settings: Settings | None = None,
) -> HeldSkills:
    settings = settings or get_settings()
    explicit: dict[NodeId, HeldSkill] = {}
    for claim in claims:
        if claim.node_id not in graph:
            continue
        base = _confidence(claim)
        existing = explicit.get(claim.node_id)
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
                continue
            confidence = source.confidence * (settings.inference_hop_decay**reach.hops)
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
    logger.info("held skills: explicit=%d inferred=%d", len(explicit), len(inferred))
    return HeldSkills(explicit=explicit, inferred=inferred)


def _prefer(candidate: HeldSkill, incumbent: HeldSkill) -> bool:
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


def _is_informative_ancestor(
    graph: SkillGraph, node_id: NodeId, settings: Settings
) -> bool:
    return len(graph.specializations_of(node_id)) <= settings.generalization_max_fanout


def classify_requirement(
    graph: SkillGraph,
    held: HeldSkills,
    requirement_node: NodeId,
    *,
    must_have: bool = False,
    settings: Settings | None = None,
) -> RequirementVerdict:
    settings = settings or get_settings()
    if requirement_node not in graph:
        return RequirementVerdict(MatchStatus.GAP, MatchEvidenceKind.NONE)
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
    entailed = held.inferred.get(requirement_node)
    if entailed is not None:
        return _classify_entailed(entailed, must_have=must_have, settings=settings)
    for parent in graph.implied_by(requirement_node):
        if parent in held.explicit and _is_informative_ancestor(
            graph, parent, settings
        ):
            source = held.explicit[parent]
            return RequirementVerdict(
                status=MatchStatus.PARTIAL,
                kind=MatchEvidenceKind.GENERALIZATION,
                evidence_node=parent,
                path=(parent, requirement_node),
                hops=1,
                confidence=source.confidence * settings.inference_hop_decay,
            )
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
        status = MatchStatus.PARTIAL
    elif entailed.hops > settings.inference_matched_max_hops:
        status = MatchStatus.PARTIAL
    elif kind is MatchEvidenceKind.BROADER_IMPLIED:
        status = MatchStatus.PARTIAL
    elif (
        kind is MatchEvidenceKind.PREREQ_IMPLIED
        and must_have
        and settings.must_have_requires_explicit
    ):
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
    "build_held_skills",
    "classify_requirement",
]
