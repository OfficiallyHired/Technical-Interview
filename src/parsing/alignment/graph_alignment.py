"""Deterministic alignment of a CV against a JD, over the skill ontology.

Drop-in replacement for `compute_score_table`. Same inputs, same `ScoreTable` out, but
every status comes from graph position rather than a cosine threshold, and every status
carries the path that produced it.

THE ASYMMETRY THIS EXISTS FOR
-----------------------------
Holding a *descendant* satisfies a requirement; holding an *ancestor* does not::

    Pandas             satisfies "data analysis"           -> MATCHED
    "machine learning" satisfies "reinforcement learning"  -> PARTIAL, never MATCHED

Cosine is symmetric and cannot express that difference, which is why the engine it
replaces needed an LLM pass to clean up after itself.

The stage order::

    1. resolve CV skills + project technologies -> ontology nodes
    2. expand to the held set by transitive closure over hard edges
    3. resolve each JD requirement, then classify it against the held set
    4. duration rows bypass the graph entirely (years ratio, unchanged)
    5. unresolved rows go to the capped text fallback

Embeddings appear in exactly one place -- step 1's resolver fallback, and only when no
alias matched. With `enable_embedding_resolution=False` the whole stage is arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from core import (
    CVAnalysis,
    EmbeddingBackend,
    JDRequirement,
    JDRequirements,
    MatchEvidenceKind,
    MatchProvenance,
    MatchStatus,
    RequirementMatch,
    ResolutionMethod,
    ScoreTable,
    Settings,
    SkillCategory,
    SkillEvidence,
    get_settings,
)
from knowledge import (
    RequirementVerdict,
    Resolver,
    SkillClaim,
    SkillGraph,
    build_held_skills,
    classify_requirement,
    load_ontology,
)
from logs.logger import get_logger
from parsing.alignment.fallback import cv_corpus, score_unresolved
from parsing.alignment.requirement_types import (
    RequirementKind,
    required_years,
    requirement_kind,
)
from parsing.alignment.scoring import coverage, overall_score

logger = get_logger("alignment")


@dataclass(frozen=True)
class GraphAlignment:
    """A ScoreTable plus the raw verdicts behind it.

    Per-row reasoning now travels on `RequirementMatch.provenance`, so consumers do not
    need this object. It is kept because `RequirementVerdict` carries the traversal in
    its native form, which is more convenient for the topic and narrative stages than
    re-reading it back off the schema.
    """

    table: ScoreTable
    verdicts: Mapping[str, RequirementVerdict] = field(default_factory=dict)
    unresolved_requirements: tuple[str, ...] = ()
    unresolved_cv_skills: tuple[str, ...] = ()

    @property
    def ontology_coverage(self) -> float:
        """Share of requirements the ontology recognised.

        The honesty metric: when this is low the graph is not doing the work, the
        fallback is, and no amount of green tests upstream will tell you that.
        """
        total = len(self.table.matches)
        if total == 0:
            return 1.0
        return (total - len(self.unresolved_requirements)) / total


@dataclass(frozen=True)
class _ResolvedCV:
    claims: list[SkillClaim]
    unresolved: list[str]
    # node id -> index into cv_analysis.skills, for naming the evidence in the report.
    skill_index: Mapping[str, int]


def _resolve_cv(cv_analysis: CVAnalysis, resolver: Resolver) -> _ResolvedCV:
    """Resolve CV skills and project technologies into graph claims, in one pass.

    Project technologies are included because they are the highest-precision resolver
    input in the whole CV -- short, concrete, name-shaped strings -- and the old engine
    only ever fed them to a cosine pool.
    """
    requests: list[tuple[str, SkillCategory | None, str]] = [
        (skill.name, skill.category, skill.evidence_snippet)
        for skill in cv_analysis.skills
    ]
    skill_count = len(requests)

    requests += [
        (technology, None, "")
        for project in cv_analysis.projects
        for technology in project.technologies
    ]

    resolutions = resolver.resolve_many(requests)
    claims: list[SkillClaim] = []
    unresolved: list[str] = []
    skill_index: dict[str, int] = {}

    for position, resolution in enumerate(resolutions):
        if resolution.node_id is None:
            unresolved.append(resolution.surface)
            continue
        if position < skill_count:
            skill = cv_analysis.skills[position]
            skill_index.setdefault(resolution.node_id, position)
            claims.append(
                SkillClaim(
                    node_id=resolution.node_id,
                    depth=skill.depth,
                    claimed_only=skill.claimed_only,
                )
            )
        else:
            # A technology named on a shipped project is demonstrated by construction:
            # the project is the evidence. It cannot be a bare claim.
            claims.append(SkillClaim(node_id=resolution.node_id))

    return _ResolvedCV(claims, unresolved, skill_index)


def _score_duration(
    requirement: JDRequirement, cv_years: float | None, settings: Settings
) -> RequirementMatch:
    """Tenure requirements never touch the graph -- years are already a number."""
    tenure = MatchProvenance(
        kind=MatchEvidenceKind.DURATION,
        resolution_method=ResolutionMethod.LEXICAL,
        note="scored from stated years of experience, not from the skill graph",
    )

    needed = required_years(requirement.text)
    if needed is None or needed <= 0:
        return RequirementMatch(
            requirement=requirement,
            confidence=1.0,
            provenance=tenure,
            status=MatchStatus.MATCHED,
        )

    if cv_years is None:
        return RequirementMatch(
            requirement=requirement,
            confidence=0.0,
            provenance=tenure,
            status=MatchStatus.GAP,
        )

    ratio = cv_years / needed
    if cv_years >= needed:
        status = MatchStatus.MATCHED
    elif ratio >= settings.duration_partial_ratio:
        status = MatchStatus.PARTIAL
    else:
        status = MatchStatus.GAP

    return RequirementMatch(
        requirement=requirement,
        confidence=min(ratio, 1.0),
        provenance=tenure,
        status=status,
    )


def _evidence_for(
    verdict: RequirementVerdict, cv_analysis: CVAnalysis, claim_nodes: Mapping[str, int]
) -> SkillEvidence | None:
    """The CV skill behind a verdict, when one can be named.

    Only explicit skills map back to a listed `SkillEvidence`; a match reached through
    a project technology or an inference chain has no single skill to point at, and
    saying so is better than attaching a misleading one.
    """
    if verdict.evidence_node is None:
        return None
    index = claim_nodes.get(verdict.evidence_node)
    return cv_analysis.skills[index] if index is not None else None


def compute_graph_alignment(
    cv_analysis: CVAnalysis,
    jd_requirements: JDRequirements,
    embeddings: EmbeddingBackend | None = None,
    settings: Settings | None = None,
    graph: SkillGraph | None = None,
) -> GraphAlignment:
    settings = settings or get_settings()
    graph = graph if graph is not None else load_ontology(tuple(settings.ontology_packs))
    resolver = Resolver(graph, embeddings, settings)

    requirements = jd_requirements.requirements
    if not requirements:
        logger.warning("JD produced no requirements; alignment has nothing to score")
        return GraphAlignment(ScoreTable([], 0.0, 1.0, 1.0))

    resolved_cv = _resolve_cv(cv_analysis, resolver)
    held = build_held_skills(graph, resolved_cv.claims, settings)

    kinds = [requirement_kind(r.text) for r in requirements]
    skill_rows = [
        (position, requirement)
        for position, (requirement, kind) in enumerate(zip(requirements, kinds, strict=True))
        if kind is RequirementKind.SKILL
    ]

    requirement_resolutions = resolver.resolve_many(
        [
            (requirement.topic or requirement.text, requirement.category, "")
            for _position, requirement in skill_rows
        ]
    )

    corpus = cv_corpus(cv_analysis)
    matches: list[RequirementMatch | None] = [None] * len(requirements)
    verdicts: dict[str, RequirementVerdict] = {}
    unresolved_requirements: list[str] = []

    for (position, requirement), resolution in zip(
        skill_rows, requirement_resolutions, strict=True
    ):
        if resolution.node_id is None:
            unresolved_requirements.append(requirement.topic or requirement.text)
            status, kind, confidence = score_unresolved(requirement, corpus, settings)
            verdicts[requirement.text] = RequirementVerdict(
                status=status, kind=kind, confidence=confidence
            )
            matches[position] = RequirementMatch(
                requirement=requirement,
                matched_evidence=None,
                confidence=confidence,
                provenance=MatchProvenance(
                    kind=kind,
                    resolution_method=ResolutionMethod.UNRESOLVED,
                    resolution_score=resolution.score,
                    note=(
                        "the ontology does not recognise this term; decided by "
                        "whole-word presence in the CV and capped below MATCHED"
                    ),
                ),
                status=status,
            )
            continue

        verdict = classify_requirement(
            graph,
            held,
            resolution.node_id,
            must_have=requirement.must_have,
            settings=settings,
        )
        verdicts[requirement.text] = verdict
        matches[position] = RequirementMatch(
            requirement=requirement,
            matched_evidence=(
                _evidence_for(verdict, cv_analysis, resolved_cv.skill_index)
                if verdict.status is not MatchStatus.GAP
                else None
            ),
            confidence=verdict.confidence,
            provenance=MatchProvenance(
                kind=verdict.kind,
                requirement_node=resolution.node_id,
                evidence_node=verdict.evidence_node,
                path=list(verdict.path),
                hops=verdict.hops,
                resolution_method=resolution.method,
                resolution_score=resolution.score,
            ),
            status=verdict.status,
        )

    for position, (requirement, row_kind) in enumerate(
        zip(requirements, kinds, strict=True)
    ):
        if row_kind is RequirementKind.DURATION:
            row = _score_duration(requirement, cv_analysis.years_of_experience, settings)
            matches[position] = row
            verdicts[requirement.text] = RequirementVerdict(
                status=row.status,
                kind=MatchEvidenceKind.DURATION,
                confidence=row.confidence,
            )

    ordered = [row for row in matches if row is not None]
    if len(ordered) != len(requirements):  # pragma: no cover - structural guard
        msg = f"produced {len(ordered)} rows for {len(requirements)} requirements"
        raise RuntimeError(msg)

    table = ScoreTable(
        matches=ordered,
        overall_score=overall_score(ordered, settings),
        must_have_coverage=coverage(ordered, must_have=True),
        nice_to_have_coverage=coverage(ordered, must_have=False),
        unresolved_requirements=tuple(unresolved_requirements),
        unresolved_cv_skills=tuple(resolved_cv.unresolved),
    )

    result = GraphAlignment(
        table=table,
        verdicts=verdicts,
        unresolved_requirements=tuple(unresolved_requirements),
        unresolved_cv_skills=tuple(resolved_cv.unresolved),
    )
    logger.info(
        "graph alignment: requirements=%d claims=%d held=%d score=%.1f "
        "must_have_coverage=%.2f ontology_coverage=%.2f",
        len(requirements),
        len(resolved_cv.claims),
        len(held.node_ids),
        table.overall_score,
        table.must_have_coverage,
        result.ontology_coverage,
    )
    if resolved_cv.unresolved:
        logger.warning(
            "ontology.unresolved cv_skills=%s", sorted(set(resolved_cv.unresolved))
        )
    return result


def compute_graph_score_table(
    cv_analysis: CVAnalysis,
    jd_requirements: JDRequirements,
    embeddings: EmbeddingBackend | None = None,
    settings: Settings | None = None,
) -> ScoreTable:
    """Signature-compatible with `compute_score_table`, for the pipeline dispatch."""
    return compute_graph_alignment(
        cv_analysis, jd_requirements, embeddings, settings
    ).table


__all__ = ["GraphAlignment", "compute_graph_alignment", "compute_graph_score_table"]
