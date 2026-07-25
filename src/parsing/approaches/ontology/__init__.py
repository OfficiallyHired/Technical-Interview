from __future__ import annotations

from dataclasses import dataclass

from core import CVAnalysis, JDRequirements, Settings, get_settings
from knowledge import SkillGraph, load_ontology
from parsing.alignment.graph_alignment import compute_graph_alignment
from parsing.approaches.base import ApproachResult


@dataclass
class OntologyApproach:
    name: str = "ontology"
    settings: Settings | None = None
    graph: SkillGraph | None = None

    def run(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> ApproachResult:
        settings = self.settings or get_settings()
        graph = (
            self.graph
            if self.graph is not None
            else load_ontology(tuple(settings.ontology_packs))
        )

        table = compute_graph_alignment(
            cv, jd, None, settings, graph, cv_text=cv_text
        ).table
        return ApproachResult(
            overall_score=table.overall_score,
            statuses={
                (match.requirement.topic or match.requirement.text): match.status
                for match in table.matches
            },
        )


__all__ = ["OntologyApproach"]
