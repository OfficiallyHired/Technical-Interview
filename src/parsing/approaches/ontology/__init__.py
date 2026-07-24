"""The system under test, behind the common approach interface.

Deliberately an adapter over `parsing.alignment` rather than a new home for it. The
engine is production code; this package is a benchmark harness. Relocating the modules
the whole project imports, in order to satisfy a directory shape, would risk a
regression in the one component whose correctness every number in the evaluation
depends on.
"""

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
        # embeddings=None: the engine resolves this domain lexically, proven in
        # tests/parsing/test_determinism.py, so the harness stays offline and exact.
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
