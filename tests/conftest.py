from __future__ import annotations

from pathlib import Path

import pytest

from knowledge import SkillGraph, load_ontology_files

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TINY_ONTOLOGY = FIXTURES / "ontology.tiny.yaml"


@pytest.fixture(scope="session")
def tiny_graph() -> SkillGraph:
    """The 20-node test ontology. Session-scoped -- SkillGraph is immutable."""
    return load_ontology_files((TINY_ONTOLOGY,))
