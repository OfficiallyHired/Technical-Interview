"""Re-categorize CSO nodes from the blanket `concept` to accurate SkillCategory values.

Only nodes that change are listed below (everything else stays `concept`). The patch
rewrites the `category:` line under each mapped id in place, preserving all other
formatting, comments, and edges. Aborts if the map references an unknown id, uses an
invalid category, or fails to touch exactly the mapped nodes.

Category calls:
  DOMAIN  -> fields, sub-disciplines, areas of study (a field, not a task/technique)
  TOOL    -> concrete systems, solvers/provers, engines, databases, devices
  CONCEPT -> theories, algorithms, techniques, models, problems (the default)
  FRAMEWORK / LANGUAGE -> none in this pack (formal logics are formalisms, not languages)
"""

from __future__ import annotations

from pathlib import Path

import yaml

CSO = Path("src/knowledge/data/ontology.cso.yaml")
VALID = {"framework", "concept", "tool", "language", "domain"}

CATEGORIES: dict[str, str] = {
    # --- DOMAIN: fields / sub-disciplines / areas of study ---
    "artificial_intelligence": "domain",
    "ai_applications": "domain",
    "adversarial_machine_learning": "domain",
    "agentic_artificial_intelligence": "domain",
    "automated_reasoning": "domain",
    "biomedical_text_mining": "domain",
    "computability_and_decidability": "domain",
    "control_and_automation": "domain",
    "decision_theory": "domain",
    "fairness_in_ai": "domain",
    "formal_logic": "domain",
    "generative_ai": "domain",
    "information_retrieval_technology": "domain",
    "intelligence_analysis": "domain",
    "knowledge_engineering": "domain",
    "knowledge_management": "domain",
    "knowledge_representation": "domain",
    "lexical_semantics": "domain",
    "machine_perception": "domain",
    "medical_computing": "domain",
    "multi_criteria_decision_making": "domain",
    "multimodal_ai": "domain",
    "natural_language_generation": "domain",
    "neurosymbolic_ai": "domain",
    "pattern_recognition": "domain",
    "quantum_machine_learning": "domain",
    "records_management": "domain",
    "soft_computing": "domain",
    "swarm_intelligence": "domain",
    "system_theory": "domain",
    "telehealth": "domain",
    # --- TOOL: concrete systems / solvers / engines / databases / devices ---
    "sat_solvers": "tool",
    "theorem_provers": "tool",
    "decision_support_systems": "tool",
    "clinical_decision_support_systems": "tool",
    "intelligent_decision_support_systems": "tool",
    "group_support_systems": "tool",
    "decision_systems": "tool",
    "expert_systems": "tool",
    "fuzzy_expert_systems": "tool",
    "fuzzy_inference_systems": "tool",
    "knowledge_based_systems": "tool",
    "inference_engines": "tool",
    "dialogue_systems": "tool",
    "intelligent_tutoring_system": "tool",
    "tutoring_system": "tool",
    "lexical_database": "tool",
    "medical_database": "tool",
    "smart_sensors": "tool",
    "intelligent_controllers": "tool",
}


def main() -> int:
    data = yaml.safe_load(CSO.read_text(encoding="utf-8"))
    ids = {node["id"] for node in data["nodes"]}
    unknown = [k for k in CATEGORIES if k not in ids]
    assert not unknown, f"mapping references ids absent from the pack: {unknown}"
    bad = {k: v for k, v in CATEGORIES.items() if v not in VALID}
    assert not bad, f"invalid category values: {bad}"

    current: str | None = None
    out: list[str] = []
    changed = 0
    for line in CSO.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- id: "):
            current = stripped[len("- id: ") :].strip()
        if current and line.startswith("    category: ") and current in CATEGORIES:
            line = f"    category: {CATEGORIES[current]}"
            changed += 1
        out.append(line)
    CSO.write_text("\n".join(out) + "\n", encoding="utf-8")
    assert changed == len(CATEGORIES), (
        f"changed {changed} lines, expected {len(CATEGORIES)}"
    )
    print(f"re-categorized {changed} nodes ({len(ids) - changed} remain concept)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
