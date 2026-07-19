"""Draft ontology nodes and edges with LLM assistance, for human review.

This is an authoring tool, like a code generator. It never runs at request time, and
nothing under `src/` imports it. Its output is a *draft*: the curator reads it, fixes
it, and promotes it into `src/knowledge/data/`. Only the reviewed file ships.

WHY TWO PASSES
--------------
Asking a model for "an ontology of machine learning" returns plausible-looking garbage
with invented node ids, duplicate concepts under different names, and edges pointing at
nodes that do not exist. So the work is split:

    pass 1 (nodes)  seed terms -> id, label, category, aliases, definition
    pass 2 (edges)  a FIXED list of node ids -> relationships among exactly those ids

Pass 2 never invents nodes because it is only ever shown ids that already exist, and it
is batched small so the model can actually attend to every pair.

REVIEW IS ASYMMETRIC
--------------------
Nodes and aliases can be skimmed: a wrong node costs one unresolved surface, which the
resolver logs and the fallback handles. Edges need a hard human gate. A wrong `broader`
edge is systematically wrong for every candidate who ever touches that subtree, it
never looks wrong from the outside, and transitive closure spreads it. Read every edge
note and delete the ones you cannot defend.

    uv run python scripts/author_ontology.py --seeds seeds.txt --pack mldl
    uv run python scripts/author_ontology.py --corpus-terms      # harvest seeds first
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from core import ChatModel, SkillCategory, build_chat_model, get_settings, structured_completion
from knowledge import OntologyPack, load_ontology_files

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUT = _REPO_ROOT / "build" / "ontology-draft"

_EDGE_BATCH = 40


# ---------------------------------------------------------------------------
# Response models -- the gateway's repair loop enforces these
# ---------------------------------------------------------------------------


class _DraftNode(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    id: str = Field(description="lowercase_underscore slug, e.g. 'gradient_boosting'")
    label: str = Field(description="Canonical name as a practitioner writes it.")
    category: SkillCategory
    aliases: list[str] = Field(
        default_factory=list,
        description="Other surface forms: abbreviations, spellings, common synonyms. "
        "Only forms a real CV or job ad would actually contain.",
    )
    definition: str = Field(
        description="One sentence describing what the skill IS. Must not merely "
        "restate the label; it is embedded for similarity search."
    )


class _DraftNodes(BaseModel):
    model_config = ConfigDict(extra="ignore")
    nodes: list[_DraftNode] = Field(default_factory=list)


class _DraftEdge(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    from_id: str = Field(description="The specific or dependent node id.")
    to_id: str = Field(description="The general or prerequisite node id.")
    kind: str = Field(description="One of: prereq, broader, enhances, co_occurs")
    note: str = Field(description="One sentence justifying the edge.")


class _DraftEdges(BaseModel):
    model_config = ConfigDict(extra="ignore")
    edges: list[_DraftEdge] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_NODE_SYSTEM = """\
You are helping build a curated skill ontology for evaluating machine learning and \
deep learning engineers. You are drafting NODES only.

For each term you are given, emit one node:
- id: lowercase_underscore slug, stable and specific ('gradient_boosting', not 'gb')
- label: the canonical name a practitioner writes ('scikit-learn', 'PyTorch')
- category: framework | concept | tool | language | domain
- aliases: other surface forms a real CV or job ad would contain -- abbreviations \
('k8s'), alternate spellings ('containerisation'), common synonyms. Do NOT invent \
aliases nobody writes. Do NOT list the label again.
- definition: ONE sentence saying what the skill is. It is embedded for similarity \
search, so describe the thing rather than restating its name.

Rules:
- One node per distinct concept. If two terms mean the same thing, emit one node and \
put the other term in aliases.
- Skip terms that are not skills (company names, job titles, soft skills).
- Prefer the specific over the vague: 'semantic_segmentation' over 'image stuff'.
"""

_EDGE_SYSTEM = """\
You are helping build a curated skill ontology for machine learning engineers. You are \
drafting EDGES only, among a fixed list of node ids.

You may ONLY use ids from the list given. Never invent a node.

Edges always point FROM the specific/dependent skill TO the general/prerequisite skill.

Edge kinds:
- prereq: A cannot be practised without B. 'pytorch -> python' (PyTorch is a Python \
library). Use only for genuine dependency, not mere association.
- broader: A is a KIND OF B. 'gradient_boosting -> machine_learning'. This is \
subsumption: anyone doing A is by definition doing B.
- enhances: knowing A makes you materially better at B, but is not required.
- co_occurs: A and B routinely appear together, with no dependency either way. \
'kubernetes -> docker'.

Rules that matter:
- prereq and broader are followed TRANSITIVELY, so a wrong one is wrong for every \
candidate in that subtree. Emit them only when you are certain.
- Never create a cycle among prereq/broader edges.
- Keep hierarchies shallow. Do not attach everything to a single root concept.
- Every prereq and broader edge needs a `note`: one sentence justifying it. If you \
cannot justify it in one sentence, do not emit it.
- Emit far fewer edges than the number of possible pairs. Most pairs are unrelated.
"""


def _render_node_prompt(terms: list[str]) -> str:
    listed = "\n".join(f"- {term}" for term in terms)
    return f"Draft one node for each of these terms:\n{listed}"


def _render_edge_prompt(nodes: list[dict[str, str]]) -> str:
    listed = "\n".join(
        f"- {node['id']} ({node['category']}): {node['definition']}" for node in nodes
    )
    return (
        "Here are the only node ids you may use. Emit the relationships that hold "
        f"among them:\n{listed}"
    )


# ---------------------------------------------------------------------------
# Corpus harvesting -- the demand-driven seed list
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-]{1,30}")
_STOPWORDS = frozenset(
    """the a an and or of for with in on at to from by as is are was were be been
    you your our we they it this that these those will would can could should must
    have has had experience experienced years year role team work working build
    built building using used use strong solid good excellent plus bonus welcome
    required essential desirable etc""".split()
)


def harvest_terms(paths: list[Path]) -> list[str]:
    """Collect candidate skill terms from real CVs and JDs.

    Crude on purpose: it produces a candidate list for a human to prune, not a node
    set. Its value is that it is *demand-driven* -- a node that never appears in a
    real CV or job ad is dead weight in a graph maintained by hand.
    """
    seen: dict[str, int] = {}
    for path in paths:
        for match in _WORD.finditer(path.read_text(encoding="utf-8")):
            token = match.group(0).strip(".,-")
            if len(token) < 2 or token.lower() in _STOPWORDS:
                continue
            seen[token] = seen.get(token, 0) + 1
    return [term for term, _count in sorted(seen.items(), key=lambda kv: -kv[1])]


# ---------------------------------------------------------------------------
# Passes
# ---------------------------------------------------------------------------


def draft_nodes(terms: list[str], chat_model: ChatModel, batch: int = 25) -> list[dict]:
    settings = get_settings()
    drafted: dict[str, dict] = {}

    for start in range(0, len(terms), batch):
        chunk = terms[start : start + batch]
        print(f"  nodes {start + 1}-{start + len(chunk)} of {len(terms)} ...")
        response = structured_completion(
            system=_NODE_SYSTEM,
            user_content=_render_node_prompt(chunk),
            response_model=_DraftNodes,
            call_name="ontology_nodes",
            settings=settings,
            chat_model=chat_model,
        )
        for node in response.nodes:
            if node.id in drafted:
                continue  # first definition wins; the curator resolves real conflicts
            drafted[node.id] = node.model_dump()

    return list(drafted.values())


def draft_edges(nodes: list[dict], chat_model: ChatModel) -> list[dict]:
    settings = get_settings()
    drafted: list[dict] = []
    known = {node["id"] for node in nodes}

    for start in range(0, len(nodes), _EDGE_BATCH):
        chunk = nodes[start : start + _EDGE_BATCH]
        print(f"  edges for nodes {start + 1}-{start + len(chunk)} of {len(nodes)} ...")
        response = structured_completion(
            system=_EDGE_SYSTEM,
            user_content=_render_edge_prompt(chunk),
            response_model=_DraftEdges,
            call_name="ontology_edges",
            settings=settings,
            chat_model=chat_model,
        )
        for edge in response.edges:
            # Drop hallucinated endpoints here rather than making the curator find
            # them: the loader would reject the file wholesale with no hint which
            # edge was invented.
            if edge.from_id not in known or edge.to_id not in known:
                print(f"    dropped invented edge: {edge.from_id} -> {edge.to_id}")
                continue
            drafted.append(
                {
                    "from": edge.from_id,
                    "to": edge.to_id,
                    "kind": edge.kind,
                    "note": edge.note,
                }
            )
    return drafted


def _write_draft(pack: str, nodes: list[dict], edges: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"ontology.{pack}.draft.yaml"
    payload = {"version": 1, "pack": pack, "nodes": nodes, "edges": edges}
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", default="mldl", help="pack name for the draft")
    parser.add_argument("--seeds", type=Path, help="newline-separated seed terms")
    parser.add_argument(
        "--corpus",
        type=Path,
        nargs="+",
        help="CV/JD files to harvest candidate terms from",
    )
    parser.add_argument(
        "--corpus-terms",
        action="store_true",
        help="only print harvested terms; make no LLM calls",
    )
    parser.add_argument("--out", type=Path, default=_DEFAULT_OUT)
    parser.add_argument(
        "--validate",
        type=Path,
        help="validate an already-drafted YAML instead of generating one",
    )
    args = parser.parse_args()

    if args.validate:
        try:
            graph = load_ontology_files((args.validate,))
        except Exception as exc:
            print(f"FAIL: {exc}")
            return 1
        print(f"OK: {len(graph)} nodes, {len(graph.edges)} edges")
        return 0

    if args.corpus:
        terms = harvest_terms(list(args.corpus))
        if args.corpus_terms:
            print("\n".join(terms))
            return 0
    elif args.seeds:
        terms = [
            line.strip()
            for line in args.seeds.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
    else:
        parser.error("pass --seeds or --corpus")

    print(f"drafting pack {args.pack!r} from {len(terms)} seed terms")
    chat_model = build_chat_model(get_settings())

    nodes = draft_nodes(terms, chat_model)
    print(f"  drafted {len(nodes)} nodes")
    edges = draft_edges(nodes, chat_model)
    print(f"  drafted {len(edges)} edges")

    path = _write_draft(args.pack, nodes, edges, args.out)
    print(f"\ndraft written to {path}")
    print("This is a DRAFT. Review every edge note before promoting it to")
    print("src/knowledge/data/ -- a wrong `broader` edge is invisible from outside.")
    print(f"Check it with: uv run python scripts/validate_ontology.py --file {path}")

    # Report rather than raise: a draft is expected to fail validation, and the
    # failure text tells the curator exactly what to fix.
    try:
        OntologyPack.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        graph = load_ontology_files((path,))
        print(f"\ndraft already validates: {len(graph)} nodes, {len(graph.edges)} edges")
    except Exception as exc:
        print(f"\ndraft does NOT yet validate (expected):\n  {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
