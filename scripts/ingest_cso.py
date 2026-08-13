"""Ingest a subset of the Computer Science Ontology (CSO) into an ontology pack.

Fetches the public CSO CSV dump, walks the `superTopicOf` hierarchy down from a
few seed topics (AI / ML / Data Engineering), maps CSO relations onto our schema
(`superTopicOf` -> `broader`, `contributesTo` -> `enhances`), fetches real
definitions from Wikipedia, and writes `src/knowledge/data/ontology.cso.yaml`.

The output is sanitised to satisfy `knowledge/loader.py`:
  * node ids are slugged to NODE_ID_PATTERN;
  * ids / surface forms already in core|mldl|genai are NOT re-emitted (they stay
    valid edge targets, which links the CSO subtree into the base graph);
  * irrelevant hardware/robotics subtrees are pruned (BLOCKLIST_ROOTS);
  * each node keeps at most MAX_BROADER_PARENTS broader parents (sparser
    poly-hierarchy), then a closure pass trims further until every node's
    transitive closure fits under MAX_IMPLICATION_CLOSURE -- no depth cap;
  * `broader` edges are reduced to a DAG *including* the existing base edges.

Run:  PYTHONPATH=src python scripts/ingest_cso.py            # fetches everything
      PYTHONPATH=src python scripts/ingest_cso.py --source cso.csv.zip
      PYTHONPATH=src python scripts/ingest_cso.py --self-check   # offline logic test
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import networkx as nx
import requests
import yaml
from openai import OpenAI

from core.schemas.constants import (
    MAX_IMPLICATION_CLOSURE,
    NODE_ID_PATTERN,
    ONTOLOGY_DATA_DIR,
)
from knowledge.normalization import variants

CSO_URL = "https://cso.kmi.open.ac.uk/download/version-3.4/CSO.3.4.csv.zip"
DEFAULT_SEEDS = ("artificial_intelligence", "machine_learning", "data_engineering")
EXISTING_PACKS = ("core", "mldl", "genai")
OUT_PATH = ONTOLOGY_DATA_DIR / "ontology.cso.yaml"

# Branches that pull in physical-world or off-domain noise (water craft, human
# walking, retail price, ...). Their entire subtrees are dropped before emit.
BLOCKLIST_ROOTS = (
    "intelligent_robots",
    "man_machine_systems",
    "ambient_intelligence",
    "game_theory",
    "intelligent_systems",
    "cognitive_systems",
)

# Cap broader parents per node: CSO's dense poly-hierarchy is what blows up the
# transitive closure. A sparse DAG keeps every closure small at any depth.
MAX_BROADER_PARENTS = 2

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_UA = "SkillGraph-CSO-Ingest/1.0 (graduation project; educational use)"
WIKI_CACHE = ONTOLOGY_DATA_DIR / ".wiki_cache.json"

# Local llama-server fallback for terms Wikipedia misses.
LLM_BASE_URL = "http://localhost:8080/v1"
LLM_API_KEY = "sk-local"
LLM_MODEL = "local-model"  # llama-server serves whatever model is loaded
LLM_CACHE = ONTOLOGY_DATA_DIR / ".llm_cache.json"
LLM_SYSTEM_PROMPT = (
    "You are an expert computer science dictionary. Define the technical concept "
    "'{node_label}' in exactly one short, precise sentence. Do not use introductory "
    "phrases, just output the definition."
)

SUPER_TOPIC_OF = "superTopicOf"
CONTRIBUTES_TO = "contributesTo"
PREFERENTIAL = "preferentialEquivalent"
LABEL = "label"

_TOPIC_RE = re.compile(r"/topics/([^>]+)>")
_PRED_RE = re.compile(r"#(\w+)>")
_SLUG_CLEAN = re.compile(r"[^a-z0-9]+")
_WS = re.compile(r"\s+")


def _slug(uri_or_slug: str) -> str:
    """Extract a topic slug from a CSO URI and coerce it to NODE_ID_PATTERN."""
    m = _TOPIC_RE.search(uri_or_slug)
    raw = m.group(1) if m else uri_or_slug
    return _SLUG_CLEAN.sub("_", raw.lower()).strip("_")


def _fetch_csv_lines(source: str | None):
    """Yield raw CSV lines from a local file/zip or the remote CSO dump."""
    if source is None:
        dest = "cso.csv.zip"
        req = urllib.request.Request(CSO_URL, headers={"User-Agent": "Mozilla/5.0"})
        print(f"downloading {CSO_URL} ...")
        with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
        source = dest
    path = Path(source)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".csv"))
            with zf.open(name) as fh:
                yield from io.TextIOWrapper(fh, encoding="utf-8")
    else:
        with path.open(encoding="utf-8") as fh:
            yield from fh


def _parse(source: str | None):
    """Return (labels, canonical, super_children, contributes) from the CSO dump.

    super_children: parent_slug -> set(child_slug)   (from `X superTopicOf Y`)
    contributes:    list of (from_slug, to_slug)     (from `A contributesTo B`)
    canonical:      non-preferred_slug -> preferred_slug
    """
    labels: dict[str, str] = {}
    canonical: dict[str, str] = {}
    super_children: dict[str, set[str]] = defaultdict(set)
    contributes: list[tuple[str, str]] = []

    for line in _fetch_csv_lines(source):
        parts = line.split('","')
        if len(parts) != 3:
            continue
        subj, pred_field, obj = parts
        pm = _PRED_RE.search(pred_field)
        if pm:
            pred = pm.group(1)
        elif "rdf-schema#label" in pred_field:
            pred = LABEL
        else:
            continue
        s = _slug(subj)
        if pred == LABEL:
            labels[s] = obj.strip().strip('"').split('"@')[0].replace('"', "")
        elif pred == SUPER_TOPIC_OF:
            super_children[s].add(_slug(obj))
        elif pred == CONTRIBUTES_TO:
            contributes.append((s, _slug(obj)))
        elif pred == PREFERENTIAL:
            canonical[s] = _slug(obj)
    return labels, canonical, super_children, contributes


def _canon(slug: str, canonical: dict[str, str]) -> str:
    seen = set()
    while slug in canonical and slug not in seen:
        seen.add(slug)
        slug = canonical[slug]
    return slug


def _descendants(roots, super_children, canonical) -> set[str]:
    """Every slug reachable downward via superTopicOf from `roots` (inclusive)."""
    out: set[str] = set()
    frontier = [_canon(r, canonical) for r in roots]
    while frontier:
        slug = frontier.pop()
        if slug in out:
            continue
        out.add(slug)
        for child in super_children.get(slug, ()):
            frontier.append(_canon(child, canonical))
    return out


def _collect(seeds, super_children, canonical, excluded, max_nodes):
    """BFS down `superTopicOf` from seeds. No depth cap; only size- and
    blocklist-bounded. Returns (collected, depth-from-seed)."""
    collected: set[str] = set()
    depth: dict[str, int] = {}
    frontier = [(_canon(s, canonical), 0) for s in seeds]
    while frontier and len(collected) < max_nodes:
        slug, d = frontier.pop(0)
        if slug in collected or slug in excluded:
            continue
        collected.add(slug)
        depth[slug] = d
        for child in sorted(super_children.get(slug, ())):
            child = _canon(child, canonical)
            if child not in excluded:
                frontier.append((child, d + 1))
    return collected, depth


def _load_existing():
    """Return (ids, surface_variants, hard_edges) from the base packs.

    hard_edges are broader+prereq (child -> implied parent) -- the edges the
    loader closes over transitively, so we need all of them to reason about
    both acyclicity and closure size.
    """
    ids: set[str] = set()
    surfaces: set[str] = set()
    hard: list[tuple[str, str]] = []
    for pack in EXISTING_PACKS:
        data = yaml.safe_load((ONTOLOGY_DATA_DIR / f"ontology.{pack}.yaml").read_text())
        for node in data.get("nodes", []):
            ids.add(node["id"])
            for surface in (node["label"], *node.get("aliases", [])):
                surfaces.update(variants(surface))
        for edge in data.get("edges", []):
            if edge["kind"] in ("broader", "prereq"):
                hard.append(
                    (
                        edge.get("from") or edge["from_id"],
                        edge.get("to") or edge["to_id"],
                    )
                )
    return ids, surfaces, hard


def _prune_parents(child_parents, depth):
    """Cap each node at MAX_BROADER_PARENTS, keeping the most specific parents
    (greatest depth-from-seed), lexicographic tie-break for determinism."""
    edges: list[tuple[str, str]] = []
    for child, parents in sorted(child_parents.items()):
        ordered = sorted(set(parents), key=lambda p: (-depth.get(p, 0), p))
        for parent in ordered[:MAX_BROADER_PARENTS]:
            edges.append((child, parent))
    return edges


def _break_cycles(existing_broader, candidate_broader):
    """Drop the fewest candidate edges so existing+candidate broader is a DAG.

    Existing edges are never removed (the base graph is already a DAG); only
    candidate CSO edges get cut. Returns (kept, removed).
    """
    g = nx.DiGraph()
    g.add_edges_from(existing_broader)
    for u, v in candidate_broader:
        g.add_edge(u, v, cso=True)
    removed: list[tuple[str, str]] = []
    while True:
        try:
            cycle = nx.find_cycle(g)
        except nx.NetworkXNoCycle:
            break
        victim = next(((u, v) for u, v in cycle if g[u][v].get("cso")), None)
        if victim is None:
            break  # cycle lives entirely in existing edges -- cannot happen
        g.remove_edge(*victim)
        removed.append(victim)
    removed_set = set(removed)
    kept = [e for e in candidate_broader if e not in removed_set]
    return kept, removed


def _extracts_from_response(data, labels):
    """Map each requested label to its extract from a batched API response.

    Walks `normalized` (case-folding) then `redirects` (article aliases) so CSO's
    plural/variant labels resolve to the real article. Pure; unit-tested offline.
    """
    q = data.get("query", {})
    norm = {d["from"]: d["to"] for d in q.get("normalized", [])}
    redir = {d["from"]: d["to"] for d in q.get("redirects", [])}
    by_title = {
        p["title"]: _WS.sub(" ", (p.get("extract") or "").strip())
        for p in q.get("pages", {}).values()
        if "title" in p
    }
    out: dict[str, str] = {}
    for label in labels:
        title = norm.get(label, label)
        seen: set[str] = set()
        while title in redir and title not in seen:
            seen.add(title)
            title = redir[title]
        extract = by_title.get(title, "")
        if "may refer to" in extract.lower():
            extract = ""  # disambiguation page -- useless as a definition
        out[label] = extract
    return out


def _batch_extracts(session, labels, tries=3):
    """Return {label: extract} for a batch (<=20 titles), or None on failure."""
    for attempt in range(tries):
        try:
            resp = session.get(
                WIKI_API,
                params={
                    "action": "query",
                    "prop": "extracts",
                    "exsentences": "2",
                    "exlimit": str(len(labels)),
                    "redirects": "1",
                    "titles": "|".join(labels),
                    "explaintext": "1",
                    "format": "json",
                },
                timeout=20,
            )
            return _extracts_from_response(resp.json(), labels)
        except (requests.RequestException, ValueError):
            time.sleep(0.5 * (attempt + 1))  # transient rate-limit / empty reply
    return None


def _enforce_closure(existing_hard, cso_broader, depth, limit=MAX_IMPLICATION_CLOSURE):
    """Drop CSO edges until every node's implication closure is <= limit.

    Out-degree caps don't suffice: a node with a single parent already at the
    limit still overflows. We enforce the real constraint the loader checks --
    transitive closure over hard edges -- trimming the *least specific*
    (shallowest) removable parent of the worst offender until all fit. Only CSO
    edges are removable; the base graph already satisfies the bound.
    """
    g = nx.DiGraph()
    g.add_edges_from(existing_hard)
    g.add_edges_from(cso_broader)
    removable = set(cso_broader)
    owners = sorted({child for child, _ in cso_broader})
    removed: list[tuple[str, str]] = []
    while True:
        worst, worst_closure = None, limit
        for n in owners:
            if not any((n, p) in removable for p in g.successors(n)):
                continue
            size = len(nx.descendants(g, n))
            if size > worst_closure:
                worst, worst_closure = n, size
        if worst is None:
            break
        cand = [(worst, p) for p in g.successors(worst) if (worst, p) in removable]
        drop = min(cand, key=lambda e: (depth.get(e[1], 0), e[1]))  # least specific
        g.remove_edge(*drop)
        removable.discard(drop)
        removed.append(drop)
    removed_set = set(removed)
    kept = [e for e in cso_broader if e not in removed_set]
    return kept, removed


def _wiki_definitions(labels_needed, cache_path, batch_size=20):
    """Fetch 2-sentence Wikipedia extracts for `labels_needed`, cached to JSON.

    Titles are fetched in batches to stay under the host's request-rate limit.
    Cache stores every resolved label (including "" for no page) so re-runs are
    offline-fast; whole-batch network failures are left uncached to retry.
    """
    cache: dict[str, str] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    todo = [lab for lab in labels_needed if lab not in cache]
    if todo:
        session = requests.Session()
        session.headers["User-Agent"] = WIKI_UA
        print(
            f"fetching {len(todo)} Wikipedia extracts in batches ({len(cache)} cached) ..."
        )
        for start in range(0, len(todo), batch_size):
            got = _batch_extracts(session, todo[start : start + batch_size])
            if got is not None:
                cache.update(got)
                cache_path.write_text(json.dumps(cache), encoding="utf-8")
            time.sleep(0.2)
    return cache


def _clean_llm(text: str) -> str:
    """Normalise an LLM reply to a single bare sentence."""
    return _WS.sub(" ", (text or "").strip()).strip('"').strip()


def _llm_one(client, label):
    """One definition from the local LLM, or None on any failure/empty reply."""
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": LLM_SYSTEM_PROMPT.format(node_label=label),
                },
                {"role": "user", "content": label},
            ],
            temperature=0.3,
            max_tokens=100,
            timeout=30,
        )
        return _clean_llm(resp.choices[0].message.content or "") or None
    except Exception:
        return None


def _llm_definitions(labels_needed, cache_path):
    """Generate definitions for Wikipedia misses via the local llama-server.

    Cached to JSON so re-runs are free. If the server is unreachable we bail after
    a few consecutive failures and let the caller use the static fallback.
    """
    cache: dict[str, str] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    todo = [lab for lab in labels_needed if lab not in cache]
    if not todo:
        return cache
    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    print(f"generating {len(todo)} definitions via local LLM ({len(cache)} cached) ...")
    consecutive_fail = 0
    for i, label in enumerate(todo):
        text = _llm_one(client, label)
        if text:
            cache[label] = text
            consecutive_fail = 0
        else:
            consecutive_fail += 1
            if consecutive_fail >= 3:
                print("  local LLM unreachable; static fallback for the remainder")
                break
        if i % 20 == 19:
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return cache


def _q(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _label_for(slug: str, labels: dict[str, str]) -> str:
    return labels.get(slug) or slug.replace("_", " ")


def build(source, seeds, max_nodes) -> str:
    labels, canonical, super_children, contributes = _parse(source)
    excluded = _descendants(BLOCKLIST_ROOTS, super_children, canonical)
    collected, depth = _collect(seeds, super_children, canonical, excluded, max_nodes)
    existing_ids, existing_surfaces, existing_hard = _load_existing()

    # Which collected topics we actually emit as NEW nodes.
    emitted: dict[str, str] = {}  # id -> label
    claimed_surfaces: set[str] = set()
    for slug in sorted(collected):
        if not NODE_ID_PATTERN.match(slug) or slug in existing_ids:
            continue  # already a base node: keep as edge target, don't redefine
        label = _label_for(slug, labels)
        sv = set(variants(label))
        if sv & existing_surfaces or sv & claimed_surfaces:
            continue  # surface collision -> skip (edges to it get dropped below)
        emitted[slug] = label
        claimed_surfaces |= sv

    valid = set(emitted) | existing_ids

    def keep(a: str, b: str) -> bool:
        return (
            a in collected and b in collected and a in valid and b in valid and a != b
        )

    # broader: child -> parent (flip CSO's parent->child), pruned to <=2 parents.
    existing_edge_set = set(existing_hard)
    child_parents: dict[str, list[str]] = defaultdict(list)
    for parent, children in super_children.items():
        parent = _canon(parent, canonical)
        for child in children:
            child = _canon(child, canonical)
            if keep(child, parent) and (child, parent) not in existing_edge_set:
                child_parents[child].append(parent)
    cand_broader = _prune_parents(child_parents, depth)
    acyclic, cut_cycles = _break_cycles(existing_hard, cand_broader)
    broader, cut_closure = _enforce_closure(existing_hard, acyclic, depth)

    primary_parent: dict[str, str] = {}
    for child, parent in broader:
        primary_parent.setdefault(child, parent)

    seen_e: set[tuple[str, str]] = set()
    enhances: list[tuple[str, str]] = []
    for a, b in contributes:
        a, b = _canon(a, canonical), _canon(b, canonical)
        if keep(a, b) and (a, b) not in seen_e:
            seen_e.add((a, b))
            enhances.append((a, b))

    defs = _wiki_definitions(sorted(set(emitted.values())), WIKI_CACHE)
    missing = sorted({lab for lab in emitted.values() if not defs.get(lab)})
    llm_defs = _llm_definitions(missing, LLM_CACHE)
    wiki_hits = sum(1 for lab in emitted.values() if defs.get(lab))
    llm_hits = sum(
        1 for lab in emitted.values() if not defs.get(lab) and llm_defs.get(lab)
    )
    text = _render(emitted, broader, enhances, labels, defs, llm_defs, primary_parent)
    print(
        f"collected={len(collected)} excluded_subtree={len(excluded)} "
        f"emitted_nodes={len(emitted)} broader={len(broader)} "
        f"(cut_cycles={len(cut_cycles)} cut_closure={len(cut_closure)}) "
        f"enhances={len(enhances)} defs: wiki={wiki_hits} llm={llm_hits} "
        f"static={len(emitted) - wiki_hits - llm_hits}"
    )
    return text


def _definition(slug, label, defs, llm_defs, primary_parent, labels) -> str:
    extract = defs.get(label, "")
    if extract:
        return extract
    if llm_defs.get(label):
        return llm_defs[label]
    parent = primary_parent.get(slug)
    parent_label = _label_for(parent, labels) if parent else "computer science"
    return f"A specialized concept within {parent_label} used in computer science."


def _render(emitted, broader, enhances, labels, defs, llm_defs, primary_parent) -> str:
    lines = ["version: 1", "pack: cso", "", "nodes:"]
    for slug, label in emitted.items():
        defn = _definition(slug, label, defs, llm_defs, primary_parent, labels)
        lines += [
            f"  - id: {slug}",
            f"    label: {_q(label)}",
            "    category: concept",
            f"    definition: {_q(defn)}",
            "",
        ]
    lines.append("edges:")
    for child, parent in broader:
        note = f'CSO hierarchy: "{_label_for(child, labels)}" is a sub-topic of "{_label_for(parent, labels)}".'
        lines += [
            f"  - from: {child}",
            f"    to: {parent}",
            "    kind: broader",
            f"    note: {_q(note)}",
        ]
    for a, b in enhances:
        note = (
            f'CSO: "{_label_for(a, labels)}" contributes to "{_label_for(b, labels)}".'
        )
        lines += [
            f"  - from: {a}",
            f"    to: {b}",
            "    kind: enhances",
            f"    note: {_q(note)}",
        ]
    return "\n".join(lines) + "\n"


def _self_check() -> None:
    assert _slug("<https://cso.kmi.open.ac.uk/topics/zig-bee>") == "zig_bee"
    assert _canon("a", {"a": "b", "b": "c"}) == "c"
    # descendants pull whole subtree
    sc = {"root": {"a", "b"}, "a": {"c"}}
    assert _descendants(["root"], sc, {}) == {"root", "a", "b", "c"}
    # poly-hierarchy pruner keeps <=2, most specific (deepest) first
    edges = _prune_parents({"x": ["p1", "p2", "p3"]}, {"p1": 1, "p2": 3, "p3": 2})
    assert edges == [("x", "p2"), ("x", "p3")], edges
    # wikipedia batch back-mapping: normalize -> redirect -> page extract
    resp = {
        "query": {
            "normalized": [
                {"from": "genetic algorithms", "to": "Genetic algorithms"},
                {"from": "foo", "to": "Foo"},
            ],
            "redirects": [{"from": "Genetic algorithms", "to": "Genetic algorithm"}],
            "pages": {
                "1": {"title": "Genetic algorithm", "extract": "A GA is a method."},
                "2": {"title": "Foo", "extract": "Foo may refer to: bar."},
            },
        }
    }
    got = _extracts_from_response(resp, ["genetic algorithms", "foo", "missing"])
    assert got["genetic algorithms"] == "A GA is a method.", got
    assert got["foo"] == "" and got["missing"] == "", got  # disambig + absent
    # llm reply cleaning: strip quotes/whitespace/newlines
    assert _clean_llm('  "A tree is a graph."\n') == "A tree is a graph."
    assert _clean_llm("") == ""
    # cycle breaking never cuts an existing edge
    kept, removed = _break_cycles([("a", "b")], [("b", "a")])
    assert removed == [("b", "a")] and kept == []
    kept2, removed2 = _break_cycles([], [("a", "b"), ("b", "c")])
    assert removed2 == [] and len(kept2) == 2
    # closure enforcement: a single parent already at the limit still overflows,
    # so it must be trimmed even though out-degree is 1.
    base_chain = [("b0", "b1"), ("b1", "b2"), ("b2", "b3")]  # b0 closure = 3
    kept3, removed3 = _enforce_closure(base_chain, [("x", "b0")], {}, limit=3)
    assert kept3 == [] and removed3 == [("x", "b0")], (kept3, removed3)
    g = nx.DiGraph()
    g.add_edges_from(base_chain + kept3)
    assert all(len(nx.descendants(g, c)) <= 3 for c, _ in kept3)
    print("self-check ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="local CSO .csv or .csv.zip (else downloads)")
    parser.add_argument("--seeds", nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--max-nodes", type=int, default=250)
    parser.add_argument(
        "--self-check", action="store_true", help="run offline logic test and exit"
    )
    args = parser.parse_args()
    if args.self_check:
        _self_check()
        return 0
    text = build(args.source, args.seeds, args.max_nodes)
    OUT_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
