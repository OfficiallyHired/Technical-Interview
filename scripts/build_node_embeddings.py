"""Precompute the ontology's node vectors into the on-disk cache.

Optional: the resolver builds them on first use anyway. Running this ahead of time
keeps that cost out of the first request (and out of a cold API boot), which is the
only reason it exists.

The cache is not committed. Its filename carries the embedding model and a hash of the
node labels/definitions, so switching `embedding_model` or editing a definition
produces a different filename and a rebuild rather than a silent mismatch -- run this
again after either, or just let the next request do it.

    uv run python scripts/build_node_embeddings.py
    uv run python scripts/build_node_embeddings.py --file tests/fixtures/ontology.tiny.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from core import build_embeddings, get_settings
from knowledge import (
    OntologyError,
    build_node_vectors,
    cache_path,
    load_ontology,
    load_ontology_files,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packs", nargs="+", default=None)
    parser.add_argument(
        "--file", type=Path, nargs="+", help="explicit YAML paths instead of packs"
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="rebuild even when a matching cache file already exists",
    )
    args = parser.parse_args()

    settings = get_settings()
    packs = tuple(args.packs) if args.packs else tuple(settings.ontology_packs)

    try:
        graph = (
            load_ontology_files(tuple(args.file)) if args.file else load_ontology(packs)
        )
    except OntologyError as exc:
        print(f"FAIL: {exc}")
        return 1

    path = cache_path(graph, settings)
    if path.exists() and not args.refresh:
        print(f"up to date: {path}")
        return 0

    print(f"embedding {len(graph)} nodes with {settings.embedding_model} ...")
    vectors = build_node_vectors(
        graph, build_embeddings(settings), settings, refresh=args.refresh
    )
    print(f"wrote {vectors.shape[0]} x {vectors.shape[1]} vectors to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
