"""Flag code-related and duplicate questions in the question bank.

Deterministic scan, not an LLM eyeballing 2656 records: code detection is a
regex over the QUESTION text only, matching a direct request to write a code
example. Code in the answer, or code quoted inside the question for context,
is in scope for this bank and is not flagged. Duplicate detection is
exact-key grouping plus cosine similarity over the SAME embedding
model+revision the retrieval index already uses (src/retrieval reuses this
call verbatim), so "similar" here means what the rest of the project
already means by it.

Usage:
    uv run python scripts/qbank_flag.py \
        --input "data/AI_QA_DS/AI_QA/Ready DS/all_questions_answers_facts.json" \
        --output data/qbank_flags.yaml
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml

CODE_REQUEST = re.compile(
    # (\w+\s+)? lets one modifier sit between article and noun, so
    # "write a SQL query" / "write a Python function" match, not just
    # "write a query" / "write a function" verbatim.
    r"\b(write (a|an|the) (\w+\s+)?(function|program|script|class|algorithm|method|query|code)"
    r"|implement (a|an|the) .*(function|algorithm|class|method)"
    r"|write (python|java|c\+\+|sql|javascript|code)"
    r"|code (a|an) (function|algorithm|program)"
    r"|(provide|show|give) (a|an) code example)\b",
    re.IGNORECASE,
)


def is_code_related(question: str) -> bool:
    return bool(CODE_REQUEST.search(question))


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def find_duplicate_groups(
    records: list[dict], *, similarity_threshold: float
) -> list[list[int]]:
    n = len(records)
    uf = UnionFind(n)

    exact = {}
    for i, r in enumerate(records):
        key = normalize(r["question"])
        exact.setdefault(key, []).append(i)
    for indices in exact.values():
        for i in indices[1:]:
            uf.union(indices[0], i)

    from core.config import RetrievalSettings
    from core.model_specs import get_model_spec
    from retrieval.embedding.embeddings import LocalEmbeddingProvider

    spec = get_model_spec("snowflake-native")
    provider = LocalEmbeddingProvider(spec, RetrievalSettings())
    vectors = provider.encode_documents([r["question"] for r in records])
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    # Batched to bound peak memory instead of one (2656, 2656) similarity matrix.
    batch = 256
    for start in range(0, n, batch):
        sims = vectors[start : start + batch] @ vectors.T
        rows, cols = np.where(sims >= similarity_threshold)
        for i, j in zip(rows, cols, strict=True):
            gi, gj = start + i, int(j)
            if gi < gj:
                uf.union(gi, gj)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    return [g for g in groups.values() if len(g) > 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--similarity-threshold", type=float, default=0.90)
    args = parser.parse_args()

    records = json.loads(args.input.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in records}

    code_related = {r["id"] for r in records if is_code_related(r["question"])}

    groups = find_duplicate_groups(
        records, similarity_threshold=args.similarity_threshold
    )
    duplicates = set()
    for group in groups:
        # Keep the longest answer as canonical; flag the rest for removal.
        keep = max(group, key=lambda i: records[i]["answer_chars"])
        duplicates.update(records[i]["id"] for i in group if i != keep)

    args.output.write_text(
        yaml.safe_dump(
            {
                "duplicates": sorted(duplicates),
                "code_related": sorted(code_related),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # code_related: full records, so a reviewer can see why each one was
    # flagged without cross-referencing back into the 15 MB source corpus.
    # duplicates: every member of each matched group (not just the ones
    # slated for removal), trimmed to id + question -- that is the pair (or
    # cluster) a human actually compares to confirm the match by hand.
    code_dup_path = args.output.with_name("code_dup.json")
    code_dup_path.write_text(
        json.dumps(
            {
                "code_related": [by_id[i] for i in sorted(code_related)],
                "duplicates": [
                    [
                        {"id": records[i]["id"], "question": records[i]["question"]}
                        for i in group
                    ]
                    for group in groups
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        f"{len(records)} records -> "
        f"{len(duplicates)} duplicates, {len(code_related)} code-related "
        f"(overlap {len(duplicates & code_related)}) -> {args.output}, {code_dup_path}"
    )


if __name__ == "__main__":
    main()
