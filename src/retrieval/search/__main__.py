from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from retrieval.search.builder import (
    CorpusValidationError,
    IndexVerificationError,
    build_index,
    verify_current,
)
from retrieval.search.config import DEFAULT_CORPUS, SearchSettings
from retrieval.search.evaluation import evaluate, load_evaluation_set
from retrieval.search.service import RetrievalService


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="python -m retrieval.search",
        description="Build and verify the local interview-question retrieval index.",
    )
    root.add_argument("--state-dir", type=Path)
    commands = root.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--input", action="append", type=Path, default=[])
    commands.add_parser("status")
    commands.add_parser("verify")
    evaluate_command = commands.add_parser("evaluate")
    evaluate_command.add_argument("--judgments", type=Path, required=True)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    overrides = {"state_dir": args.state_dir} if args.state_dir is not None else {}
    settings = SearchSettings(**overrides)
    try:
        if args.command == "build":
            result = build_index(args.input or [DEFAULT_CORPUS], settings=settings)
        elif args.command in {"status", "verify"}:
            result = verify_current(settings)
        else:
            service = RetrievalService(settings=settings)
            try:
                result = evaluate(service, load_evaluation_set(args.judgments))
            finally:
                service.close()
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (CorpusValidationError, IndexVerificationError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
