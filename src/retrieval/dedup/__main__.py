from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from retrieval.dedup.calibration import CalibrationPending
from retrieval.dedup.catalog import CatalogError
from retrieval.dedup.config import DEFAULT_CORPUS, DEFAULT_STATE_DIR, DedupPaths
from retrieval.dedup.review import create_review_app
from retrieval.dedup.workflow import DedupService


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m retrieval.dedup",
        description=(
            "Incremental, local question-bank duplicate detection and review."
        ),
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=DEFAULT_STATE_DIR,
        help=f"Persistent deduplication state (default: {DEFAULT_STATE_DIR})",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    initialize = commands.add_parser(
        "init", help="Initialize and analyze the existing question bank"
    )
    initialize.add_argument("--input", type=Path, default=DEFAULT_CORPUS)

    ingest = commands.add_parser(
        "ingest", help="Stage and analyze a new JSON or JSONL batch"
    )
    ingest.add_argument("--input", type=Path, required=True)

    calibrate = commands.add_parser(
        "calibrate", help="Train the review classifier from manual labels"
    )
    calibrate.add_argument("--batch")
    calibrate.add_argument(
        "--force",
        action="store_true",
        help="Train with fewer than the recommended class counts",
    )

    serve = commands.add_parser("serve", help="Run the local manual-review application")
    serve.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--batch", help="Initially select this batch in the review UI")

    finalize = commands.add_parser("finalize", help="Commit a fully reviewed batch")
    finalize.add_argument("--batch")

    commands.add_parser("status", help="Show catalog, batch, and review state")
    commands.add_parser("export", help="Export the active canonical corpus")
    commands.add_parser("verify-index", help="Verify index consistency and ANN recall")
    commands.add_parser(
        "rebuild-index", help="Rebuild the semantic index from active records"
    )
    refresh = commands.add_parser(
        "refresh-features",
        help="Recompute question and answer lexical features without re-embedding",
    )
    refresh.add_argument("--batch")
    return parser


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot encode {type(value).__name__}")


def _print(value: object) -> None:
    print(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=_json_default,
        )
    )


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    paths = DedupPaths(arguments.state_dir.resolve())
    service: DedupService | None = None
    try:
        service = DedupService(paths=paths)
        if arguments.command == "init":
            _print(service.initialize(arguments.input))
        elif arguments.command == "ingest":
            _print(service.ingest(arguments.input))
        elif arguments.command == "calibrate":
            _print(
                service.calibrate(
                    batch_id=arguments.batch,
                    force=arguments.force,
                )
            )
        elif arguments.command == "serve":
            import uvicorn

            if arguments.batch is not None:
                service.catalog.get_batch(arguments.batch)
            uvicorn.run(
                create_review_app(service, default_batch=arguments.batch),
                host=arguments.host,
                port=arguments.port,
            )
        elif arguments.command == "finalize":
            _print(service.finalize(arguments.batch))
        elif arguments.command == "status":
            _print(service.status())
        elif arguments.command == "export":
            _print(service.export())
        elif arguments.command == "verify-index":
            _print(service.verify_index())
        elif arguments.command == "rebuild-index":
            _print(service.rebuild_index())
        elif arguments.command == "refresh-features":
            _print(service.refresh_features(arguments.batch))
        else:
            raise AssertionError(f"Unhandled command {arguments.command!r}")
        return 0
    except CalibrationPending as exc:
        _print(
            {"status": "needs_labels", "message": str(exc), "selected": exc.selected}
        )
        return 2
    except (CatalogError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if service is not None:
            service.close()


if __name__ == "__main__":
    raise SystemExit(main())
