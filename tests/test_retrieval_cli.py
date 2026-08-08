from __future__ import annotations

from pathlib import Path

from retrieval.__main__ import build_parser


def test_cli_contains_library_only_workflow() -> None:
    parser = build_parser()
    for command in (
        "index",
        "verify",
        "status",
        "retrieve",
        "prepare-encoder-judgments",
        "benchmark-encoders",
        "activate",
    ):
        namespace = parser.parse_args(
            {
                "index": [command, "--model", "snowflake-native"],
                "verify": [command],
                "status": [command],
                "retrieve": [command, "--profile", "profile.json"],
                "prepare-encoder-judgments": [
                    command,
                    "--cases",
                    "cases.json",
                    "--output",
                    "judgments.json",
                ],
                "benchmark-encoders": [
                    command,
                    "--judgments",
                    "judgments.json",
                    "--output",
                    "report.json",
                ],
                "activate": [command, "--report", "report.json"],
            }[command]
        )
        assert namespace.command == command


def test_fastapi_application_was_removed() -> None:
    for removed_package in (
        Path("src/api"),
        Path("src/retrieval/search"),
        Path("src/retrieval/dedup"),
    ):
        assert not any(removed_package.rglob("*.py"))
