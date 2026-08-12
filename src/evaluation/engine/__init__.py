"""eval_engine -- LLM-based answer evaluation on five criteria."""

import os
import sys
import logging
from pathlib import Path

# Ensure UTF-8 output encoding for Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _auto_load_env():
    # Search cwd, package dir, and parent dirs up to repo root
    search_paths = (
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent.parent / ".env",
        Path(__file__).resolve().parent.parent.parent.parent / ".env",
    )
    for p in search_paths:
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip())


_auto_load_env()

from evaluation.engine.models import ModelName  # noqa: E402
from evaluation.engine.llm_factory import resolve_llm, detect_provider  # noqa: E402
from evaluation.engine.evaluate import run_evaluation  # noqa: E402
from evaluation.engine.feedback import generate_feedback  # noqa: E402
from evaluation.engine.logger import Logger, get_logger, logger  # noqa: E402

__all__ = [
    "ModelName",
    "run_evaluation",
    "generate_feedback",
    "resolve_llm",
    "detect_provider",
    "Logger",
    "get_logger",
    "logger",
]
