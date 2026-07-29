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
    if "GOOGLE_API_KEY" not in os.environ and "GEMINI_API_KEY" not in os.environ:
        # Search cwd and parent dirs up to repo root
        for p in (Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"):
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            os.environ.setdefault(k.strip(), v.strip())
                break


_auto_load_env()

from eval_engine.models import ModelName  # noqa: E402
from eval_engine.evaluate import run_evaluation  # noqa: E402
from eval_engine.logger import Logger, get_logger, logger  # noqa: E402

__all__ = ["ModelName", "run_evaluation", "Logger", "get_logger", "logger"]
