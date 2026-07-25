"""Pytest configuration and environment setup."""

import os
from pathlib import Path

# Auto-load .env file if present, or set fallback key for local runs
env_file = Path(__file__).resolve().parent.parent / ".env"
if env_file.exists():
    with open(env_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
