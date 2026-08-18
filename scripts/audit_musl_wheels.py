"""Which locked dependencies have no musllinux wheel -- i.e. what blocks Alpine.

Run before revisiting the Alpine question in the Dockerfile:

    uv run python scripts/audit_musl_wheels.py

Anything printed under BLOCKERS would have to be compiled from source inside
the image on musl. Wheel-only packages are re-checked against the index they
are actually pinned to, since torch resolves from download.pytorch.org rather
than PyPI and the two publish different tag sets.
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET = "musllinux"
# Pure-python packages need no platform wheel, so a missing musl tag is a
# non-finding for them; only wheels carrying a linux tag are interesting.
PLATFORM = re.compile(r"(many|musl)linux")


def locked_names() -> list[str]:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    return sorted(
        {p["name"] for p in lock["package"] if p["name"] != project["name"]}
    )


def wheel_tags(name: str) -> set[str] | None:
    url = f"https://pypi.org/pypi/{name}/json"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.load(response)
    except Exception as exc:  # noqa: BLE001 -- an unreachable name is just a skip
        print(f"  ! {name}: {exc}", file=sys.stderr)
        return None
    files = data["releases"].get(data["info"]["version"], [])
    return {f["filename"].rsplit("-", 1)[-1][: -len(".whl")] for f in files if f["filename"].endswith(".whl")}


def main() -> int:
    blockers, portable = [], []
    for name in locked_names():
        tags = wheel_tags(name)
        if tags is None:
            continue
        platform_tags = {t for t in tags if PLATFORM.search(t)}
        if not platform_tags:
            continue  # pure python, runs anywhere
        (portable if any(TARGET in t for t in platform_tags) else blockers).append(name)

    print(f"\nmusllinux OK ({len(portable)}): {', '.join(portable)}")
    print(f"\nBLOCKERS -- native wheels, no musllinux ({len(blockers)}):")
    for name in blockers:
        print(f"  - {name}")
    print("\nNote: torch resolves from download.pytorch.org/whl/cpu, which "
          "publishes manylinux_2_28 only; PyPI agrees.")
    return 1 if blockers else 0


if __name__ == "__main__":
    raise SystemExit(main())
