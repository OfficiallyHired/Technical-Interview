from __future__ import annotations

import re

NODE_ID_PATTERN = re.compile(r"^[a-z0-9]+(_[a-z0-9]+)*$")

SCHEMA_VERSION = "2.0"

__all__ = ["NODE_ID_PATTERN", "SCHEMA_VERSION"]
