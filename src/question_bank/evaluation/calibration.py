from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

CALIBRATION_SELECTION_POLICY = "benchmark-development-hard-audit-v1"
CALIBRATION_HARD_STRATA = (
    "guarded_hard_negative",
    "boundary_disagreement",
)


def development_calibration_rows(
    benchmark_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Copy the development split without changing the source benchmark."""
    rows = [dict(row) for row in benchmark_rows if row.get("split") == "development"]
    rows.sort(key=lambda row: str(row["pair_id"]))
    if not rows:
        raise ValueError("The source benchmark has no development pairs")
    if len({str(row["pair_id"]) for row in rows}) != len(rows):
        raise ValueError("The source benchmark development split has duplicate pair IDs")
    return rows


def select_hard_audit_pair_ids(
    calibration_rows: Sequence[Mapping[str, Any]],
    *,
    count: int,
    seed: int,
) -> set[str]:
    """Select a deterministic, balanced audit from the two hardest strata."""
    if count < 0:
        raise ValueError("Hard-audit pair count cannot be negative")
    if count == 0:
        return set()

    by_stratum = {
        stratum: sorted(
            str(row["pair_id"])
            for row in calibration_rows
            if row.get("stratum") == stratum
        )
        for stratum in CALIBRATION_HARD_STRATA
    }
    base, remainder = divmod(count, len(CALIBRATION_HARD_STRATA))
    requested = {
        stratum: base + int(index < remainder)
        for index, stratum in enumerate(CALIBRATION_HARD_STRATA)
    }
    insufficient = {
        stratum: (requested[stratum], len(by_stratum[stratum]))
        for stratum in CALIBRATION_HARD_STRATA
        if len(by_stratum[stratum]) < requested[stratum]
    }
    if insufficient:
        details = ", ".join(
            f"{stratum}: requested {needed}, available {available}"
            for stratum, (needed, available) in sorted(insufficient.items())
        )
        raise ValueError(f"Not enough hard calibration pairs for the audit ({details})")

    selected: set[str] = set()
    for index, stratum in enumerate(CALIBRATION_HARD_STRATA):
        values = list(by_stratum[stratum])
        random.Random(seed + index).shuffle(values)
        selected.update(values[: requested[stratum]])
    if len(selected) != count:
        raise AssertionError(f"Selected {len(selected)} hard-audit pairs; expected {count}")
    return selected


def calibration_summary(
    rows: Sequence[Mapping[str, Any]], audit_pair_ids: set[str]
) -> dict[str, Any]:
    by_id = {str(row["pair_id"]): row for row in rows}
    if not audit_pair_ids <= set(by_id):
        raise ValueError("Hard-audit pair IDs must belong to the calibration pool")
    return {
        "pair_count": len(rows),
        "strata": dict(sorted(Counter(str(row["stratum"]) for row in rows).items())),
        "selection_reasons": dict(
            sorted(Counter(str(row["selection_reason"]) for row in rows).items())
        ),
        "hard_audit_pair_count": len(audit_pair_ids),
        "hard_audit_strata": dict(
            sorted(Counter(str(by_id[pair_id]["stratum"]) for pair_id in audit_pair_ids).items())
        ),
    }


__all__ = [
    "CALIBRATION_HARD_STRATA",
    "CALIBRATION_SELECTION_POLICY",
    "calibration_summary",
    "development_calibration_rows",
    "select_hard_audit_pair_ids",
]
