"""Run the shipped Progressive Extraction stage over every PDF in data/.

Calls parsing.CV.extractors.extract directly -- the same function the pipeline
calls -- and reports the gate decision extract_with_fallback would take, without
spending the Vision call. Deterministic: pymupdf only, zero network.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from check_matrix import REPO_ROOT
from corpus import is_cv

from core import get_settings
from parsing.CV.extractors import ExtractionError, extract

FOLDERS = ("generated_cvs", "real_world_cvs")


def main() -> int:
    settings = get_settings()
    threshold = settings.short_text_min_chars
    print(f"short_text_min_chars = {threshold}\n")
    print(f"{'set':<16}{'file':<34}{'pages':>6}{'chars':>8}{'method':>12}{'gate':>22}")

    rows = []
    for folder in FOLDERS:
        for pdf in sorted((REPO_ROOT / "data" / folder).glob("*.pdf")):
            if not is_cv(pdf):
                continue
            try:
                doc = extract(pdf, settings)
            except ExtractionError as exc:
                print(f"{folder:<16}{pdf.name:<34}{'ERROR':>48}  {exc}")
                rows.append({"folder": folder, "file": pdf.name, "error": str(exc)})
                continue
            gate = (
                "ESCALATE -> Vision"
                if doc.is_suspiciously_short
                else "accept text layer"
            )
            print(
                f"{folder:<16}{pdf.name:<34}{doc.page_count or 0:>6}"
                f"{doc.char_count:>8}{doc.extraction_method.value:>12}{gate:>22}"
            )
            rows.append(
                {
                    "folder": folder,
                    "file": pdf.name,
                    "pages": doc.page_count,
                    "chars": doc.char_count,
                    "method": doc.extraction_method.value,
                    "escalates": doc.is_suspiciously_short,
                }
            )

    ok = [r for r in rows if not r.get("error")]
    esc = [r for r in ok if r["escalates"]]
    print(f"\n{len(ok)} PDFs, {sum(r['pages'] or 0 for r in ok)} pages")
    print(f"  text layer accepted : {len(ok) - len(esc)}/{len(ok)}")
    print(f"  escalated to Vision : {len(esc)}/{len(ok)}  {[r['file'] for r in esc]}")
    chars = sorted(r["chars"] for r in ok)
    print(f"  chars min/median/max: {chars[0]} / {chars[len(chars) // 2]} / {chars[-1]}")

    (REPO_ROOT / "data" / "extraction_sweep.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
