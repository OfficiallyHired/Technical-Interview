from __future__ import annotations

from pydantic import Field, computed_field

from core.schemas.base import Schema
from core.schemas.enums import ExtractionMethod, FileType


class ExtractedDocument(Schema):
    source_filename: str = Field(
        min_length=1,
        description="Original name of the uploaded file, including extension.",
    )
    file_type: FileType = Field(
        description="Type of the source document: 'pdf' or 'docx'.",
    )
    extraction_method: ExtractionMethod = Field(
        description=(
            "Which extractor produced 'extracted_text': 'pymupdf' for PDFs, 'docx' "
            "for Word files, or 'multimodal_fallback' when the file was sent to the "
            "LLM directly because the text layer was empty/scanned."
        ),
    )
    extracted_text: str = Field(
        description="Full plain-text content recovered from the document.",
    )
    page_count: int | None = Field(
        default=None,
        ge=0,
        description="Number of pages, when the format exposes it (PDFs). Null for DOCX.",
    )
    is_suspiciously_short: bool = Field(
        default=False,
        description=(
            "Heuristic flag: True when the recovered text is implausibly short for a "
            "real CV (likely a scanned/image PDF), signalling the multimodal fallback."
        ),
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def char_count(self) -> int:
        return len(self.extracted_text)


__all__ = ["ExtractedDocument"]
