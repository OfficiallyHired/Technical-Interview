from __future__ import annotations

import base64
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument
from pydantic import BaseModel, ConfigDict, Field

from core import (
    get_settings,
    structured_completion,
    TRANSCRIPTION_SYSTEM_PROMPT,
    TRANSCRIPTION_USER_INSTRUCTION,
    Settings,
    ChatModel,
    ExtractedDocument,
    ExtractionMethod,
    FileType,
)
from logs.logger import get_logger

logger = get_logger("extractors")


class ExtractionError(RuntimeError):
    """A source file exists but its text could not be recovered."""


class UnsupportedFileTypeError(ExtractionError):
    """The file's suffix is not one this system can read."""


_SUFFIX_TO_FILE_TYPE: dict[str, FileType] = {
    ".pdf": FileType.PDF,
    ".docx": FileType.DOCX,
}

_PDF_MIME_TYPE = "application/pdf"


class _TranscribedCV(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    text: str = Field(
        description=(
            "The complete CV text, transcribed verbatim from the document, "
            "preserving section headings and line breaks."
        ),
    )


def extract(path: Path, settings: Settings | None = None) -> ExtractedDocument:
    settings = settings or get_settings()
    path = Path(path)

    if not path.is_file():
        msg = f"No such CV file: {path}"
        raise FileNotFoundError(msg)

    file_type = _SUFFIX_TO_FILE_TYPE.get(path.suffix.lower())
    if file_type is None:
        supported = ", ".join(sorted(_SUFFIX_TO_FILE_TYPE))
        found = path.suffix.lower() or "no suffix"
        msg = f"Cannot extract {path.name!r}: {found} is not supported. Supported: {supported}."
        raise UnsupportedFileTypeError(msg)

    if file_type is FileType.PDF:
        text, page_count = _extract_pdf(path)
        method = ExtractionMethod.PYMUPDF
    else:
        text, page_count = _extract_docx(path), None
        method = ExtractionMethod.DOCX

    return _build_document(path, file_type, method, text, page_count, settings)


def transcribe_pdf(
    path: Path,
    settings: Settings | None = None,
    chat_model: ChatModel | None = None,
) -> ExtractedDocument:
    settings = settings or get_settings()
    path = Path(path)

    if not path.is_file():
        msg = f"No such CV file: {path}"
        raise FileNotFoundError(msg)

    if path.suffix.lower() != ".pdf":
        msg = f"Multimodal fallback only handles PDFs, got {path.suffix.lower()!r}."
        raise UnsupportedFileTypeError(msg)
    page_count = _page_count(path)
    if page_count and page_count > 5:
        logger.error("PDF is too long for fallback transcription: %d pages", page_count)
        raise ExtractionError(
            f"File exceeds maximum allowed pages for scanned CVs ({page_count} > 5)."
        )

    pdf_bytes = path.read_bytes()
    logger.info("multimodal fallback: file=%s bytes=%d", path.name, len(pdf_bytes))

    response = structured_completion(
        system=TRANSCRIPTION_SYSTEM_PROMPT,
        user_content=[
            {"type": "text", "text": TRANSCRIPTION_USER_INSTRUCTION},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{_PDF_MIME_TYPE};base64,{base64.b64encode(pdf_bytes).decode('ascii')}"
                },
            },
        ],
        response_model=_TranscribedCV,
        call_name="cv_transcription",
        settings=settings,
        chat_model=chat_model,
    )

    return _build_document(
        path,
        FileType.PDF,
        ExtractionMethod.MULTIMODAL_FALLBACK,
        response.text,
        _page_count(path),
        settings,
    )


def _page_count(path: Path) -> int | None:
    try:
        with pymupdf.open(path) as document:
            count: int = document.page_count
    except Exception:
        logger.debug("could not read page count for %s", path.name, exc_info=True)
        return None
    return count


def _extract_pdf(path: Path) -> tuple[str, int | None]:
    try:
        with pymupdf.open(path) as document:
            pages = [page.get_text() for page in document]
            page_count = document.page_count
    except Exception as exc:
        msg = f"Could not read PDF {path.name!r}: {exc}"
        raise ExtractionError(msg) from exc
    return "\n".join(pages), page_count  # type: ignore


def _extract_docx(path: Path) -> str:
    try:
        document = DocxDocument(str(path))
    except Exception as exc:
        msg = f"Could not read DOCX {path.name!r}: {exc}"
        raise ExtractionError(msg) from exc

    blocks: list[str] = [p.text for p in document.paragraphs]

    for table in document.tables:
        for row in table.rows:
            row_texts: list[str] = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                # تجنب تكرار الخلايا المدمجة (Merged Cells)
                if cell_text and (not row_texts or row_texts[-1] != cell_text):
                    row_texts.append(cell_text)

            if row_texts:
                blocks.append(" | ".join(row_texts))

    return "\n".join(block.strip() for block in blocks if block.strip())


def _build_document(
    path: Path,
    file_type: FileType,
    method: ExtractionMethod,
    text: str,
    page_count: int | None,
    settings: Settings,
) -> ExtractedDocument:
    stripped = text.strip()
    is_short = len(stripped) < settings.short_text_min_chars

    if is_short:
        logger.info(
            "extraction is suspiciously short: file=%s method=%s chars=%d threshold=%d",
            path.name,
            method.value,
            len(stripped),
            settings.short_text_min_chars,
        )

    return ExtractedDocument(
        source_filename=path.name,
        file_type=file_type,
        extraction_method=method,
        extracted_text=stripped,
        page_count=page_count,
        is_suspiciously_short=is_short,
    )


def extract_with_fallback(
    cv_path: Path, settings: Settings, chat_model: ChatModel
) -> ExtractedDocument:
    document = extract(cv_path, settings)

    if document.is_suspiciously_short and document.file_type is FileType.PDF:
        logger.info(
            "text layer looks empty (chars=%d); escalating to multimodal transcription",
            document.char_count,
        )
        document = transcribe_pdf(cv_path, settings, chat_model)
    else:
        logger.info(
            "extracted via %s: chars=%d",
            document.extraction_method.value,
            document.char_count,
        )
    return document