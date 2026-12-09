from pathlib import Path

from app.models import ParsedDocument, SourceType
from app.parsers.docx_parser import extract_docx_text
from app.parsers.errors import DocumentParseError, UnsupportedFileTypeError
from app.parsers.pdf_parser import extract_pdf_text
from app.parsers.text_parser import approx_token_count, decode_text_bytes, normalize_text

SUPPORTED_EXTENSIONS: dict[str, SourceType] = {
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
    ".pdf": "pdf",
    ".docx": "docx",
}


def parse_raw_text(title: str | None, raw_text: str) -> ParsedDocument:
    """Validate and wrap pasted raw text into a ParsedDocument."""
    cleaned_text = normalize_text(raw_text)
    if not cleaned_text:
        raise DocumentParseError("Input text is empty.")

    resolved_title = (title or "").strip() or "Untitled Note"
    return ParsedDocument(
        title=resolved_title,
        text=cleaned_text,
        source_type="text",
        page_count=None,
        char_count=len(cleaned_text),
        approx_tokens=approx_token_count(cleaned_text),
        metadata={"source_name": resolved_title},
    )


def parse_upload(filename: str, data: bytes, title_override: str | None = None) -> ParsedDocument:
    """Dispatch an uploaded file by extension and extract normalized text."""
    if not data:
        raise DocumentParseError("Uploaded file is empty.")

    suffix = Path(filename).suffix.lower()
    source_type = SUPPORTED_EXTENSIONS.get(suffix)
    if source_type is None:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS.keys()))
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{suffix or 'unknown'}'. Supported types: {supported}"
        )

    page_count: int | None = None
    if source_type in ("txt", "md"):
        extracted = decode_text_bytes(data)
    elif source_type == "pdf":
        extracted, page_count = extract_pdf_text(data)
    else:
        extracted = extract_docx_text(data)

    cleaned_text = normalize_text(extracted)
    if not cleaned_text:
        raise DocumentParseError(f"No readable text could be extracted from '{filename}'.")

    default_title = Path(filename).stem or filename
    resolved_title = (title_override or "").strip() or default_title
    metadata: dict[str, str | int] = {"filename": filename, "source_name": resolved_title}
    if page_count is not None:
        metadata["page_count"] = page_count

    return ParsedDocument(
        title=resolved_title,
        text=cleaned_text,
        source_type=source_type,
        page_count=page_count,
        char_count=len(cleaned_text),
        approx_tokens=approx_token_count(cleaned_text),
        metadata=metadata,
    )
