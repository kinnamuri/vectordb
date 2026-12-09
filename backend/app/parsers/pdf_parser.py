from io import BytesIO

from pypdf import PdfReader

from app.parsers.errors import DocumentParseError


def extract_pdf_text(data: bytes) -> tuple[str, int]:
    """Extract text across all pages of a PDF and return (text, page_count)."""
    try:
        reader = PdfReader(BytesIO(data))
    except Exception as exc:
        raise DocumentParseError(f"Failed to read PDF file: {exc}") from exc

    if reader.is_encrypted:
        raise DocumentParseError("Encrypted PDFs are not supported. Please decrypt it first.")

    pages: list[str] = []
    for index, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(f"[Page {index}]\n{extracted}")

    if not pages:
        raise DocumentParseError(
            "No extractable text found in PDF. Scanned image-only PDFs require OCR first."
        )

    return "\n\n".join(pages), len(reader.pages)
