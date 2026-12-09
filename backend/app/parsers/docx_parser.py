from io import BytesIO

from docx import Document

from app.parsers.errors import DocumentParseError


def extract_docx_text(data: bytes) -> str:
    """Extract paragraphs and non-empty table rows from a DOCX file."""
    try:
        doc = Document(BytesIO(data))
    except Exception as exc:
        raise DocumentParseError(f"Failed to read DOCX file: {exc}") from exc

    blocks: list[str] = []
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            blocks.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))

    if not blocks:
        raise DocumentParseError("The DOCX file contains no extractable text.")

    return "\n\n".join(blocks)
