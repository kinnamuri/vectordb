from io import BytesIO

import pytest
from docx import Document

from app.parsers import DocumentParseError, UnsupportedFileTypeError, parse_raw_text, parse_upload


def _build_minimal_pdf(text: str) -> bytes:
    """Create a minimal single-page PDF containing extractable literal text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]
    buf = BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for offset in offsets[1:]:
        buf.write(f"{offset:010d} 00000 n \n".encode("latin-1"))
    buf.write(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return buf.getvalue()


def _build_docx(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_parse_raw_text_normalizes_and_defaults_title():
    doc = parse_raw_text(title=None, raw_text="Hello\r\n\r\n\r\nWorld   ")
    assert doc.title == "Untitled Note"
    assert doc.source_type == "text"
    assert doc.text == "Hello\n\nWorld"
    assert doc.char_count == len("Hello\n\nWorld")
    assert doc.approx_tokens >= 1


def test_parse_upload_txt_and_markdown():
    md_bytes = b"# Title\n\nSome **markdown** body."
    doc = parse_upload("notes.md", md_bytes)
    assert doc.source_type == "md"
    assert doc.title == "notes"
    assert "Some **markdown** body." in doc.text


def test_parse_upload_docx_extracts_paragraphs_and_tables():
    docx_bytes = _build_docx(
        paragraphs=["Intro paragraph", "Second paragraph"],
        table_rows=[["Key", "Value"], ["VectorDB", "Chroma"]],
    )
    doc = parse_upload("spec.docx", docx_bytes, title_override="Architecture Spec")
    assert doc.source_type == "docx"
    assert doc.title == "Architecture Spec"
    assert "Intro paragraph" in doc.text
    assert "VectorDB | Chroma" in doc.text


def test_parse_upload_pdf_extracts_text_and_page_count():
    pdf_bytes = _build_minimal_pdf("ChromaDB stores vector embeddings locally.")
    doc = parse_upload("paper.pdf", pdf_bytes)
    assert doc.source_type == "pdf"
    assert doc.page_count == 1
    assert "ChromaDB stores vector embeddings locally." in doc.text


def test_parse_upload_rejects_unsupported_and_empty():
    with pytest.raises(UnsupportedFileTypeError):
        parse_upload("archive.zip", b"PK\x03\x04")

    with pytest.raises(DocumentParseError):
        parse_upload("empty.txt", b"")

    with pytest.raises(DocumentParseError):
        parse_raw_text("Empty", "   \n  ")
