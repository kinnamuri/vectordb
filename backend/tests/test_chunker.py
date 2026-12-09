import pytest

from app.chunking import ChunkingError, chunk_text


def test_fixed_chunking_respects_size_and_overlap():
    text = "A" * 250
    chunks = chunk_text(text, strategy="fixed", chunk_size=100, chunk_overlap=20)
    assert len(chunks) == 3
    assert [c.index for c in chunks] == [0, 1, 2]
    assert chunks[0].char_count == 100
    assert chunks[1].char_count == 100
    assert chunks[2].char_count == 90


def test_recursive_chunking_preserves_paragraphs_when_fitting():
    text = (
        "First paragraph explains vector indexing.\n\n"
        "Second paragraph explains cosine similarity and retrieval.\n\n"
        "Third paragraph covers metadata filtering in ChromaDB."
    )
    chunks = chunk_text(text, strategy="recursive", chunk_size=110, chunk_overlap=20)
    assert len(chunks) >= 2
    assert all(c.char_count <= 110 for c in chunks)
    assert "vector indexing" in chunks[0].text


def test_markdown_chunking_attaches_heading_hierarchy_metadata():
    md = (
        "# Vector Database\n\n"
        "Overview of embeddings.\n\n"
        "## Ingestion\n\n"
        "Documents are parsed and chunked.\n\n"
        "### Overlap\n\n"
        "Overlap preserves context across chunk boundaries."
    )
    chunks = chunk_text(md, strategy="markdown", chunk_size=200, chunk_overlap=20)
    sections = [c.metadata.get("section") for c in chunks]
    assert "Vector Database" in sections
    assert "Vector Database > Ingestion" in sections
    assert "Vector Database > Ingestion > Overlap" in sections


def test_chunk_param_validation():
    with pytest.raises(ChunkingError):
        chunk_text("Some text", strategy="recursive", chunk_size=50, chunk_overlap=10)

    with pytest.raises(ChunkingError):
        chunk_text("Some text", strategy="recursive", chunk_size=200, chunk_overlap=200)

    with pytest.raises(ChunkingError):
        chunk_text("   ", strategy="recursive", chunk_size=200, chunk_overlap=20)
