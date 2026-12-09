import re

from app.models import ChunkPreview, ChunkStrategy, MetadataValue
from app.parsers.text_parser import approx_token_count

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_RECURSIVE_SEPARATORS = ("\n\n", "\n", ". ", " ", "")


class ChunkingError(ValueError):
    """Raised when chunking configuration or input is invalid."""


def _validate_params(chunk_size: int, chunk_overlap: int) -> None:
    if not (100 <= chunk_size <= 8000):
        raise ChunkingError("chunk_size must be between 100 and 8000 characters.")
    if not (0 <= chunk_overlap < chunk_size):
        raise ChunkingError("chunk_overlap must be >= 0 and strictly less than chunk_size.")


def _split_fixed(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start += step
    return chunks


def _split_recursive_pieces(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    """Break text into pieces each <= chunk_size using the ordered separator hierarchy."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= chunk_size:
        return [stripped]

    if not separators:
        return [stripped[i : i + chunk_size] for i in range(0, len(stripped), chunk_size)]

    sep = separators[0]
    if sep == "":
        return [stripped[i : i + chunk_size] for i in range(0, len(stripped), chunk_size)]

    if sep not in stripped:
        return _split_recursive_pieces(stripped, chunk_size, separators[1:])

    parts = stripped.split(sep)
    pieces: list[str] = []
    for idx, part in enumerate(parts):
        if not part:
            continue
        # Re-attach sentence period if we split on ". "
        candidate = f"{part}." if sep == ". " and idx < len(parts) - 1 else part
        if len(candidate) <= chunk_size:
            pieces.append(candidate.strip())
        else:
            pieces.extend(_split_recursive_pieces(candidate, chunk_size, separators[1:]))
    return [p for p in pieces if p]


def _overlap_tail(text: str, overlap: int) -> str:
    """Return up to `overlap` trailing chars, snapping to whitespace when possible."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    space_idx = tail.find(" ")
    if 0 < space_idx < len(tail) - 1:
        return tail[space_idx + 1 :]
    return tail


def _merge_pieces_with_overlap(pieces: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    """Pack atomic pieces into chunks of up to chunk_size with overlap."""
    if not pieces:
        return []

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        joiner = "\n\n" if ("\n" in piece or "\n" in current) else " "
        candidate = f"{current}{joiner}{piece}".strip() if current else piece

        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = _overlap_tail(current, chunk_overlap)
            # Only prepend overlap if piece + tail still fits inside chunk_size
            if tail and len(tail) + 1 + len(piece) <= chunk_size:
                current = f"{tail} {piece}".strip()
            else:
                current = piece
        else:
            chunks.append(piece)
            current = ""

    if current:
        chunks.append(current)
    return chunks


def _split_recursive(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    pieces = _split_recursive_pieces(text, chunk_size, _RECURSIVE_SEPARATORS)
    return _merge_pieces_with_overlap(pieces, chunk_size, chunk_overlap)


def _split_markdown_sections(text: str) -> list[tuple[str | None, str]]:
    """Group markdown lines by heading hierarchy, returning (section_path, content) pairs."""
    sections: list[tuple[str | None, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    current_section: str | None = None

    for line in text.split("\n"):
        match = _HEADING_RE.match(line)
        if match:
            body = "\n".join(buffer).strip()
            if body:
                sections.append((current_section, body))
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack = [(lvl, txt) for lvl, txt in heading_stack if lvl < level]
            heading_stack.append((level, title))
            current_section = " > ".join(txt for _, txt in heading_stack)
            buffer = [line]
        else:
            buffer.append(line)

    tail_body = "\n".join(buffer).strip()
    if tail_body:
        sections.append((current_section, tail_body))
    return sections


def chunk_text(
    text: str,
    strategy: ChunkStrategy = "recursive",
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[ChunkPreview]:
    """Split text into ChunkPreview items according to the selected strategy."""
    _validate_params(chunk_size, chunk_overlap)
    cleaned = text.strip()
    if not cleaned:
        raise ChunkingError("Cannot chunk empty text.")

    raw_chunks: list[tuple[str, dict[str, MetadataValue]]] = []
    if strategy == "fixed":
        for chunk in _split_fixed(cleaned, chunk_size, chunk_overlap):
            raw_chunks.append((chunk, {}))
    elif strategy == "recursive":
        for chunk in _split_recursive(cleaned, chunk_size, chunk_overlap):
            raw_chunks.append((chunk, {}))
    elif strategy == "markdown":
        for section, body in _split_markdown_sections(cleaned):
            meta: dict[str, MetadataValue] = {"section": section} if section else {}
            for chunk in _split_recursive(body, chunk_size, chunk_overlap):
                raw_chunks.append((chunk, dict(meta)))
    else:
        raise ChunkingError(f"Unknown chunking strategy: {strategy}")

    return [
        ChunkPreview(
            index=idx,
            text=chunk_str,
            char_count=len(chunk_str),
            approx_tokens=approx_token_count(chunk_str),
            metadata=meta,
        )
        for idx, (chunk_str, meta) in enumerate(raw_chunks)
    ]
