import re

from app.parsers.errors import DocumentParseError


def decode_text_bytes(data: bytes) -> str:
    """Decode raw bytes into text using UTF-8 with Latin-1 fallback."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentParseError("Unable to decode text file using UTF-8 or Latin-1.")


def normalize_text(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines without losing structure."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def approx_token_count(text: str) -> int:
    """Estimate token count (~4 characters per token for English prose)."""
    return max(1, (len(text) + 3) // 4) if text else 0
