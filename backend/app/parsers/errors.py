class DocumentParseError(Exception):
    """Raised when a document cannot be parsed or contains no extractable text."""


class UnsupportedFileTypeError(DocumentParseError):
    """Raised when an uploaded file has an unsupported extension."""
