from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ChunkStrategy = Literal["recursive", "markdown", "fixed"]
SourceType = Literal["text", "txt", "md", "pdf", "docx"]
IndexSpace = Literal["cosine", "l2", "ip"]
EmbeddingInputType = Literal["document", "query"]
MetadataValue = str | int | float | bool


class ParsedDocument(BaseModel):
    """Normalized representation of a parsed user input or uploaded file."""

    title: str
    text: str
    source_type: SourceType
    page_count: int | None = None
    char_count: int
    approx_tokens: int
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)


class ChunkPreview(BaseModel):
    """A single document chunk produced by the chunking engine."""

    index: int
    text: str
    char_count: int
    approx_tokens: int
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)


class ParsePreviewResponse(BaseModel):
    """Response returned by /api/parse-preview before persisting to ChromaDB."""

    document: ParsedDocument
    strategy: ChunkStrategy
    chunk_size: int
    chunk_overlap: int
    chunks: list[ChunkPreview]


class IngestChunkInput(BaseModel):
    """Chunk payload submitted for embedding and persistence."""

    text: str = Field(..., min_length=1)
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    """Request payload for /api/ingest."""

    collection_name: str = Field(..., min_length=1, max_length=63)
    title: str = Field(..., min_length=1, max_length=255)
    source_type: SourceType = "text"
    chunks: list[IngestChunkInput] = Field(..., min_length=1)
    extra_metadata: dict[str, MetadataValue] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    """Response payload returned after storing chunks in ChromaDB."""

    doc_id: str
    collection_name: str
    title: str
    chunk_count: int
    embedding_model: str
    duration_ms: int


class BatchFilePreviewItem(BaseModel):
    """Per-file result returned by /api/parse-preview/batch."""

    filename: str
    status: Literal["ok", "error"]
    preview: ParsePreviewResponse | None = None
    error: str | None = None


class BatchParsePreviewResponse(BaseModel):
    """Response returned by /api/parse-preview/batch."""

    strategy: ChunkStrategy
    chunk_size: int
    chunk_overlap: int
    results: list[BatchFilePreviewItem]


class BatchIngestDocumentInput(BaseModel):
    """Single document entry inside a batch ingest request."""

    title: str = Field(..., min_length=1, max_length=255)
    source_type: SourceType = "text"
    chunks: list[IngestChunkInput] = Field(..., min_length=1)
    extra_metadata: dict[str, MetadataValue] = Field(default_factory=dict)


class BatchIngestRequest(BaseModel):
    """Request payload for /api/ingest/batch."""

    collection_name: str = Field(..., min_length=1, max_length=63)
    documents: list[BatchIngestDocumentInput] = Field(..., min_length=1)
    extra_metadata: dict[str, MetadataValue] = Field(default_factory=dict)


class BatchIngestResponse(BaseModel):
    """Response payload returned after storing multiple documents in ChromaDB."""

    collection_name: str
    results: list[IngestResponse]
    total_documents: int
    total_chunks: int
    embedding_model: str
    duration_ms: int


class HnswIndexConfig(BaseModel):
    """ChromaDB HNSW index configuration used at collection creation time."""

    space: IndexSpace = "cosine"
    ef_construction: int = Field(default=100, ge=10, le=2048)
    max_neighbors: int = Field(default=16, ge=4, le=256)
    ef_search: int = Field(default=100, ge=10, le=2048)


class UpdateCollectionIndexRequest(BaseModel):
    """Mutable HNSW runtime search parameters for an existing collection."""

    ef_search: int = Field(..., ge=10, le=2048)


class CollectionInfo(BaseModel):
    """Summary of a ChromaDB collection."""

    name: str
    chunk_count: int
    document_count: int
    embedding_provider: str | None = None
    embedding_model: str | None = None
    index_config: HnswIndexConfig = Field(default_factory=HnswIndexConfig)


class CreateCollectionRequest(BaseModel):
    """Request payload for creating a new ChromaDB collection."""

    name: str = Field(..., min_length=3, max_length=63)
    embedding_provider: str | None = None
    embedding_model: str | None = None
    index_config: HnswIndexConfig = Field(default_factory=HnswIndexConfig)

    @field_validator("name")
    @classmethod
    def validate_collection_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not all(c.isalnum() or c in "-_" for c in cleaned):
            raise ValueError("Collection name must use only letters, numbers, '-' or '_'.")
        if not (cleaned[0].isalnum() and cleaned[-1].isalnum()):
            raise ValueError("Collection name must start and end with a letter or number.")
        return cleaned


class DocumentSummary(BaseModel):
    """Aggregated document entry derived from stored chunks in ChromaDB."""

    doc_id: str
    title: str
    source_type: str
    chunk_count: int
    created_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class StoredChunk(BaseModel):
    """Chunk record retrieved from ChromaDB."""

    id: str
    chunk_index: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentDetail(BaseModel):
    """Full stored chunk listing for a single document."""

    doc_id: str
    collection_name: str
    title: str
    source_type: str
    chunks: list[StoredChunk]


class SearchRequest(BaseModel):
    """Semantic search request against a collection."""

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    doc_id_filter: str | None = None


class SearchMatch(BaseModel):
    """A single semantic search hit."""

    id: str
    score: float
    distance: float
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Semantic search results."""

    collection_name: str
    query: str
    matches: list[SearchMatch]


class HealthResponse(BaseModel):
    """Backend health and embedding configuration summary."""

    status: str
    chroma_path: str
    embedding_provider: str
    embedding_model: str
    collections_count: int


class DeleteResourceResponse(BaseModel):
    """Response returned after deleting a named resource."""

    deleted: str


class DeleteDocumentResponse(BaseModel):
    """Response returned after deleting a document and its chunks."""

    doc_id: str
    deleted_chunks: int


class EmbeddingRequest(BaseModel):
    """Request payload for standalone vector embedding generation."""

    input: str | list[str]
    input_type: EmbeddingInputType = "document"
    provider: str | None = None
    model: str | None = None
    normalize: bool = True

    @field_validator("input")
    @classmethod
    def validate_input_texts(cls, value: str | list[str]) -> str | list[str]:
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("Input text must be non-empty.")
            return value
        if not value:
            raise ValueError("Provide at least one input text.")
        if any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError("All input items must be non-empty strings.")
        return value


class EmbeddingResponse(BaseModel):
    """Response payload returning generated vector embeddings."""

    provider: str
    model: str
    input_type: EmbeddingInputType
    dimensions: int
    count: int
    embeddings: list[list[float]]
    approx_tokens: int
    latency_ms: float


class EmbeddingModelOption(BaseModel):
    """Metadata describing an embedding model option for a provider."""

    model: str
    dimensions: int | None = None
    description: str = ""


class EmbeddingProviderInfo(BaseModel):
    """Status and supported models for a configured or optional embedding provider."""

    provider: str
    label: str
    configured: bool
    default_model: str
    notes: str = ""
    suggested_models: list[EmbeddingModelOption] = Field(default_factory=list)
