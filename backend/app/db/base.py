from typing import Protocol, runtime_checkable

from app.models import (
    CollectionInfo,
    DocumentDetail,
    DocumentSummary,
    HnswIndexConfig,
    IngestChunkInput,
    MetadataValue,
    SearchMatch,
)


@runtime_checkable
class VectorIndexStore(Protocol):
    """Backend-agnostic interface for vector index collections and similarity search."""

    def ensure_default_collection(
        self,
        embedding_model: str,
        embedding_provider: str | None = None,
    ) -> None: ...

    def list_collections(self) -> list[CollectionInfo]: ...

    def get_collection_info(self, name: str) -> CollectionInfo: ...

    def create_collection(
        self,
        name: str,
        embedding_model: str,
        embedding_provider: str | None = None,
        index_config: HnswIndexConfig | None = None,
    ) -> CollectionInfo: ...

    def update_collection_index(self, name: str, ef_search: int) -> CollectionInfo: ...

    def delete_collection(self, name: str) -> None: ...

    def upsert_document(
        self,
        collection_name: str,
        title: str,
        source_type: str,
        chunks: list[IngestChunkInput],
        embeddings: list[list[float]],
        embedding_model: str,
        extra_metadata: dict[str, MetadataValue] | None = None,
        embedding_provider: str | None = None,
    ) -> str: ...

    def list_documents(self, collection_name: str) -> list[DocumentSummary]: ...

    def get_document_chunks(self, collection_name: str, doc_id: str) -> DocumentDetail: ...

    def delete_document(self, collection_name: str, doc_id: str) -> int: ...

    def query(
        self,
        collection_name: str,
        query_embedding: list[float],
        embedding_model: str,
        top_k: int = 5,
        doc_id_filter: str | None = None,
        embedding_provider: str | None = None,
    ) -> list[SearchMatch]: ...
