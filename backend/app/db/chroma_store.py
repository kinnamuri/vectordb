from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import chromadb
from chromadb.api.models.Collection import Collection

from app.models import (
    CollectionInfo,
    DocumentDetail,
    DocumentSummary,
    HnswIndexConfig,
    IndexSpace,
    IngestChunkInput,
    MetadataValue,
    SearchMatch,
    StoredChunk,
)

_INTERNAL_META_KEYS = {
    "doc_id",
    "title",
    "source_type",
    "chunk_index",
    "total_chunks",
    "created_at",
}


class CollectionNotFoundError(LookupError):
    """Raised when a requested ChromaDB collection does not exist."""


class DocumentNotFoundError(LookupError):
    """Raised when a requested document ID is not found in a collection."""


class EmbeddingModelMismatchError(ValueError):
    """Raised when the active embedding model differs from the collection's model."""


def _sanitize_metadata(meta: dict[str, Any]) -> dict[str, MetadataValue]:
    """Ensure all metadata values conform to ChromaDB scalar constraints."""
    cleaned: dict[str, MetadataValue] = {}
    for key, value in meta.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[str(key)] = value
        else:
            cleaned[str(key)] = str(value)
    return cleaned


def _extract_index_config(collection: Collection) -> HnswIndexConfig:
    """Extract HNSW index settings from ChromaDB collection configuration."""
    config_json = getattr(collection, "configuration_json", None) or {}
    hnsw = config_json.get("hnsw") or {}
    col_meta = collection.metadata or {}

    raw_space = hnsw.get("space") or col_meta.get("hnsw:space") or "cosine"
    space: IndexSpace = raw_space if raw_space in ("cosine", "l2", "ip") else "cosine"

    return HnswIndexConfig(
        space=space,
        ef_construction=int(hnsw.get("ef_construction") or 100),
        max_neighbors=int(hnsw.get("max_neighbors") or 16),
        ef_search=int(hnsw.get("ef_search") or 100),
    )


def _distance_to_score(distance: float, space: IndexSpace) -> float:
    """Normalize ChromaDB distance values into a [0, 1]-oriented similarity score."""
    if space == "l2":
        return round(1.0 / (1.0 + max(0.0, distance)), 4)
    return max(0.0, round(1.0 - distance, 4))


class ChromaStore:
    """Persistence and vector search layer backed by ChromaDB PersistentClient."""

    def __init__(self, persist_path: Path, default_collection: str = "documents") -> None:
        self._persist_path = persist_path
        self._default_collection = default_collection
        self._client = chromadb.PersistentClient(path=str(persist_path))

    def ensure_default_collection(
        self,
        embedding_model: str,
        embedding_provider: str | None = None,
    ) -> None:
        """Create the default collection if no collections exist yet."""
        if not self._client.list_collections():
            self.create_collection(
                self._default_collection,
                embedding_model=embedding_model,
                embedding_provider=embedding_provider,
            )

    def _get_collection(self, name: str) -> Collection:
        try:
            return self._client.get_collection(name=name)
        except Exception as exc:
            raise CollectionNotFoundError(f"Collection '{name}' does not exist.") from exc

    def _check_model_compatibility(
        self,
        collection: Collection,
        embedding_model: str,
        embedding_provider: str | None = None,
    ) -> None:
        col_meta = collection.metadata or {}
        expected_model = col_meta.get("embedding_model")
        if expected_model and expected_model != embedding_model:
            raise EmbeddingModelMismatchError(
                f"Collection '{collection.name}' uses embedding model '{expected_model}', "
                f"but active model is '{embedding_model}'."
            )
        expected_provider = col_meta.get("embedding_provider")
        if expected_provider and embedding_provider and expected_provider != embedding_provider:
            raise EmbeddingModelMismatchError(
                f"Collection '{collection.name}' uses embedding provider '{expected_provider}', "
                f"but active provider is '{embedding_provider}'."
            )

    @staticmethod
    def _build_collection_info(col: Collection) -> CollectionInfo:
        chunk_count = col.count()
        doc_ids: set[str] = set()
        if chunk_count > 0:
            payload = col.get(include=["metadatas"])
            for meta in payload.get("metadatas") or []:
                if meta and "doc_id" in meta:
                    doc_ids.add(str(meta["doc_id"]))
        col_meta = col.metadata or {}
        return CollectionInfo(
            name=col.name,
            chunk_count=chunk_count,
            document_count=len(doc_ids),
            embedding_provider=col_meta.get("embedding_provider"),
            embedding_model=col_meta.get("embedding_model"),
            index_config=_extract_index_config(col),
        )

    def list_collections(self) -> list[CollectionInfo]:
        """List all ChromaDB collections along with chunk, document, and index metadata."""
        results = [self._build_collection_info(col) for col in self._client.list_collections()]
        return sorted(results, key=lambda item: item.name.lower())

    def get_collection_info(self, name: str) -> CollectionInfo:
        """Fetch index and embedding metadata for a single collection."""
        return self._build_collection_info(self._get_collection(name))

    def create_collection(
        self,
        name: str,
        embedding_model: str,
        embedding_provider: str | None = None,
        index_config: HnswIndexConfig | None = None,
    ) -> CollectionInfo:
        """Create an HNSW-indexed collection bound to its embedding spec and distance space."""
        cfg = index_config or HnswIndexConfig()
        metadata: dict[str, Any] = {"embedding_model": embedding_model}
        if embedding_provider:
            metadata["embedding_provider"] = embedding_provider

        col = self._client.get_or_create_collection(
            name=name,
            configuration={
                "hnsw": {
                    "space": cfg.space,
                    "ef_construction": cfg.ef_construction,
                    "max_neighbors": cfg.max_neighbors,
                    "ef_search": cfg.ef_search,
                }
            },
            metadata=metadata,
        )
        return self._build_collection_info(col)

    def update_collection_index(self, name: str, ef_search: int) -> CollectionInfo:
        """Update mutable HNSW runtime search parameters for an existing collection."""
        col = self._get_collection(name)
        col.modify(configuration={"hnsw": {"ef_search": ef_search}})
        return self._build_collection_info(self._get_collection(name))

    def delete_collection(self, name: str) -> None:
        """Delete a collection by name."""
        self._get_collection(name)
        self._client.delete_collection(name=name)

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
    ) -> str:
        """Persist document chunks and embeddings in the target collection and return doc_id."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk count and embedding count must match.")

        collection = self._get_collection(collection_name)
        self._check_model_compatibility(
            collection,
            embedding_model=embedding_model,
            embedding_provider=embedding_provider,
        )

        doc_id = uuid4().hex[:12]
        created_at = datetime.now(timezone.utc).isoformat()
        total_chunks = len(chunks)
        base_extra = _sanitize_metadata(extra_metadata or {})

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, MetadataValue]] = []

        for idx, chunk in enumerate(chunks):
            chunk_meta = _sanitize_metadata(
                {
                    **base_extra,
                    **chunk.metadata,
                    "doc_id": doc_id,
                    "title": title,
                    "source_type": source_type,
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "created_at": created_at,
                }
            )
            ids.append(f"{doc_id}:{idx}")
            documents.append(chunk.text)
            metadatas.append(chunk_meta)

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return doc_id

    def list_documents(self, collection_name: str) -> list[DocumentSummary]:
        """Aggregate stored chunks into document summaries for a collection."""
        collection = self._get_collection(collection_name)
        if collection.count() == 0:
            return []

        payload = collection.get(include=["metadatas"])
        grouped: dict[str, dict[str, Any]] = {}
        for meta in payload.get("metadatas") or []:
            if not meta:
                continue
            doc_id = str(meta.get("doc_id") or "unknown")
            entry = grouped.get(doc_id)
            if entry is None:
                custom_meta = {
                    k: v for k, v in meta.items() if k not in _INTERNAL_META_KEYS and k != "section"
                }
                grouped[doc_id] = {
                    "doc_id": doc_id,
                    "title": str(meta.get("title") or "Untitled"),
                    "source_type": str(meta.get("source_type") or "text"),
                    "chunk_count": 1,
                    "created_at": str(meta.get("created_at") or ""),
                    "metadata": custom_meta,
                }
            else:
                entry["chunk_count"] += 1

        summaries = [DocumentSummary(**data) for data in grouped.values()]
        return sorted(summaries, key=lambda d: d.created_at, reverse=True)

    def get_document_chunks(self, collection_name: str, doc_id: str) -> DocumentDetail:
        """Fetch all stored chunks for a document ordered by chunk_index."""
        collection = self._get_collection(collection_name)
        payload = collection.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
        ids = payload.get("ids") or []
        if not ids:
            raise DocumentNotFoundError(
                f"Document '{doc_id}' not found in collection '{collection_name}'."
            )

        docs = payload.get("documents") or []
        metas = payload.get("metadatas") or []
        stored: list[StoredChunk] = []
        for chunk_id, text, meta in zip(ids, docs, metas):
            meta_dict = dict(meta or {})
            stored.append(
                StoredChunk(
                    id=chunk_id,
                    chunk_index=int(meta_dict.get("chunk_index", 0)),
                    text=text or "",
                    metadata=meta_dict,
                )
            )
        stored.sort(key=lambda c: c.chunk_index)
        first_meta = stored[0].metadata
        return DocumentDetail(
            doc_id=doc_id,
            collection_name=collection_name,
            title=str(first_meta.get("title") or "Untitled"),
            source_type=str(first_meta.get("source_type") or "text"),
            chunks=stored,
        )

    def delete_document(self, collection_name: str, doc_id: str) -> int:
        """Delete all chunks belonging to `doc_id` and return the number removed."""
        collection = self._get_collection(collection_name)
        existing = collection.get(where={"doc_id": doc_id}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            raise DocumentNotFoundError(
                f"Document '{doc_id}' not found in collection '{collection_name}'."
            )
        collection.delete(where={"doc_id": doc_id})
        return len(ids)

    def query(
        self,
        collection_name: str,
        query_embedding: list[float],
        embedding_model: str,
        top_k: int = 5,
        doc_id_filter: str | None = None,
        embedding_provider: str | None = None,
    ) -> list[SearchMatch]:
        """Run vector similarity search in a collection."""
        collection = self._get_collection(collection_name)
        self._check_model_compatibility(
            collection,
            embedding_model=embedding_model,
            embedding_provider=embedding_provider,
        )

        total_count = collection.count()
        if total_count == 0:
            return []

        where_clause = {"doc_id": doc_id_filter} if doc_id_filter else None
        if where_clause:
            filtered = collection.get(where=where_clause, include=[])
            available = len(filtered.get("ids") or [])
            if available == 0:
                return []
            n_results = min(top_k, available)
        else:
            n_results = min(top_k, total_count)

        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        space = _extract_index_config(collection).space
        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        matches: list[SearchMatch] = []
        for match_id, text, meta, distance in zip(ids, docs, metas, distances):
            dist_val = float(distance)
            matches.append(
                SearchMatch(
                    id=match_id,
                    score=_distance_to_score(dist_val, space),
                    distance=round(dist_val, 4),
                    text=text or "",
                    metadata=dict(meta or {}),
                )
            )
        return matches
