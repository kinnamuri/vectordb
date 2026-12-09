from functools import lru_cache

from app.config import settings
from app.db import ChromaStore
from app.embeddings import EmbeddingProvider, get_embedding_provider


@lru_cache(maxsize=1)
def get_store() -> ChromaStore:
    """Return the singleton ChromaStore instance and ensure default collection exists."""
    store = ChromaStore(
        persist_path=settings.resolved_chroma_path,
        default_collection=settings.default_collection,
    )
    store.ensure_default_collection(embedding_model=settings.embedding_model)
    return store


def get_embedder() -> EmbeddingProvider:
    """Dependency wrapper for the configured EmbeddingProvider."""
    return get_embedding_provider()
