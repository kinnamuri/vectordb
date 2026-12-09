from fastapi import APIRouter, Depends

from app.config import settings
from app.db import ChromaStore
from app.deps import get_embedder, get_store
from app.embeddings import EmbeddingProvider
from app.models import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    store: ChromaStore = Depends(get_store),
    embedder: EmbeddingProvider = Depends(get_embedder),
) -> HealthResponse:
    collections = store.list_collections()
    return HealthResponse(
        status="ok",
        chroma_path=str(settings.resolved_chroma_path),
        embedding_provider=embedder.provider_name,
        embedding_model=embedder.model_id,
        collections_count=len(collections),
    )
