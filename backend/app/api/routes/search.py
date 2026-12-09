from fastapi import APIRouter, Depends, HTTPException, status

from app.db import ChromaStore, CollectionNotFoundError, EmbeddingModelMismatchError
from app.deps import get_embedder, get_store
from app.embeddings import EmbeddingConfigError, EmbeddingProvider
from app.models import SearchRequest, SearchResponse

router = APIRouter(prefix="/collections/{collection_name}/search", tags=["search"])


@router.post("", response_model=SearchResponse)
def semantic_search(
    collection_name: str,
    payload: SearchRequest,
    store: ChromaStore = Depends(get_store),
    embedder: EmbeddingProvider = Depends(get_embedder),
) -> SearchResponse:
    try:
        query_vector = embedder.embed_query(payload.query)
        matches = store.query(
            collection_name=collection_name,
            query_embedding=query_vector,
            embedding_model=embedder.model_id,
            top_k=payload.top_k,
            doc_id_filter=payload.doc_id_filter,
        )
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except EmbeddingModelMismatchError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except EmbeddingConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc

    return SearchResponse(
        collection_name=collection_name,
        query=payload.query,
        matches=matches,
    )
