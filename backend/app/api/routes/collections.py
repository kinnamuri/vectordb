from fastapi import APIRouter, Depends, HTTPException, status

from app.db import ChromaStore, CollectionNotFoundError
from app.deps import get_embedder, get_embedder_resolver, get_store
from app.embeddings import (
    EmbedderResolver,
    EmbeddingConfigError,
    EmbeddingProvider,
    resolve_requested_embedder,
)
from app.models import (
    CollectionInfo,
    CreateCollectionRequest,
    DeleteResourceResponse,
    UpdateCollectionIndexRequest,
)

router = APIRouter(prefix="/collections", tags=["collections"])


@router.get("", response_model=list[CollectionInfo])
def list_collections(store: ChromaStore = Depends(get_store)) -> list[CollectionInfo]:
    return store.list_collections()


@router.get("/{name}", response_model=CollectionInfo)
def get_collection(
    name: str,
    store: ChromaStore = Depends(get_store),
) -> CollectionInfo:
    try:
        return store.get_collection_info(name)
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("", response_model=CollectionInfo, status_code=status.HTTP_201_CREATED)
def create_collection(
    payload: CreateCollectionRequest,
    store: ChromaStore = Depends(get_store),
    embedder: EmbeddingProvider = Depends(get_embedder),
    embedder_resolver: EmbedderResolver = Depends(get_embedder_resolver),
) -> CollectionInfo:
    try:
        resolved = resolve_requested_embedder(
            provider=payload.embedding_provider,
            model=payload.embedding_model,
            default_embedder=embedder,
            embedder_resolver=embedder_resolver,
        )
    except EmbeddingConfigError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return store.create_collection(
        name=payload.name,
        embedding_model=resolved.model_id,
        embedding_provider=resolved.provider_name,
        index_config=payload.index_config,
    )


@router.patch("/{name}/index", response_model=CollectionInfo)
def update_collection_index(
    name: str,
    payload: UpdateCollectionIndexRequest,
    store: ChromaStore = Depends(get_store),
) -> CollectionInfo:
    try:
        return store.update_collection_index(name=name, ef_search=payload.ef_search)
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete("/{name}", response_model=DeleteResourceResponse)
def delete_collection(
    name: str, store: ChromaStore = Depends(get_store)
) -> DeleteResourceResponse:
    try:
        store.delete_collection(name)
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return DeleteResourceResponse(deleted=name)
