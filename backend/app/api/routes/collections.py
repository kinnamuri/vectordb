from fastapi import APIRouter, Depends, HTTPException, status

from app.db import ChromaStore, CollectionNotFoundError
from app.deps import get_embedder, get_store
from app.embeddings import EmbeddingProvider
from app.models import CollectionInfo, CreateCollectionRequest, DeleteResourceResponse

router = APIRouter(prefix="/collections", tags=["collections"])


@router.get("", response_model=list[CollectionInfo])
def list_collections(store: ChromaStore = Depends(get_store)) -> list[CollectionInfo]:
    return store.list_collections()


@router.post("", response_model=CollectionInfo, status_code=status.HTTP_201_CREATED)
def create_collection(
    payload: CreateCollectionRequest,
    store: ChromaStore = Depends(get_store),
    embedder: EmbeddingProvider = Depends(get_embedder),
) -> CollectionInfo:
    return store.create_collection(name=payload.name, embedding_model=embedder.model_id)


@router.delete("/{name}", response_model=DeleteResourceResponse)
def delete_collection(
    name: str, store: ChromaStore = Depends(get_store)
) -> DeleteResourceResponse:
    try:
        store.delete_collection(name)
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return DeleteResourceResponse(deleted=name)
