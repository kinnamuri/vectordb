from fastapi import APIRouter, Depends, HTTPException, status

from app.db import ChromaStore, CollectionNotFoundError, DocumentNotFoundError
from app.deps import get_store
from app.models import DeleteDocumentResponse, DocumentDetail, DocumentSummary

router = APIRouter(prefix="/collections/{collection_name}/documents", tags=["documents"])


@router.get("", response_model=list[DocumentSummary])
def list_documents(
    collection_name: str,
    store: ChromaStore = Depends(get_store),
) -> list[DocumentSummary]:
    try:
        return store.list_documents(collection_name)
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{doc_id}", response_model=DocumentDetail)
def get_document(
    collection_name: str,
    doc_id: str,
    store: ChromaStore = Depends(get_store),
) -> DocumentDetail:
    try:
        return store.get_document_chunks(collection_name, doc_id)
    except (CollectionNotFoundError, DocumentNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete("/{doc_id}", response_model=DeleteDocumentResponse)
def delete_document(
    collection_name: str,
    doc_id: str,
    store: ChromaStore = Depends(get_store),
) -> DeleteDocumentResponse:
    try:
        deleted_chunks = store.delete_document(collection_name, doc_id)
    except (CollectionNotFoundError, DocumentNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return DeleteDocumentResponse(doc_id=doc_id, deleted_chunks=deleted_chunks)
