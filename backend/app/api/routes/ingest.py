import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.chunking import ChunkingError, chunk_text
from app.config import settings
from app.db import ChromaStore, CollectionNotFoundError, EmbeddingModelMismatchError
from app.deps import get_embedder, get_store
from app.embeddings import EmbeddingConfigError, EmbeddingProvider
from app.models import (
    BatchFilePreviewItem,
    BatchIngestRequest,
    BatchIngestResponse,
    BatchParsePreviewResponse,
    ChunkStrategy,
    IngestChunkInput,
    IngestRequest,
    IngestResponse,
    MetadataValue,
    ParsePreviewResponse,
    SourceType,
)
from app.parsers import DocumentParseError, UnsupportedFileTypeError, parse_raw_text, parse_upload

router = APIRouter(tags=["ingest"])


async def _parse_and_chunk_upload(
    file: UploadFile,
    *,
    title: str | None,
    strategy: ChunkStrategy,
    chunk_size: int,
    chunk_overlap: int,
) -> ParsePreviewResponse:
    data = await file.read()
    if len(data) > settings.max_upload_bytes:
        raise ValueError(f"File exceeds the {settings.max_upload_mb} MB upload limit.")
    document = parse_upload(
        filename=file.filename or "upload.txt",
        data=data,
        title_override=title,
    )
    chunks = chunk_text(
        text=document.text,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return ParsePreviewResponse(
        document=document,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunks=chunks,
    )


def _ingest_single_document(
    *,
    collection_name: str,
    title: str,
    source_type: SourceType,
    chunks: list[IngestChunkInput],
    extra_metadata: dict[str, MetadataValue],
    store: ChromaStore,
    embedder: EmbeddingProvider,
) -> IngestResponse:
    started = time.perf_counter()
    texts = [chunk.text for chunk in chunks]
    embeddings = embedder.embed_documents(texts)
    doc_id = store.upsert_document(
        collection_name=collection_name,
        title=title,
        source_type=source_type,
        chunks=chunks,
        embeddings=embeddings,
        embedding_model=embedder.model_id,
        extra_metadata=extra_metadata,
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return IngestResponse(
        doc_id=doc_id,
        collection_name=collection_name,
        title=title,
        chunk_count=len(chunks),
        embedding_model=embedder.model_id,
        duration_ms=elapsed_ms,
    )


@router.post("/parse-preview", response_model=ParsePreviewResponse)
async def parse_and_preview_chunks(
    file: UploadFile | None = File(default=None),
    raw_text: str | None = Form(default=None),
    title: str | None = Form(default=None),
    strategy: ChunkStrategy = Form(default="recursive"),
    chunk_size: int = Form(default=800),
    chunk_overlap: int = Form(default=120),
) -> ParsePreviewResponse:
    """Parse an uploaded file or pasted text and return preview chunks without persisting."""
    if file is None and (raw_text is None or not raw_text.strip()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either an uploaded file or non-empty raw_text.",
        )

    try:
        if file is not None:
            data = await file.read()
            if len(data) > settings.max_upload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File exceeds the {settings.max_upload_mb} MB upload limit.",
                )
            document = parse_upload(
                filename=file.filename or "upload.txt",
                data=data,
                title_override=title,
            )
            chunks = chunk_text(
                text=document.text,
                strategy=strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            return ParsePreviewResponse(
                document=document,
                strategy=strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                chunks=chunks,
            )

        document = parse_raw_text(title=title, raw_text=raw_text or "")
        chunks = chunk_text(
            text=document.text,
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except UnsupportedFileTypeError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except (DocumentParseError, ChunkingError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return ParsePreviewResponse(
        document=document,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunks=chunks,
    )


@router.post("/parse-preview/batch", response_model=BatchParsePreviewResponse)
async def parse_and_preview_batch(
    files: list[UploadFile] = File(...),
    strategy: ChunkStrategy = Form(default="recursive"),
    chunk_size: int = Form(default=800),
    chunk_overlap: int = Form(default=120),
) -> BatchParsePreviewResponse:
    """Parse and chunk multiple uploaded files and return per-file preview results."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide at least one uploaded file.",
        )

    results: list[BatchFilePreviewItem] = []
    for file in files:
        filename = file.filename or "upload.txt"
        try:
            preview = await _parse_and_chunk_upload(
                file,
                title=None,
                strategy=strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            results.append(BatchFilePreviewItem(filename=filename, status="ok", preview=preview))
        except (UnsupportedFileTypeError, DocumentParseError, ChunkingError, ValueError) as exc:
            results.append(
                BatchFilePreviewItem(
                    filename=filename,
                    status="error",
                    preview=None,
                    error=str(exc),
                )
            )

    return BatchParsePreviewResponse(
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        results=results,
    )


@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
def ingest_chunks(
    payload: IngestRequest,
    store: ChromaStore = Depends(get_store),
    embedder: EmbeddingProvider = Depends(get_embedder),
) -> IngestResponse:
    """Embed prepared document chunks and store them in ChromaDB."""
    try:
        return _ingest_single_document(
            collection_name=payload.collection_name,
            title=payload.title,
            source_type=payload.source_type,
            chunks=payload.chunks,
            extra_metadata=payload.extra_metadata,
            store=store,
            embedder=embedder,
        )
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (EmbeddingModelMismatchError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except EmbeddingConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc


@router.post(
    "/ingest/batch",
    response_model=BatchIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
def ingest_batch(
    payload: BatchIngestRequest,
    store: ChromaStore = Depends(get_store),
    embedder: EmbeddingProvider = Depends(get_embedder),
) -> BatchIngestResponse:
    """Embed and store multiple prepared documents into a ChromaDB collection."""
    started = time.perf_counter()
    results: list[IngestResponse] = []

    try:
        for doc in payload.documents:
            merged_meta = {**payload.extra_metadata, **doc.extra_metadata}
            res = _ingest_single_document(
                collection_name=payload.collection_name,
                title=doc.title,
                source_type=doc.source_type,
                chunks=doc.chunks,
                extra_metadata=merged_meta,
                store=store,
                embedder=embedder,
            )
            results.append(res)
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (EmbeddingModelMismatchError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except EmbeddingConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc

    total_ms = int((time.perf_counter() - started) * 1000)
    return BatchIngestResponse(
        collection_name=payload.collection_name,
        results=results,
        total_documents=len(results),
        total_chunks=sum(item.chunk_count for item in results),
        embedding_model=embedder.model_id,
        duration_ms=total_ms,
    )
