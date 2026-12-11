import logging
import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from opentelemetry import trace

from app.chunking import ChunkingError, chunk_text
from app.config import settings
from app.db import ChromaStore, CollectionNotFoundError, EmbeddingModelMismatchError
from app.deps import get_embedder, get_embedder_resolver, get_store, get_telemetry_store
from app.embeddings import (
    EmbedderResolver,
    EmbeddingConfigError,
    EmbeddingProvider,
    resolve_collection_embedder,
)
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
from app.observability import (
    TelemetryStore,
    UsageEventInput,
    estimate_approx_tokens,
    estimate_embedding_cost,
    get_current_trace_context,
)
from app.parsers import DocumentParseError, UnsupportedFileTypeError, parse_raw_text, parse_upload

router = APIRouter(tags=["ingest"])
logger = logging.getLogger("app.ingest")
_tracer = trace.get_tracer("vectorvault.ingest")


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
    embedder_resolver: EmbedderResolver | None = None,
    telemetry_store: TelemetryStore | None = None,
) -> IngestResponse:
    started = time.perf_counter()
    active_embedder = (
        resolve_collection_embedder(
            collection_name,
            store,
            embedder,
            embedder_resolver=embedder_resolver,
        )
        if embedder_resolver is not None
        else resolve_collection_embedder(collection_name, store, embedder)
    )
    texts = [chunk.text for chunk in chunks]
    approx_tokens = estimate_approx_tokens(texts)
    cost = estimate_embedding_cost(
        active_embedder.provider_name, active_embedder.model_id, approx_tokens
    )

    with _tracer.start_as_current_span(
        "embeddings.embed_documents",
        attributes={
            "embedding.provider": active_embedder.provider_name,
            "embedding.model": active_embedder.model_id,
            "embedding.chunk_count": len(texts),
            "embedding.approx_tokens": approx_tokens,
            "embedding.cost_usd": cost.total_cost_usd,
        },
    ):
        emb_start = time.perf_counter()
        embeddings = active_embedder.embed_documents(texts)
        emb_ms = round((time.perf_counter() - emb_start) * 1000.0, 2)
        if telemetry_store is not None:
            trace_id, span_id = get_current_trace_context()
            telemetry_store.record_usage(
                UsageEventInput(
                    trace_id=trace_id,
                    span_id=span_id,
                    operation="embedding",
                    category="embedding",
                    provider=active_embedder.provider_name,
                    model=active_embedder.model_id,
                    collection_name=collection_name,
                    input_tokens=approx_tokens,
                    output_tokens=0,
                    total_tokens=approx_tokens,
                    cost_usd=cost.total_cost_usd,
                    latency_ms=emb_ms,
                    status="ok",
                ),
                is_billed=True,
            )

    with _tracer.start_as_current_span(
        "chroma.upsert_document",
        attributes={
            "chroma.collection": collection_name,
            "chroma.chunk_count": len(chunks),
            "chroma.title": title,
        },
    ):
        doc_id = store.upsert_document(
            collection_name=collection_name,
            title=title,
            source_type=source_type,
            chunks=chunks,
            embeddings=embeddings,
            embedding_model=active_embedder.model_id,
            embedding_provider=active_embedder.provider_name,
            extra_metadata=extra_metadata,
        )

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "Ingested document '%s' (%d chunks) into '%s' in %d ms",
        title,
        len(chunks),
        collection_name,
        elapsed_ms,
        extra={
            "doc_id": doc_id,
            "collection_name": collection_name,
            "chunk_count": len(chunks),
            "embedding_model": active_embedder.model_id,
            "duration_ms": elapsed_ms,
            "cost_usd": cost.total_cost_usd,
        },
    )
    return IngestResponse(
        doc_id=doc_id,
        collection_name=collection_name,
        title=title,
        chunk_count=len(chunks),
        embedding_model=active_embedder.model_id,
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
        with _tracer.start_as_current_span(
            "ingest.parse_preview",
            attributes={
                "ingest.strategy": strategy,
                "ingest.chunk_size": chunk_size,
                "ingest.chunk_overlap": chunk_overlap,
                "ingest.has_file": file is not None,
            },
        ):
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
    embedder_resolver: EmbedderResolver = Depends(get_embedder_resolver),
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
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
            embedder_resolver=embedder_resolver,
            telemetry_store=telemetry_store,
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
    embedder_resolver: EmbedderResolver = Depends(get_embedder_resolver),
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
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
                embedder_resolver=embedder_resolver,
                telemetry_store=telemetry_store,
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
    resolved_model = results[0].embedding_model if results else embedder.model_id
    return BatchIngestResponse(
        collection_name=payload.collection_name,
        results=results,
        total_documents=len(results),
        total_chunks=sum(item.chunk_count for item in results),
        embedding_model=resolved_model,
        duration_ms=total_ms,
    )
