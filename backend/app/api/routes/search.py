import logging
import time

from fastapi import APIRouter, Depends, HTTPException, status
from opentelemetry import trace

from app.db import ChromaStore, CollectionNotFoundError, EmbeddingModelMismatchError
from app.deps import get_embedder, get_embedder_resolver, get_store, get_telemetry_store
from app.embeddings import (
    EmbedderResolver,
    EmbeddingConfigError,
    EmbeddingProvider,
    resolve_collection_embedder,
)
from app.models import SearchRequest, SearchResponse
from app.observability import (
    TelemetryStore,
    UsageEventInput,
    estimate_approx_tokens,
    estimate_embedding_cost,
    get_current_trace_context,
)

router = APIRouter(prefix="/collections/{collection_name}/search", tags=["search"])
logger = logging.getLogger("app.search")
_tracer = trace.get_tracer("vectorvault.search")


@router.post("", response_model=SearchResponse)
def semantic_search(
    collection_name: str,
    payload: SearchRequest,
    store: ChromaStore = Depends(get_store),
    embedder: EmbeddingProvider = Depends(get_embedder),
    embedder_resolver: EmbedderResolver = Depends(get_embedder_resolver),
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
) -> SearchResponse:
    started = time.perf_counter()
    approx_tokens = estimate_approx_tokens([payload.query])

    try:
        active_embedder = resolve_collection_embedder(
            collection_name,
            store,
            embedder,
            embedder_resolver=embedder_resolver,
        )
        cost = estimate_embedding_cost(
            active_embedder.provider_name, active_embedder.model_id, approx_tokens
        )
        with _tracer.start_as_current_span(
            "embeddings.embed_query",
            attributes={
                "embedding.provider": active_embedder.provider_name,
                "embedding.model": active_embedder.model_id,
                "embedding.approx_tokens": approx_tokens,
                "embedding.cost_usd": cost.total_cost_usd,
            },
        ):
            emb_start = time.perf_counter()
            query_vector = active_embedder.embed_query(payload.query)
            emb_ms = round((time.perf_counter() - emb_start) * 1000.0, 2)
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
            "chroma.query",
            attributes={
                "chroma.collection": collection_name,
                "chroma.top_k": payload.top_k,
            },
        ) as q_span:
            matches = store.query(
                collection_name=collection_name,
                query_embedding=query_vector,
                embedding_model=active_embedder.model_id,
                embedding_provider=active_embedder.provider_name,
                top_k=payload.top_k,
                doc_id_filter=payload.doc_id_filter,
            )
            q_span.set_attribute("chroma.match_count", len(matches))
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except EmbeddingModelMismatchError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except EmbeddingConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc

    total_ms = round((time.perf_counter() - started) * 1000.0, 2)
    trace_id, span_id = get_current_trace_context()
    telemetry_store.record_usage(
        UsageEventInput(
            trace_id=trace_id,
            span_id=span_id,
            operation="rag_search",
            category="rag",
            collection_name=collection_name,
            latency_ms=total_ms,
            status="ok",
        ),
        is_billed=False,
    )
    logger.info(
        "Semantic search in '%s' returned %d matches (%.2f ms)",
        collection_name,
        len(matches),
        total_ms,
        extra={
            "collection_name": collection_name,
            "top_k": payload.top_k,
            "match_count": len(matches),
            "latency_ms": total_ms,
        },
    )

    return SearchResponse(
        collection_name=collection_name,
        query=payload.query,
        matches=matches,
    )
