import time

from fastapi import APIRouter, Depends, HTTPException, status
from opentelemetry import trace

from app.deps import get_embedder, get_embedder_resolver, get_telemetry_store
from app.embeddings import (
    EmbedderResolver,
    EmbeddingConfigError,
    EmbeddingProvider,
    list_embedding_providers,
    normalize_vectors,
    resolve_requested_embedder,
)
from app.models import EmbeddingProviderInfo, EmbeddingRequest, EmbeddingResponse
from app.observability import (
    TelemetryStore,
    UsageEventInput,
    estimate_approx_tokens,
    estimate_embedding_cost,
    get_current_trace_context,
)

router = APIRouter(prefix="/embeddings", tags=["embeddings"])
_tracer = trace.get_tracer("vectorvault.embeddings")


@router.get("/providers", response_model=list[EmbeddingProviderInfo])
def get_embedding_providers() -> list[EmbeddingProviderInfo]:
    """List supported embedding providers, configuration status, and suggested models."""
    return list_embedding_providers()


@router.post("", response_model=EmbeddingResponse)
def generate_embeddings(
    payload: EmbeddingRequest,
    default_embedder: EmbeddingProvider = Depends(get_embedder),
    embedder_resolver: EmbedderResolver = Depends(get_embedder_resolver),
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
) -> EmbeddingResponse:
    """Generate raw vector embeddings for one or more input texts."""
    texts = [payload.input] if isinstance(payload.input, str) else list(payload.input)

    try:
        embedder = resolve_requested_embedder(
            provider=payload.provider,
            model=payload.model,
            default_embedder=default_embedder,
            embedder_resolver=embedder_resolver,
        )
    except EmbeddingConfigError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    approx_tokens = estimate_approx_tokens(texts)
    cost = estimate_embedding_cost(embedder.provider_name, embedder.model_id, approx_tokens)

    try:
        with _tracer.start_as_current_span(
            "embeddings.generate",
            attributes={
                "embedding.provider": embedder.provider_name,
                "embedding.model": embedder.model_id,
                "embedding.input_type": payload.input_type,
                "embedding.input_count": len(texts),
                "embedding.approx_tokens": approx_tokens,
                "embedding.cost_usd": cost.total_cost_usd,
            },
        ):
            started = time.perf_counter()
            if payload.input_type == "query":
                vectors = [embedder.embed_query(text) for text in texts]
            else:
                vectors = embedder.embed_documents(texts)
            if payload.normalize:
                vectors = normalize_vectors(vectors)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    except EmbeddingConfigError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    trace_id, span_id = get_current_trace_context()
    telemetry_store.record_usage(
        UsageEventInput(
            trace_id=trace_id,
            span_id=span_id,
            operation="embedding",
            category="embedding",
            provider=embedder.provider_name,
            model=embedder.model_id,
            input_tokens=approx_tokens,
            output_tokens=0,
            total_tokens=approx_tokens,
            cost_usd=cost.total_cost_usd,
            latency_ms=latency_ms,
            status="ok",
        ),
        is_billed=True,
    )

    dimensions = len(vectors[0]) if vectors else 0
    return EmbeddingResponse(
        provider=embedder.provider_name,
        model=embedder.model_id,
        input_type=payload.input_type,
        dimensions=dimensions,
        count=len(vectors),
        embeddings=vectors,
        approx_tokens=approx_tokens,
        latency_ms=latency_ms,
    )
