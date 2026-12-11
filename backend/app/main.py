import logging
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry.trace import SpanKind, Status, StatusCode

from app.api.routes import (
    collections,
    documents,
    embeddings,
    evals,
    health,
    ingest,
    observability,
    search,
    workflows,
)
from app.config import settings
from app.deps import get_eval_store, get_store, get_telemetry_store, get_workflow_store
from app.observability import (
    ObservabilityRuntime,
    TelemetryStore,
    UsageEventInput,
    configure_logging,
    get_current_trace_context,
    request_id_var,
    skip_telemetry_var,
)

logger = logging.getLogger("app.http")

_EXCLUDED_TELEMETRY_PREFIXES = ("/api/observability", "/docs", "/redoc", "/openapi.json")


def _resolve_telemetry_store(app: FastAPI) -> TelemetryStore:
    override = app.dependency_overrides.get(get_telemetry_store)
    if override is not None:
        return override()
    return get_telemetry_store()


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_store()
    get_workflow_store()
    if get_eval_store not in app.dependency_overrides:
        get_eval_store()
    telemetry_store = _resolve_telemetry_store(app)
    runtime = ObservabilityRuntime(store=telemetry_store)
    configure_logging(telemetry_store)
    app.state.telemetry_store = telemetry_store
    app.state.observability = runtime
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="VectorVault API",
        version="0.1.0",
        description="Document parser, chunking preview, and ChromaDB vector store API.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def observability_middleware(request: Request, call_next):
        path = request.url.path
        if any(path.startswith(prefix) for prefix in _EXCLUDED_TELEMETRY_PREFIXES):
            skip_tok = skip_telemetry_var.set(True)
            try:
                return await call_next(request)
            finally:
                skip_telemetry_var.reset(skip_tok)

        req_id = request.headers.get("X-Request-ID") or uuid4().hex[:12]
        token = request_id_var.set(req_id)

        runtime: ObservabilityRuntime | None = getattr(request.app.state, "observability", None)
        telemetry_store: TelemetryStore | None = getattr(
            request.app.state, "telemetry_store", None
        )
        if telemetry_store is None:
            telemetry_store = _resolve_telemetry_store(request.app)
            runtime = ObservabilityRuntime(store=telemetry_store)
            configure_logging(telemetry_store)
            request.app.state.telemetry_store = telemetry_store
            request.app.state.observability = runtime

        assert runtime is not None
        started = time.perf_counter()
        method = request.method
        span_name = f"HTTP {method} {path}"

        with runtime.tracer.start_as_current_span(
            span_name,
            kind=SpanKind.SERVER,
            attributes={
                "http.request.method": method,
                "url.path": path,
                "vectorvault.request_id": req_id,
            },
        ) as span:
            trace_id, span_id = get_current_trace_context()
            status_code = 500
            err_msg: str | None = None
            try:
                response = await call_next(request)
                status_code = response.status_code
                span.set_attribute("http.response.status_code", status_code)
                if status_code >= 500:
                    span.set_status(Status(StatusCode.ERROR, f"HTTP {status_code}"))
                response.headers["X-Request-ID"] = req_id
                if trace_id:
                    response.headers["X-Trace-ID"] = trace_id
                return response
            except Exception as exc:
                err_msg = str(exc)
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, err_msg))
                raise
            finally:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                is_err = status_code >= 500 or err_msg is not None
                telemetry_store.record_usage(
                    UsageEventInput(
                        trace_id=trace_id,
                        span_id=span_id,
                        operation="http",
                        category="http",
                        latency_ms=latency_ms,
                        status="error" if is_err else "ok",
                        error=err_msg or (f"HTTP {status_code}" if status_code >= 500 else None),
                    ),
                    is_billed=False,
                )
                if is_err:
                    log_fn = logger.error
                elif status_code >= 400:
                    log_fn = logger.warning
                else:
                    log_fn = logger.info
                log_fn(
                    "%s %s -> %s (%.2f ms)",
                    method,
                    path,
                    status_code,
                    latency_ms,
                    extra={
                        "http_method": method,
                        "http_path": path,
                        "status_code": status_code,
                        "latency_ms": latency_ms,
                    },
                )
                request_id_var.reset(token)

    app.include_router(health.router, prefix="/api")
    app.include_router(collections.router, prefix="/api")
    app.include_router(embeddings.router, prefix="/api")
    app.include_router(ingest.router, prefix="/api")
    app.include_router(documents.router, prefix="/api")
    app.include_router(search.router, prefix="/api")
    app.include_router(workflows.router, prefix="/api")
    app.include_router(observability.router, prefix="/api")
    app.include_router(evals.router, prefix="/api")

    return app


app = create_app()
