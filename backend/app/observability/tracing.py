from __future__ import annotations

import contextvars
import threading
from datetime import datetime, timezone
from typing import Any, Sequence

import logfire
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import SpanKind, StatusCode
from pydantic_ai.models.instrumented import InstrumentationSettings

from app.config import settings
from app.observability.schemas import SpanCategory, SpanRecord
from app.observability.store import TelemetryStore

_CONFIG_LOCK = threading.Lock()
_LOGFIRE_INITIALIZED = False
_EXCLUDED_PATH_PREFIXES = ("/api/observability", "/docs", "/redoc", "/openapi.json")
skip_telemetry_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "vectorvault_skip_telemetry",
    default=False,
)


def _is_excluded_span(name: str, raw_attrs: dict[str, Any]) -> bool:
    # Logfire emits zero-duration spans for log messages; logs are stored separately.
    if raw_attrs.get("logfire.span_type") == "log" or raw_attrs.get("vectorvault.skip_telemetry"):
        return True
    for key in ("url.path", "http.route", "http.target"):
        val = str(raw_attrs.get(key, ""))
        if any(val.startswith(prefix) for prefix in _EXCLUDED_PATH_PREFIXES):
            return True
    return any(prefix in name for prefix in _EXCLUDED_PATH_PREFIXES)


def _ns_to_iso(ns: int | None) -> str:
    if not ns:
        return datetime.now(timezone.utc).isoformat()
    return datetime.fromtimestamp(ns / 1_000_000_000, tz=timezone.utc).isoformat()


def _infer_category(name: str, attrs: dict[str, Any]) -> SpanCategory:
    gen_ai_op = str(attrs.get("gen_ai.operation.name", "")).lower()
    if gen_ai_op == "chat":
        return "llm"
    if gen_ai_op == "invoke_agent":
        return "agent"
    if gen_ai_op == "execute_tool":
        return "tool"

    lower = name.lower()
    if lower.startswith("workflow."):
        return "workflow"
    if lower.startswith("rag.") or lower.startswith("chroma."):
        return "rag"
    if lower.startswith("embeddings."):
        return "embedding"
    if lower.startswith("ingest."):
        return "ingest"
    if lower.startswith("eval.") or lower.startswith("evaluate ") or lower.startswith("case: "):
        return "eval"
    if "http.method" in attrs or "http.request.method" in attrs or lower.startswith("http "):
        return "http"
    return "other"


def _clean_attributes(raw_attrs: dict[str, Any] | None) -> dict[str, Any]:
    if not raw_attrs:
        return {}
    cleaned: dict[str, Any] = {}
    for key, val in raw_attrs.items():
        if key in ("logfire.json_schema", "logfire.null_args"):
            continue
        if isinstance(val, (str, int, float, bool)) or val is None:
            if isinstance(val, str) and len(val) > 4000:
                cleaned[key] = f"{val[:3997]}..."
            else:
                cleaned[key] = val
        elif isinstance(val, (list, tuple)):
            cleaned[key] = [str(item)[:500] for item in val[:50]]
        else:
            cleaned[key] = str(val)[:2000]
    return cleaned


def _kind_name(kind: SpanKind) -> str:
    return getattr(kind, "name", str(kind))


class DynamicStoreSpanExporter(SpanExporter):
    """OpenTelemetry SpanExporter that persists spans into the active SQLite TelemetryStore."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: TelemetryStore | None = None
        self._stopped = False

    def set_store(self, store: TelemetryStore | None) -> None:
        with self._lock:
            self._store = store
            self._stopped = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if self._stopped or skip_telemetry_var.get():
            return SpanExportResult.SUCCESS
        with self._lock:
            store = self._store
        if store is None:
            return SpanExportResult.SUCCESS

        records: list[SpanRecord] = []
        for span in spans:
            ctx = span.context
            if ctx is None:
                continue
            raw_attrs = dict(span.attributes or {})
            if _is_excluded_span(span.name, raw_attrs):
                continue

            attrs = _clean_attributes(raw_attrs)
            trace_id = format(ctx.trace_id, "032x")
            span_id = format(ctx.span_id, "016x")
            parent_span_id = (
                format(span.parent.span_id, "016x")
                if span.parent is not None and span.parent.span_id
                else None
            )
            start_ns = span.start_time or 0
            end_ns = span.end_time or start_ns
            duration_ms = round(max(0, end_ns - start_ns) / 1_000_000.0, 2)
            is_error = span.status.status_code == StatusCode.ERROR
            error_msg = span.status.description if is_error else None
            if is_error and not error_msg and span.events:
                for ev in span.events:
                    if ev.name == "exception" and ev.attributes:
                        error_msg = str(
                            ev.attributes.get("exception.message")
                            or ev.attributes.get("exception.type")
                            or ""
                        )
                        break

            records.append(
                SpanRecord(
                    span_id=span_id,
                    trace_id=trace_id,
                    parent_span_id=parent_span_id,
                    name=span.name,
                    category=_infer_category(span.name, raw_attrs),
                    kind=_kind_name(span.kind),
                    status="error" if is_error else "ok",
                    started_at=_ns_to_iso(start_ns),
                    ended_at=_ns_to_iso(end_ns),
                    duration_ms=duration_ms,
                    attributes=attrs,
                    error_message=error_msg or None,
                )
            )

        if records:
            store.record_spans(records)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self._stopped = True

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


_GLOBAL_SPAN_EXPORTER = DynamicStoreSpanExporter()


def get_current_trace_context() -> tuple[str | None, str | None]:
    """Return `(trace_id, span_id)` hex strings for the active OTel span, if recording."""
    span = trace.get_current_span()
    ctx = span.get_span_context() if span is not None else None
    if ctx is None or not ctx.is_valid:
        return None, None
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")


class ObservabilityRuntime:
    """Coordinates Logfire/OpenTelemetry tracing and PydanticAI instrumentation."""

    def __init__(self, store: TelemetryStore) -> None:
        self.store = store
        self._configure_logfire(store)
        self.tracer = trace.get_tracer("vectorvault")
        self.instrumentation_settings = InstrumentationSettings(
            include_content=settings.observability_include_content,
            include_model_request_parameters=False,
        )

    @staticmethod
    def _configure_logfire(store: TelemetryStore) -> None:
        global _LOGFIRE_INITIALIZED
        _GLOBAL_SPAN_EXPORTER.set_store(store)
        with _CONFIG_LOCK:
            if _LOGFIRE_INITIALIZED:
                return
            processors: list[Any] = [SimpleSpanProcessor(_GLOBAL_SPAN_EXPORTER)]
            otlp_endpoint = settings.otel_exporter_otlp_endpoint.strip()
            if otlp_endpoint:
                processors.append(
                    BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint))
                )

            send_to_logfire: bool | str = (
                "if-token-present" if settings.logfire_token.strip() else False
            )
            console_opt: Any = None if settings.logfire_console else False

            logfire.configure(
                send_to_logfire=send_to_logfire,  # type: ignore[arg-type]
                token=settings.logfire_token.strip() or None,
                service_name=settings.otel_service_name,
                console=console_opt,
                inspect_arguments=False,
                additional_span_processors=processors,
            )
            _LOGFIRE_INITIALIZED = True

    def bind_store(self, store: TelemetryStore) -> None:
        self.store = store
        _GLOBAL_SPAN_EXPORTER.set_store(store)
