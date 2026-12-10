from __future__ import annotations

import contextvars
import json
import logging
import sys
import threading
from datetime import datetime, timezone
from typing import Any

from app.config import settings
from app.observability.store import TelemetryStore
from app.observability.tracing import get_current_trace_context

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "vectorvault_request_id",
    default=None,
)

_STANDARD_LOG_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)

_LOGGING_LOCK = threading.Lock()
_TELEMETRY_LOG_HANDLER: TelemetryLogHandler | None = None


def _extract_extra(record: logging.LogRecord) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    for key, val in record.__dict__.items():
        if key in _STANDARD_LOG_ATTRS or key.startswith("_"):
            continue
        if isinstance(val, (str, int, float, bool)) or val is None:
            extra[key] = val
        else:
            extra[key] = str(val)
    return extra


class StructuredFormatter(logging.Formatter):
    """Formats Python log records as structured JSON or clean single-line text."""

    def __init__(self, fmt_mode: str = "json") -> None:
        super().__init__()
        self._json_mode = fmt_mode.strip().lower() != "text"

    def format(self, record: logging.LogRecord) -> str:
        trace_id, span_id = get_current_trace_context()
        request_id = request_id_var.get()
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
        message = record.getMessage()
        extra = _extract_extra(record)

        if self._json_mode:
            payload: dict[str, Any] = {
                "timestamp": ts,
                "level": record.levelname,
                "logger": record.name,
                "message": message,
            }
            if trace_id:
                payload["trace_id"] = trace_id
            if span_id:
                payload["span_id"] = span_id
            if request_id:
                payload["request_id"] = request_id
            if extra:
                payload["attributes"] = extra
            if record.exc_info:
                payload["exception"] = self.formatException(record.exc_info)
            return json.dumps(payload, default=str)

        ctx_parts: list[str] = []
        if request_id:
            ctx_parts.append(f"req={request_id}")
        if trace_id:
            ctx_parts.append(f"trace={trace_id[:8]}")
        ctx = f" [{' '.join(ctx_parts)}]" if ctx_parts else ""
        base = f"{ts} {record.levelname} {record.name}{ctx}: {message}"
        if extra:
            base = f"{base} | {json.dumps(extra, default=str)}"
        if record.exc_info:
            base = f"{base}\n{self.formatException(record.exc_info)}"
        return base


class TelemetryLogHandler(logging.Handler):
    """Logging handler that persists structured application logs to TelemetryStore."""

    def __init__(self, store: TelemetryStore | None = None) -> None:
        super().__init__()
        self._store = store
        self._store_lock = threading.Lock()
        self._local = threading.local()

    def set_store(self, store: TelemetryStore | None) -> None:
        with self._store_lock:
            self._store = store

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(self._local, "emitting", False):
            return
        with self._store_lock:
            store = self._store
        if store is None:
            return

        self._local.emitting = True
        try:
            trace_id, span_id = get_current_trace_context()
            request_id = request_id_var.get()
            attrs = _extract_extra(record)
            if record.exc_info:
                attrs["exception"] = logging.Formatter().formatException(record.exc_info)
            ts = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
            store.record_log(
                timestamp=ts,
                level=record.levelname,
                logger_name=record.name,
                message=record.getMessage(),
                trace_id=trace_id,
                span_id=span_id,
                request_id=request_id,
                attributes=attrs,
            )
        except Exception:
            self.handleError(record)
        finally:
            self._local.emitting = False


def configure_logging(store: TelemetryStore) -> None:
    """Configure structured stdout and SQLite log handlers for the `app` logger tree."""
    global _TELEMETRY_LOG_HANDLER
    with _LOGGING_LOCK:
        app_logger = logging.getLogger("app")
        level_name = settings.log_level.strip().upper()
        level = getattr(logging, level_name, logging.INFO)
        app_logger.setLevel(level)
        app_logger.propagate = False

        if _TELEMETRY_LOG_HANDLER is None:
            stream_handler = logging.StreamHandler(sys.stdout)
            stream_handler.setFormatter(StructuredFormatter(settings.log_format))
            app_logger.addHandler(stream_handler)

            _TELEMETRY_LOG_HANDLER = TelemetryLogHandler(store)
            app_logger.addHandler(_TELEMETRY_LOG_HANDLER)
        else:
            _TELEMETRY_LOG_HANDLER.set_store(store)
