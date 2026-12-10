from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.deps import get_telemetry_store
from app.observability import (
    ClearObservabilityResponse,
    LogEntry,
    ObservabilitySummary,
    TelemetryStore,
    TimeWindow,
    TraceDetail,
    TraceSummary,
)

router = APIRouter(prefix="/observability", tags=["observability"])


@router.get("/summary", response_model=ObservabilitySummary)
def get_observability_summary(
    window: TimeWindow = Query(default="24h"),
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
) -> ObservabilitySummary:
    """Return aggregated cost, token, latency percentiles, and error metrics."""
    return telemetry_store.get_summary(window=window)


@router.get("/traces", response_model=list[TraceSummary])
def list_traces(
    limit: int = Query(default=50, ge=1, le=200),
    category: str | None = Query(default=None),
    trace_status: str | None = Query(default=None, alias="status"),
    q: str | None = Query(default=None),
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
) -> list[TraceSummary]:
    """List recent distributed traces with duration, cost, and error summary."""
    return telemetry_store.list_traces(
        limit=limit,
        category=category,
        status=trace_status,
        query=q,
    )


@router.get("/traces/{trace_id}", response_model=TraceDetail)
def get_trace_detail(
    trace_id: str,
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
) -> TraceDetail:
    """Return the full span waterfall, correlated logs, and usage events for a trace."""
    detail = telemetry_store.get_trace_detail(trace_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trace '{trace_id}' does not exist.",
        )
    return detail


@router.get("/logs", response_model=list[LogEntry])
def list_logs(
    limit: int = Query(default=100, ge=1, le=500),
    level: str | None = Query(default=None),
    trace_id: str | None = Query(default=None),
    q: str | None = Query(default=None),
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
) -> list[LogEntry]:
    """Search and filter persisted structured application logs."""
    return telemetry_store.list_logs(
        limit=limit,
        level=level,
        trace_id=trace_id,
        query=q,
    )


@router.delete("/data", response_model=ClearObservabilityResponse)
def clear_observability_data(
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
) -> ClearObservabilityResponse:
    """Delete all locally persisted spans, logs, and usage events."""
    return telemetry_store.clear_telemetry()
