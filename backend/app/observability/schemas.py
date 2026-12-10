from typing import Any, Literal

from pydantic import BaseModel, Field

SpanCategory = Literal[
    "http",
    "workflow",
    "agent",
    "llm",
    "tool",
    "rag",
    "embedding",
    "ingest",
    "eval",
    "other",
]
SpanStatus = Literal["ok", "error"]
TimeWindow = Literal["1h", "24h", "7d", "30d", "all"]


class SpanRecord(BaseModel):
    """Persisted OpenTelemetry span record."""

    span_id: str
    trace_id: str
    parent_span_id: str | None = None
    name: str
    category: SpanCategory = "other"
    kind: str = "INTERNAL"
    status: SpanStatus = "ok"
    started_at: str
    ended_at: str
    duration_ms: float
    attributes: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None


class LogEntry(BaseModel):
    """Persisted structured application log record correlated with OTel trace context."""

    id: str
    timestamp: str
    level: str
    logger_name: str
    message: str
    trace_id: str | None = None
    span_id: str | None = None
    request_id: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class UsageEventInput(BaseModel):
    """Input payload for recording a cost/latency telemetry event."""

    timestamp: str | None = None
    trace_id: str | None = None
    span_id: str | None = None
    operation: str
    category: SpanCategory = "other"
    provider: str = ""
    model: str = ""
    collection_name: str | None = None
    workflow_id: str | None = None
    workflow_name: str | None = None
    run_id: str | None = None
    step_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    status: SpanStatus = "ok"
    error: str | None = None


class UsageEventRecord(UsageEventInput):
    """Persisted cost/latency telemetry event."""

    id: str
    timestamp: str


class TraceSummary(BaseModel):
    """Aggregated summary of a distributed trace for list views."""

    trace_id: str
    root_name: str
    category: SpanCategory
    status: SpanStatus
    started_at: str
    duration_ms: float
    span_count: int
    total_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0


class TraceDetail(BaseModel):
    """Full distributed trace waterfall with correlated logs and usage events."""

    trace_id: str
    summary: TraceSummary
    spans: list[SpanRecord] = Field(default_factory=list)
    logs: list[LogEntry] = Field(default_factory=list)
    usage_events: list[UsageEventRecord] = Field(default_factory=list)


class ModelCostBreakdown(BaseModel):
    """Aggregated cost, token, and latency metrics per model."""

    provider: str
    model: str
    calls: int
    input_tokens: int
    output_tokens: int
    total_cost_usd: float
    avg_latency_ms: float
    p95_latency_ms: float
    error_count: int


class OperationLatencyBreakdown(BaseModel):
    """Aggregated call count, cost, and latency percentiles per operation."""

    operation: str
    category: SpanCategory
    calls: int
    total_cost_usd: float
    avg_latency_ms: float
    p95_latency_ms: float
    error_count: int


class WorkflowMonitorBreakdown(BaseModel):
    """Aggregated execution metrics per workflow."""

    workflow_id: str
    workflow_name: str
    runs: int
    failed_runs: int
    total_cost_usd: float
    avg_latency_ms: float
    p95_latency_ms: float


class TimeseriesPoint(BaseModel):
    """Time-bucketed cost, request, error, and latency series point."""

    bucket: str
    requests: int
    errors: int
    cost_usd: float
    avg_latency_ms: float
    p95_latency_ms: float


class ObservabilitySummary(BaseModel):
    """Aggregated cost, latency, token, and error summary for the Monitor dashboard."""

    window: TimeWindow
    total_requests: int
    total_traces: int
    error_count: int
    error_rate: float
    total_cost_usd: float
    total_input_tokens: int
    total_output_tokens: int
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    by_model: list[ModelCostBreakdown] = Field(default_factory=list)
    by_operation: list[OperationLatencyBreakdown] = Field(default_factory=list)
    by_workflow: list[WorkflowMonitorBreakdown] = Field(default_factory=list)
    timeseries: list[TimeseriesPoint] = Field(default_factory=list)


class ClearObservabilityResponse(BaseModel):
    """Counts of deleted telemetry records."""

    deleted_spans: int
    deleted_logs: int
    deleted_usage_events: int
