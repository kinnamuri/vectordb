import json
import threading
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, func, or_, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app.db.sqlite import create_sqlite_engine, create_sqlite_session_factory
from app.observability.db_models import LogRow, ObservabilityBase, SpanRow, UsageEventRow
from app.observability.schemas import (
    ClearObservabilityResponse,
    LogEntry,
    ModelCostBreakdown,
    ObservabilitySummary,
    OperationLatencyBreakdown,
    SpanCategory,
    SpanRecord,
    TimeseriesPoint,
    TimeWindow,
    TraceDetail,
    TraceSummary,
    UsageEventInput,
    UsageEventRecord,
    WorkflowMonitorBreakdown,
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute a linear-interpolated percentile from an already-sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    val = sorted_values[low] + (sorted_values[high] - sorted_values[low]) * frac
    return round(val, 2)


def _window_cutoff_iso(window: TimeWindow) -> str | None:
    now = _utc_now()
    deltas = {
        "1h": timedelta(hours=1),
        "24h": timedelta(hours=24),
        "7d": timedelta(days=7),
        "30d": timedelta(days=30),
    }
    delta = deltas.get(window)
    if delta is None:
        return None
    return (now - delta).isoformat()


def _bucket_label(iso_ts: str, window: TimeWindow) -> str:
    """Bucket an ISO timestamp into minute/hour/day strings for timeseries charts."""
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
    except ValueError:
        return iso_ts[:16]
    if window == "1h":
        minute = (dt.minute // 5) * 5
        return dt.replace(minute=minute, second=0, microsecond=0).isoformat()
    if window == "24h":
        return dt.replace(minute=0, second=0, microsecond=0).isoformat()
    return dt.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()


class TelemetryStore:
    """SQLAlchemy ORM persistence for OTel spans, structured logs, and cost/latency events."""

    def __init__(self, db_path: Path, retention_limit: int = 5000) -> None:
        self._db_path = db_path
        self._retention_limit = max(100, retention_limit)
        self._lock = threading.Lock()
        self._write_counter = 0
        self._engine = create_sqlite_engine(db_path)
        self._session_factory = create_sqlite_session_factory(self._engine)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            ObservabilityBase.metadata.create_all(self._engine)

    def close(self) -> None:
        with self._lock:
            self._engine.dispose()

    def _prune_table(
        self,
        session: Session,
        pk_col: Any,
        order_col: Any,
    ) -> None:
        keep_subquery = select(pk_col).order_by(order_col.desc()).limit(self._retention_limit)
        session.execute(delete(pk_col.class_).where(pk_col.not_in(keep_subquery)))

    def _maybe_prune_locked(self, session: Session) -> None:
        self._write_counter += 1
        if self._write_counter % 100 != 0:
            return
        self._prune_table(session, SpanRow.span_id, SpanRow.started_at)
        self._prune_table(session, LogRow.id, LogRow.timestamp)
        self._prune_table(session, UsageEventRow.id, UsageEventRow.timestamp)

    def record_spans(self, spans: list[SpanRecord]) -> None:
        if not spans:
            return
        values = [
            {
                "span_id": sp.span_id,
                "trace_id": sp.trace_id,
                "parent_span_id": sp.parent_span_id,
                "name": sp.name,
                "category": sp.category,
                "kind": sp.kind,
                "status": sp.status,
                "started_at": sp.started_at,
                "ended_at": sp.ended_at,
                "duration_ms": float(sp.duration_ms),
                "attributes_json": json.dumps(sp.attributes, default=str),
                "error_message": sp.error_message,
            }
            for sp in spans
        ]
        stmt = sqlite_insert(SpanRow).values(values)
        upsert_stmt = stmt.on_conflict_do_update(
            index_elements=[SpanRow.span_id],
            set_={
                "trace_id": stmt.excluded.trace_id,
                "parent_span_id": stmt.excluded.parent_span_id,
                "name": stmt.excluded.name,
                "category": stmt.excluded.category,
                "kind": stmt.excluded.kind,
                "status": stmt.excluded.status,
                "started_at": stmt.excluded.started_at,
                "ended_at": stmt.excluded.ended_at,
                "duration_ms": stmt.excluded.duration_ms,
                "attributes_json": stmt.excluded.attributes_json,
                "error_message": stmt.excluded.error_message,
            },
        )
        with self._lock, self._session_factory() as session:
            session.execute(upsert_stmt)
            self._maybe_prune_locked(session)
            session.commit()

    def record_log(
        self,
        *,
        level: str,
        logger_name: str,
        message: str,
        trace_id: str | None = None,
        span_id: str | None = None,
        request_id: str | None = None,
        attributes: dict[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> LogEntry:
        entry = LogEntry(
            id=uuid4().hex[:16],
            timestamp=timestamp or _utc_now_iso(),
            level=level.upper(),
            logger_name=logger_name,
            message=message,
            trace_id=trace_id,
            span_id=span_id,
            request_id=request_id,
            attributes=attributes or {},
        )
        row = LogRow(
            id=entry.id,
            timestamp=entry.timestamp,
            level=entry.level,
            logger_name=entry.logger_name,
            message=entry.message,
            trace_id=entry.trace_id,
            span_id=entry.span_id,
            request_id=entry.request_id,
            attributes_json=json.dumps(entry.attributes, default=str),
        )
        with self._lock, self._session_factory() as session:
            session.add(row)
            self._maybe_prune_locked(session)
            session.commit()
        return entry

    def record_usage(
        self,
        event: UsageEventInput,
        *,
        is_billed: bool = True,
    ) -> UsageEventRecord:
        record = UsageEventRecord(
            id=uuid4().hex[:16],
            timestamp=event.timestamp or _utc_now_iso(),
            trace_id=event.trace_id,
            span_id=event.span_id,
            operation=event.operation,
            category=event.category,
            provider=event.provider,
            model=event.model,
            collection_name=event.collection_name,
            workflow_id=event.workflow_id,
            workflow_name=event.workflow_name,
            run_id=event.run_id,
            step_id=event.step_id,
            input_tokens=event.input_tokens,
            output_tokens=event.output_tokens,
            total_tokens=event.total_tokens or (event.input_tokens + event.output_tokens),
            cost_usd=float(event.cost_usd),
            latency_ms=float(event.latency_ms),
            status=event.status,
            error=event.error,
        )
        row = UsageEventRow(
            id=record.id,
            timestamp=record.timestamp,
            trace_id=record.trace_id,
            span_id=record.span_id,
            operation=record.operation,
            category=record.category,
            provider=record.provider,
            model=record.model,
            collection_name=record.collection_name,
            workflow_id=record.workflow_id,
            workflow_name=record.workflow_name,
            run_id=record.run_id,
            step_id=record.step_id,
            input_tokens=record.input_tokens,
            output_tokens=record.output_tokens,
            total_tokens=record.total_tokens,
            cost_usd=record.cost_usd,
            latency_ms=record.latency_ms,
            status=record.status,
            error=record.error,
            is_billed=is_billed,
        )
        with self._lock, self._session_factory() as session:
            session.add(row)
            self._maybe_prune_locked(session)
            session.commit()
        return record

    @staticmethod
    def _row_to_span(row: SpanRow) -> SpanRecord:
        return SpanRecord(
            span_id=row.span_id,
            trace_id=row.trace_id,
            parent_span_id=row.parent_span_id,
            name=row.name,
            category=row.category,  # type: ignore[arg-type]
            kind=row.kind,
            status=row.status,  # type: ignore[arg-type]
            started_at=row.started_at,
            ended_at=row.ended_at,
            duration_ms=float(row.duration_ms),
            attributes=json.loads(row.attributes_json),
            error_message=row.error_message,
        )

    @staticmethod
    def _row_to_log(row: LogRow) -> LogEntry:
        return LogEntry(
            id=row.id,
            timestamp=row.timestamp,
            level=row.level,
            logger_name=row.logger_name,
            message=row.message,
            trace_id=row.trace_id,
            span_id=row.span_id,
            request_id=row.request_id,
            attributes=json.loads(row.attributes_json),
        )

    @staticmethod
    def _row_to_usage(row: UsageEventRow) -> UsageEventRecord:
        return UsageEventRecord(
            id=row.id,
            timestamp=row.timestamp,
            trace_id=row.trace_id,
            span_id=row.span_id,
            operation=row.operation,
            category=row.category,  # type: ignore[arg-type]
            provider=row.provider,
            model=row.model,
            collection_name=row.collection_name,
            workflow_id=row.workflow_id,
            workflow_name=row.workflow_name,
            run_id=row.run_id,
            step_id=row.step_id,
            input_tokens=int(row.input_tokens),
            output_tokens=int(row.output_tokens),
            total_tokens=int(row.total_tokens),
            cost_usd=float(row.cost_usd),
            latency_ms=float(row.latency_ms),
            status=row.status,  # type: ignore[arg-type]
            error=row.error,
        )

    @staticmethod
    def _summarize_trace_spans(
        trace_id: str,
        spans: list[SpanRecord],
        usage_rows: list[UsageEventRow],
    ) -> TraceSummary:
        span_ids = {s.span_id for s in spans}
        root = next(
            (s for s in spans if not s.parent_span_id or s.parent_span_id not in span_ids),
            spans[0],
        )
        has_error = any(s.status == "error" for s in spans)
        total_cost = sum(float(r.cost_usd) for r in usage_rows if r.is_billed)
        total_in = sum(int(r.input_tokens) for r in usage_rows if r.is_billed)
        total_out = sum(int(r.output_tokens) for r in usage_rows if r.is_billed)
        duration = max([root.duration_ms, *(s.duration_ms for s in spans)])
        return TraceSummary(
            trace_id=trace_id,
            root_name=root.name,
            category=root.category,
            status="error" if has_error else "ok",
            started_at=root.started_at,
            duration_ms=round(duration, 2),
            span_count=len(spans),
            total_cost_usd=round(total_cost, 8),
            total_input_tokens=total_in,
            total_output_tokens=total_out,
        )

    def list_traces(
        self,
        *,
        limit: int = 50,
        category: SpanCategory | str | None = None,
        status: str | None = None,
        query: str | None = None,
    ) -> list[TraceSummary]:
        bounded = max(1, min(200, limit))
        with self._lock, self._session_factory() as session:
            latest_col = func.max(SpanRow.started_at).label("latest_at")
            trace_ids = list(
                session.scalars(
                    select(SpanRow.trace_id)
                    .group_by(SpanRow.trace_id)
                    .order_by(latest_col.desc())
                    .limit(bounded * 4)
                ).all()
            )
            if not trace_ids:
                return []
            span_rows = session.scalars(
                select(SpanRow)
                .where(SpanRow.trace_id.in_(trace_ids))
                .order_by(SpanRow.started_at.asc())
            ).all()
            usage_rows = session.scalars(
                select(UsageEventRow).where(UsageEventRow.trace_id.in_(trace_ids))
            ).all()

        spans_by_trace: dict[str, list[SpanRecord]] = defaultdict(list)
        for row in span_rows:
            spans_by_trace[row.trace_id].append(self._row_to_span(row))

        usage_by_trace: dict[str, list[UsageEventRow]] = defaultdict(list)
        for row in usage_rows:
            if row.trace_id:
                usage_by_trace[row.trace_id].append(row)

        summaries: list[TraceSummary] = []
        needle = (query or "").strip().lower()
        for tid in trace_ids:
            spans = spans_by_trace.get(tid)
            if not spans:
                continue
            summary = self._summarize_trace_spans(tid, spans, usage_by_trace.get(tid, []))
            if category and category != "all":
                if summary.category != category and not any(s.category == category for s in spans):
                    continue
            if status and status != "all" and summary.status != status:
                continue
            if needle:
                matches_name = needle in summary.root_name.lower() or needle in tid.lower()
                matches_span = any(needle in s.name.lower() for s in spans)
                if not (matches_name or matches_span):
                    continue
            summaries.append(summary)
            if len(summaries) >= bounded:
                break
        return summaries

    def get_trace_detail(self, trace_id: str) -> TraceDetail | None:
        with self._lock, self._session_factory() as session:
            span_rows = list(
                session.scalars(
                    select(SpanRow)
                    .where(SpanRow.trace_id == trace_id)
                    .order_by(SpanRow.started_at.asc())
                ).all()
            )
            if not span_rows:
                return None
            log_rows = list(
                session.scalars(
                    select(LogRow)
                    .where(LogRow.trace_id == trace_id)
                    .order_by(LogRow.timestamp.asc())
                ).all()
            )
            usage_rows = list(
                session.scalars(
                    select(UsageEventRow)
                    .where(UsageEventRow.trace_id == trace_id)
                    .order_by(UsageEventRow.timestamp.asc())
                ).all()
            )

        spans = [self._row_to_span(r) for r in span_rows]
        logs = [self._row_to_log(r) for r in log_rows]
        usages = [self._row_to_usage(r) for r in usage_rows]
        summary = self._summarize_trace_spans(trace_id, spans, usage_rows)
        return TraceDetail(
            trace_id=trace_id,
            summary=summary,
            spans=spans,
            logs=logs,
            usage_events=usages,
        )

    def list_logs(
        self,
        *,
        limit: int = 100,
        level: str | None = None,
        trace_id: str | None = None,
        query: str | None = None,
    ) -> list[LogEntry]:
        bounded = max(1, min(500, limit))
        stmt = select(LogRow)
        if level and level.upper() != "ALL":
            stmt = stmt.where(LogRow.level == level.upper())
        if trace_id:
            stmt = stmt.where(LogRow.trace_id == trace_id.strip())
        if query and query.strip():
            like = f"%{query.strip()}%"
            stmt = stmt.where(
                or_(
                    LogRow.message.like(like),
                    LogRow.logger_name.like(like),
                    LogRow.attributes_json.like(like),
                )
            )
        stmt = stmt.order_by(LogRow.timestamp.desc()).limit(bounded)

        with self._lock, self._session_factory() as session:
            rows = session.scalars(stmt).all()
        return [self._row_to_log(r) for r in rows]

    def get_summary(self, window: TimeWindow = "24h") -> ObservabilitySummary:
        cutoff = _window_cutoff_iso(window)
        with self._lock, self._session_factory() as session:
            usage_stmt = select(UsageEventRow).order_by(UsageEventRow.timestamp.asc())
            span_count_stmt = select(func.count(func.distinct(SpanRow.trace_id)))
            if cutoff:
                usage_stmt = usage_stmt.where(UsageEventRow.timestamp >= cutoff)
                span_count_stmt = span_count_stmt.where(SpanRow.started_at >= cutoff)
            usage_rows = list(session.scalars(usage_stmt).all())
            total_traces = int(session.scalar(span_count_stmt) or 0)

        # Request-level latencies: prefer HTTP roots; else standalone operations.
        http_events = [r for r in usage_rows if r.operation == "http"]
        request_events = (
            http_events
            if http_events
            else [
                r
                for r in usage_rows
                if r.operation in ("workflow_run", "rag_search", "ingest")
            ]
        )
        if not request_events:
            request_events = list(usage_rows)

        req_latencies = sorted(float(r.latency_ms) for r in request_events)
        total_requests = len(request_events)
        error_count = sum(1 for r in request_events if r.status == "error")
        error_rate = round((error_count / total_requests) * 100.0, 2) if total_requests else 0.0
        avg_latency = round(sum(req_latencies) / len(req_latencies), 2) if req_latencies else 0.0

        billed_rows = [r for r in usage_rows if r.is_billed]
        total_cost = round(sum(float(r.cost_usd) for r in billed_rows), 8)
        total_in = sum(int(r.input_tokens) for r in billed_rows)
        total_out = sum(int(r.output_tokens) for r in billed_rows)

        # Model breakdown
        by_model_map: dict[tuple[str, str], list[UsageEventRow]] = defaultdict(list)
        for r in billed_rows:
            if r.model:
                by_model_map[(r.provider or "local", r.model)].append(r)

        by_model: list[ModelCostBreakdown] = []
        for (provider, model), rows in by_model_map.items():
            lats = sorted(float(r.latency_ms) for r in rows)
            by_model.append(
                ModelCostBreakdown(
                    provider=provider,
                    model=model,
                    calls=len(rows),
                    input_tokens=sum(int(r.input_tokens) for r in rows),
                    output_tokens=sum(int(r.output_tokens) for r in rows),
                    total_cost_usd=round(sum(float(r.cost_usd) for r in rows), 8),
                    avg_latency_ms=round(sum(lats) / len(lats), 2) if lats else 0.0,
                    p95_latency_ms=_percentile(lats, 95),
                    error_count=sum(1 for r in rows if r.status == "error"),
                )
            )
        by_model.sort(key=lambda item: (item.total_cost_usd, item.calls), reverse=True)

        # Operation breakdown
        by_op_map: dict[tuple[str, str], list[UsageEventRow]] = defaultdict(list)
        for r in usage_rows:
            by_op_map[(r.operation, r.category)].append(r)

        by_operation: list[OperationLatencyBreakdown] = []
        for (op, cat), rows in by_op_map.items():
            lats = sorted(float(r.latency_ms) for r in rows)
            op_cost = sum(float(r.cost_usd) for r in rows if r.is_billed)
            by_operation.append(
                OperationLatencyBreakdown(
                    operation=op,
                    category=cat,  # type: ignore[arg-type]
                    calls=len(rows),
                    total_cost_usd=round(op_cost, 8),
                    avg_latency_ms=round(sum(lats) / len(lats), 2) if lats else 0.0,
                    p95_latency_ms=_percentile(lats, 95),
                    error_count=sum(1 for r in rows if r.status == "error"),
                )
            )
        by_operation.sort(key=lambda item: item.calls, reverse=True)

        # Workflow breakdown
        by_wf_map: dict[str, list[UsageEventRow]] = defaultdict(list)
        for r in usage_rows:
            if r.operation == "workflow_run" and r.workflow_id:
                by_wf_map[r.workflow_id].append(r)

        by_workflow: list[WorkflowMonitorBreakdown] = []
        for wf_id, rows in by_wf_map.items():
            lats = sorted(float(r.latency_ms) for r in rows)
            wf_name = rows[-1].workflow_name or wf_id
            by_workflow.append(
                WorkflowMonitorBreakdown(
                    workflow_id=wf_id,
                    workflow_name=wf_name,
                    runs=len(rows),
                    failed_runs=sum(1 for r in rows if r.status == "error"),
                    total_cost_usd=round(sum(float(r.cost_usd) for r in rows), 8),
                    avg_latency_ms=round(sum(lats) / len(lats), 2) if lats else 0.0,
                    p95_latency_ms=_percentile(lats, 95),
                )
            )
        by_workflow.sort(key=lambda item: item.runs, reverse=True)

        # Timeseries buckets
        bucket_reqs: dict[str, list[UsageEventRow]] = defaultdict(list)
        bucket_costs: dict[str, float] = defaultdict(float)
        for r in request_events:
            bucket_reqs[_bucket_label(r.timestamp, window)].append(r)
        for r in billed_rows:
            bucket = _bucket_label(r.timestamp, window)
            bucket_costs[bucket] += float(r.cost_usd)
            bucket_reqs.setdefault(bucket, [])

        timeseries: list[TimeseriesPoint] = []
        for bucket in sorted(bucket_reqs.keys()):
            rows = bucket_reqs[bucket]
            lats = sorted(float(r.latency_ms) for r in rows)
            timeseries.append(
                TimeseriesPoint(
                    bucket=bucket,
                    requests=len(rows),
                    errors=sum(1 for r in rows if r.status == "error"),
                    cost_usd=round(bucket_costs.get(bucket, 0.0), 8),
                    avg_latency_ms=round(sum(lats) / len(lats), 2) if lats else 0.0,
                    p95_latency_ms=_percentile(lats, 95),
                )
            )

        return ObservabilitySummary(
            window=window,
            total_requests=total_requests,
            total_traces=total_traces,
            error_count=error_count,
            error_rate=error_rate,
            total_cost_usd=total_cost,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            avg_latency_ms=avg_latency,
            p50_latency_ms=_percentile(req_latencies, 50),
            p95_latency_ms=_percentile(req_latencies, 95),
            p99_latency_ms=_percentile(req_latencies, 99),
            by_model=by_model,
            by_operation=by_operation,
            by_workflow=by_workflow,
            timeseries=timeseries,
        )

    def clear_telemetry(self) -> ClearObservabilityResponse:
        with self._lock, self._session_factory() as session:
            spans_cnt = int(session.scalar(select(func.count(SpanRow.span_id))) or 0)
            logs_cnt = int(session.scalar(select(func.count(LogRow.id))) or 0)
            usage_cnt = int(session.scalar(select(func.count(UsageEventRow.id))) or 0)
            session.execute(delete(SpanRow))
            session.execute(delete(LogRow))
            session.execute(delete(UsageEventRow))
            session.commit()
        return ClearObservabilityResponse(
            deleted_spans=spans_cnt,
            deleted_logs=logs_cnt,
            deleted_usage_events=usage_cnt,
        )
