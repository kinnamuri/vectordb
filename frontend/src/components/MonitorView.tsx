import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Clock,
  FlaskConical,
  GitCommitHorizontal,
  RefreshCw,
  ScrollText,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api/client";
import type {
  CollectionInfo,
  LogEntry,
  ObservabilitySummary,
  SpanCategory,
  SpanRecord,
  TimeWindow,
  TraceDetail,
  TraceSummary,
} from "../types";
import { EvalsSubView, formatUsd } from "./EvalsSubView";

export type MonitorSubTab = "overview" | "traces" | "logs" | "evals";

interface MonitorViewProps {
  collections: CollectionInfo[];
  activeCollection: string;
  initialTraceId?: string | null;
  onClearInitialTraceId?: () => void;
}

const WINDOW_OPTIONS: { value: TimeWindow; label: string }[] = [
  { value: "1h", label: "1h" },
  { value: "24h", label: "24h" },
  { value: "7d", label: "7d" },
  { value: "30d", label: "30d" },
  { value: "all", label: "All" },
];

const CATEGORY_COLORS: Record<SpanCategory, string> = {
  workflow: "#0f766e",
  agent: "#0369a1",
  llm: "#7c3aed",
  tool: "#b45309",
  rag: "#047857",
  embedding: "#0d9488",
  ingest: "#4f46e5",
  eval: "#be185d",
  http: "#475569",
  other: "#64748b",
};

function formatTimeShort(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleTimeString(undefined, {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function buildSpanDepths(spans: SpanRecord[]): Map<string, number> {
  const byId = new Map<string, SpanRecord>();
  for (const s of spans) {
    byId.set(s.span_id, s);
  }
  const depths = new Map<string, number>();
  const getDepth = (span: SpanRecord, visited: Set<string>): number => {
    if (depths.has(span.span_id)) return depths.get(span.span_id)!;
    if (!span.parent_span_id || !byId.has(span.parent_span_id) || visited.has(span.span_id)) {
      depths.set(span.span_id, 0);
      return 0;
    }
    visited.add(span.span_id);
    const parentDepth = getDepth(byId.get(span.parent_span_id)!, visited);
    const d = parentDepth + 1;
    depths.set(span.span_id, d);
    return d;
  };
  for (const s of spans) {
    getDepth(s, new Set());
  }
  return depths;
}

export function MonitorView({
  collections,
  activeCollection,
  initialTraceId,
  onClearInitialTraceId,
}: MonitorViewProps) {
  const [subTab, setSubTab] = useState<MonitorSubTab>(initialTraceId ? "traces" : "overview");
  const [windowRange, setWindowRange] = useState<TimeWindow>("24h");
  const [autoRefresh, setAutoRefresh] = useState(false);

  const [summary, setSummary] = useState<ObservabilitySummary | null>(null);
  const [traces, setTraces] = useState<TraceSummary[]>([]);
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(initialTraceId ?? null);
  const [traceDetail, setTraceDetail] = useState<TraceDetail | null>(null);
  const [expandedSpanId, setExpandedSpanId] = useState<string | null>(null);

  const [traceCategory, setTraceCategory] = useState<string>("all");
  const [traceStatus, setTraceStatus] = useState<string>("all");
  const [traceQuery, setTraceQuery] = useState<string>("");

  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [logLevel, setLogLevel] = useState<string>("ALL");
  const [logTraceFilter, setLogTraceFilter] = useState<string>("");
  const [logQuery, setLogQuery] = useState<string>("");
  const [expandedLogId, setExpandedLogId] = useState<string | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchOverview = useCallback(async () => {
    const data = await api.getObservabilitySummary(windowRange);
    setSummary(data);
  }, [windowRange]);

  const fetchTraces = useCallback(async () => {
    const list = await api.listTraces({
      limit: 60,
      category: traceCategory,
      status: traceStatus,
      q: traceQuery,
    });
    setTraces(list);
  }, [traceCategory, traceStatus, traceQuery]);

  const fetchLogs = useCallback(async () => {
    const list = await api.listLogs({
      limit: 150,
      level: logLevel,
      trace_id: logTraceFilter,
      q: logQuery,
    });
    setLogs(list);
  }, [logLevel, logTraceFilter, logQuery]);

  const loadTraceDetail = useCallback(async (traceId: string) => {
    try {
      const detail = await api.getTraceDetail(traceId);
      setTraceDetail(detail);
      setExpandedSpanId(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load trace detail.");
    }
  }, []);

  const refreshActiveTab = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      if (subTab === "overview") {
        await fetchOverview();
      } else if (subTab === "traces") {
        await fetchTraces();
        if (selectedTraceId) {
          await loadTraceDetail(selectedTraceId);
        }
      } else if (subTab === "logs") {
        await fetchLogs();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load telemetry.");
    } finally {
      setLoading(false);
    }
  }, [subTab, fetchOverview, fetchTraces, fetchLogs, selectedTraceId, loadTraceDetail]);

  useEffect(() => {
    if (initialTraceId) {
      setSubTab("traces");
      setSelectedTraceId(initialTraceId);
      void loadTraceDetail(initialTraceId);
      onClearInitialTraceId?.();
    }
  }, [initialTraceId, loadTraceDetail, onClearInitialTraceId]);

  useEffect(() => {
    if (subTab !== "evals") {
      void refreshActiveTab();
    }
  }, [subTab, refreshActiveTab]);

  useEffect(() => {
    if (!autoRefresh || subTab === "evals") return;
    const id = window.setInterval(() => {
      void refreshActiveTab();
    }, 5000);
    return () => window.clearInterval(id);
  }, [autoRefresh, subTab, refreshActiveTab]);

  async function handleClearTelemetry() {
    if (!window.confirm("Clear all locally stored traces, logs, and cost/latency telemetry?")) {
      return;
    }
    try {
      await api.clearObservability();
      setSelectedTraceId(null);
      setTraceDetail(null);
      await refreshActiveTab();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear telemetry.");
    }
  }

  function openTraceInWaterfall(traceId: string) {
    setSubTab("traces");
    setSelectedTraceId(traceId);
    void loadTraceDetail(traceId);
  }

  const waterfallMetrics = useMemo(() => {
    if (!traceDetail || traceDetail.spans.length === 0) {
      return { minStart: 0, totalSpanMs: 1, depths: new Map<string, number>() };
    }
    const starts = traceDetail.spans.map((s) => new Date(s.started_at).getTime());
    const ends = traceDetail.spans.map((s) => new Date(s.ended_at).getTime());
    const minStart = Math.min(...starts);
    const maxEnd = Math.max(...ends);
    const totalSpanMs = Math.max(1, maxEnd - minStart, traceDetail.summary.duration_ms);
    return {
      minStart,
      totalSpanMs,
      depths: buildSpanDepths(traceDetail.spans),
    };
  }, [traceDetail]);

  const chartMax = useMemo(() => {
    const pts = summary?.timeseries ?? [];
    return {
      requests: Math.max(1, ...pts.map((p) => p.requests)),
      cost: Math.max(0.00001, ...pts.map((p) => p.cost_usd)),
      latency: Math.max(1, ...pts.map((p) => p.p95_latency_ms || p.avg_latency_ms)),
    };
  }, [summary]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div className="section-header">
        <div>
          <h2 className="section-title">Observability &amp; Pydantic Evals</h2>
          <p className="section-subtitle">
            OpenTelemetry / Logfire distributed traces, correlated structured logs,{" "}
            <span className="mono">genai-prices</span> cost &amp; latency telemetry, and{" "}
            <span className="mono">pydantic-evals</span> benchmarks.
          </p>
        </div>

        <div className="chunk-meta-group">
          {subTab === "overview" && (
            <div className="segmented" aria-label="Time window">
              {WINDOW_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  className={`segmented-btn ${windowRange === opt.value ? "active" : ""}`}
                  style={{ padding: "5px 10px" }}
                  onClick={() => setWindowRange(opt.value)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}

          {subTab !== "evals" && (
            <>
              <label className="wf-checkbox-row" style={{ padding: "5px 10px", fontSize: 12.5 }}>
                <input
                  type="checkbox"
                  checked={autoRefresh}
                  onChange={(e) => setAutoRefresh(e.target.checked)}
                />
                Auto-refresh (5s)
              </label>

              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void refreshActiveTab()}
                disabled={loading}
              >
                <RefreshCw size={13} className={loading ? "spin" : ""} />
                Refresh
              </button>

              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => void handleClearTelemetry()}
                title="Clear recorded telemetry"
              >
                <Trash2 size={13} />
                Clear
              </button>
            </>
          )}
        </div>
      </div>

      {/* Sub-navigation */}
      <div className="segmented" style={{ width: "fit-content" }} role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={subTab === "overview"}
          className={`segmented-btn ${subTab === "overview" ? "active" : ""}`}
          onClick={() => setSubTab("overview")}
        >
          <Activity size={14} />
          Cost &amp; Latency
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={subTab === "traces"}
          className={`segmented-btn ${subTab === "traces" ? "active" : ""}`}
          onClick={() => setSubTab("traces")}
        >
          <GitCommitHorizontal size={14} />
          Traces
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={subTab === "logs"}
          className={`segmented-btn ${subTab === "logs" ? "active" : ""}`}
          onClick={() => setSubTab("logs")}
        >
          <ScrollText size={14} />
          Logs
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={subTab === "evals"}
          className={`segmented-btn ${subTab === "evals" ? "active" : ""}`}
          onClick={() => setSubTab("evals")}
        >
          <FlaskConical size={14} />
          Pydantic Evals
        </button>
      </div>

      {error && (
        <div className="banner banner-error">
          <span>{error}</span>
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => setError(null)}>
            Dismiss
          </button>
        </div>
      )}

      {/* OVERVIEW TAB */}
      {subTab === "overview" && summary && (
        <>
          <div className="mon-kpi-strip">
            <div className="mon-kpi-cell">
              <span className="mon-kpi-label">Total Cost</span>
              <span className="mon-kpi-value mono tabular">
                {formatUsd(summary.total_cost_usd)}
              </span>
              <span className="mon-kpi-sub mono tabular">
                {summary.total_input_tokens.toLocaleString()} in /{" "}
                {summary.total_output_tokens.toLocaleString()} out tok
              </span>
            </div>

            <div className="mon-kpi-cell">
              <span className="mon-kpi-label">Requests &amp; Traces</span>
              <span className="mon-kpi-value mono tabular">{summary.total_requests}</span>
              <span className="mon-kpi-sub mono tabular">
                {summary.total_traces} traces · {summary.error_count} errors ({summary.error_rate}%)
              </span>
            </div>

            <div className="mon-kpi-cell">
              <span className="mon-kpi-label">Avg / p50 Latency</span>
              <span className="mon-kpi-value mono tabular">{summary.avg_latency_ms} ms</span>
              <span className="mon-kpi-sub mono tabular">p50: {summary.p50_latency_ms} ms</span>
            </div>

            <div className="mon-kpi-cell">
              <span className="mon-kpi-label">Tail Latency (p95 / p99)</span>
              <span className="mon-kpi-value mono tabular">{summary.p95_latency_ms} ms</span>
              <span className="mon-kpi-sub mono tabular">p99: {summary.p99_latency_ms} ms</span>
            </div>
          </div>

          <div className="panel">
            <div className="panel-header">
              <h3 className="panel-title">Traffic, Latency &amp; Cost Over Time</h3>
              <span className="badge mono">{summary.timeseries.length} buckets</span>
            </div>
            {summary.timeseries.length === 0 ? (
              <div className="empty-state" style={{ padding: "32px 18px" }}>
                <Clock size={22} color="var(--ink-muted)" />
                <p>No telemetry recorded in this window yet. Ingest docs, search, or run a workflow.</p>
              </div>
            ) : (
              <div className="panel-body">
                <div className="mon-chart-wrap">
                  <svg
                    viewBox={`0 0 ${Math.max(420, summary.timeseries.length * 42)} 130`}
                    className="mon-chart-svg"
                    role="img"
                    aria-label="Request volume and cost over time"
                  >
                    {summary.timeseries.map((pt, i) => {
                      const x = 14 + i * 40;
                      const barH = Math.max(4, Math.round((pt.requests / chartMax.requests) * 82));
                      const latH = Math.max(
                        2,
                        Math.round(((pt.p95_latency_ms || pt.avg_latency_ms) / chartMax.latency) * 82)
                      );
                      return (
                        <g key={pt.bucket}>
                          <title>
                            {`${new Date(pt.bucket).toLocaleString()}\nRequests: ${pt.requests} (Errors: ${pt.errors})\nCost: ${formatUsd(pt.cost_usd)}\nAvg: ${pt.avg_latency_ms}ms | p95: ${pt.p95_latency_ms}ms`}
                          </title>
                          <rect
                            x={x}
                            y={96 - barH}
                            width={14}
                            height={barH}
                            rx={2}
                            fill={pt.errors > 0 ? "#b42318" : "#0f766e"}
                            opacity={0.85}
                          />
                          <rect
                            x={x + 16}
                            y={96 - latH}
                            width={8}
                            height={latH}
                            rx={2}
                            fill="#0369a1"
                            opacity={0.55}
                          />
                          <text
                            x={x + 12}
                            y={116}
                            textAnchor="middle"
                            fontSize={9}
                            fill="#5c5b63"
                            fontFamily="var(--font-mono)"
                          >
                            {new Date(pt.bucket).toLocaleTimeString(undefined, {
                              hour: "2-digit",
                              minute: "2-digit",
                            })}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>
                <div className="chunk-meta-group" style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                  <span className="chunk-meta-group" style={{ gap: 5 }}>
                    <span className="mon-legend-dot" style={{ background: "#0f766e" }} /> Requests
                  </span>
                  <span className="chunk-meta-group" style={{ gap: 5 }}>
                    <span className="mon-legend-dot" style={{ background: "#0369a1", opacity: 0.65 }} />{" "}
                    p95 Latency
                  </span>
                  <span className="chunk-meta-group" style={{ gap: 5 }}>
                    <span className="mon-legend-dot" style={{ background: "#b42318" }} /> Errors
                  </span>
                </div>
              </div>
            )}
          </div>

          <div className="wf-two-col">
            <div className="panel">
              <div className="panel-header">
                <h3 className="panel-title">Cost &amp; Latency by Model</h3>
              </div>
              {summary.by_model.length === 0 ? (
                <div className="empty-state" style={{ padding: "24px 16px" }}>
                  <p>No LLM or embedding model calls recorded yet.</p>
                </div>
              ) : (
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Calls</th>
                        <th>Tokens (In/Out)</th>
                        <th>Avg / p95</th>
                        <th>Cost</th>
                      </tr>
                    </thead>
                    <tbody>
                      {summary.by_model.map((m) => (
                        <tr key={`${m.provider}:${m.model}`}>
                          <td>
                            <div className="mono" style={{ fontSize: 12.5, fontWeight: 600 }}>
                              {m.model}
                            </div>
                            <div style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                              {m.provider}
                            </div>
                          </td>
                          <td className="mono tabular">{m.calls}</td>
                          <td className="mono tabular" style={{ fontSize: 12 }}>
                            {m.input_tokens.toLocaleString()} / {m.output_tokens.toLocaleString()}
                          </td>
                          <td className="mono tabular" style={{ fontSize: 12 }}>
                            {m.avg_latency_ms} / {m.p95_latency_ms} ms
                          </td>
                          <td className="mono tabular" style={{ fontWeight: 600 }}>
                            {formatUsd(m.total_cost_usd)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            <div className="panel">
              <div className="panel-header">
                <h3 className="panel-title">Operations &amp; Workflows</h3>
              </div>
              {summary.by_operation.length === 0 ? (
                <div className="empty-state" style={{ padding: "24px 16px" }}>
                  <p>No operations recorded yet.</p>
                </div>
              ) : (
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Operation</th>
                        <th>Calls</th>
                        <th>Avg / p95</th>
                        <th>Errors</th>
                      </tr>
                    </thead>
                    <tbody>
                      {summary.by_operation.map((op) => (
                        <tr key={`${op.operation}:${op.category}`}>
                          <td>
                            <span className="mono" style={{ fontSize: 12.5, fontWeight: 600 }}>
                              {op.operation}
                            </span>{" "}
                            <span className="badge">{op.category}</span>
                          </td>
                          <td className="mono tabular">{op.calls}</td>
                          <td className="mono tabular" style={{ fontSize: 12 }}>
                            {op.avg_latency_ms} / {op.p95_latency_ms} ms
                          </td>
                          <td className="mono tabular">{op.error_count}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>

          {summary.by_workflow.length > 0 && (
            <div className="panel">
              <div className="panel-header">
                <h3 className="panel-title">Workflow Performance &amp; Spend</h3>
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Workflow</th>
                      <th>Runs</th>
                      <th>Failed</th>
                      <th>Avg Latency</th>
                      <th>p95 Latency</th>
                      <th>Total Cost</th>
                    </tr>
                  </thead>
                  <tbody>
                    {summary.by_workflow.map((wf) => (
                      <tr key={wf.workflow_id}>
                        <td style={{ fontWeight: 600 }}>{wf.workflow_name}</td>
                        <td className="mono tabular">{wf.runs}</td>
                        <td className="mono tabular">{wf.failed_runs}</td>
                        <td className="mono tabular">{wf.avg_latency_ms} ms</td>
                        <td className="mono tabular">{wf.p95_latency_ms} ms</td>
                        <td className="mono tabular" style={{ fontWeight: 600 }}>
                          {formatUsd(wf.total_cost_usd)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}

      {/* TRACES TAB */}
      {subTab === "traces" && (
        <div className="mon-traces-layout">
          <div className="panel">
            <div className="panel-header" style={{ flexWrap: "wrap", gap: 8 }}>
              <h3 className="panel-title">Distributed Traces ({traces.length})</h3>
              <div className="chunk-meta-group">
                <select
                  aria-label="Filter trace category"
                  className="select-input"
                  style={{ padding: "4px 8px", fontSize: 12.5 }}
                  value={traceCategory}
                  onChange={(e) => setTraceCategory(e.target.value)}
                >
                  <option value="all">All categories</option>
                  <option value="workflow">workflow</option>
                  <option value="agent">agent</option>
                  <option value="llm">llm</option>
                  <option value="rag">rag</option>
                  <option value="embedding">embedding</option>
                  <option value="ingest">ingest</option>
                  <option value="eval">eval</option>
                  <option value="http">http</option>
                </select>
                <select
                  aria-label="Filter trace status"
                  className="select-input"
                  style={{ padding: "4px 8px", fontSize: 12.5 }}
                  value={traceStatus}
                  onChange={(e) => setTraceStatus(e.target.value)}
                >
                  <option value="all">All status</option>
                  <option value="ok">ok</option>
                  <option value="error">error</option>
                </select>
                <input
                  className="text-input"
                  style={{ padding: "4px 8px", fontSize: 12.5, width: 150 }}
                  placeholder="Search span or ID..."
                  value={traceQuery}
                  onChange={(e) => setTraceQuery(e.target.value)}
                />
              </div>
            </div>

            {traces.length === 0 ? (
              <div className="empty-state" style={{ padding: "28px 16px" }}>
                <GitCommitHorizontal size={22} color="var(--ink-muted)" />
                <p>No traces match the current filters.</p>
              </div>
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Root Operation</th>
                      <th>Status</th>
                      <th>Spans</th>
                      <th>Duration</th>
                      <th>Cost</th>
                    </tr>
                  </thead>
                  <tbody>
                    {traces.map((t) => (
                      <tr
                        key={t.trace_id}
                        className={selectedTraceId === t.trace_id ? "mon-row-selected" : undefined}
                        style={{ cursor: "pointer" }}
                        onClick={() => openTraceInWaterfall(t.trace_id)}
                      >
                        <td>
                          <div style={{ fontWeight: 600, fontSize: 13 }}>{t.root_name}</div>
                          <div className="mono" style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                            {t.trace_id.slice(0, 12)} · {formatTimeShort(t.started_at)}
                          </div>
                        </td>
                        <td>
                          {t.status === "ok" ? (
                            <CheckCircle2 size={14} color="var(--success)" />
                          ) : (
                            <AlertCircle size={14} color="var(--danger)" />
                          )}
                        </td>
                        <td className="mono tabular">{t.span_count}</td>
                        <td className="mono tabular">{t.duration_ms} ms</td>
                        <td className="mono tabular">{formatUsd(t.total_cost_usd)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Waterfall Detail */}
          <div className="panel">
            <div className="panel-header">
              <h3 className="panel-title">
                {traceDetail ? `Trace Waterfall` : "Select a trace"}
              </h3>
              {traceDetail && (
                <div className="chunk-meta-group">
                  <span className="badge mono">{traceDetail.trace_id.slice(0, 16)}</span>
                  <span className="badge mono">{traceDetail.summary.duration_ms} ms</span>
                  <span className="badge mono">
                    {formatUsd(traceDetail.summary.total_cost_usd)}
                  </span>
                </div>
              )}
            </div>

            {!traceDetail ? (
              <div className="empty-state" style={{ padding: "36px 18px" }}>
                <GitCommitHorizontal size={24} color="var(--ink-muted)" />
                <p>Click any trace on the left to inspect its OpenTelemetry span waterfall and correlated logs.</p>
              </div>
            ) : (
              <div className="panel-body">
                <div className="mon-waterfall-list">
                  {traceDetail.spans.map((span) => {
                    const depth = waterfallMetrics.depths.get(span.span_id) ?? 0;
                    const startOffset =
                      new Date(span.started_at).getTime() - waterfallMetrics.minStart;
                    const leftPct = Math.max(
                      0,
                      Math.min(96, (startOffset / waterfallMetrics.totalSpanMs) * 100)
                    );
                    const widthPct = Math.max(
                      2,
                      Math.min(100 - leftPct, (span.duration_ms / waterfallMetrics.totalSpanMs) * 100)
                    );
                    const isExpanded = expandedSpanId === span.span_id;
                    const barColor =
                      span.status === "error"
                        ? "#b42318"
                        : CATEGORY_COLORS[span.category] ?? "#0f766e";

                    return (
                      <div key={span.span_id} className="mon-span-item">
                        <button
                          type="button"
                          className="mon-span-row"
                          onClick={() =>
                            setExpandedSpanId(isExpanded ? null : span.span_id)
                          }
                        >
                          <div
                            className="mon-span-label"
                            style={{ paddingLeft: `${Math.min(depth, 5) * 14}px` }}
                          >
                            <span
                              className="badge"
                              style={{
                                background: `${barColor}18`,
                                color: barColor,
                                fontSize: 11,
                              }}
                            >
                              {span.category}
                            </span>
                            <span className="mono" style={{ fontSize: 12.5, fontWeight: 550 }}>
                              {span.name}
                            </span>
                          </div>

                          <div className="mon-span-track">
                            <div
                              className="mon-span-bar"
                              style={{
                                left: `${leftPct}%`,
                                width: `${widthPct}%`,
                                background: barColor,
                              }}
                            />
                          </div>

                          <div className="mono tabular" style={{ fontSize: 12, textAlign: "right" }}>
                            {span.duration_ms} ms
                          </div>
                        </button>

                        {isExpanded && (
                          <div className="mon-span-attrs">
                            {span.error_message && (
                              <div className="banner banner-error" style={{ marginBottom: 8 }}>
                                {span.error_message}
                              </div>
                            )}
                            <pre className="meta-pre" style={{ maxHeight: 220, overflowY: "auto" }}>
                              {JSON.stringify(span.attributes, null, 2)}
                            </pre>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                {traceDetail.logs.length > 0 && (
                  <div className="field" style={{ marginTop: 8 }}>
                    <span className="field-label">
                      Correlated Logs ({traceDetail.logs.length})
                    </span>
                    <div className="mon-correlated-logs">
                      {traceDetail.logs.map((lg) => (
                        <div key={lg.id} className="mon-correlated-log-row">
                          <span className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                            {formatTimeShort(lg.timestamp)}
                          </span>
                          <span
                            className={`badge ${lg.level === "ERROR" ? "" : "badge-accent"}`}
                            style={
                              lg.level === "ERROR"
                                ? { background: "var(--danger-soft)", color: "var(--danger)" }
                                : undefined
                            }
                          >
                            {lg.level}
                          </span>
                          <span className="mono" style={{ fontSize: 12 }}>
                            {lg.message}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* LOGS TAB */}
      {subTab === "logs" && (
        <div className="panel">
          <div className="panel-header" style={{ flexWrap: "wrap", gap: 8 }}>
            <h3 className="panel-title">Structured Application Logs ({logs.length})</h3>
            <div className="chunk-meta-group">
              <select
                aria-label="Filter log level"
                className="select-input"
                style={{ padding: "4px 8px", fontSize: 12.5 }}
                value={logLevel}
                onChange={(e) => setLogLevel(e.target.value)}
              >
                <option value="ALL">ALL</option>
                <option value="INFO">INFO</option>
                <option value="WARNING">WARNING</option>
                <option value="ERROR">ERROR</option>
              </select>
              <input
                className="text-input"
                style={{ padding: "4px 8px", fontSize: 12.5, width: 170 }}
                placeholder="Filter trace_id..."
                value={logTraceFilter}
                onChange={(e) => setLogTraceFilter(e.target.value)}
              />
              <input
                className="text-input"
                style={{ padding: "4px 8px", fontSize: 12.5, width: 190 }}
                placeholder="Search log message..."
                value={logQuery}
                onChange={(e) => setLogQuery(e.target.value)}
              />
            </div>
          </div>

          {logs.length === 0 ? (
            <div className="empty-state" style={{ padding: "28px 16px" }}>
              <ScrollText size={22} color="var(--ink-muted)" />
              <p>No structured logs match your filters.</p>
            </div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Level</th>
                    <th>Logger</th>
                    <th>Message</th>
                    <th>Trace</th>
                  </tr>
                </thead>
                <tbody>
                  {logs.map((lg) => {
                    const isOpen = expandedLogId === lg.id;
                    return (
                      <tr
                        key={lg.id}
                        style={{ cursor: "pointer" }}
                        onClick={() => setExpandedLogId(isOpen ? null : lg.id)}
                      >
                        <td className="mono" style={{ fontSize: 12, whiteSpace: "nowrap" }}>
                          {formatTimeShort(lg.timestamp)}
                        </td>
                        <td>
                          <span
                            className="badge"
                            style={
                              lg.level === "ERROR"
                                ? { background: "var(--danger-soft)", color: "var(--danger)" }
                                : lg.level === "WARNING"
                                  ? { background: "#fef3c7", color: "#92400e" }
                                  : undefined
                            }
                          >
                            {lg.level}
                          </span>
                        </td>
                        <td className="mono" style={{ fontSize: 12 }}>
                          {lg.logger_name}
                        </td>
                        <td>
                          <div style={{ fontSize: 13 }}>{lg.message}</div>
                          {isOpen && Object.keys(lg.attributes).length > 0 && (
                            <pre className="meta-pre" style={{ marginTop: 6 }}>
                              {JSON.stringify(lg.attributes, null, 2)}
                            </pre>
                          )}
                        </td>
                        <td>
                          {lg.trace_id ? (
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm mono"
                              onClick={(e) => {
                                e.stopPropagation();
                                openTraceInWaterfall(lg.trace_id!);
                              }}
                            >
                              {lg.trace_id.slice(0, 8)}
                            </button>
                          ) : (
                            "—"
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* PYDANTIC EVALS TAB */}
      {subTab === "evals" && (
        <EvalsSubView
          collections={collections}
          activeCollection={activeCollection}
          onInspectTrace={openTraceInWaterfall}
        />
      )}
    </div>
  );
}
