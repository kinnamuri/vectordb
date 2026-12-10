import { CheckCircle2, Clock, History, Loader2, Play, XCircle } from "lucide-react";
import { useState } from "react";
import { api } from "../api/client";
import type {
  CollectionInfo,
  StepTrace,
  WorkflowDefinition,
  WorkflowRunRecord,
} from "../types";

interface WorkflowRunPanelProps {
  workflow: WorkflowDefinition;
  collections: CollectionInfo[];
  activeCollection: string;
  runs: WorkflowRunRecord[];
  onRunCompleted: () => Promise<void>;
  onInspectTrace?: (traceId: string) => void;
}

function formatUsd(amount?: number | null): string {
  if (!amount) return "$0.00";
  if (amount < 0.0001) return `$${amount.toFixed(6)}`;
  if (amount < 0.01) return `$${amount.toFixed(5)}`;
  return `$${amount.toFixed(4)}`;
}

function formatOutput(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 2);
}

function formatTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function WorkflowRunPanel({
  workflow,
  collections,
  activeCollection,
  runs,
  onRunCompleted,
  onInspectTrace,
}: WorkflowRunPanelProps) {
  const [inputText, setInputText] = useState("");
  const [collectionOverride, setCollectionOverride] = useState(activeCollection);
  const [running, setRunning] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);

  const [activeStep, setActiveStep] = useState<{
    step_id: string;
    step_name: string;
    step_type: string;
    tokens: string;
  } | null>(null);
  const [liveTraces, setLiveTraces] = useState<StepTrace[]>([]);
  const [selectedRun, setSelectedRun] = useState<WorkflowRunRecord | null>(null);

  async function handleRun(event: React.FormEvent) {
    event.preventDefault();
    if (!inputText.trim() || running) return;

    setRunning(true);
    setStreamError(null);
    setSelectedRun(null);
    setLiveTraces([]);
    setActiveStep(null);

    try {
      await api.streamWorkflowRun(
        workflow.id,
        {
          input_text: inputText.trim(),
          collection_name: collectionOverride || activeCollection || null,
        },
        (ev) => {
          if (ev.event === "step_started") {
            setActiveStep({
              step_id: ev.step_id,
              step_name: ev.step_name,
              step_type: ev.step_type,
              tokens: "",
            });
          } else if (ev.event === "token_delta") {
            setActiveStep((prev) =>
              prev && prev.step_id === ev.step_id
                ? { ...prev, tokens: prev.tokens + ev.delta }
                : prev
            );
          } else if (ev.event === "step_completed") {
            setActiveStep(null);
            setLiveTraces((prev) => [...prev, ev.trace]);
          } else if (ev.event === "run_completed") {
            setActiveStep(null);
            setSelectedRun(ev.run);
          } else if (ev.event === "run_failed") {
            setActiveStep(null);
            setStreamError(ev.error);
            setSelectedRun(ev.run);
          }
        }
      );
      await onRunCompleted();
    } catch (err) {
      setStreamError(err instanceof Error ? err.message : "Failed to run workflow.");
    } finally {
      setRunning(false);
    }
  }

  const displayedTraces = selectedRun ? selectedRun.step_traces : liveTraces;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Run "{workflow.name}"</h3>
          <span className="badge mono">{workflow.steps.length} steps</span>
        </div>

        <form className="panel-body" onSubmit={handleRun}>
          <div className="field">
            <label className="field-label" htmlFor="wf-run-input">
              Workflow Input
            </label>
            <textarea
              id="wf-run-input"
              className="textarea-input"
              style={{ minHeight: 110 }}
              placeholder="Enter a question, document excerpt, or prompt for the workflow..."
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
            />
          </div>

          <div className="wf-run-controls">
            <div className="field" style={{ flex: 1 }}>
              <label className="field-label" htmlFor="wf-run-collection">
                Default RAG Collection
              </label>
              <select
                id="wf-run-collection"
                className="select-input"
                value={collectionOverride || activeCollection}
                onChange={(e) => setCollectionOverride(e.target.value)}
              >
                {collections.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.document_count} docs)
                  </option>
                ))}
              </select>
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={running || !inputText.trim()}
              style={{ alignSelf: "flex-end" }}
            >
              {running ? (
                <>
                  <Loader2 size={15} className="spin" />
                  Running...
                </>
              ) : (
                <>
                  <Play size={15} />
                  Run Workflow
                </>
              )}
            </button>
          </div>

          {streamError && <div className="banner banner-error">{streamError}</div>}
        </form>
      </div>

      {(running || displayedTraces.length > 0 || selectedRun) && (
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">
              {selectedRun
                ? `Execution Trace (${selectedRun.status})`
                : "Live Execution Trace"}
            </h3>
            <div className="chunk-meta-group">
              {selectedRun?.total_cost_usd != null && selectedRun.total_cost_usd > 0 && (
                <span className="badge mono">{formatUsd(selectedRun.total_cost_usd)}</span>
              )}
              {selectedRun?.duration_ms != null && (
                <span className="badge mono">{selectedRun.duration_ms} ms total</span>
              )}
              {selectedRun?.trace_id && onInspectTrace && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => onInspectTrace(selectedRun.trace_id!)}
                >
                  Inspect Waterfall
                </button>
              )}
            </div>
          </div>

          <div className="panel-body">
            <div className="wf-trace-list">
              {displayedTraces.map((trace, idx) => (
                <div className="wf-trace-card" key={`${trace.step_id}-${idx}`}>
                  <div className="chunk-row-header">
                    <div className="chunk-meta-group">
                      {trace.status === "completed" ? (
                        <CheckCircle2 size={15} color="var(--success)" />
                      ) : (
                        <XCircle size={15} color="var(--danger)" />
                      )}
                      <strong>{trace.step_name}</strong>
                      <span className="badge">{trace.step_type}</span>
                      {trace.route_label && (
                        <span className="badge badge-accent">route: {trace.route_label}</span>
                      )}
                    </div>

                    <div className="chunk-meta-group">
                      {trace.model && <span className="badge mono">{trace.model}</span>}
                      {trace.usage && (
                        <span className="badge mono">
                          {trace.usage.input_tokens}→{trace.usage.output_tokens} tok
                        </span>
                      )}
                      {trace.cost_usd != null && trace.cost_usd > 0 && (
                        <span className="badge mono">{formatUsd(trace.cost_usd)}</span>
                      )}
                      <span className="badge mono">{trace.duration_ms} ms</span>
                    </div>
                  </div>

                  {trace.error ? (
                    <div className="banner banner-error" style={{ marginTop: 8 }}>
                      {trace.error}
                    </div>
                  ) : (
                    <pre className="meta-pre" style={{ maxHeight: 220, overflowY: "auto" }}>
                      {formatOutput(trace.output)}
                    </pre>
                  )}
                </div>
              ))}

              {activeStep && (
                <div className="wf-trace-card running">
                  <div className="chunk-row-header">
                    <div className="chunk-meta-group">
                      <Loader2 size={15} className="spin" color="var(--accent)" />
                      <strong>{activeStep.step_name}</strong>
                      <span className="badge badge-accent">{activeStep.step_type}</span>
                    </div>
                    <span className="badge">Streaming...</span>
                  </div>
                  {activeStep.tokens && (
                    <pre className="meta-pre" style={{ whiteSpace: "pre-wrap" }}>
                      {activeStep.tokens}
                    </pre>
                  )}
                </div>
              )}
            </div>

            {selectedRun && selectedRun.final_output !== null && selectedRun.final_output !== undefined && (
              <div className="field">
                <span className="field-label">Final Output</span>
                <pre className="meta-pre" style={{ whiteSpace: "pre-wrap", fontSize: 13 }}>
                  {formatOutput(selectedRun.final_output)}
                </pre>
              </div>
            )}
          </div>
        </div>
      )}

      <div className="panel">
        <div className="panel-header">
          <div className="chunk-meta-group">
            <History size={15} color="var(--ink-secondary)" />
            <h3 className="panel-title">Recent Runs ({runs.length})</h3>
          </div>
        </div>

        {runs.length === 0 ? (
          <div className="empty-state" style={{ padding: "28px 18px" }}>
            <Clock size={22} color="var(--ink-muted)" />
            <p>No executions recorded yet for this workflow.</p>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Started</th>
                  <th>Status</th>
                  <th>Input</th>
                  <th>Collection</th>
                  <th>Cost</th>
                  <th>Duration</th>
                  <th style={{ textAlign: "right" }}>Inspect</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((run) => (
                  <tr key={run.id}>
                    <td className="mono" style={{ fontSize: 12.5 }}>
                      {formatTime(run.started_at)}
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          run.status === "completed" ? "badge-accent" : ""
                        }`}
                      >
                        {run.status}
                      </span>
                    </td>
                    <td style={{ maxWidth: 260, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {run.input_text}
                    </td>
                    <td className="mono" style={{ fontSize: 12.5 }}>
                      {run.collection_name}
                    </td>
                    <td className="mono tabular" style={{ fontSize: 12.5 }}>
                      {run.total_cost_usd ? formatUsd(run.total_cost_usd) : "$0.00"}
                    </td>
                    <td className="mono" style={{ fontSize: 12.5 }}>
                      {run.duration_ms != null ? `${run.duration_ms} ms` : "—"}
                    </td>
                    <td style={{ textAlign: "right" }}>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => {
                          setStreamError(run.error);
                          setSelectedRun(run);
                        }}
                      >
                        View Trace
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
