import {
  CheckCircle2,
  FlaskConical,
  Play,
  Plus,
  Save,
  Sparkles,
  Trash2,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import type {
  CollectionInfo,
  EvalCaseSpec,
  EvalDatasetPayload,
  EvalDatasetRecord,
  EvalDatasetSummary,
  EvalEvaluatorKind,
  EvalEvaluatorSpec,
  EvalRunRecord,
  EvalTemplate,
  WorkflowSummary,
} from "../types";

interface EvalsSubViewProps {
  collections: CollectionInfo[];
  activeCollection: string;
  onInspectTrace: (traceId: string) => void;
}

const EVALUATOR_OPTIONS: { kind: EvalEvaluatorKind; label: string }[] = [
  { kind: "max_duration", label: "Max Duration (s)" },
  { kind: "max_cost_usd", label: "Max Cost ($)" },
  { kind: "has_matching_span", label: "Has Matching Span" },
  { kind: "contains", label: "Output Contains" },
  { kind: "rag_context_contains", label: "RAG Context Contains" },
  { kind: "equals_expected", label: "Equals Expected" },
  { kind: "is_instance", label: "Output Type" },
  { kind: "llm_judge", label: "LLMJudge (Rubric)" },
];

function makeDefaultEvaluator(kind: EvalEvaluatorKind): EvalEvaluatorSpec {
  switch (kind) {
    case "max_duration":
      return { kind, name: "LatencySLA", max_seconds: 5.0 };
    case "max_cost_usd":
      return { kind, name: "CostBudget", max_cost_usd: 0.05 };
    case "has_matching_span":
      return { kind, name: "SpanCheck", value: "chroma.query" };
    case "contains":
      return { kind, name: "ContainsText", value: "", case_sensitive: false };
    case "rag_context_contains":
      return { kind, name: "ContextMatch", value: "", case_sensitive: false };
    case "equals_expected":
      return { kind, name: "ExactMatch" };
    case "is_instance":
      return { kind, name: "TypeCheck", value: "str" };
    case "llm_judge":
      return {
        kind,
        name: "LLMJudge",
        rubric: "The response accurately and concisely answers the input.",
        include_input: true,
        include_expected_output: false,
      };
  }
}

export function formatUsd(amount: number): string {
  if (!amount) return "$0.00";
  if (amount < 0.0001) return `$${amount.toFixed(6)}`;
  if (amount < 0.01) return `$${amount.toFixed(5)}`;
  return `$${amount.toFixed(4)}`;
}

export function EvalsSubView({
  collections,
  activeCollection,
  onInspectTrace,
}: EvalsSubViewProps) {
  const [datasets, setDatasets] = useState<EvalDatasetSummary[]>([]);
  const [templates, setTemplates] = useState<EvalTemplate[]>([]);
  const [workflows, setWorkflows] = useState<WorkflowSummary[]>([]);
  const [activeDataset, setActiveDataset] = useState<EvalDatasetRecord | null>(null);
  const [draft, setDraft] = useState<EvalDatasetPayload | null>(null);
  const [runs, setRuns] = useState<EvalRunRecord[]>([]);
  const [selectedRun, setSelectedRun] = useState<EvalRunRecord | null>(null);

  const [dirty, setDirty] = useState(false);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [running, setRunning] = useState(false);
  const [judgeModel, setJudgeModel] = useState("");
  const [showTemplates, setShowTemplates] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const selectDataset = useCallback(async (datasetId: string) => {
    setError(null);
    setNotice(null);
    const [full, runList] = await Promise.all([
      api.getEvalDataset(datasetId),
      api.listEvalRuns(datasetId),
    ]);
    setActiveDataset(full);
    setDraft({
      name: full.name,
      description: full.description,
      target_type: full.target_type,
      workflow_id: full.workflow_id ?? null,
      collection_name: full.collection_name ?? null,
      top_k: full.top_k,
      evaluators: full.evaluators,
      cases: full.cases,
    });
    setRuns(runList);
    setSelectedRun(runList[0] ?? null);
    setDirty(false);
  }, []);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [dsList, tplList, wfList] = await Promise.all([
        api.listEvalDatasets(),
        api.getEvalTemplates(),
        api.listWorkflows(),
      ]);
      setDatasets(dsList);
      setTemplates(tplList);
      setWorkflows(wfList);
      if (dsList.length > 0) {
        await selectDataset(dsList[0].id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load eval datasets.");
    } finally {
      setLoading(false);
    }
  }, [selectDataset]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  function updateDraft(patch: Partial<EvalDatasetPayload>) {
    setDraft((prev) => (prev ? { ...prev, ...patch } : prev));
    setDirty(true);
    setNotice(null);
  }

  async function handleCreateBlank() {
    setError(null);
    setNotice(null);
    const payload: EvalDatasetPayload = {
      name: `RAG Eval ${datasets.length + 1}`,
      description: "Pydantic Evals dataset",
      target_type: "rag_search",
      collection_name: activeCollection || null,
      top_k: 5,
      evaluators: [makeDefaultEvaluator("max_duration"), makeDefaultEvaluator("has_matching_span")],
      cases: [
        {
          name: "sample_query",
          inputs: "How are documents chunked and embedded?",
          expected_output: null,
          metadata: {},
          evaluators: [],
        },
      ],
    };
    try {
      const created = await api.createEvalDataset(payload);
      setDatasets(await api.listEvalDatasets());
      await selectDataset(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create dataset.");
    }
  }

  async function handleUseTemplate(tpl: EvalTemplate) {
    setError(null);
    setNotice(null);
    const payload: EvalDatasetPayload = {
      ...tpl.dataset,
      collection_name: activeCollection || tpl.dataset.collection_name || null,
      workflow_id:
        tpl.dataset.target_type === "workflow" ? workflows[0]?.id ?? null : null,
    };
    try {
      const created = await api.createEvalDataset(payload);
      setDatasets(await api.listEvalDatasets());
      await selectDataset(created.id);
      setShowTemplates(false);
      setNotice(`Created "${created.name}" from template.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create dataset from template.");
    }
  }

  async function handleSave(): Promise<boolean> {
    if (!activeDataset || !draft) return false;
    setSaving(true);
    setError(null);
    setNotice(null);
    try {
      const updated = await api.updateEvalDataset(activeDataset.id, draft);
      setActiveDataset(updated);
      setDraft({
        name: updated.name,
        description: updated.description,
        target_type: updated.target_type,
        workflow_id: updated.workflow_id ?? null,
        collection_name: updated.collection_name ?? null,
        top_k: updated.top_k,
        evaluators: updated.evaluators,
        cases: updated.cases,
      });
      setDatasets(await api.listEvalDatasets());
      setDirty(false);
      setNotice("Dataset saved.");
      return true;
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save dataset.");
      return false;
    } finally {
      setSaving(false);
    }
  }

  async function handleDelete(id: string) {
    if (!window.confirm("Delete this evaluation dataset and its run history?")) return;
    setError(null);
    try {
      await api.deleteEvalDataset(id);
      const remaining = await api.listEvalDatasets();
      setDatasets(remaining);
      if (remaining.length > 0) {
        await selectDataset(remaining[0].id);
      } else {
        setActiveDataset(null);
        setDraft(null);
        setRuns([]);
        setSelectedRun(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete dataset.");
    }
  }

  async function handleRunEval() {
    if (!activeDataset) return;
    if (dirty) {
      const ok = await handleSave();
      if (!ok) return;
    }
    setRunning(true);
    setError(null);
    setNotice(null);
    try {
      const result = await api.runEvalDataset(activeDataset.id, {
        collection_name: draft?.collection_name || activeCollection || null,
        workflow_id: draft?.workflow_id || null,
        judge_model: judgeModel.trim() || null,
      });
      setSelectedRun(result);
      setRuns(await api.listEvalRuns(activeDataset.id));
      if (result.status === "failed") {
        setError(result.error || "Evaluation run failed.");
      } else {
        setNotice(
          `Evaluation completed: ${result.passed_cases}/${result.total_cases} cases passed (${result.pass_rate}%).`
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run evaluation.");
    } finally {
      setRunning(false);
    }
  }

  function updateEvaluator(idx: number, patch: Partial<EvalEvaluatorSpec>) {
    if (!draft) return;
    const next = draft.evaluators.map((ev, i) => (i === idx ? { ...ev, ...patch } : ev));
    updateDraft({ evaluators: next });
  }

  function updateCase(idx: number, patch: Partial<EvalCaseSpec>) {
    if (!draft) return;
    const next = draft.cases.map((c, i) => (i === idx ? { ...c, ...patch } : c));
    updateDraft({ cases: next });
  }

  return (
    <div className="wf-layout">
      <aside className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Eval Datasets</h3>
          <div style={{ display: "flex", gap: 6 }}>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => setShowTemplates(true)}
            >
              <Sparkles size={13} />
              Templates
            </button>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => void handleCreateBlank()}
            >
              <Plus size={13} />
              New
            </button>
          </div>
        </div>

        <div className="wf-sidebar-list">
          {loading ? (
            <div className="empty-state" style={{ padding: "24px 14px" }}>
              <p>Loading datasets...</p>
            </div>
          ) : datasets.length === 0 ? (
            <div className="empty-state" style={{ padding: "28px 14px" }}>
              <FlaskConical size={22} color="var(--ink-muted)" />
              <strong style={{ color: "var(--ink-primary)" }}>No eval datasets</strong>
              <p>Create a Pydantic Evals suite from a template or start blank.</p>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => setShowTemplates(true)}
              >
                <Sparkles size={13} />
                Browse Templates
              </button>
            </div>
          ) : (
            datasets.map((ds) => (
              <div
                key={ds.id}
                className={`wf-sidebar-item ${activeDataset?.id === ds.id ? "active" : ""}`}
              >
                <button
                  type="button"
                  className="wf-sidebar-btn"
                  onClick={() => void selectDataset(ds.id)}
                >
                  <div className="wf-sidebar-name">{ds.name}</div>
                  <div className="wf-sidebar-meta">
                    <span className="badge">{ds.target_type}</span>
                    <span>{ds.case_count} cases</span>
                  </div>
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  title="Delete dataset"
                  onClick={() => void handleDelete(ds.id)}
                >
                  <Trash2 size={13} />
                </button>
              </div>
            ))
          )}
        </div>
      </aside>

      <section style={{ display: "flex", flexDirection: "column", gap: 18 }}>
        {error && (
          <div className="banner banner-error">
            <span>{error}</span>
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => setError(null)}>
              Dismiss
            </button>
          </div>
        )}
        {notice && <div className="banner banner-success">{notice}</div>}

        {!activeDataset || !draft ? (
          <div className="panel">
            <div className="empty-state">
              <FlaskConical size={28} color="var(--ink-muted)" />
              <strong style={{ color: "var(--ink-primary)" }}>
                Pydantic Evals Workbench
              </strong>
              <p>
                Evaluate RAG retrieval and multi-step Workflows using deterministic assertions,
                OpenTelemetry span checks (<span className="mono">HasMatchingSpan</span>), latency
                SLAs, cost budgets, and <span className="mono">LLMJudge</span>.
              </p>
              <div style={{ display: "flex", gap: 10 }}>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => setShowTemplates(true)}
                >
                  <Sparkles size={14} />
                  Starter Eval Templates
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => void handleCreateBlank()}
                >
                  <Plus size={14} />
                  Blank Dataset
                </button>
              </div>
            </div>
          </div>
        ) : (
          <>
            <div className="panel">
              <div className="panel-header" style={{ flexWrap: "wrap" }}>
                <div className="chunk-meta-group">
                  <h3 className="panel-title">{draft.name}</h3>
                  <span className="badge">{draft.target_type}</span>
                  {dirty && <span className="badge">Unsaved</span>}
                </div>

                <div className="chunk-meta-group">
                  <input
                    className="text-input"
                    style={{ width: 190, padding: "5px 9px", fontSize: 12.5 }}
                    placeholder="Judge model override..."
                    value={judgeModel}
                    onChange={(e) => setJudgeModel(e.target.value)}
                    title="Optional model for LLMJudge (defaults to backend DEFAULT_LLM_MODEL)"
                  />
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => void handleSave()}
                    disabled={saving || !dirty}
                  >
                    <Save size={13} />
                    {saving ? "Saving..." : "Save"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => void handleRunEval()}
                    disabled={running}
                  >
                    <Play size={13} />
                    {running ? "Running Evals..." : "Run Evaluation"}
                  </button>
                </div>
              </div>

              <div className="panel-body">
                <div className="wf-two-col">
                  <div className="field">
                    <label className="field-label" htmlFor="eval-name">
                      Dataset Name
                    </label>
                    <input
                      id="eval-name"
                      className="text-input"
                      value={draft.name}
                      onChange={(e) => updateDraft({ name: e.target.value })}
                    />
                  </div>

                  <div className="field">
                    <label className="field-label" htmlFor="eval-target-type">
                      Target Type
                    </label>
                    <select
                      id="eval-target-type"
                      className="select-input"
                      value={draft.target_type}
                      onChange={(e) =>
                        updateDraft({
                          target_type: e.target.value as "rag_search" | "workflow",
                        })
                      }
                    >
                      <option value="rag_search">RAG Search</option>
                      <option value="workflow">Workflow Execution</option>
                    </select>
                  </div>
                </div>

                <div className="wf-two-col">
                  <div className="field">
                    <label className="field-label" htmlFor="eval-collection">
                      Collection
                    </label>
                    <select
                      id="eval-collection"
                      className="select-input"
                      value={draft.collection_name ?? activeCollection}
                      onChange={(e) => updateDraft({ collection_name: e.target.value || null })}
                    >
                      {collections.map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name} ({c.document_count} docs)
                        </option>
                      ))}
                    </select>
                  </div>

                  {draft.target_type === "workflow" ? (
                    <div className="field">
                      <label className="field-label" htmlFor="eval-workflow">
                        Target Workflow
                      </label>
                      <select
                        id="eval-workflow"
                        className="select-input"
                        value={draft.workflow_id ?? ""}
                        onChange={(e) => updateDraft({ workflow_id: e.target.value || null })}
                      >
                        <option value="">Select workflow...</option>
                        {workflows.map((w) => (
                          <option key={w.id} value={w.id}>
                            {w.name} ({w.step_count} steps)
                          </option>
                        ))}
                      </select>
                    </div>
                  ) : (
                    <div className="field">
                      <label className="field-label" htmlFor="eval-topk">
                        Top K Matches
                      </label>
                      <input
                        id="eval-topk"
                        type="number"
                        min={1}
                        max={50}
                        className="text-input"
                        value={draft.top_k}
                        onChange={(e) =>
                          updateDraft({ top_k: Math.max(1, Number(e.target.value) || 5) })
                        }
                      />
                    </div>
                  )}
                </div>

                {/* Evaluators */}
                <div className="field">
                  <div className="field-label">
                    <span>Dataset Evaluators ({draft.evaluators.length})</span>
                    <select
                      aria-label="Add evaluator"
                      className="select-input"
                      style={{ padding: "4px 8px", fontSize: 12.5 }}
                      value=""
                      onChange={(e) => {
                        if (!e.target.value) return;
                        const kind = e.target.value as EvalEvaluatorKind;
                        updateDraft({
                          evaluators: [...draft.evaluators, makeDefaultEvaluator(kind)],
                        });
                      }}
                    >
                      <option value="">+ Add Evaluator...</option>
                      {EVALUATOR_OPTIONS.map((opt) => (
                        <option key={opt.kind} value={opt.kind}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="wf-route-list">
                    {draft.evaluators.map((ev, idx) => (
                      <div className="wf-route-card" key={`${ev.kind}-${idx}`}>
                        <div className="eval-row-grid">
                          <span className="badge badge-accent">{ev.kind}</span>
                          <input
                            className="text-input"
                            placeholder="Label"
                            value={ev.name ?? ""}
                            onChange={(e) => updateEvaluator(idx, { name: e.target.value })}
                          />
                          {ev.kind === "max_duration" ? (
                            <input
                              type="number"
                              step="0.5"
                              min="0.1"
                              className="text-input"
                              placeholder="Seconds"
                              value={ev.max_seconds ?? 5}
                              onChange={(e) =>
                                updateEvaluator(idx, { max_seconds: Number(e.target.value) || 1 })
                              }
                            />
                          ) : ev.kind === "max_cost_usd" ? (
                            <input
                              type="number"
                              step="0.001"
                              min="0"
                              className="text-input"
                              placeholder="Max USD"
                              value={ev.max_cost_usd ?? 0.05}
                              onChange={(e) =>
                                updateEvaluator(idx, { max_cost_usd: Number(e.target.value) || 0 })
                              }
                            />
                          ) : ev.kind === "llm_judge" ? (
                            <input
                              className="text-input"
                              placeholder="Rubric criteria..."
                              value={ev.rubric ?? ""}
                              onChange={(e) => updateEvaluator(idx, { rubric: e.target.value })}
                            />
                          ) : ev.kind === "equals_expected" ? (
                            <span style={{ fontSize: 12.5, color: "var(--ink-secondary)" }}>
                              Compares output == expected_output
                            </span>
                          ) : (
                            <input
                              className="text-input"
                              placeholder={
                                ev.kind === "has_matching_span"
                                  ? "Span name substring (e.g. chroma.query)"
                                  : "Expected substring or type"
                              }
                              value={ev.value ?? ""}
                              onChange={(e) => updateEvaluator(idx, { value: e.target.value })}
                            />
                          )}
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            onClick={() =>
                              updateDraft({
                                evaluators: draft.evaluators.filter((_, i) => i !== idx),
                              })
                            }
                            title="Remove evaluator"
                          >
                            <Trash2 size={13} />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Test Cases */}
                <div className="field">
                  <div className="field-label">
                    <span>Test Cases ({draft.cases.length})</span>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() =>
                        updateDraft({
                          cases: [
                            ...draft.cases,
                            {
                              name: `case_${draft.cases.length + 1}`,
                              inputs: "",
                              expected_output: null,
                              metadata: {},
                              evaluators: [],
                            },
                          ],
                        })
                      }
                    >
                      <Plus size={13} />
                      Add Case
                    </button>
                  </div>

                  <div className="wf-route-list">
                    {draft.cases.map((c, idx) => (
                      <div className="wf-route-card" key={idx}>
                        <div className="eval-case-grid">
                          <input
                            className="text-input"
                            placeholder="Case name"
                            value={c.name}
                            onChange={(e) => updateCase(idx, { name: e.target.value })}
                          />
                          <input
                            className="text-input"
                            placeholder="Input prompt or query..."
                            value={c.inputs}
                            onChange={(e) => updateCase(idx, { inputs: e.target.value })}
                          />
                          <input
                            className="text-input"
                            placeholder="Expected output (optional)"
                            value={
                              c.expected_output === null || c.expected_output === undefined
                                ? ""
                                : String(c.expected_output)
                            }
                            onChange={(e) =>
                              updateCase(idx, {
                                expected_output: e.target.value.trim() ? e.target.value : null,
                              })
                            }
                          />
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            disabled={draft.cases.length <= 1}
                            onClick={() =>
                              updateDraft({
                                cases: draft.cases.filter((_, i) => i !== idx),
                              })
                            }
                            title="Remove case"
                          >
                            <Trash2 size={13} />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>

            {/* Latest / Selected Evaluation Report */}
            {selectedRun && (
              <div className="panel">
                <div className="panel-header" style={{ flexWrap: "wrap" }}>
                  <div className="chunk-meta-group">
                    <h3 className="panel-title">Evaluation Report</h3>
                    <span
                      className={`badge ${
                        selectedRun.pass_rate === 100 ? "badge-accent" : ""
                      }`}
                    >
                      {selectedRun.passed_cases}/{selectedRun.total_cases} passed (
                      {selectedRun.pass_rate}%)
                    </span>
                    <span className="badge mono">{selectedRun.avg_duration_ms} ms avg</span>
                    <span className="badge mono">{formatUsd(selectedRun.total_cost_usd)}</span>
                  </div>
                  {selectedRun.trace_id && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => onInspectTrace(selectedRun.trace_id!)}
                    >
                      View Eval Trace
                    </button>
                  )}
                </div>

                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Case</th>
                        <th>Status</th>
                        <th>Assertions</th>
                        <th>Duration</th>
                        <th>Cost</th>
                        <th style={{ textAlign: "right" }}>Trace</th>
                      </tr>
                    </thead>
                    <tbody>
                      {selectedRun.case_results.map((cr, idx) => (
                        <tr key={`${cr.case_name}-${idx}`}>
                          <td>
                            <div style={{ fontWeight: 600 }}>{cr.case_name}</div>
                            <div
                              style={{
                                fontSize: 12,
                                color: "var(--ink-secondary)",
                                maxWidth: 260,
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                                whiteSpace: "nowrap",
                              }}
                              title={cr.inputs}
                            >
                              {cr.inputs}
                            </div>
                          </td>
                          <td>
                            {cr.passed ? (
                              <span className="chunk-meta-group" style={{ color: "var(--success)" }}>
                                <CheckCircle2 size={14} />
                                Pass
                              </span>
                            ) : (
                              <span className="chunk-meta-group" style={{ color: "var(--danger)" }}>
                                <XCircle size={14} />
                                Fail
                              </span>
                            )}
                          </td>
                          <td>
                            {cr.error ? (
                              <span style={{ color: "var(--danger)", fontSize: 12.5 }}>
                                {cr.error}
                              </span>
                            ) : (
                              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                                {cr.assertions.map((a, aIdx) => (
                                  <span
                                    key={aIdx}
                                    className={`badge ${a.passed ? "badge-accent" : ""}`}
                                    style={
                                      a.passed
                                        ? undefined
                                        : {
                                            background: "var(--danger-soft)",
                                            color: "var(--danger)",
                                          }
                                    }
                                    title={a.reason ?? undefined}
                                  >
                                    {a.name}: {a.passed ? "ok" : "fail"}
                                  </span>
                                ))}
                              </div>
                            )}
                          </td>
                          <td className="mono tabular" style={{ fontSize: 12.5 }}>
                            {cr.duration_ms} ms
                          </td>
                          <td className="mono tabular" style={{ fontSize: 12.5 }}>
                            {formatUsd(cr.cost_usd)}
                          </td>
                          <td style={{ textAlign: "right" }}>
                            {cr.trace_id ? (
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                onClick={() => onInspectTrace(cr.trace_id!)}
                              >
                                Waterfall
                              </button>
                            ) : (
                              "—"
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {runs.length > 1 && (
              <div className="panel">
                <div className="panel-header">
                  <h3 className="panel-title">Past Eval Runs ({runs.length})</h3>
                </div>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Started</th>
                        <th>Pass Rate</th>
                        <th>Avg Latency</th>
                        <th>Cost</th>
                        <th style={{ textAlign: "right" }}>Report</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runs.map((r) => (
                        <tr key={r.id}>
                          <td className="mono" style={{ fontSize: 12.5 }}>
                            {new Date(r.started_at).toLocaleString()}
                          </td>
                          <td className="mono tabular">
                            {r.passed_cases}/{r.total_cases} ({r.pass_rate}%)
                          </td>
                          <td className="mono tabular">{r.avg_duration_ms} ms</td>
                          <td className="mono tabular">{formatUsd(r.total_cost_usd)}</td>
                          <td style={{ textAlign: "right" }}>
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => setSelectedRun(r)}
                            >
                              Inspect
                            </button>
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
      </section>

      {showTemplates && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="eval-tpl-title">
          <div className="modal-card">
            <div className="panel-header">
              <h2 id="eval-tpl-title" className="panel-title">
                Starter Pydantic Evals Templates
              </h2>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setShowTemplates(false)}
              >
                Close
              </button>
            </div>
            <div className="modal-body">
              {templates.map((tpl) => (
                <div className="wf-template-card" key={tpl.template_id}>
                  <div className="chunk-row-header">
                    <div className="chunk-meta-group">
                      <strong>{tpl.name}</strong>
                      <span className="badge badge-accent">{tpl.category}</span>
                      <span className="badge mono">{tpl.dataset.cases.length} cases</span>
                    </div>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => void handleUseTemplate(tpl)}
                    >
                      Use Template
                    </button>
                  </div>
                  <p style={{ margin: "6px 0 0", fontSize: 13.5, color: "var(--ink-secondary)" }}>
                    {tpl.description}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
