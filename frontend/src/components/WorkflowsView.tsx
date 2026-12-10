import {
  ArrowRight,
  Bot,
  Database,
  FilePlus2,
  GitBranch,
  Play,
  Plus,
  Save,
  Search,
  Sparkles,
  Trash2,
  Wand2,
  Workflow,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import type {
  CollectionInfo,
  ProviderStatus,
  WorkflowDefinition,
  WorkflowDefinitionPayload,
  WorkflowRunRecord,
  WorkflowStep,
  WorkflowSummary,
  WorkflowTemplate,
} from "../types";
import { WorkflowRunPanel } from "./WorkflowRunPanel";
import { WorkflowStepEditor } from "./WorkflowStepEditor";

interface WorkflowsViewProps {
  activeCollection: string;
  collections: CollectionInfo[];
  onWorkspaceChanged: () => Promise<void>;
  onInspectTrace?: (traceId: string) => void;
}

type SubView = "builder" | "run";

function makeDefaultStep(type: WorkflowStep["type"], existingIds: string[]): WorkflowStep {
  let idx = existingIds.length + 1;
  let id = `${type}_${idx}`;
  while (existingIds.includes(id)) {
    idx += 1;
    id = `${type}_${idx}`;
  }

  if (type === "agent") {
    return {
      id,
      name: `Agent Step ${idx}`,
      type: "agent",
      model: "openai:gpt-4o-mini",
      system_prompt: "You are a helpful AI assistant.",
      prompt_template: "{input}",
      output_schema: null,
      enable_rag_tool: false,
      rag_collection: null,
      temperature: null,
      next_step_id: null,
    };
  }
  if (type === "rag_search") {
    return {
      id,
      name: `RAG Search ${idx}`,
      type: "rag_search",
      collection_name: null,
      query_template: "{input}",
      top_k: 5,
      doc_id_filter: null,
      next_step_id: null,
    };
  }
  if (type === "rag_ingest") {
    return {
      id,
      name: `RAG Ingest ${idx}`,
      type: "rag_ingest",
      collection_name: null,
      title_template: "Workflow Output",
      content_template: "{last_output}",
      chunk_strategy: "recursive",
      chunk_size: 800,
      chunk_overlap: 120,
      extra_metadata: {},
      next_step_id: null,
    };
  }
  if (type === "transform") {
    return {
      id,
      name: `Transform ${idx}`,
      type: "transform",
      operation: "template",
      template: "{last_output}",
      source_expr: "last_output",
      param: "",
      next_step_id: null,
    };
  }
  return {
    id,
    name: `Router ${idx}`,
    type: "router",
    mode: "expression",
    expression_routes: [],
    classifier_routes: [
      { label: "default_branch", description: "Default route", target_step_id: null },
    ],
    model: "openai:gpt-4o-mini",
    prompt_template: "{input}",
    default_target_step_id: null,
  };
}

function stepIcon(type: WorkflowStep["type"]) {
  switch (type) {
    case "agent":
      return <Bot size={14} />;
    case "rag_search":
      return <Search size={14} />;
    case "rag_ingest":
      return <Database size={14} />;
    case "transform":
      return <Wand2 size={14} />;
    case "router":
      return <GitBranch size={14} />;
  }
}

export function WorkflowsView({
  activeCollection,
  collections,
  onWorkspaceChanged,
  onInspectTrace,
}: WorkflowsViewProps) {
  const [workflows, setWorkflows] = useState<WorkflowSummary[]>([]);
  const [templates, setTemplates] = useState<WorkflowTemplate[]>([]);
  const [providers, setProviders] = useState<ProviderStatus[]>([]);
  const [activeWorkflow, setActiveWorkflow] = useState<WorkflowDefinition | null>(null);
  const [draft, setDraft] = useState<WorkflowDefinitionPayload | null>(null);
  const [selectedStepId, setSelectedStepId] = useState<string>("");
  const [runs, setRuns] = useState<WorkflowRunRecord[]>([]);
  const [subView, setSubView] = useState<SubView>("builder");
  const [dirty, setDirty] = useState(false);

  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [showTemplatesModal, setShowTemplatesModal] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const selectWorkflow = useCallback(async (workflowId: string) => {
    setError(null);
    setNotice(null);
    const [full, runList] = await Promise.all([
      api.getWorkflow(workflowId),
      api.listWorkflowRuns(workflowId),
    ]);
    setActiveWorkflow(full);
    setDraft({
      name: full.name,
      description: full.description,
      entry_step_id: full.entry_step_id,
      max_steps: full.max_steps,
      steps: full.steps,
    });
    setSelectedStepId(full.entry_step_id || full.steps[0]?.id || "");
    setRuns(runList);
    setDirty(false);
  }, []);

  const loadInitial = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [wfList, tplList, provList] = await Promise.all([
        api.listWorkflows(),
        api.getWorkflowTemplates(),
        api.getWorkflowProviders(),
      ]);
      setWorkflows(wfList);
      setTemplates(tplList);
      setProviders(provList);
      if (wfList.length > 0) {
        await selectWorkflow(wfList[0].id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load workflows.");
    } finally {
      setLoading(false);
    }
  }, [selectWorkflow]);

  useEffect(() => {
    void loadInitial();
  }, [loadInitial]);

  async function handleCreateBlank() {
    setError(null);
    setNotice(null);
    const payload: WorkflowDefinitionPayload = {
      name: `Custom Workflow ${workflows.length + 1}`,
      description: "Custom PydanticAI workflow",
      entry_step_id: "agent_1",
      max_steps: 25,
      steps: [makeDefaultStep("agent", [])],
    };
    try {
      const created = await api.createWorkflow(payload);
      const updatedList = await api.listWorkflows();
      setWorkflows(updatedList);
      await selectWorkflow(created.id);
      setSubView("builder");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create workflow.");
    }
  }

  async function handleCreateFromTemplate(tpl: WorkflowTemplate) {
    setError(null);
    setNotice(null);
    try {
      const created = await api.createWorkflow(tpl.definition);
      const updatedList = await api.listWorkflows();
      setWorkflows(updatedList);
      await selectWorkflow(created.id);
      setShowTemplatesModal(false);
      setSubView("builder");
      setNotice(`Created "${created.name}" from template.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create workflow from template.");
    }
  }

  async function handleSave(): Promise<boolean> {
    if (!activeWorkflow || !draft) return false;
    setSaving(true);
    setError(null);
    setNotice(null);
    try {
      const updated = await api.updateWorkflow(activeWorkflow.id, draft);
      setActiveWorkflow(updated);
      setDraft({
        name: updated.name,
        description: updated.description,
        entry_step_id: updated.entry_step_id,
        max_steps: updated.max_steps,
        steps: updated.steps,
      });
      setDirty(false);
      setWorkflows(await api.listWorkflows());
      setNotice("Workflow saved.");
      return true;
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save workflow.");
      return false;
    } finally {
      setSaving(false);
    }
  }

  async function handleDeleteWorkflow(id: string) {
    if (!window.confirm("Delete this workflow and its run history?")) return;
    setError(null);
    setNotice(null);
    try {
      await api.deleteWorkflow(id);
      const remaining = await api.listWorkflows();
      setWorkflows(remaining);
      if (remaining.length > 0) {
        await selectWorkflow(remaining[0].id);
      } else {
        setActiveWorkflow(null);
        setDraft(null);
        setRuns([]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete workflow.");
    }
  }

  function updateDraft(patch: Partial<WorkflowDefinitionPayload>) {
    setDraft((prev) => (prev ? { ...prev, ...patch } : prev));
    setDirty(true);
    setNotice(null);
  }

  function handleAddStep(type: WorkflowStep["type"]) {
    if (!draft) return;
    const newStep = makeDefaultStep(
      type,
      draft.steps.map((s) => s.id)
    );
    const updatedSteps = draft.steps.map((step, index) => {
      if (
        index === draft.steps.length - 1 &&
        step.type !== "router" &&
        step.next_step_id === null
      ) {
        return { ...step, next_step_id: newStep.id };
      }
      return step;
    });
    updateDraft({ steps: [...updatedSteps, newStep] });
    setSelectedStepId(newStep.id);
  }

  function handleUpdateStep(updatedStep: WorkflowStep) {
    if (!draft) return;
    updateDraft({
      steps: draft.steps.map((s) => (s.id === updatedStep.id ? updatedStep : s)),
    });
  }

  function handleDeleteStep(stepId: string) {
    if (!draft || draft.steps.length <= 1) return;
    const remaining = draft.steps
      .filter((s) => s.id !== stepId)
      .map((step) => {
        if (step.type === "router") {
          return {
            ...step,
            expression_routes: step.expression_routes.map((r) =>
              r.target_step_id === stepId ? { ...r, target_step_id: null } : r
            ),
            classifier_routes: step.classifier_routes.map((r) =>
              r.target_step_id === stepId ? { ...r, target_step_id: null } : r
            ),
            default_target_step_id:
              step.default_target_step_id === stepId ? null : step.default_target_step_id,
          };
        }
        return step.next_step_id === stepId ? { ...step, next_step_id: null } : step;
      });

    const nextEntry =
      draft.entry_step_id === stepId ? remaining[0].id : draft.entry_step_id;
    updateDraft({ entry_step_id: nextEntry, steps: remaining });
    if (selectedStepId === stepId) {
      setSelectedStepId(remaining[0].id);
    }
  }

  async function handleSwitchToRun() {
    if (dirty) {
      const ok = await handleSave();
      if (!ok) return;
    }
    setSubView("run");
  }

  const selectedStep =
    draft?.steps.find((s) => s.id === selectedStepId) ?? draft?.steps[0] ?? null;

  return (
    <div>
      <div className="section-header">
        <div>
          <h2 className="section-title">PydanticAI Workflows</h2>
          <p className="section-subtitle">
            Build custom multi-step agent, ChromaDB RAG, deterministic transform, and branching{" "}
            <span className="mono">pydantic-graph</span> pipelines.
          </p>
        </div>

        <div className="chunk-meta-group">
          {providers.map((p) => (
            <span
              key={p.provider}
              className="status-pill"
              title={
                p.configured
                  ? `${p.label} key configured`
                  : `Set ${p.env_var} in backend/.env to run ${p.label} models`
              }
            >
              <span className={`status-dot ${p.configured ? "" : "offline"}`} />
              <span>{p.label}</span>
            </span>
          ))}
        </div>
      </div>

      {error && (
        <div className="banner banner-error" style={{ marginBottom: 16 }}>
          <span>{error}</span>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setError(null)}
          >
            Dismiss
          </button>
        </div>
      )}

      {notice && (
        <div className="banner banner-success" style={{ marginBottom: 16 }}>
          <span>{notice}</span>
        </div>
      )}

      <div className="wf-layout">
        {/* Saved Workflows Sidebar */}
        <aside className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Workflows</h3>
            <div style={{ display: "flex", gap: 6 }}>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setShowTemplatesModal(true)}
                title="Create from starter template"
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
              <div className="empty-state" style={{ padding: "28px 16px" }}>
                <p>Loading workflows...</p>
              </div>
            ) : workflows.length === 0 ? (
              <div className="empty-state" style={{ padding: "32px 16px" }}>
                <Workflow size={24} color="var(--ink-muted)" />
                <strong style={{ color: "var(--ink-primary)" }}>No workflows yet</strong>
                <p>Start from a template or create a blank workflow.</p>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => setShowTemplatesModal(true)}
                >
                  <Sparkles size={13} />
                  Browse Templates
                </button>
              </div>
            ) : (
              workflows.map((wf) => (
                <div
                  key={wf.id}
                  className={`wf-sidebar-item ${
                    activeWorkflow?.id === wf.id ? "active" : ""
                  }`}
                >
                  <button
                    type="button"
                    className="wf-sidebar-btn"
                    onClick={() => void selectWorkflow(wf.id)}
                  >
                    <div className="wf-sidebar-name">{wf.name}</div>
                    <div className="wf-sidebar-meta">
                      <span>{wf.step_count} steps</span>
                      {wf.description && (
                        <span className="wf-sidebar-desc">{wf.description}</span>
                      )}
                    </div>
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    title="Delete workflow"
                    onClick={() => void handleDeleteWorkflow(wf.id)}
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              ))
            )}
          </div>
        </aside>

        {/* Main Builder / Runner Area */}
        <section style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          {!activeWorkflow || !draft ? (
            <div className="panel">
              <div className="empty-state">
                <FilePlus2 size={28} color="var(--ink-muted)" />
                <strong style={{ color: "var(--ink-primary)" }}>
                  Create or select a workflow
                </strong>
                <p>
                  Choose a starter template (RAG Q&amp;A, Adaptive Router, or Structured
                  Extract &amp; Store) or create a custom workflow from scratch.
                </p>
                <div style={{ display: "flex", gap: 10 }}>
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => setShowTemplatesModal(true)}
                  >
                    <Sparkles size={14} />
                    Starter Templates
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => void handleCreateBlank()}
                  >
                    <Plus size={14} />
                    Blank Workflow
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <>
              <div className="panel">
                <div className="panel-header" style={{ flexWrap: "wrap" }}>
                  <div className="segmented" style={{ width: 260 }}>
                    <button
                      type="button"
                      className={`segmented-btn ${subView === "builder" ? "active" : ""}`}
                      onClick={() => setSubView("builder")}
                    >
                      <Workflow size={14} />
                      Edit Graph
                    </button>
                    <button
                      type="button"
                      className={`segmented-btn ${subView === "run" ? "active" : ""}`}
                      onClick={() => void handleSwitchToRun()}
                    >
                      <Play size={14} />
                      Run &amp; Traces
                    </button>
                  </div>

                  <div className="chunk-meta-group">
                    {dirty && <span className="badge">Unsaved changes</span>}
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => void handleSave()}
                      disabled={saving || !dirty}
                    >
                      <Save size={14} />
                      {saving ? "Saving..." : "Save Workflow"}
                    </button>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => void handleSwitchToRun()}
                    >
                      <Play size={14} />
                      {dirty ? "Save & Run" : "Run"}
                    </button>
                  </div>
                </div>

                {subView === "builder" && (
                  <div className="panel-body">
                    <div className="wf-two-col">
                      <div className="field">
                        <label className="field-label" htmlFor="wf-name">
                          Workflow Name
                        </label>
                        <input
                          id="wf-name"
                          className="text-input"
                          value={draft.name}
                          onChange={(e) => updateDraft({ name: e.target.value })}
                        />
                      </div>

                      <div className="field">
                        <label className="field-label" htmlFor="wf-entry">
                          Entry Step
                        </label>
                        <select
                          id="wf-entry"
                          className="select-input"
                          value={draft.entry_step_id}
                          onChange={(e) => updateDraft({ entry_step_id: e.target.value })}
                        >
                          {draft.steps.map((s) => (
                            <option key={s.id} value={s.id}>
                              {s.name} ({s.id})
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <div className="field">
                      <label className="field-label" htmlFor="wf-desc">
                        Description
                      </label>
                      <input
                        id="wf-desc"
                        className="text-input"
                        value={draft.description}
                        onChange={(e) => updateDraft({ description: e.target.value })}
                        placeholder="Describe what this workflow automates..."
                      />
                    </div>

                    {/* Visual Step Pipeline Strip */}
                    <div className="field">
                      <div className="field-label">
                        <span>Graph Steps ({draft.steps.length})</span>
                        <div className="chunk-meta-group">
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => handleAddStep("agent")}
                          >
                            <Bot size={13} />+ Agent
                          </button>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => handleAddStep("rag_search")}
                          >
                            <Search size={13} />+ RAG Search
                          </button>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => handleAddStep("rag_ingest")}
                          >
                            <Database size={13} />+ RAG Ingest
                          </button>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => handleAddStep("transform")}
                          >
                            <Wand2 size={13} />+ Transform
                          </button>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => handleAddStep("router")}
                          >
                            <GitBranch size={13} />+ Router
                          </button>
                        </div>
                      </div>

                      <div className="wf-flow-strip">
                        {draft.steps.map((step) => {
                          const isSelected = selectedStep?.id === step.id;
                          const isEntry = draft.entry_step_id === step.id;
                          return (
                            <button
                              type="button"
                              key={step.id}
                              className={`wf-node-card ${isSelected ? "selected" : ""}`}
                              onClick={() => setSelectedStepId(step.id)}
                            >
                              <div className="wf-node-top">
                                <span className="chunk-meta-group" style={{ gap: 5 }}>
                                  {stepIcon(step.type)}
                                  <strong>{step.name}</strong>
                                </span>
                                {isEntry && <span className="badge badge-accent">entry</span>}
                              </div>
                              <div className="wf-node-sub mono">
                                <span>{step.id}</span>
                                <span>
                                  <ArrowRight size={11} style={{ verticalAlign: "middle" }} />{" "}
                                  {step.type === "router"
                                    ? `${
                                        step.mode === "expression"
                                          ? step.expression_routes.length
                                          : step.classifier_routes.length
                                      } branches`
                                    : step.next_step_id ?? "End"}
                                </span>
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {subView === "builder" && selectedStep && (
                <WorkflowStepEditor
                  step={selectedStep}
                  allSteps={draft.steps}
                  collections={collections}
                  providers={providers}
                  onChange={handleUpdateStep}
                  onDelete={() => handleDeleteStep(selectedStep.id)}
                  canDelete={draft.steps.length > 1}
                />
              )}

              {subView === "run" && (
                <WorkflowRunPanel
                  workflow={activeWorkflow}
                  collections={collections}
                  activeCollection={activeCollection}
                  runs={runs}
                  onInspectTrace={onInspectTrace}
                  onRunCompleted={async () => {
                    const [updatedRuns] = await Promise.all([
                      api.listWorkflowRuns(activeWorkflow.id),
                      onWorkspaceChanged(),
                    ]);
                    setRuns(updatedRuns);
                  }}
                />
              )}
            </>
          )}
        </section>
      </div>

      {showTemplatesModal && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-labelledby="tpl-modal-title"
        >
          <div className="modal-card">
            <div className="panel-header">
              <h2 id="tpl-modal-title" className="panel-title">
                Starter Workflow Templates
              </h2>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setShowTemplatesModal(false)}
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
                      <span className="badge mono">{tpl.definition.steps.length} steps</span>
                    </div>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => void handleCreateFromTemplate(tpl)}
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
