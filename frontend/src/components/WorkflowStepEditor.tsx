import { Plus, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import type {
  AgentStep,
  ChunkStrategy,
  ClassifierRoute,
  CollectionInfo,
  ExpressionRoute,
  ProviderStatus,
  RagIngestStep,
  RagSearchStep,
  RouteOperator,
  RouterStep,
  TransformOperation,
  TransformStep,
  WorkflowStep,
} from "../types";

interface WorkflowStepEditorProps {
  step: WorkflowStep;
  allSteps: WorkflowStep[];
  collections: CollectionInfo[];
  providers: ProviderStatus[];
  onChange: (updated: WorkflowStep) => void;
  onDelete: () => void;
  canDelete: boolean;
}

const EXAMPLE_SCHEMA = JSON.stringify(
  {
    type: "object",
    properties: {
      title: { type: "string" },
      summary: { type: "string" },
      tags: { type: "array", items: { type: "string" } },
    },
    required: ["title", "summary"],
  },
  null,
  2
);

const ROUTE_OPERATORS: { value: RouteOperator; label: string }[] = [
  { value: "equals", label: "equals" },
  { value: "not_equals", label: "not equals" },
  { value: "contains", label: "contains" },
  { value: "gt", label: ">" },
  { value: "gte", label: ">=" },
  { value: "lt", label: "<" },
  { value: "lte", label: "<=" },
  { value: "is_empty", label: "is empty" },
  { value: "not_empty", label: "not empty" },
];

export function WorkflowStepEditor({
  step,
  allSteps,
  collections,
  providers,
  onChange,
  onDelete,
  canDelete,
}: WorkflowStepEditorProps) {
  const [schemaText, setSchemaText] = useState("");
  const [schemaError, setSchemaError] = useState<string | null>(null);

  useEffect(() => {
    if (step.type === "agent") {
      setSchemaText(step.output_schema ? JSON.stringify(step.output_schema, null, 2) : "");
      setSchemaError(null);
    }
  }, [step.id, step.type]);

  const otherSteps = allSteps.filter((s) => s.id !== step.id);
  const allSuggestedModels = providers.flatMap((p) => p.suggested_models);

  function renderNextStepSelect(value: string | null, onSelect: (nextId: string | null) => void) {
    return (
      <div className="field">
        <label className="field-label" htmlFor={`next-step-${step.id}`}>
          Next Step Transition
        </label>
        <select
          id={`next-step-${step.id}`}
          className="select-input"
          value={value ?? ""}
          onChange={(e) => onSelect(e.target.value ? e.target.value : null)}
        >
          <option value="">End workflow</option>
          {otherSteps.map((target) => (
            <option key={target.id} value={target.id}>
              {target.name} ({target.id})
            </option>
          ))}
        </select>
      </div>
    );
  }

  function handleSchemaInput(raw: string) {
    setSchemaText(raw);
    if (step.type !== "agent") return;
    if (!raw.trim()) {
      setSchemaError(null);
      onChange({ ...step, output_schema: null });
      return;
    }
    try {
      const parsed = JSON.parse(raw);
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        setSchemaError("JSON Schema must be a JSON object.");
        return;
      }
      setSchemaError(null);
      onChange({ ...step, output_schema: parsed as Record<string, unknown> });
    } catch (err) {
      setSchemaError(err instanceof Error ? err.message : "Invalid JSON.");
    }
  }

  function renderAgentFields(agentStep: AgentStep) {
    return (
      <>
        <div className="wf-two-col">
          <div className="field">
            <label className="field-label" htmlFor={`model-preset-${agentStep.id}`}>
              Model Preset
            </label>
            <select
              id={`model-preset-${agentStep.id}`}
              className="select-input"
              value={allSuggestedModels.includes(agentStep.model) ? agentStep.model : "__custom__"}
              onChange={(e) => {
                if (e.target.value !== "__custom__") {
                  onChange({ ...agentStep, model: e.target.value });
                }
              }}
            >
              {providers.map((p) => (
                <optgroup
                  key={p.provider}
                  label={`${p.label}${p.configured ? "" : " (Key missing)"}`}
                >
                  {p.suggested_models.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </optgroup>
              ))}
              <option value="__custom__">Custom model ID...</option>
            </select>
          </div>

          <div className="field">
            <label className="field-label" htmlFor={`model-id-${agentStep.id}`}>
              Model Identifier
            </label>
            <input
              id={`model-id-${agentStep.id}`}
              className="text-input mono"
              value={agentStep.model}
              onChange={(e) => onChange({ ...agentStep, model: e.target.value })}
              placeholder="openai:gpt-4o-mini"
            />
          </div>
        </div>

        <div className="field">
          <label className="field-label" htmlFor={`sys-prompt-${agentStep.id}`}>
            System Prompt
          </label>
          <textarea
            id={`sys-prompt-${agentStep.id}`}
            className="textarea-input"
            style={{ minHeight: 82 }}
            value={agentStep.system_prompt}
            onChange={(e) => onChange({ ...agentStep, system_prompt: e.target.value })}
          />
        </div>

        <div className="field">
          <label className="field-label" htmlFor={`prompt-tpl-${agentStep.id}`}>
            <span>Prompt Template</span>
            <span className="mono" style={{ fontWeight: 400, fontSize: 11.5 }}>
              {"{input} {last_output} {steps.<id>.output}"}
            </span>
          </label>
          <textarea
            id={`prompt-tpl-${agentStep.id}`}
            className="textarea-input mono"
            style={{ minHeight: 100, fontSize: 13 }}
            value={agentStep.prompt_template}
            onChange={(e) => onChange({ ...agentStep, prompt_template: e.target.value })}
          />
        </div>

        <div className="wf-two-col">
          <div className="field">
            <label className="field-label" htmlFor={`rag-tool-${agentStep.id}`}>
              ChromaDB RAG Tool
            </label>
            <label className="wf-checkbox-row">
              <input
                id={`rag-tool-${agentStep.id}`}
                type="checkbox"
                checked={agentStep.enable_rag_tool}
                onChange={(e) =>
                  onChange({ ...agentStep, enable_rag_tool: e.target.checked })
                }
              />
              <span>Allow agent to call search_collection tool</span>
            </label>
          </div>

          {agentStep.enable_rag_tool && (
            <div className="field">
              <label className="field-label" htmlFor={`rag-col-${agentStep.id}`}>
                Tool Collection
              </label>
              <select
                id={`rag-col-${agentStep.id}`}
                className="select-input"
                value={agentStep.rag_collection ?? ""}
                onChange={(e) =>
                  onChange({
                    ...agentStep,
                    rag_collection: e.target.value ? e.target.value : null,
                  })
                }
              >
                <option value="">Use run collection</option>
                {collections.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        <div className="field">
          <div className="field-label">
            <span>Structured Output JSON Schema (optional)</span>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => handleSchemaInput(EXAMPLE_SCHEMA)}
            >
              Insert Example Schema
            </button>
          </div>
          <textarea
            className="textarea-input mono"
            style={{ minHeight: 110, fontSize: 12.5 }}
            placeholder="Leave blank for plain text streaming output, or paste a JSON Schema object for PydanticAI StructuredDict validation..."
            value={schemaText}
            onChange={(e) => handleSchemaInput(e.target.value)}
          />
          {schemaError && <span style={{ color: "var(--danger)", fontSize: 12 }}>{schemaError}</span>}
        </div>

        {renderNextStepSelect(agentStep.next_step_id, (nextId) =>
          onChange({ ...agentStep, next_step_id: nextId })
        )}
      </>
    );
  }

  function renderRagSearchFields(ragStep: RagSearchStep) {
    return (
      <>
        <div className="wf-two-col">
          <div className="field">
            <label className="field-label" htmlFor={`search-col-${ragStep.id}`}>
              Collection
            </label>
            <select
              id={`search-col-${ragStep.id}`}
              className="select-input"
              value={ragStep.collection_name ?? ""}
              onChange={(e) =>
                onChange({
                  ...ragStep,
                  collection_name: e.target.value ? e.target.value : null,
                })
              }
            >
              <option value="">Use run collection</option>
              {collections.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name} ({c.chunk_count} chunks)
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label className="field-label" htmlFor={`search-topk-${ragStep.id}`}>
              Top K Matches
            </label>
            <input
              id={`search-topk-${ragStep.id}`}
              type="number"
              min={1}
              max={50}
              className="text-input"
              value={ragStep.top_k}
              onChange={(e) =>
                onChange({
                  ...ragStep,
                  top_k: Math.max(1, Math.min(50, Number(e.target.value) || 5)),
                })
              }
            />
          </div>
        </div>

        <div className="field">
          <label className="field-label" htmlFor={`search-query-${ragStep.id}`}>
            Query Template
          </label>
          <input
            id={`search-query-${ragStep.id}`}
            className="text-input mono"
            value={ragStep.query_template}
            onChange={(e) => onChange({ ...ragStep, query_template: e.target.value })}
          />
        </div>

        {renderNextStepSelect(ragStep.next_step_id, (nextId) =>
          onChange({ ...ragStep, next_step_id: nextId })
        )}
      </>
    );
  }

  function renderRagIngestFields(ingestStep: RagIngestStep) {
    return (
      <>
        <div className="wf-two-col">
          <div className="field">
            <label className="field-label" htmlFor={`ingest-col-${ingestStep.id}`}>
              Target Collection
            </label>
            <select
              id={`ingest-col-${ingestStep.id}`}
              className="select-input"
              value={ingestStep.collection_name ?? ""}
              onChange={(e) =>
                onChange({
                  ...ingestStep,
                  collection_name: e.target.value ? e.target.value : null,
                })
              }
            >
              <option value="">Use run collection</option>
              {collections.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name}
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label className="field-label" htmlFor={`ingest-strat-${ingestStep.id}`}>
              Chunk Strategy
            </label>
            <select
              id={`ingest-strat-${ingestStep.id}`}
              className="select-input"
              value={ingestStep.chunk_strategy}
              onChange={(e) =>
                onChange({ ...ingestStep, chunk_strategy: e.target.value as ChunkStrategy })
              }
            >
              <option value="recursive">Recursive</option>
              <option value="markdown">Markdown</option>
              <option value="fixed">Fixed</option>
            </select>
          </div>
        </div>

        <div className="field">
          <label className="field-label" htmlFor={`ingest-title-${ingestStep.id}`}>
            Document Title Template
          </label>
          <input
            id={`ingest-title-${ingestStep.id}`}
            className="text-input mono"
            value={ingestStep.title_template}
            onChange={(e) => onChange({ ...ingestStep, title_template: e.target.value })}
          />
        </div>

        <div className="field">
          <label className="field-label" htmlFor={`ingest-content-${ingestStep.id}`}>
            Content Template
          </label>
          <textarea
            id={`ingest-content-${ingestStep.id}`}
            className="textarea-input mono"
            style={{ minHeight: 96, fontSize: 13 }}
            value={ingestStep.content_template}
            onChange={(e) => onChange({ ...ingestStep, content_template: e.target.value })}
          />
        </div>

        <div className="wf-two-col">
          <div className="field">
            <label className="field-label" htmlFor={`ingest-size-${ingestStep.id}`}>
              Chunk Size
            </label>
            <input
              id={`ingest-size-${ingestStep.id}`}
              type="number"
              min={100}
              max={4000}
              className="text-input"
              value={ingestStep.chunk_size}
              onChange={(e) =>
                onChange({ ...ingestStep, chunk_size: Number(e.target.value) || 800 })
              }
            />
          </div>
          <div className="field">
            <label className="field-label" htmlFor={`ingest-overlap-${ingestStep.id}`}>
              Chunk Overlap
            </label>
            <input
              id={`ingest-overlap-${ingestStep.id}`}
              type="number"
              min={0}
              max={1000}
              className="text-input"
              value={ingestStep.chunk_overlap}
              onChange={(e) =>
                onChange({ ...ingestStep, chunk_overlap: Number(e.target.value) || 0 })
              }
            />
          </div>
        </div>

        {renderNextStepSelect(ingestStep.next_step_id, (nextId) =>
          onChange({ ...ingestStep, next_step_id: nextId })
        )}
      </>
    );
  }

  function renderTransformFields(transformStep: TransformStep) {
    return (
      <>
        <div className="field">
          <label className="field-label" htmlFor={`tx-op-${transformStep.id}`}>
            Transform Operation
          </label>
          <select
            id={`tx-op-${transformStep.id}`}
            className="select-input"
            value={transformStep.operation}
            onChange={(e) =>
              onChange({
                ...transformStep,
                operation: e.target.value as TransformOperation,
              })
            }
          >
            <option value="template">Template Formatting</option>
            <option value="extract_json_field">Extract JSON Field</option>
            <option value="join_matches">Join RAG Matches</option>
            <option value="regex_extract">Regex Extract</option>
          </select>
        </div>

        {transformStep.operation === "template" ? (
          <div className="field">
            <label className="field-label" htmlFor={`tx-tpl-${transformStep.id}`}>
              Template
            </label>
            <textarea
              id={`tx-tpl-${transformStep.id}`}
              className="textarea-input mono"
              style={{ minHeight: 110, fontSize: 13 }}
              value={transformStep.template}
              onChange={(e) => onChange({ ...transformStep, template: e.target.value })}
            />
          </div>
        ) : (
          <div className="wf-two-col">
            <div className="field">
              <label className="field-label" htmlFor={`tx-src-${transformStep.id}`}>
                Source Expression
              </label>
              <input
                id={`tx-src-${transformStep.id}`}
                className="text-input mono"
                value={transformStep.source_expr}
                onChange={(e) => onChange({ ...transformStep, source_expr: e.target.value })}
                placeholder="last_output or steps.retrieve.output"
              />
            </div>

            <div className="field">
              <label className="field-label" htmlFor={`tx-param-${transformStep.id}`}>
                {transformStep.operation === "extract_json_field"
                  ? "Field Path"
                  : transformStep.operation === "join_matches"
                    ? "Separator"
                    : "Regex Pattern"}
              </label>
              <input
                id={`tx-param-${transformStep.id}`}
                className="text-input mono"
                value={transformStep.param}
                onChange={(e) => onChange({ ...transformStep, param: e.target.value })}
              />
            </div>
          </div>
        )}

        {renderNextStepSelect(transformStep.next_step_id, (nextId) =>
          onChange({ ...transformStep, next_step_id: nextId })
        )}
      </>
    );
  }

  function renderRouterFields(routerStep: RouterStep) {
    function updateExpressionRoute(index: number, patch: Partial<ExpressionRoute>) {
      const next = routerStep.expression_routes.map((route, i) =>
        i === index ? { ...route, ...patch } : route
      );
      onChange({ ...routerStep, expression_routes: next });
    }

    function updateClassifierRoute(index: number, patch: Partial<ClassifierRoute>) {
      const next = routerStep.classifier_routes.map((route, i) =>
        i === index ? { ...route, ...patch } : route
      );
      onChange({ ...routerStep, classifier_routes: next });
    }

    return (
      <>
        <div className="field">
          <span className="field-label">Routing Mode</span>
          <div className="segmented">
            <button
              type="button"
              className={`segmented-btn ${routerStep.mode === "expression" ? "active" : ""}`}
              onClick={() => onChange({ ...routerStep, mode: "expression" })}
            >
              Expression Rules
            </button>
            <button
              type="button"
              className={`segmented-btn ${routerStep.mode === "llm_classifier" ? "active" : ""}`}
              onClick={() => onChange({ ...routerStep, mode: "llm_classifier" })}
            >
              PydanticAI Classifier
            </button>
          </div>
        </div>

        {routerStep.mode === "expression" ? (
          <div className="field">
            <div className="field-label">
              <span>Branch Rules (evaluated top to bottom)</span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() =>
                  onChange({
                    ...routerStep,
                    expression_routes: [
                      ...routerStep.expression_routes,
                      {
                        label: `rule_${routerStep.expression_routes.length + 1}`,
                        source_expr: "last_output",
                        operator: "not_empty",
                        value: null,
                        target_step_id: otherSteps[0]?.id ?? null,
                      },
                    ],
                  })
                }
              >
                <Plus size={13} />
                Add Rule
              </button>
            </div>

            <div className="wf-route-list">
              {routerStep.expression_routes.map((route, idx) => (
                <div className="wf-route-card" key={`${route.label}-${idx}`}>
                  <div className="wf-route-grid">
                    <input
                      className="text-input"
                      value={route.label}
                      onChange={(e) => updateExpressionRoute(idx, { label: e.target.value })}
                      placeholder="Label"
                    />
                    <input
                      className="text-input mono"
                      value={route.source_expr}
                      onChange={(e) =>
                        updateExpressionRoute(idx, { source_expr: e.target.value })
                      }
                      placeholder="steps.search.output.match_count"
                    />
                    <select
                      className="select-input"
                      value={route.operator}
                      onChange={(e) =>
                        updateExpressionRoute(idx, {
                          operator: e.target.value as RouteOperator,
                        })
                      }
                    >
                      {ROUTE_OPERATORS.map((op) => (
                        <option key={op.value} value={op.value}>
                          {op.label}
                        </option>
                      ))}
                    </select>
                    <input
                      className="text-input"
                      value={route.value === null ? "" : String(route.value)}
                      disabled={route.operator === "is_empty" || route.operator === "not_empty"}
                      onChange={(e) => updateExpressionRoute(idx, { value: e.target.value })}
                      placeholder="Value"
                    />
                    <select
                      className="select-input"
                      value={route.target_step_id ?? ""}
                      onChange={(e) =>
                        updateExpressionRoute(idx, {
                          target_step_id: e.target.value ? e.target.value : null,
                        })
                      }
                    >
                      <option value="">End workflow</option>
                      {allSteps.map((target) => (
                        <option key={target.id} value={target.id}>
                          {target.name} ({target.id})
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      title="Remove rule"
                      onClick={() =>
                        onChange({
                          ...routerStep,
                          expression_routes: routerStep.expression_routes.filter(
                            (_, i) => i !== idx
                          ),
                        })
                      }
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <>
            <div className="field">
              <label className="field-label" htmlFor={`clf-model-${routerStep.id}`}>
                Classifier Model
              </label>
              <input
                id={`clf-model-${routerStep.id}`}
                className="text-input mono"
                value={routerStep.model}
                onChange={(e) => onChange({ ...routerStep, model: e.target.value })}
              />
            </div>

            <div className="field">
              <label className="field-label" htmlFor={`clf-prompt-${routerStep.id}`}>
                Classification Prompt Template
              </label>
              <textarea
                id={`clf-prompt-${routerStep.id}`}
                className="textarea-input mono"
                style={{ minHeight: 82, fontSize: 13 }}
                value={routerStep.prompt_template}
                onChange={(e) => onChange({ ...routerStep, prompt_template: e.target.value })}
              />
            </div>

            <div className="field">
              <div className="field-label">
                <span>Classifier Routes</span>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() =>
                    onChange({
                      ...routerStep,
                      classifier_routes: [
                        ...routerStep.classifier_routes,
                        {
                          label: `route_${routerStep.classifier_routes.length + 1}`,
                          description: "Describe when to select this route",
                          target_step_id: otherSteps[0]?.id ?? null,
                        },
                      ],
                    })
                  }
                >
                  <Plus size={13} />
                  Add Route
                </button>
              </div>

              <div className="wf-route-list">
                {routerStep.classifier_routes.map((route, idx) => (
                  <div className="wf-route-card" key={`${route.label}-${idx}`}>
                    <div className="wf-classifier-grid">
                      <input
                        className="text-input mono"
                        value={route.label}
                        onChange={(e) => updateClassifierRoute(idx, { label: e.target.value })}
                        placeholder="route_label"
                      />
                      <input
                        className="text-input"
                        value={route.description}
                        onChange={(e) =>
                          updateClassifierRoute(idx, { description: e.target.value })
                        }
                        placeholder="When should the LLM pick this route?"
                      />
                      <select
                        className="select-input"
                        value={route.target_step_id ?? ""}
                        onChange={(e) =>
                          updateClassifierRoute(idx, {
                            target_step_id: e.target.value ? e.target.value : null,
                          })
                        }
                      >
                        <option value="">End workflow</option>
                        {allSteps.map((target) => (
                          <option key={target.id} value={target.id}>
                            {target.name} ({target.id})
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        title="Remove route"
                        onClick={() =>
                          onChange({
                            ...routerStep,
                            classifier_routes: routerStep.classifier_routes.filter(
                              (_, i) => i !== idx
                            ),
                          })
                        }
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}

        <div className="field">
          <label className="field-label" htmlFor={`router-default-${routerStep.id}`}>
            Default Fallback Target
          </label>
          <select
            id={`router-default-${routerStep.id}`}
            className="select-input"
            value={routerStep.default_target_step_id ?? ""}
            onChange={(e) =>
              onChange({
                ...routerStep,
                default_target_step_id: e.target.value ? e.target.value : null,
              })
            }
          >
            <option value="">End workflow</option>
            {allSteps.map((target) => (
              <option key={target.id} value={target.id}>
                {target.name} ({target.id})
              </option>
            ))}
          </select>
        </div>
      </>
    );
  }

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3 className="panel-title">Step Configuration</h3>
          <span className="mono" style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
            id: {step.id} · type: {step.type}
          </span>
        </div>

        <button
          type="button"
          className="btn btn-danger btn-sm"
          onClick={onDelete}
          disabled={!canDelete}
          title={canDelete ? "Remove step" : "Workflow must have at least one step"}
        >
          <Trash2 size={13} />
          Remove Step
        </button>
      </div>

      <div className="panel-body">
        <div className="field">
          <label className="field-label" htmlFor={`step-name-${step.id}`}>
            Step Name
          </label>
          <input
            id={`step-name-${step.id}`}
            className="text-input"
            value={step.name}
            onChange={(e) => onChange({ ...step, name: e.target.value })}
          />
        </div>

        {step.type === "agent" && renderAgentFields(step)}
        {step.type === "rag_search" && renderRagSearchFields(step)}
        {step.type === "rag_ingest" && renderRagIngestFields(step)}
        {step.type === "transform" && renderTransformFields(step)}
        {step.type === "router" && renderRouterFields(step)}
      </div>
    </div>
  );
}
