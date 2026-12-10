from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.models import ChunkStrategy, MetadataValue, SearchMatch

TransformOperation = Literal["template", "extract_json_field", "join_matches", "regex_extract"]
RouteOperator = Literal[
    "equals",
    "not_equals",
    "contains",
    "gt",
    "gte",
    "lt",
    "lte",
    "is_empty",
    "not_empty",
]
RunStatus = Literal["running", "completed", "failed"]


class _BaseStep(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=120)

    @field_validator("id")
    @classmethod
    def validate_step_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not all(ch.isalnum() or ch in "-_" for ch in cleaned):
            raise ValueError("Step ID must contain only letters, numbers, '-' or '_'.")
        return cleaned


class AgentStep(_BaseStep):
    """LLM agent step powered by PydanticAI."""

    type: Literal["agent"] = "agent"
    model: str = Field(default="openai:gpt-4o-mini", min_length=1, max_length=120)
    system_prompt: str = "You are a helpful AI assistant."
    prompt_template: str = Field(default="{input}", min_length=1)
    output_schema: dict[str, Any] | None = None
    enable_rag_tool: bool = False
    rag_collection: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    next_step_id: str | None = None


class RagSearchStep(_BaseStep):
    """Semantic search step against a ChromaDB collection."""

    type: Literal["rag_search"] = "rag_search"
    collection_name: str | None = None
    query_template: str = Field(default="{input}", min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    doc_id_filter: str | None = None
    next_step_id: str | None = None


class RagIngestStep(_BaseStep):
    """Chunk and persist content back into a ChromaDB collection."""

    type: Literal["rag_ingest"] = "rag_ingest"
    collection_name: str | None = None
    title_template: str = Field(default="Workflow Output", min_length=1)
    content_template: str = Field(default="{last_output}", min_length=1)
    chunk_strategy: ChunkStrategy = "recursive"
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    extra_metadata: dict[str, MetadataValue] = Field(default_factory=dict)
    next_step_id: str | None = None

    @model_validator(mode="after")
    def validate_chunk_bounds(self) -> "RagIngestStep":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        return self


class TransformStep(_BaseStep):
    """Deterministic non-LLM data formatting or extraction step."""

    type: Literal["transform"] = "transform"
    operation: TransformOperation = "template"
    template: str = "{last_output}"
    source_expr: str = "last_output"
    param: str = ""
    next_step_id: str | None = None


class ExpressionRoute(BaseModel):
    """Deterministic conditional branch rule."""

    label: str = Field(..., min_length=1, max_length=64)
    source_expr: str = Field(..., min_length=1)
    operator: RouteOperator = "equals"
    value: str | int | float | bool | None = None
    target_step_id: str | None = None


class ClassifierRoute(BaseModel):
    """LLM-classified branch choice."""

    label: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., min_length=1, max_length=300)
    target_step_id: str | None = None


class RouterStep(_BaseStep):
    """Conditional branching node compiled to a pydantic-graph Decision."""

    type: Literal["router"] = "router"
    mode: Literal["expression", "llm_classifier"] = "expression"
    expression_routes: list[ExpressionRoute] = Field(default_factory=list)
    classifier_routes: list[ClassifierRoute] = Field(default_factory=list)
    model: str = Field(default="openai:gpt-4o-mini", min_length=1, max_length=120)
    prompt_template: str = "{input}"
    default_target_step_id: str | None = None

    @model_validator(mode="after")
    def validate_router_routes(self) -> "RouterStep":
        if self.mode == "llm_classifier" and not self.classifier_routes:
            raise ValueError("llm_classifier router requires at least one classifier route.")
        labels = [r.label for r in self.classifier_routes]
        if len(labels) != len(set(labels)):
            raise ValueError("Classifier route labels must be unique.")
        return self


WorkflowStep = Annotated[
    AgentStep | RagSearchStep | RagIngestStep | TransformStep | RouterStep,
    Field(discriminator="type"),
]


class WorkflowDefinitionPayload(BaseModel):
    """Validated custom workflow definition shared by create/update/stored models."""

    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    entry_step_id: str = ""
    max_steps: int = Field(default=25, ge=1, le=100)
    steps: list[WorkflowStep] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_graph_integrity(self) -> "WorkflowDefinitionPayload":
        step_ids = [step.id for step in self.steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("Step IDs within a workflow must be unique.")

        valid_ids = set(step_ids)
        if not self.entry_step_id.strip():
            self.entry_step_id = step_ids[0]
        elif self.entry_step_id not in valid_ids:
            raise ValueError(f"entry_step_id '{self.entry_step_id}' does not match any step.")

        for step in self.steps:
            if isinstance(step, RouterStep):
                for route in step.expression_routes:
                    if route.target_step_id is not None and route.target_step_id not in valid_ids:
                        raise ValueError(
                            f"Router '{step.id}' references unknown target "
                            f"'{route.target_step_id}'."
                        )
                for route in step.classifier_routes:
                    if route.target_step_id is not None and route.target_step_id not in valid_ids:
                        raise ValueError(
                            f"Router '{step.id}' references unknown target "
                            f"'{route.target_step_id}'."
                        )
                if (
                    step.default_target_step_id is not None
                    and step.default_target_step_id not in valid_ids
                ):
                    raise ValueError(
                        f"Router '{step.id}' default target "
                        f"'{step.default_target_step_id}' is unknown."
                    )
            else:
                if step.next_step_id is not None and step.next_step_id not in valid_ids:
                    raise ValueError(
                        f"Step '{step.id}' references unknown next_step_id '{step.next_step_id}'."
                    )
        return self


class WorkflowDefinition(WorkflowDefinitionPayload):
    """Persisted custom workflow definition."""

    id: str
    created_at: str
    updated_at: str


class WorkflowSummary(BaseModel):
    """Lightweight workflow summary for list views."""

    id: str
    name: str
    description: str
    step_count: int
    entry_step_id: str
    created_at: str
    updated_at: str


class WorkflowTemplate(BaseModel):
    """Built-in starter workflow template."""

    template_id: str
    name: str
    description: str
    category: str
    definition: WorkflowDefinitionPayload


class ProviderCatalogEntry(BaseModel):
    """Internal catalog metadata describing an LLM provider."""

    label: str
    env_var: str
    suggested_models: list[str]


class ProviderStatus(BaseModel):
    """LLM provider availability and suggested models."""

    provider: Literal["openai", "anthropic", "google"]
    label: str
    configured: bool
    env_var: str
    suggested_models: list[str]


class RagSearchOutput(BaseModel):
    """Structured output returned by a RAG search workflow step."""

    collection_name: str
    query: str
    match_count: int
    context_text: str
    matches: list[SearchMatch] = Field(default_factory=list)


class RagIngestOutput(BaseModel):
    """Structured output returned by a RAG ingest workflow step."""

    doc_id: str
    collection_name: str
    title: str
    chunk_count: int


class RouterDecisionRecord(BaseModel):
    """Structured trace output recorded by a router step."""

    route_label: str
    target_step_id: str | None = None


class StepTrace(BaseModel):
    """Execution trace recorded for a single step during a workflow run."""

    step_id: str
    step_name: str
    step_type: str
    status: Literal["completed", "failed"]
    started_at: str
    duration_ms: int
    input_preview: str = ""
    output: Any = None
    next_step_id: str | None = None
    route_label: str | None = None
    model: str | None = None
    usage: dict[str, int] | None = None
    cost_usd: float | None = None
    span_id: str | None = None
    error: str | None = None


class WorkflowRunRequest(BaseModel):
    """Request payload for running a workflow."""

    input_text: str = Field(..., min_length=1)
    collection_name: str | None = None


class WorkflowRunRecord(BaseModel):
    """Persisted record of a workflow execution."""

    id: str
    workflow_id: str
    workflow_name: str
    status: RunStatus
    input_text: str
    collection_name: str
    final_output: Any = None
    step_traces: list[StepTrace] = Field(default_factory=list)
    trace_id: str | None = None
    total_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    error: str | None = None
    started_at: str
    completed_at: str | None = None
    duration_ms: int | None = None
