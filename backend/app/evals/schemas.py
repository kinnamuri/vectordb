from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models import SearchMatch

EvalTargetType = Literal["rag_search", "workflow"]
EvalEvaluatorKind = Literal[
    "equals_expected",
    "contains",
    "is_instance",
    "max_duration",
    "max_cost_usd",
    "has_matching_span",
    "rag_context_contains",
    "llm_judge",
]


class EvalEvaluatorSpec(BaseModel):
    """Serializable specification mapped to a pydantic-evals Evaluator."""

    kind: EvalEvaluatorKind
    name: str | None = None
    value: str | None = None
    case_sensitive: bool = False
    max_seconds: float | None = Field(default=None, gt=0.0)
    max_cost_usd: float | None = Field(default=None, ge=0.0)
    rubric: str | None = None
    model: str | None = None
    include_input: bool = True
    include_expected_output: bool = False


class EvalCaseSpec(BaseModel):
    """Serializable test case mapped to a pydantic_evals.Case."""

    name: str = Field(..., min_length=1, max_length=120)
    inputs: str = Field(..., min_length=1)
    expected_output: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    evaluators: list[EvalEvaluatorSpec] = Field(default_factory=list)


class EvalDatasetPayload(BaseModel):
    """Validated payload for creating or updating an evaluation dataset."""

    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    target_type: EvalTargetType = "rag_search"
    workflow_id: str | None = None
    collection_name: str | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    evaluators: list[EvalEvaluatorSpec] = Field(default_factory=list)
    cases: list[EvalCaseSpec] = Field(..., min_length=1)


class EvalDatasetRecord(EvalDatasetPayload):
    """Persisted evaluation dataset."""

    id: str
    created_at: str
    updated_at: str


class EvalDatasetSummary(BaseModel):
    """Lightweight summary of an evaluation dataset."""

    id: str
    name: str
    description: str
    target_type: EvalTargetType
    workflow_id: str | None = None
    collection_name: str | None = None
    case_count: int
    evaluator_count: int
    created_at: str
    updated_at: str


class EvalTemplate(BaseModel):
    """Built-in starter evaluation dataset template."""

    template_id: str
    name: str
    description: str
    category: str
    dataset: EvalDatasetPayload


class EvalAssertionResult(BaseModel):
    """Single evaluator assertion outcome for an eval case."""

    name: str
    passed: bool
    reason: str | None = None


class EvalCaseResult(BaseModel):
    """Recorded execution & evaluation outcome for a single Case."""

    case_name: str
    inputs: str
    expected_output: Any = None
    output: Any = None
    assertions: list[EvalAssertionResult] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    passed: bool = True
    duration_ms: float = 0.0
    cost_usd: float = 0.0
    trace_id: str | None = None
    error: str | None = None


class EvalRunRequest(BaseModel):
    """Optional runtime overrides when executing an evaluation dataset."""

    workflow_id: str | None = None
    collection_name: str | None = None
    judge_model: str | None = None


class RagEvalOutput(BaseModel):
    """Structured output returned by the rag_search evaluation task."""

    collection_name: str
    match_count: int
    context_text: str
    matches: list[SearchMatch] = Field(default_factory=list)


class EvalRunRecord(BaseModel):
    """Persisted EvaluationReport summary and per-case results."""

    id: str
    dataset_id: str
    dataset_name: str
    target_type: EvalTargetType
    workflow_id: str | None = None
    collection_name: str | None = None
    status: Literal["completed", "failed"]
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_duration_ms: float
    total_cost_usd: float
    case_results: list[EvalCaseResult] = Field(default_factory=list)
    trace_id: str | None = None
    started_at: str
    completed_at: str
    duration_ms: int
    error: str | None = None
