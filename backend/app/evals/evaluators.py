from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic_ai.models import Model
from pydantic_evals.evaluators import (
    Contains,
    EqualsExpected,
    EvaluationReason,
    Evaluator,
    EvaluatorContext,
    HasMatchingSpan,
    IsInstance,
    LLMJudge,
    MaxDuration,
)
from pydantic_evals.otel import SpanQuery

from app.config import settings
from app.evals.schemas import EvalEvaluatorSpec

ModelResolver = Callable[[str], Model | str]


@dataclass
class MaxCostUsd(Evaluator[Any, Any, Any]):
    """Custom pydantic-evals evaluator enforcing a per-case USD cost budget."""

    max_cost_usd: float
    evaluation_name: str = "MaxCostUsd"

    def evaluate(self, ctx: EvaluatorContext[Any, Any, Any]) -> dict[str, EvaluationReason]:
        actual = float(ctx.metrics.get("cost_usd", 0.0) or 0.0)
        passed = actual <= self.max_cost_usd
        return {
            self.evaluation_name: EvaluationReason(
                value=passed,
                reason=f"cost=${actual:.6f} <= budget=${self.max_cost_usd:.6f}"
                if passed
                else f"cost=${actual:.6f} exceeded budget=${self.max_cost_usd:.6f}",
            )
        }


@dataclass
class RagContextContains(Evaluator[Any, Any, Any]):
    """Custom pydantic-evals evaluator checking retrieved RAG context or output text."""

    value: str
    case_sensitive: bool = False
    evaluation_name: str = "RagContextContains"

    def evaluate(self, ctx: EvaluatorContext[Any, Any, Any]) -> dict[str, EvaluationReason]:
        haystack = ""
        out = ctx.output
        if isinstance(out, dict):
            if "context_text" in out:
                haystack = str(out["context_text"])
            elif "matches" in out:
                haystack = json.dumps(out["matches"], default=str)
            else:
                haystack = json.dumps(out, default=str)
        elif out is not None:
            haystack = str(out)

        needle = self.value
        if not self.case_sensitive:
            found = needle.lower() in haystack.lower()
        else:
            found = needle in haystack

        return {
            self.evaluation_name: EvaluationReason(
                value=found,
                reason=f"Found '{self.value}' in retrieved context"
                if found
                else f"Missing '{self.value}' in retrieved context",
            )
        }


def build_evaluator(
    spec: EvalEvaluatorSpec,
    *,
    model_resolver: ModelResolver | None = None,
    default_judge_model: str | None = None,
) -> Evaluator[Any, Any, Any]:
    """Convert a serializable EvalEvaluatorSpec into a pydantic_evals Evaluator."""
    kind = spec.kind
    if kind == "equals_expected":
        return EqualsExpected(evaluation_name=spec.name)

    if kind == "contains":
        return Contains(
            value=spec.value or "",
            case_sensitive=spec.case_sensitive,
            as_strings=True,
            evaluation_name=spec.name,
        )

    if kind == "is_instance":
        return IsInstance(
            type_name=spec.value or "str",
            evaluation_name=spec.name,
        )

    if kind == "max_duration":
        return MaxDuration(seconds=float(spec.max_seconds or 5.0))

    if kind == "max_cost_usd":
        return MaxCostUsd(
            max_cost_usd=float(spec.max_cost_usd if spec.max_cost_usd is not None else 0.05),
            evaluation_name=spec.name or "MaxCostUsd",
        )

    if kind == "has_matching_span":
        return HasMatchingSpan(
            query=SpanQuery(name_contains=spec.value or ""),
            evaluation_name=spec.name,
        )

    if kind == "rag_context_contains":
        return RagContextContains(
            value=spec.value or "",
            case_sensitive=spec.case_sensitive,
            evaluation_name=spec.name or "RagContextContains",
        )

    if kind == "llm_judge":
        model_id = (spec.model or default_judge_model or settings.default_llm_model).strip()
        resolved_model: Model | str = (
            model_resolver(model_id) if model_resolver is not None else model_id
        )
        return LLMJudge(
            rubric=spec.rubric or "The output accurately and concisely answers the input.",
            model=resolved_model,
            include_input=spec.include_input,
            include_expected_output=spec.include_expected_output,
        )

    raise ValueError(f"Unsupported evaluator kind '{kind}'.")
