from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from opentelemetry import trace as otel_trace
from opentelemetry.trace import Status, StatusCode
from pydantic_ai.models import Model
from pydantic_evals import Case, Dataset
from pydantic_evals.dataset import increment_eval_metric

from app.config import settings
from app.db import ChromaStore
from app.embeddings import (
    EmbedderResolver,
    EmbeddingProvider,
    resolve_collection_embedder,
    resolve_embedding_provider,
)
from app.evals.evaluators import build_evaluator
from app.evals.schemas import (
    EvalAssertionResult,
    EvalCaseResult,
    EvalDatasetRecord,
    EvalRunRecord,
    EvalRunRequest,
    RagEvalOutput,
)
from app.evals.store import EvalStore
from app.observability import (
    ObservabilityRuntime,
    TelemetryStore,
    UsageEventInput,
    estimate_approx_tokens,
    estimate_embedding_cost,
    get_current_trace_context,
)
from app.workflows import WorkflowStore, execute_workflow

ModelResolver = Callable[[str], Model | str]

logger = logging.getLogger("app.evals")
_tracer = otel_trace.get_tracer("vectorvault.evals")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


async def run_eval_dataset(
    *,
    dataset_record: EvalDatasetRecord,
    request: EvalRunRequest,
    eval_store: EvalStore,
    workflow_store: WorkflowStore,
    chroma_store: ChromaStore,
    embedder: EmbeddingProvider,
    model_resolver: ModelResolver,
    telemetry_store: TelemetryStore,
    observability: ObservabilityRuntime,
    embedder_resolver: EmbedderResolver = resolve_embedding_provider,
) -> EvalRunRecord:
    """Execute a saved EvalDatasetRecord using pydantic-evals and persist the report."""
    run_id = uuid4().hex[:12]
    started_at = _utc_now_iso()
    started_perf = time.perf_counter()

    target_collection = (
        (request.collection_name or "").strip()
        or (dataset_record.collection_name or "").strip()
        or settings.default_collection
    )
    target_workflow_id = (
        (request.workflow_id or "").strip() or (dataset_record.workflow_id or "").strip() or None
    )
    judge_model = (request.judge_model or "").strip() or settings.default_llm_model

    workflow_def = None
    if dataset_record.target_type == "workflow":
        if not target_workflow_id:
            raise ValueError("Dataset target_type='workflow' requires a workflow_id.")
        workflow_def = workflow_store.get_workflow(target_workflow_id)

    dataset_evaluators = [
        build_evaluator(
            spec,
            model_resolver=model_resolver,
            default_judge_model=judge_model,
        )
        for spec in dataset_record.evaluators
    ]

    cases = [
        Case(
            name=c.name,
            inputs=c.inputs,
            expected_output=c.expected_output,
            metadata=c.metadata or None,
            evaluators=tuple(
                build_evaluator(
                    spec,
                    model_resolver=model_resolver,
                    default_judge_model=judge_model,
                )
                for spec in c.evaluators
            ),
        )
        for c in dataset_record.cases
    ]

    pydantic_dataset = Dataset(
        name=dataset_record.name,
        cases=cases,
        evaluators=dataset_evaluators,
    )

    case_costs: dict[str, float] = {}
    case_traces: dict[str, str] = {}

    async def _eval_task(case_input: str) -> Any:
        trace_id, _ = get_current_trace_context()
        if dataset_record.target_type == "rag_search":
            active_embedder = resolve_collection_embedder(
                target_collection,
                chroma_store,
                embedder,
                embedder_resolver=embedder_resolver,
            )
            approx_tok = estimate_approx_tokens([case_input])
            emb_cost = estimate_embedding_cost(
                active_embedder.provider_name, active_embedder.model_id, approx_tok
            )
            with _tracer.start_as_current_span(
                "embeddings.embed_query",
                attributes={
                    "embedding.provider": active_embedder.provider_name,
                    "embedding.model": active_embedder.model_id,
                },
            ):
                query_vec = active_embedder.embed_query(case_input)

            with _tracer.start_as_current_span(
                "chroma.query",
                attributes={
                    "chroma.collection": target_collection,
                    "chroma.top_k": dataset_record.top_k,
                },
            ) as q_span:
                matches = chroma_store.query(
                    collection_name=target_collection,
                    query_embedding=query_vec,
                    embedding_model=active_embedder.model_id,
                    embedding_provider=active_embedder.provider_name,
                    top_k=dataset_record.top_k,
                )
                q_span.set_attribute("chroma.match_count", len(matches))

            increment_eval_metric("cost_usd", emb_cost.total_cost_usd)
            case_costs[case_input] = emb_cost.total_cost_usd
            if trace_id:
                case_traces[case_input] = trace_id
            return RagEvalOutput(
                collection_name=target_collection,
                match_count=len(matches),
                context_text="\n\n".join(m.text for m in matches),
                matches=matches,
            ).model_dump()

        assert workflow_def is not None
        wf_run = await execute_workflow(
            definition=workflow_def,
            input_text=case_input,
            collection_name=target_collection,
            workflow_store=workflow_store,
            chroma_store=chroma_store,
            embedder=embedder,
            embedder_resolver=embedder_resolver,
            model_resolver=model_resolver,
            telemetry_store=telemetry_store,
            observability=observability,
        )
        increment_eval_metric("cost_usd", wf_run.total_cost_usd)
        case_costs[case_input] = wf_run.total_cost_usd
        if wf_run.trace_id:
            case_traces[case_input] = wf_run.trace_id
        elif trace_id:
            case_traces[case_input] = trace_id
        if wf_run.status == "failed":
            raise RuntimeError(wf_run.error or "Workflow execution failed.")
        return wf_run.final_output

    with _tracer.start_as_current_span(
        f"eval.run:{dataset_record.name}",
        attributes={
            "eval.dataset_id": dataset_record.id,
            "eval.dataset_name": dataset_record.name,
            "eval.target_type": dataset_record.target_type,
        },
    ) as eval_span:
        eval_trace_id, eval_span_id = get_current_trace_context()
        try:
            report = await pydantic_dataset.evaluate(_eval_task, progress=False, max_concurrency=1)

            case_results: list[EvalCaseResult] = []
            for rep_case in report.cases:
                assertions: list[EvalAssertionResult] = []
                for a_name, a_res in rep_case.assertions.items():
                    assertions.append(
                        EvalAssertionResult(
                            name=a_name,
                            passed=bool(a_res.value),
                            reason=a_res.reason,
                        )
                    )
                for ev_fail in rep_case.evaluator_failures:
                    assertions.append(
                        EvalAssertionResult(
                            name=ev_fail.name,
                            passed=False,
                            reason=ev_fail.error_message,
                        )
                    )
                scores = {k: float(v.value) for k, v in rep_case.scores.items()}
                all_passed = all(a.passed for a in assertions) if assertions else True
                dur_ms = round(float(rep_case.total_duration) * 1000.0, 2)
                cost = float(
                    rep_case.metrics.get("cost_usd", case_costs.get(str(rep_case.inputs), 0.0))
                )
                case_results.append(
                    EvalCaseResult(
                        case_name=rep_case.name or "case",
                        inputs=str(rep_case.inputs),
                        expected_output=rep_case.expected_output,
                        output=rep_case.output,
                        assertions=assertions,
                        scores=scores,
                        passed=all_passed,
                        duration_ms=dur_ms,
                        cost_usd=round(cost, 8),
                        trace_id=rep_case.trace_id or case_traces.get(str(rep_case.inputs)),
                    )
                )

            for fail in report.failures:
                case_results.append(
                    EvalCaseResult(
                        case_name=fail.name or "case",
                        inputs=str(fail.inputs),
                        expected_output=fail.expected_output,
                        output=None,
                        assertions=[],
                        scores={},
                        passed=False,
                        duration_ms=0.0,
                        cost_usd=round(case_costs.get(str(fail.inputs), 0.0), 8),
                        trace_id=fail.trace_id or case_traces.get(str(fail.inputs)),
                        error=fail.error_message,
                    )
                )

            total_cases = len(case_results)
            passed_cases = sum(1 for c in case_results if c.passed)
            pass_rate = round((passed_cases / total_cases) * 100.0, 2) if total_cases else 0.0
            avg_dur = (
                round(sum(c.duration_ms for c in case_results) / total_cases, 2)
                if total_cases
                else 0.0
            )
            total_cost = round(sum(c.cost_usd for c in case_results), 8)
            duration_ms = int((time.perf_counter() - started_perf) * 1000)

            record = EvalRunRecord(
                id=run_id,
                dataset_id=dataset_record.id,
                dataset_name=dataset_record.name,
                target_type=dataset_record.target_type,
                workflow_id=target_workflow_id,
                collection_name=target_collection,
                status="completed",
                total_cases=total_cases,
                passed_cases=passed_cases,
                pass_rate=pass_rate,
                avg_duration_ms=avg_dur,
                total_cost_usd=total_cost,
                case_results=case_results,
                trace_id=eval_trace_id,
                started_at=started_at,
                completed_at=_utc_now_iso(),
                duration_ms=duration_ms,
            )
            eval_store.save_run(record)
            telemetry_store.record_usage(
                UsageEventInput(
                    trace_id=eval_trace_id,
                    span_id=eval_span_id,
                    operation="eval_run",
                    category="eval",
                    collection_name=target_collection,
                    workflow_id=target_workflow_id,
                    cost_usd=total_cost,
                    latency_ms=float(duration_ms),
                    status="ok",
                ),
                is_billed=False,
            )
            logger.info(
                "Eval '%s' completed: %d/%d passed (%.1f%%) in %d ms",
                dataset_record.name,
                passed_cases,
                total_cases,
                pass_rate,
                duration_ms,
                extra={
                    "dataset_id": dataset_record.id,
                    "eval_run_id": run_id,
                    "pass_rate": pass_rate,
                    "duration_ms": duration_ms,
                },
            )
            return record
        except Exception as exc:
            duration_ms = int((time.perf_counter() - started_perf) * 1000)
            eval_span.record_exception(exc)
            eval_span.set_status(Status(StatusCode.ERROR, str(exc)))
            failed = EvalRunRecord(
                id=run_id,
                dataset_id=dataset_record.id,
                dataset_name=dataset_record.name,
                target_type=dataset_record.target_type,
                workflow_id=target_workflow_id,
                collection_name=target_collection,
                status="failed",
                total_cases=len(dataset_record.cases),
                passed_cases=0,
                pass_rate=0.0,
                avg_duration_ms=0.0,
                total_cost_usd=0.0,
                case_results=[],
                trace_id=eval_trace_id,
                started_at=started_at,
                completed_at=_utc_now_iso(),
                duration_ms=duration_ms,
                error=str(exc),
            )
            eval_store.save_run(failed)
            logger.error("Eval '%s' failed: %s", dataset_record.name, str(exc))
            return failed
