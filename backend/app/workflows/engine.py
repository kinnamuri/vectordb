from __future__ import annotations

import logging
import re
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from opentelemetry import trace as otel_trace
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelSettings
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models import Model
from pydantic_ai.output import StructuredDict
from pydantic_graph import Graph, GraphBuilder, StepContext

from app.chunking import chunk_text
from app.db import ChromaStore
from app.embeddings import (
    EmbedderResolver,
    EmbeddingProvider,
    resolve_collection_embedder,
    resolve_embedding_provider,
)
from app.models import IngestChunkInput
from app.observability import (
    ObservabilityRuntime,
    SpanCategory,
    TelemetryStore,
    UsageEventInput,
    estimate_approx_tokens,
    estimate_embedding_cost,
    estimate_llm_cost,
    get_current_trace_context,
    parse_model_identifier,
)
from app.workflows.schemas import (
    AgentStep,
    RagIngestOutput,
    RagIngestStep,
    RagSearchOutput,
    RagSearchStep,
    RouterDecisionRecord,
    RouterStep,
    StepTrace,
    TransformStep,
    WorkflowDefinition,
    WorkflowRunRecord,
    WorkflowStep,
)
from app.workflows.store import WorkflowStore
from app.workflows.templating import (
    evaluate_condition,
    render_template,
    resolve_expr,
    stringify_value,
)

ModelResolver = Callable[[str], Model | str]
EventCallback = Callable[[dict[str, Any]], Awaitable[None]]

logger = logging.getLogger("app.workflows")
_tracer = otel_trace.get_tracer("vectorvault.workflows")


class WorkflowExecutionError(RuntimeError):
    """Raised when a workflow fails during graph execution."""


class WorkflowRunState(BaseModel):
    """Mutable Pydantic state carried across pydantic-graph step transitions."""

    input_text: str
    collection_name: str
    run_id: str = ""
    step_outputs: dict[str, Any] = Field(default_factory=dict)
    last_output: Any = None
    traces: list[StepTrace] = Field(default_factory=list)
    steps_executed: int = 0


class WorkflowDeps(BaseModel):
    """Runtime dependencies injected into pydantic-graph StepContext."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    definition: WorkflowDefinition
    store: ChromaStore
    embedder: EmbeddingProvider
    embedder_resolver: EmbedderResolver = resolve_embedding_provider
    model_resolver: ModelResolver
    emit_event: EventCallback | None = None
    telemetry_store: TelemetryStore | None = None
    observability: ObservabilityRuntime | None = None


class _RouteSignal(BaseModel):
    target_step_id: str | None = None
    route_label: str


class _ClassifierDecision(BaseModel):
    route_label: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _preview_text(value: Any, limit: int = 240) -> str:
    text = stringify_value(value).strip()
    if len(text) <= limit:
        return text
    return f"{text[: limit - 3]}..."


def _format_rag_context(matches: list[Any]) -> str:
    if not matches:
        return "No matching context found in collection."
    sections: list[str] = []
    for idx, match in enumerate(matches, start=1):
        meta = match.metadata or {}
        title = meta.get("title", "Untitled")
        chunk_idx = meta.get("chunk_index", 0)
        sections.append(
            f"[{idx}] Title: {title} | Chunk: {chunk_idx} | Score: {match.score}\n{match.text}"
        )
    return "\n\n---\n\n".join(sections)


def _extract_usage(usage_obj: Any) -> dict[str, int] | None:
    if usage_obj is None:
        return None
    return {
        "input_tokens": int(getattr(usage_obj, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage_obj, "output_tokens", 0) or 0),
        "requests": int(getattr(usage_obj, "requests", 0) or 0),
    }


def _agent_capabilities(deps: WorkflowDeps) -> list[Any] | None:
    if deps.observability is None:
        return None
    return [Instrumentation(deps.observability.instrumentation_settings)]


def _record_step_usage(
    deps: WorkflowDeps,
    state: WorkflowRunState,
    *,
    step_id: str,
    operation: str,
    category: SpanCategory,
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    latency_ms: float,
    collection_name: str | None = None,
    is_billed: bool = True,
    status: str = "ok",
    error: str | None = None,
) -> None:
    if deps.telemetry_store is None:
        return
    trace_id, span_id = get_current_trace_context()
    deps.telemetry_store.record_usage(
        UsageEventInput(
            trace_id=trace_id,
            span_id=span_id,
            operation=operation,
            category=category,
            provider=provider,
            model=model,
            collection_name=collection_name,
            workflow_id=deps.definition.id,
            workflow_name=deps.definition.name,
            run_id=state.run_id or None,
            step_id=step_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            status="error" if status == "error" else "ok",
            error=error,
        ),
        is_billed=is_billed,
    )


async def _emit(deps: WorkflowDeps, event_type: str, payload: dict[str, Any]) -> None:
    if deps.emit_event is not None:
        await deps.emit_event({"event": event_type, **payload})


async def _run_agent_step(
    step: AgentStep,
    state: WorkflowRunState,
    deps: WorkflowDeps,
) -> tuple[Any, dict[str, int] | None, str]:
    prompt = render_template(
        step.prompt_template,
        input_text=state.input_text,
        collection_name=state.collection_name,
        step_outputs=state.step_outputs,
        last_output=state.last_output,
    )
    model = deps.model_resolver(step.model)
    output_type: Any = (
        StructuredDict(step.output_schema, validate=True)
        if step.output_schema is not None
        else str
    )
    model_settings = (
        ModelSettings(temperature=step.temperature) if step.temperature is not None else None
    )

    agent: Agent[None, Any] = Agent(
        model=model,
        name=step.name,
        system_prompt=step.system_prompt,
        output_type=output_type,
        model_settings=model_settings,
        capabilities=_agent_capabilities(deps),
    )

    if step.enable_rag_tool:
        target_collection = step.rag_collection or state.collection_name

        @agent.tool_plain
        def search_collection(query: str, top_k: int = 5) -> list[dict[str, Any]]:
            """Search the VectorVault ChromaDB collection for relevant document chunks."""
            bounded_k = max(1, min(20, int(top_k)))
            active_embedder = resolve_collection_embedder(
                target_collection,
                deps.store,
                deps.embedder,
                embedder_resolver=deps.embedder_resolver,
            )
            approx_tok = estimate_approx_tokens([query])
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
                emb_t0 = time.perf_counter()
                query_vec = active_embedder.embed_query(query)
                emb_ms = round((time.perf_counter() - emb_t0) * 1000.0, 2)
                _record_step_usage(
                    deps,
                    state,
                    step_id=step.id,
                    operation="embedding",
                    category="embedding",
                    provider=active_embedder.provider_name,
                    model=active_embedder.model_id,
                    input_tokens=approx_tok,
                    output_tokens=0,
                    cost_usd=emb_cost.total_cost_usd,
                    latency_ms=emb_ms,
                    collection_name=target_collection,
                )

            with _tracer.start_as_current_span(
                "chroma.query",
                attributes={"chroma.collection": target_collection, "chroma.top_k": bounded_k},
            ):
                matches = deps.store.query(
                    collection_name=target_collection,
                    query_embedding=query_vec,
                    embedding_model=active_embedder.model_id,
                    embedding_provider=active_embedder.provider_name,
                    top_k=bounded_k,
                )
            return [m.model_dump() for m in matches]

    if deps.emit_event is not None and step.output_schema is None:
        async with agent.run_stream(prompt) as streamed:
            async for delta in streamed.stream_text(delta=True):
                if delta:
                    await _emit(deps, "token_delta", {"step_id": step.id, "delta": delta})
            output = await streamed.get_output()
            usage = _extract_usage(streamed.usage)
            return output, usage, _preview_text(prompt)

    result = await agent.run(prompt)
    usage = _extract_usage(result.usage)
    return result.output, usage, _preview_text(prompt)


async def _run_rag_search_step(
    step: RagSearchStep,
    state: WorkflowRunState,
    deps: WorkflowDeps,
) -> tuple[dict[str, Any], str]:
    query = render_template(
        step.query_template,
        input_text=state.input_text,
        collection_name=state.collection_name,
        step_outputs=state.step_outputs,
        last_output=state.last_output,
    )
    target_collection = step.collection_name or state.collection_name
    active_embedder = resolve_collection_embedder(
        target_collection,
        deps.store,
        deps.embedder,
        embedder_resolver=deps.embedder_resolver,
    )
    approx_tok = estimate_approx_tokens([query])
    emb_cost = estimate_embedding_cost(
        active_embedder.provider_name, active_embedder.model_id, approx_tok
    )

    with _tracer.start_as_current_span(
        "embeddings.embed_query",
        attributes={
            "embedding.provider": active_embedder.provider_name,
            "embedding.model": active_embedder.model_id,
            "embedding.approx_tokens": approx_tok,
        },
    ):
        emb_t0 = time.perf_counter()
        query_vec = active_embedder.embed_query(query)
        emb_ms = round((time.perf_counter() - emb_t0) * 1000.0, 2)
        _record_step_usage(
            deps,
            state,
            step_id=step.id,
            operation="embedding",
            category="embedding",
            provider=active_embedder.provider_name,
            model=active_embedder.model_id,
            input_tokens=approx_tok,
            output_tokens=0,
            cost_usd=emb_cost.total_cost_usd,
            latency_ms=emb_ms,
            collection_name=target_collection,
        )

    with _tracer.start_as_current_span(
        "chroma.query",
        attributes={"chroma.collection": target_collection, "chroma.top_k": step.top_k},
    ) as q_span:
        matches = deps.store.query(
            collection_name=target_collection,
            query_embedding=query_vec,
            embedding_model=active_embedder.model_id,
            embedding_provider=active_embedder.provider_name,
            top_k=step.top_k,
            doc_id_filter=step.doc_id_filter,
        )
        q_span.set_attribute("chroma.match_count", len(matches))

    output = RagSearchOutput(
        collection_name=target_collection,
        query=query,
        match_count=len(matches),
        context_text=_format_rag_context(matches),
        matches=matches,
    )
    return output.model_dump(), _preview_text(query)


async def _run_rag_ingest_step(
    step: RagIngestStep,
    state: WorkflowRunState,
    deps: WorkflowDeps,
) -> tuple[dict[str, Any], str]:
    title = render_template(
        step.title_template,
        input_text=state.input_text,
        collection_name=state.collection_name,
        step_outputs=state.step_outputs,
        last_output=state.last_output,
    ).strip() or "Workflow Output"
    content = render_template(
        step.content_template,
        input_text=state.input_text,
        collection_name=state.collection_name,
        step_outputs=state.step_outputs,
        last_output=state.last_output,
    )
    if not content.strip():
        raise WorkflowExecutionError(
            f"RAG ingest step '{step.id}' rendered empty content."
        )

    previews = chunk_text(
        text=content,
        strategy=step.chunk_strategy,
        chunk_size=step.chunk_size,
        chunk_overlap=step.chunk_overlap,
    )
    chunks = [IngestChunkInput(text=c.text, metadata=c.metadata) for c in previews]
    target_collection = step.collection_name or state.collection_name
    active_embedder = resolve_collection_embedder(
        target_collection,
        deps.store,
        deps.embedder,
        embedder_resolver=deps.embedder_resolver,
    )
    texts = [c.text for c in chunks]
    approx_tok = estimate_approx_tokens(texts)
    emb_cost = estimate_embedding_cost(
        active_embedder.provider_name, active_embedder.model_id, approx_tok
    )

    with _tracer.start_as_current_span(
        "embeddings.embed_documents",
        attributes={
            "embedding.provider": active_embedder.provider_name,
            "embedding.model": active_embedder.model_id,
            "embedding.chunk_count": len(texts),
        },
    ):
        emb_t0 = time.perf_counter()
        embeddings = active_embedder.embed_documents(texts)
        emb_ms = round((time.perf_counter() - emb_t0) * 1000.0, 2)
        _record_step_usage(
            deps,
            state,
            step_id=step.id,
            operation="embedding",
            category="embedding",
            provider=active_embedder.provider_name,
            model=active_embedder.model_id,
            input_tokens=approx_tok,
            output_tokens=0,
            cost_usd=emb_cost.total_cost_usd,
            latency_ms=emb_ms,
            collection_name=target_collection,
        )

    with _tracer.start_as_current_span(
        "chroma.upsert_document",
        attributes={"chroma.collection": target_collection, "chroma.chunk_count": len(chunks)},
    ):
        doc_id = deps.store.upsert_document(
            collection_name=target_collection,
            title=title,
            source_type="text",
            chunks=chunks,
            embeddings=embeddings,
            embedding_model=active_embedder.model_id,
            embedding_provider=active_embedder.provider_name,
            extra_metadata=step.extra_metadata,
        )

    output = RagIngestOutput(
        doc_id=doc_id,
        collection_name=target_collection,
        title=title,
        chunk_count=len(chunks),
    )
    return output.model_dump(), _preview_text(title)


async def _run_transform_step(
    step: TransformStep,
    state: WorkflowRunState,
) -> tuple[Any, str]:
    if step.operation == "template":
        rendered = render_template(
            step.template,
            input_text=state.input_text,
            collection_name=state.collection_name,
            step_outputs=state.step_outputs,
            last_output=state.last_output,
        )
        return rendered, _preview_text(step.template)

    source_val = resolve_expr(
        step.source_expr,
        input_text=state.input_text,
        collection_name=state.collection_name,
        step_outputs=state.step_outputs,
        last_output=state.last_output,
    )

    if step.operation == "extract_json_field":
        if not step.param.strip():
            return source_val, _preview_text(source_val)
        current = source_val
        for part in step.param.strip().split("."):
            if isinstance(current, dict):
                current = current.get(part)
            elif isinstance(current, list) and part.isdigit():
                idx = int(part)
                current = current[idx] if 0 <= idx < len(current) else None
            else:
                current = None
                break
        return current, _preview_text(source_val)

    if step.operation == "join_matches":
        separator = step.param or "\n\n---\n\n"
        if isinstance(source_val, dict) and "matches" in source_val:
            items = source_val["matches"]
        elif isinstance(source_val, list):
            items = source_val
        else:
            items = [source_val] if source_val is not None else []
        texts: list[str] = []
        for item in items:
            if isinstance(item, dict) and "text" in item:
                texts.append(str(item["text"]))
            else:
                texts.append(stringify_value(item))
        return separator.join(texts), _preview_text(source_val)

    if step.operation == "regex_extract":
        pattern = step.param
        text = stringify_value(source_val)
        if not pattern:
            return text, _preview_text(text)
        match = re.search(pattern, text)
        if not match:
            return "", _preview_text(text)
        extracted = match.group(1) if match.groups() else match.group(0)
        return extracted, _preview_text(text)

    raise WorkflowExecutionError(f"Unsupported transform operation '{step.operation}'.")


async def _run_router_step(
    step: RouterStep,
    state: WorkflowRunState,
    deps: WorkflowDeps,
) -> tuple[_RouteSignal, dict[str, int] | None, str]:
    if step.mode == "expression":
        for route in step.expression_routes:
            actual = resolve_expr(
                route.source_expr,
                input_text=state.input_text,
                collection_name=state.collection_name,
                step_outputs=state.step_outputs,
                last_output=state.last_output,
            )
            if evaluate_condition(actual, route.operator, route.value):
                return (
                    _RouteSignal(target_step_id=route.target_step_id, route_label=route.label),
                    None,
                    _preview_text(actual),
                )
        return (
            _RouteSignal(target_step_id=step.default_target_step_id, route_label="default"),
            None,
            "default fallback",
        )

    prompt = render_template(
        step.prompt_template,
        input_text=state.input_text,
        collection_name=state.collection_name,
        step_outputs=state.step_outputs,
        last_output=state.last_output,
    )
    route_descriptions = "\n".join(
        f"- {r.label}: {r.description}" for r in step.classifier_routes
    )
    model = deps.model_resolver(step.model)
    classifier_agent: Agent[None, _ClassifierDecision] = Agent(
        model=model,
        name=step.name,
        output_type=_ClassifierDecision,
        system_prompt=(
            "You are a workflow router. Choose the single best route_label from the allowed "
            "options below and return it in route_label.\n\nAllowed routes:\n"
            f"{route_descriptions}"
        ),
        capabilities=_agent_capabilities(deps),
    )
    result = await classifier_agent.run(prompt)
    chosen_label = result.output.route_label.strip()
    usage = _extract_usage(result.usage)

    route_map = {r.label: r.target_step_id for r in step.classifier_routes}
    if chosen_label in route_map:
        return (
            _RouteSignal(target_step_id=route_map[chosen_label], route_label=chosen_label),
            usage,
            _preview_text(prompt),
        )
    return (
        _RouteSignal(
            target_step_id=step.default_target_step_id,
            route_label=chosen_label or "default",
        ),
        usage,
        _preview_text(prompt),
    )


def _build_pydantic_graph(
    definition: WorkflowDefinition,
) -> Graph[WorkflowRunState, WorkflowDeps, str, Any]:
    """Compile a declarative WorkflowDefinition into an executable pydantic-graph Graph."""
    builder: GraphBuilder[WorkflowRunState, WorkflowDeps, str, Any] = GraphBuilder(
        name=f"workflow_{definition.id}",
        state_type=WorkflowRunState,
        deps_type=WorkflowDeps,
        input_type=str,
        output_type=object,
    )
    step_nodes: dict[str, Any] = {}

    for step in definition.steps:
        step_nodes[step.id] = _make_graph_step(builder, step)

    for step in definition.steps:
        node = step_nodes[step.id]
        if isinstance(step, RouterStep):
            targets: list[str | None] = [r.target_step_id for r in step.expression_routes]
            targets.extend(r.target_step_id for r in step.classifier_routes)
            targets.append(step.default_target_step_id)
            unique_targets = list(dict.fromkeys(targets))

            decision = builder.decision(node_id=f"{step.id}__decision")
            for target_id in unique_targets:
                if target_id is None:
                    decision = decision.branch(
                        builder.match(
                            _RouteSignal,
                            matches=lambda sig: sig.target_step_id is None,
                        ).to(builder.end_node)
                    )
                else:
                    decision = decision.branch(
                        builder.match(
                            _RouteSignal,
                            matches=lambda sig, expected=target_id: sig.target_step_id == expected,
                        ).to(step_nodes[target_id])
                    )
            builder.add(builder.edge_from(node).to(decision))
        else:
            if step.next_step_id is None:
                builder.add(builder.edge_from(node).to(builder.end_node))
            else:
                builder.add(builder.edge_from(node).to(step_nodes[step.next_step_id]))

    builder.add(builder.edge_from(builder.start_node).to(step_nodes[definition.entry_step_id]))
    return builder.build(validate_graph_structure=False)


def _step_model_id(step: WorkflowStep) -> str | None:
    if isinstance(step, AgentStep):
        return step.model
    if isinstance(step, RouterStep) and step.mode == "llm_classifier":
        return step.model
    return None


def _make_graph_step(
    builder: GraphBuilder[WorkflowRunState, WorkflowDeps, str, Any],
    step: WorkflowStep,
) -> Any:
    @builder.step(node_id=step.id, label=step.name)
    async def _execute_step(ctx: StepContext[WorkflowRunState, WorkflowDeps, object]) -> Any:
        state = ctx.state
        deps = ctx.deps

        if state.steps_executed >= deps.definition.max_steps:
            raise WorkflowExecutionError(
                f"Workflow exceeded maximum step limit ({deps.definition.max_steps})."
            )
        state.steps_executed += 1

        step_started_iso = _utc_now_iso()
        started_perf = time.perf_counter()
        await _emit(
            deps,
            "step_started",
            {
                "step_id": step.id,
                "step_name": step.name,
                "step_type": step.type,
                "step_index": state.steps_executed,
            },
        )

        usage: dict[str, int] | None = None
        route_label: str | None = None
        next_step_id: str | None = None
        input_preview = ""
        step_model = _step_model_id(step)
        cost_usd: float | None = None

        with _tracer.start_as_current_span(
            f"workflow.step.{step.type}",
            attributes={
                "workflow.id": deps.definition.id,
                "workflow.run_id": state.run_id,
                "workflow.step_id": step.id,
                "workflow.step_name": step.name,
                "workflow.step_type": step.type,
            },
        ) as span:
            _, step_span_id = get_current_trace_context()
            try:
                if isinstance(step, AgentStep):
                    output, usage, input_preview = await _run_agent_step(step, state, deps)
                    next_step_id = step.next_step_id
                    state.step_outputs[step.id] = output
                    state.last_output = output
                    trace_output = output
                    return_value: Any = output
                elif isinstance(step, RagSearchStep):
                    output, input_preview = await _run_rag_search_step(step, state, deps)
                    next_step_id = step.next_step_id
                    state.step_outputs[step.id] = output
                    state.last_output = output
                    trace_output = output
                    return_value = output
                elif isinstance(step, RagIngestStep):
                    output, input_preview = await _run_rag_ingest_step(step, state, deps)
                    next_step_id = step.next_step_id
                    state.step_outputs[step.id] = output
                    state.last_output = output
                    trace_output = output
                    return_value = output
                elif isinstance(step, TransformStep):
                    output, input_preview = await _run_transform_step(step, state)
                    next_step_id = step.next_step_id
                    state.step_outputs[step.id] = output
                    state.last_output = output
                    trace_output = output
                    return_value = output
                elif isinstance(step, RouterStep):
                    signal, usage, input_preview = await _run_router_step(step, state, deps)
                    route_label = signal.route_label
                    next_step_id = signal.target_step_id
                    router_record = RouterDecisionRecord(
                        route_label=signal.route_label,
                        target_step_id=signal.target_step_id,
                    ).model_dump()
                    state.step_outputs[step.id] = router_record
                    trace_output = router_record
                    return_value = signal
                else:
                    raise WorkflowExecutionError(f"Unknown step type '{step.type}'.")

                duration_ms = int((time.perf_counter() - started_perf) * 1000)
                if step_model and usage:
                    est = estimate_llm_cost(
                        step_model,
                        usage.get("input_tokens", 0),
                        usage.get("output_tokens", 0),
                    )
                    cost_usd = round(est.total_cost_usd, 8)
                    provider, model_name = parse_model_identifier(step_model)
                    op_name = "llm_agent" if isinstance(step, AgentStep) else "llm_classifier"
                    _record_step_usage(
                        deps,
                        state,
                        step_id=step.id,
                        operation=op_name,
                        category="llm",
                        provider=provider or est.provider,
                        model=model_name or step_model,
                        input_tokens=usage.get("input_tokens", 0),
                        output_tokens=usage.get("output_tokens", 0),
                        cost_usd=cost_usd,
                        latency_ms=float(duration_ms),
                    )
                    span.set_attribute("llm.cost_usd", cost_usd)
                    span.set_attribute("llm.model", step_model)

                trace = StepTrace(
                    step_id=step.id,
                    step_name=step.name,
                    step_type=step.type,
                    status="completed",
                    started_at=step_started_iso,
                    duration_ms=duration_ms,
                    input_preview=input_preview,
                    output=trace_output,
                    next_step_id=next_step_id,
                    route_label=route_label,
                    model=step_model,
                    usage=usage,
                    cost_usd=cost_usd,
                    span_id=step_span_id,
                )
                state.traces.append(trace)
                await _emit(deps, "step_completed", {"trace": trace.model_dump()})
                return return_value
            except Exception as exc:
                duration_ms = int((time.perf_counter() - started_perf) * 1000)
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                trace = StepTrace(
                    step_id=step.id,
                    step_name=step.name,
                    step_type=step.type,
                    status="failed",
                    started_at=step_started_iso,
                    duration_ms=duration_ms,
                    input_preview=input_preview,
                    output=None,
                    next_step_id=None,
                    route_label=route_label,
                    model=step_model,
                    usage=usage,
                    cost_usd=cost_usd,
                    span_id=step_span_id,
                    error=str(exc),
                )
                state.traces.append(trace)
                await _emit(deps, "step_completed", {"trace": trace.model_dump()})
                raise

    return _execute_step


async def execute_workflow(
    *,
    definition: WorkflowDefinition,
    input_text: str,
    collection_name: str,
    workflow_store: WorkflowStore,
    chroma_store: ChromaStore,
    embedder: EmbeddingProvider,
    model_resolver: ModelResolver,
    embedder_resolver: EmbedderResolver = resolve_embedding_provider,
    emit_event: EventCallback | None = None,
    telemetry_store: TelemetryStore | None = None,
    observability: ObservabilityRuntime | None = None,
) -> WorkflowRunRecord:
    """Execute a WorkflowDefinition via pydantic-graph and persist its run record."""
    with _tracer.start_as_current_span(
        f"workflow.run:{definition.name}",
        attributes={
            "workflow.id": definition.id,
            "workflow.name": definition.name,
            "workflow.collection": collection_name,
        },
    ) as run_span:
        trace_id, span_id = get_current_trace_context()
        run_record = workflow_store.create_run(
            workflow_id=definition.id,
            workflow_name=definition.name,
            input_text=input_text,
            collection_name=collection_name,
            trace_id=trace_id,
        )
        run_span.set_attribute("workflow.run_id", run_record.id)
        started_perf = time.perf_counter()
        state = WorkflowRunState(
            input_text=input_text,
            collection_name=collection_name,
            run_id=run_record.id,
        )
        deps = WorkflowDeps(
            definition=definition,
            store=chroma_store,
            embedder=embedder,
            embedder_resolver=embedder_resolver,
            model_resolver=model_resolver,
            emit_event=emit_event,
            telemetry_store=telemetry_store,
            observability=observability,
        )

        await _emit(
            deps,
            "run_started",
            {
                "run_id": run_record.id,
                "workflow_id": definition.id,
                "started_at": run_record.started_at,
                "trace_id": trace_id,
            },
        )

        try:
            graph = _build_pydantic_graph(definition)
            async with graph.iter(state=state, deps=deps, inputs=input_text) as graph_run:
                async for _event in graph_run:
                    pass

            duration_ms = int((time.perf_counter() - started_perf) * 1000)
            final_output = state.last_output
            completed = workflow_store.finalize_run(
                run_id=run_record.id,
                status="completed",
                final_output=final_output,
                step_traces=state.traces,
                error=None,
                duration_ms=duration_ms,
                trace_id=trace_id,
            )
            run_span.set_attribute("workflow.total_cost_usd", completed.total_cost_usd)
            run_span.set_attribute("workflow.total_input_tokens", completed.total_input_tokens)
            run_span.set_attribute("workflow.total_output_tokens", completed.total_output_tokens)
            if telemetry_store is not None:
                telemetry_store.record_usage(
                    UsageEventInput(
                        trace_id=trace_id,
                        span_id=span_id,
                        operation="workflow_run",
                        category="workflow",
                        collection_name=collection_name,
                        workflow_id=definition.id,
                        workflow_name=definition.name,
                        run_id=completed.id,
                        input_tokens=completed.total_input_tokens,
                        output_tokens=completed.total_output_tokens,
                        total_tokens=completed.total_input_tokens + completed.total_output_tokens,
                        cost_usd=completed.total_cost_usd,
                        latency_ms=float(duration_ms),
                        status="ok",
                    ),
                    is_billed=False,
                )
            logger.info(
                "Workflow '%s' run %s completed in %d ms ($%.6f)",
                definition.name,
                completed.id,
                duration_ms,
                completed.total_cost_usd,
                extra={
                    "workflow_id": definition.id,
                    "run_id": completed.id,
                    "duration_ms": duration_ms,
                    "cost_usd": completed.total_cost_usd,
                },
            )
            await _emit(deps, "run_completed", {"run": completed.model_dump()})
            return completed
        except Exception as exc:
            duration_ms = int((time.perf_counter() - started_perf) * 1000)
            run_span.record_exception(exc)
            run_span.set_status(Status(StatusCode.ERROR, str(exc)))
            failed = workflow_store.finalize_run(
                run_id=run_record.id,
                status="failed",
                final_output=state.last_output,
                step_traces=state.traces,
                error=str(exc),
                duration_ms=duration_ms,
                trace_id=trace_id,
            )
            if telemetry_store is not None:
                telemetry_store.record_usage(
                    UsageEventInput(
                        trace_id=trace_id,
                        span_id=span_id,
                        operation="workflow_run",
                        category="workflow",
                        collection_name=collection_name,
                        workflow_id=definition.id,
                        workflow_name=definition.name,
                        run_id=failed.id,
                        input_tokens=failed.total_input_tokens,
                        output_tokens=failed.total_output_tokens,
                        total_tokens=failed.total_input_tokens + failed.total_output_tokens,
                        cost_usd=failed.total_cost_usd,
                        latency_ms=float(duration_ms),
                        status="error",
                        error=str(exc),
                    ),
                    is_billed=False,
                )
            logger.error(
                "Workflow '%s' run %s failed after %d ms: %s",
                definition.name,
                failed.id,
                duration_ms,
                str(exc),
                extra={
                    "workflow_id": definition.id,
                    "run_id": failed.id,
                    "duration_ms": duration_ms,
                },
            )
            await _emit(
                deps,
                "run_failed",
                {
                    "run_id": run_record.id,
                    "error": str(exc),
                    "run": failed.model_dump(),
                },
            )
            return failed
