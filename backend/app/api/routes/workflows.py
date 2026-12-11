import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic_ai.models import Model

from app.config import settings
from app.db import ChromaStore
from app.deps import (
    get_embedder,
    get_embedder_resolver,
    get_model_resolver,
    get_observability,
    get_store,
    get_telemetry_store,
    get_workflow_store,
)
from app.embeddings import EmbedderResolver, EmbeddingProvider
from app.models import DeleteResourceResponse
from app.observability import ObservabilityRuntime, TelemetryStore
from app.workflows import (
    ProviderStatus,
    WorkflowDefinition,
    WorkflowDefinitionPayload,
    WorkflowNotFoundError,
    WorkflowRunNotFoundError,
    WorkflowRunRecord,
    WorkflowRunRequest,
    WorkflowStore,
    WorkflowSummary,
    WorkflowTemplate,
    execute_workflow,
    get_provider_statuses,
    get_workflow_templates,
)

router = APIRouter(prefix="/workflows", tags=["workflows"])


@router.get("/providers", response_model=list[ProviderStatus])
def list_workflow_providers() -> list[ProviderStatus]:
    """Return LLM provider configuration statuses and suggested models."""
    return get_provider_statuses()


@router.get("/templates", response_model=list[WorkflowTemplate])
def list_workflow_templates() -> list[WorkflowTemplate]:
    """Return built-in starter workflow templates."""
    return get_workflow_templates()


@router.get("", response_model=list[WorkflowSummary])
def list_workflows(
    workflow_store: WorkflowStore = Depends(get_workflow_store),
) -> list[WorkflowSummary]:
    """List all saved custom workflows."""
    return workflow_store.list_workflows()


@router.post("", response_model=WorkflowDefinition, status_code=status.HTTP_201_CREATED)
def create_workflow(
    payload: WorkflowDefinitionPayload,
    workflow_store: WorkflowStore = Depends(get_workflow_store),
) -> WorkflowDefinition:
    """Create and persist a new custom workflow definition."""
    return workflow_store.create_workflow(payload)


@router.get("/runs/{run_id}", response_model=WorkflowRunRecord)
def get_workflow_run(
    run_id: str,
    workflow_store: WorkflowStore = Depends(get_workflow_store),
) -> WorkflowRunRecord:
    """Retrieve a single persisted workflow run record."""
    try:
        return workflow_store.get_run(run_id)
    except WorkflowRunNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{workflow_id}", response_model=WorkflowDefinition)
def get_workflow(
    workflow_id: str,
    workflow_store: WorkflowStore = Depends(get_workflow_store),
) -> WorkflowDefinition:
    """Fetch a full workflow definition by ID."""
    try:
        return workflow_store.get_workflow(workflow_id)
    except WorkflowNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.put("/{workflow_id}", response_model=WorkflowDefinition)
def update_workflow(
    workflow_id: str,
    payload: WorkflowDefinitionPayload,
    workflow_store: WorkflowStore = Depends(get_workflow_store),
) -> WorkflowDefinition:
    """Update an existing workflow definition."""
    try:
        return workflow_store.update_workflow(workflow_id, payload)
    except WorkflowNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete("/{workflow_id}", response_model=DeleteResourceResponse)
def delete_workflow(
    workflow_id: str,
    workflow_store: WorkflowStore = Depends(get_workflow_store),
) -> DeleteResourceResponse:
    """Delete a workflow definition and its run history."""
    try:
        workflow_store.delete_workflow(workflow_id)
    except WorkflowNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return DeleteResourceResponse(deleted=workflow_id)


@router.get("/{workflow_id}/runs", response_model=list[WorkflowRunRecord])
def list_workflow_runs(
    workflow_id: str,
    limit: int = 25,
    workflow_store: WorkflowStore = Depends(get_workflow_store),
) -> list[WorkflowRunRecord]:
    """List recent execution history for a workflow."""
    bounded_limit = max(1, min(100, limit))
    try:
        return workflow_store.list_runs(workflow_id, limit=bounded_limit)
    except WorkflowNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/{workflow_id}/run", response_model=WorkflowRunRecord)
async def run_workflow_sync(
    workflow_id: str,
    payload: WorkflowRunRequest,
    workflow_store: WorkflowStore = Depends(get_workflow_store),
    chroma_store: ChromaStore = Depends(get_store),
    embedder: EmbeddingProvider = Depends(get_embedder),
    embedder_resolver: EmbedderResolver = Depends(get_embedder_resolver),
    model_resolver: Callable[[str], Model | str] = Depends(get_model_resolver),
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
    observability: ObservabilityRuntime = Depends(get_observability),
) -> WorkflowRunRecord:
    """Execute a custom workflow synchronously and return its persisted run record."""
    try:
        definition = workflow_store.get_workflow(workflow_id)
    except WorkflowNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    target_collection = (payload.collection_name or "").strip() or settings.default_collection
    return await execute_workflow(
        definition=definition,
        input_text=payload.input_text,
        collection_name=target_collection,
        workflow_store=workflow_store,
        chroma_store=chroma_store,
        embedder=embedder,
        embedder_resolver=embedder_resolver,
        model_resolver=model_resolver,
        telemetry_store=telemetry_store,
        observability=observability,
    )


@router.post("/{workflow_id}/run/stream")
async def run_workflow_stream(
    workflow_id: str,
    payload: WorkflowRunRequest,
    workflow_store: WorkflowStore = Depends(get_workflow_store),
    chroma_store: ChromaStore = Depends(get_store),
    embedder: EmbeddingProvider = Depends(get_embedder),
    embedder_resolver: EmbedderResolver = Depends(get_embedder_resolver),
    model_resolver: Callable[[str], Model | str] = Depends(get_model_resolver),
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
    observability: ObservabilityRuntime = Depends(get_observability),
) -> StreamingResponse:
    """Execute a custom workflow and stream live step/token SSE events."""
    try:
        definition = workflow_store.get_workflow(workflow_id)
    except WorkflowNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    target_collection = (payload.collection_name or "").strip() or settings.default_collection
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def _emit(event: dict[str, Any]) -> None:
        await queue.put(event)

    async def _runner() -> None:
        try:
            await execute_workflow(
                definition=definition,
                input_text=payload.input_text,
                collection_name=target_collection,
                workflow_store=workflow_store,
                chroma_store=chroma_store,
                embedder=embedder,
                embedder_resolver=embedder_resolver,
                model_resolver=model_resolver,
                emit_event=_emit,
                telemetry_store=telemetry_store,
                observability=observability,
            )
        finally:
            await queue.put(None)

    async def _event_stream() -> AsyncIterator[str]:
        task = asyncio.create_task(_runner())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                event_name = item.get("event", "message")
                data_json = json.dumps(item, default=str)
                yield f"event: {event_name}\ndata: {data_json}\n\n"
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
