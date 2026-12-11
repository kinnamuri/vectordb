from collections.abc import Callable

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic_ai.models import Model

from app.db import ChromaStore
from app.deps import (
    get_embedder,
    get_embedder_resolver,
    get_eval_store,
    get_model_resolver,
    get_observability,
    get_store,
    get_telemetry_store,
    get_workflow_store,
)
from app.embeddings import EmbedderResolver, EmbeddingProvider
from app.evals import (
    EvalDatasetNotFoundError,
    EvalDatasetPayload,
    EvalDatasetRecord,
    EvalDatasetSummary,
    EvalRunNotFoundError,
    EvalRunRecord,
    EvalRunRequest,
    EvalStore,
    EvalTemplate,
    get_eval_templates,
    run_eval_dataset,
)
from app.models import DeleteResourceResponse
from app.observability import ObservabilityRuntime, TelemetryStore
from app.workflows import WorkflowNotFoundError, WorkflowStore

router = APIRouter(prefix="/evals", tags=["evals"])


@router.get("/templates", response_model=list[EvalTemplate])
def list_eval_templates() -> list[EvalTemplate]:
    """Return built-in starter Pydantic Evals dataset templates."""
    return get_eval_templates()


@router.get("/datasets", response_model=list[EvalDatasetSummary])
def list_eval_datasets(
    eval_store: EvalStore = Depends(get_eval_store),
) -> list[EvalDatasetSummary]:
    """List saved evaluation datasets."""
    return eval_store.list_datasets()


@router.post("/datasets", response_model=EvalDatasetRecord, status_code=status.HTTP_201_CREATED)
def create_eval_dataset(
    payload: EvalDatasetPayload,
    eval_store: EvalStore = Depends(get_eval_store),
) -> EvalDatasetRecord:
    """Create and persist a new evaluation dataset."""
    return eval_store.create_dataset(payload)


@router.get("/runs/{run_id}", response_model=EvalRunRecord)
def get_eval_run(
    run_id: str,
    eval_store: EvalStore = Depends(get_eval_store),
) -> EvalRunRecord:
    """Fetch a persisted evaluation run report by ID."""
    try:
        return eval_store.get_run(run_id)
    except EvalRunNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/datasets/{dataset_id}", response_model=EvalDatasetRecord)
def get_eval_dataset(
    dataset_id: str,
    eval_store: EvalStore = Depends(get_eval_store),
) -> EvalDatasetRecord:
    """Fetch a full evaluation dataset definition."""
    try:
        return eval_store.get_dataset(dataset_id)
    except EvalDatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.put("/datasets/{dataset_id}", response_model=EvalDatasetRecord)
def update_eval_dataset(
    dataset_id: str,
    payload: EvalDatasetPayload,
    eval_store: EvalStore = Depends(get_eval_store),
) -> EvalDatasetRecord:
    """Update a saved evaluation dataset."""
    try:
        return eval_store.update_dataset(dataset_id, payload)
    except EvalDatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete("/datasets/{dataset_id}", response_model=DeleteResourceResponse)
def delete_eval_dataset(
    dataset_id: str,
    eval_store: EvalStore = Depends(get_eval_store),
) -> DeleteResourceResponse:
    """Delete an evaluation dataset and its run history."""
    try:
        eval_store.delete_dataset(dataset_id)
    except EvalDatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return DeleteResourceResponse(deleted=dataset_id)


@router.get("/datasets/{dataset_id}/runs", response_model=list[EvalRunRecord])
def list_eval_runs(
    dataset_id: str,
    limit: int = 25,
    eval_store: EvalStore = Depends(get_eval_store),
) -> list[EvalRunRecord]:
    """List execution history for an evaluation dataset."""
    bounded = max(1, min(100, limit))
    try:
        return eval_store.list_runs(dataset_id, limit=bounded)
    except EvalDatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/run", response_model=EvalRunRecord)
async def execute_eval_dataset(
    dataset_id: str,
    payload: EvalRunRequest | None = None,
    eval_store: EvalStore = Depends(get_eval_store),
    workflow_store: WorkflowStore = Depends(get_workflow_store),
    chroma_store: ChromaStore = Depends(get_store),
    embedder: EmbeddingProvider = Depends(get_embedder),
    embedder_resolver: EmbedderResolver = Depends(get_embedder_resolver),
    model_resolver: Callable[[str], Model | str] = Depends(get_model_resolver),
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
    observability: ObservabilityRuntime = Depends(get_observability),
) -> EvalRunRecord:
    """Run a saved evaluation dataset via pydantic-evals and persist the report."""
    try:
        dataset_record = eval_store.get_dataset(dataset_id)
    except EvalDatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    req = payload or EvalRunRequest()
    try:
        return await run_eval_dataset(
            dataset_record=dataset_record,
            request=req,
            eval_store=eval_store,
            workflow_store=workflow_store,
            chroma_store=chroma_store,
            embedder=embedder,
            embedder_resolver=embedder_resolver,
            model_resolver=model_resolver,
            telemetry_store=telemetry_store,
            observability=observability,
        )
    except (WorkflowNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
