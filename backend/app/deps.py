from collections.abc import Callable
from functools import lru_cache

from fastapi import Depends
from pydantic_ai.models import Model

from app.config import settings
from app.db import ChromaStore
from app.embeddings import (
    EmbedderResolver,
    EmbeddingProvider,
    get_embedding_provider,
    resolve_embedding_provider,
)
from app.evals import EvalStore
from app.models import HnswIndexConfig
from app.observability import ObservabilityRuntime, TelemetryStore
from app.workflows import WorkflowStore, resolve_model


@lru_cache(maxsize=1)
def get_store() -> ChromaStore:
    """Return the singleton VectorIndexStore instance and ensure default collection exists."""
    backend = settings.vector_backend.strip().lower()
    if backend != "chroma":
        raise ValueError(f"Unsupported vector backend: '{settings.vector_backend}'.")
    store = ChromaStore(
        persist_path=settings.resolved_chroma_path,
        default_collection=settings.default_collection,
    )
    if not store.list_collections():
        store.create_collection(
            settings.default_collection,
            embedding_model=settings.embedding_model,
            embedding_provider=settings.embedding_provider,
            index_config=HnswIndexConfig(space=settings.default_index_space),
        )
    return store


def get_embedder() -> EmbeddingProvider:
    """Dependency wrapper for the default configured EmbeddingProvider."""
    return get_embedding_provider()


def get_embedder_resolver() -> EmbedderResolver:
    """Dependency wrapper returning the dynamic (provider, model) resolver."""
    return resolve_embedding_provider


@lru_cache(maxsize=1)
def get_workflow_store() -> WorkflowStore:
    """Return the singleton SQLite WorkflowStore instance."""
    return WorkflowStore(db_path=settings.resolved_workflows_db_path)


@lru_cache(maxsize=1)
def get_telemetry_store() -> TelemetryStore:
    """Return the singleton SQLite TelemetryStore instance."""
    return TelemetryStore(
        db_path=settings.resolved_observability_db_path,
        retention_limit=settings.observability_retention_limit,
    )


@lru_cache(maxsize=1)
def get_eval_store() -> EvalStore:
    """Return the singleton SQLite EvalStore instance."""
    return EvalStore(db_path=settings.resolved_observability_db_path)


def get_observability(
    telemetry_store: TelemetryStore = Depends(get_telemetry_store),
) -> ObservabilityRuntime:
    """Return an ObservabilityRuntime bound to the active TelemetryStore."""
    return ObservabilityRuntime(store=telemetry_store)


def get_model_resolver() -> Callable[[str], Model | str]:
    """Dependency wrapper returning the PydanticAI model resolver function."""
    return resolve_model
