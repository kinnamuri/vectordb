import math
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db import ChromaStore
from app.deps import (
    get_embedder,
    get_eval_store,
    get_store,
    get_telemetry_store,
    get_workflow_store,
)
from app.evals import EvalStore
from app.main import create_app
from app.observability import TelemetryStore
from app.workflows import WorkflowStore


class DeterministicFakeEmbedder:
    """Bag-of-words hashed embedder for fast, deterministic vector tests."""

    provider_name = "fake"
    model_id = "fake-bow-32"
    _dim = 32

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            idx = sum(ord(ch) * (i + 1) for i, ch in enumerate(token)) % self._dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture()
def temp_store(tmp_path: Path) -> ChromaStore:
    store = ChromaStore(persist_path=tmp_path / "chroma", default_collection="documents")
    store.ensure_default_collection(embedding_model=DeterministicFakeEmbedder.model_id)
    return store


@pytest.fixture()
def temp_workflow_store(tmp_path: Path) -> WorkflowStore:
    store = WorkflowStore(db_path=tmp_path / "workflows.sqlite3")
    yield store
    store.close()


@pytest.fixture()
def temp_telemetry_store(tmp_path: Path) -> TelemetryStore:
    store = TelemetryStore(db_path=tmp_path / "observability.sqlite3")
    yield store
    store.close()


@pytest.fixture()
def temp_eval_store(tmp_path: Path) -> EvalStore:
    store = EvalStore(db_path=tmp_path / "observability.sqlite3")
    yield store
    store.close()


@pytest.fixture()
def client(
    temp_store: ChromaStore,
    temp_workflow_store: WorkflowStore,
    temp_telemetry_store: TelemetryStore,
    temp_eval_store: EvalStore,
) -> TestClient:
    app = create_app()
    fake_embedder = DeterministicFakeEmbedder()
    app.dependency_overrides[get_store] = lambda: temp_store
    app.dependency_overrides[get_embedder] = lambda: fake_embedder
    app.dependency_overrides[get_workflow_store] = lambda: temp_workflow_store
    app.dependency_overrides[get_telemetry_store] = lambda: temp_telemetry_store
    app.dependency_overrides[get_eval_store] = lambda: temp_eval_store
    with TestClient(app) as test_client:
        yield test_client
