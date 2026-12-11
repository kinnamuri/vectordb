import json
import math
import re
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.db import ChromaStore
from app.deps import (
    get_embedder,
    get_embedder_resolver,
    get_eval_store,
    get_store,
    get_telemetry_store,
    get_workflow_store,
)
from app.embeddings import (
    EmbeddingConfigError,
    OllamaEmbeddingProvider,
    normalize_vectors,
    resolve_embedding_provider,
)
from app.evals import EvalStore
from app.main import create_app
from app.observability import TelemetryStore
from app.workflows import WorkflowStore
from tests.conftest import DeterministicFakeEmbedder


class Compact16dFakeEmbedder:
    """Alternate 16-d deterministic embedder to test per-collection model routing."""

    provider_name = "custom"
    model_id = "custom-16d"
    _dim = 16

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            idx = sum(ord(ch) for ch in token) % self._dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_create_collection_with_custom_hnsw_index_and_patch_ef_search(client: TestClient):
    create_res = client.post(
        "/api/collections",
        json={
            "name": "l2_index",
            "index_config": {
                "space": "l2",
                "ef_construction": 160,
                "max_neighbors": 24,
                "ef_search": 80,
            },
        },
    )
    assert create_res.status_code == 201
    created = create_res.json()
    assert created["embedding_provider"] == "fake"
    assert created["embedding_model"] == "fake-bow-32"
    assert created["index_config"] == {
        "space": "l2",
        "ef_construction": 160,
        "max_neighbors": 24,
        "ef_search": 80,
    }

    get_res = client.get("/api/collections/l2_index")
    assert get_res.status_code == 200
    assert get_res.json()["index_config"]["ef_construction"] == 160

    patch_res = client.patch("/api/collections/l2_index/index", json={"ef_search": 180})
    assert patch_res.status_code == 200
    assert patch_res.json()["index_config"]["ef_search"] == 180

    # Out-of-bounds ef_search is rejected
    bad_patch = client.patch("/api/collections/l2_index/index", json={"ef_search": 5})
    assert bad_patch.status_code == 422

    # Missing collection returns 404
    assert client.get("/api/collections/missing_col").status_code == 404
    assert (
        client.patch("/api/collections/missing_col/index", json={"ef_search": 100}).status_code
        == 404
    )


@pytest.mark.parametrize("space", ["cosine", "l2", "ip"])
def test_ingest_and_search_across_distance_metrics(client: TestClient, space: str):
    col_name = f"metric_{space}"
    res = client.post(
        "/api/collections",
        json={"name": col_name, "index_config": {"space": space}},
    )
    assert res.status_code == 201

    ingest_res = client.post(
        "/api/ingest",
        json={
            "collection_name": col_name,
            "title": "Index Guide",
            "source_type": "text",
            "chunks": [
                {"text": "HNSW approximate nearest neighbor vector index tuning.", "metadata": {}},
                {"text": "Sourdough bread fermentation takes twelve hours.", "metadata": {}},
            ],
            "extra_metadata": {},
        },
    )
    assert ingest_res.status_code == 201

    search_res = client.post(
        f"/api/collections/{col_name}/search",
        json={"query": "HNSW vector index", "top_k": 2},
    )
    assert search_res.status_code == 200
    matches = search_res.json()["matches"]
    assert len(matches) == 2
    assert "hnsw" in matches[0]["text"].lower()
    assert matches[0]["score"] >= matches[1]["score"]


def test_per_collection_embedding_provider_and_model_routing(tmp_path: Path):
    store = ChromaStore(persist_path=tmp_path / "chroma", default_collection="documents")
    default_embedder = DeterministicFakeEmbedder()
    custom_embedder = Compact16dFakeEmbedder()
    store.create_collection(
        "documents",
        embedding_model=default_embedder.model_id,
        embedding_provider=default_embedder.provider_name,
    )
    wf_store = WorkflowStore(db_path=tmp_path / "wf.sqlite3")
    tel_store = TelemetryStore(db_path=tmp_path / "obs.sqlite3")
    eval_store = EvalStore(db_path=tmp_path / "obs.sqlite3")

    def fake_resolver(provider: str | None, model: str | None):
        if provider == "custom" and model == "custom-16d":
            return custom_embedder
        if provider in (None, "fake") and model in (None, "fake-bow-32"):
            return default_embedder
        raise EmbeddingConfigError(f"Unknown test provider/model: {provider}:{model}")

    app = create_app()
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_embedder] = lambda: default_embedder
    app.dependency_overrides[get_embedder_resolver] = lambda: fake_resolver
    app.dependency_overrides[get_workflow_store] = lambda: wf_store
    app.dependency_overrides[get_telemetry_store] = lambda: tel_store
    app.dependency_overrides[get_eval_store] = lambda: eval_store

    try:
        with TestClient(app) as client:
            # Invalid provider returns 400
            bad_col = client.post(
                "/api/collections",
                json={
                    "name": "bad_col",
                    "embedding_provider": "nonexistent",
                    "embedding_model": "foo",
                },
            )
            assert bad_col.status_code == 400

            # Create collection bound to custom 16-d embedder
            col_res = client.post(
                "/api/collections",
                json={
                    "name": "custom_idx",
                    "embedding_provider": "custom",
                    "embedding_model": "custom-16d",
                    "index_config": {"space": "cosine", "ef_construction": 120},
                },
            )
            assert col_res.status_code == 201
            assert col_res.json()["embedding_provider"] == "custom"
            assert col_res.json()["embedding_model"] == "custom-16d"

            # Ingest into custom_idx uses custom-16d (would fail Chroma dim check if 32d leaked)
            ingest_custom = client.post(
                "/api/ingest",
                json={
                    "collection_name": "custom_idx",
                    "title": "Custom Embeddings",
                    "source_type": "text",
                    "chunks": [
                        {"text": "Custom 16d vector embedding index.", "metadata": {}},
                        {"text": "Unrelated astronomy nebula notes.", "metadata": {}},
                    ],
                },
            )
            assert ingest_custom.status_code == 201
            assert ingest_custom.json()["embedding_model"] == "custom-16d"

            # Search custom_idx routes to custom-16d automatically
            search_custom = client.post(
                "/api/collections/custom_idx/search",
                json={"query": "16d vector embedding", "top_k": 2},
            )
            assert search_custom.status_code == 200
            assert "16d" in search_custom.json()["matches"][0]["text"]

            # Default collection still uses fake-bow-32
            ingest_def = client.post(
                "/api/ingest",
                json={
                    "collection_name": "documents",
                    "title": "Default Embeddings",
                    "source_type": "text",
                    "chunks": [{"text": "Default 32d vector embedding.", "metadata": {}}],
                },
            )
            assert ingest_def.status_code == 201
            assert ingest_def.json()["embedding_model"] == "fake-bow-32"

            # Standalone /api/embeddings respects provider/model override
            emb_res = client.post(
                "/api/embeddings",
                json={
                    "input": "hello custom model",
                    "provider": "custom",
                    "model": "custom-16d",
                },
            )
            assert emb_res.status_code == 200
            assert emb_res.json()["dimensions"] == 16
            assert emb_res.json()["provider"] == "custom"
    finally:
        wf_store.close()
        tel_store.close()
        eval_store.close()


def test_embeddings_providers_and_generate_endpoint(client: TestClient):
    providers_res = client.get("/api/embeddings/providers")
    assert providers_res.status_code == 200
    providers = providers_res.json()
    names = {p["provider"] for p in providers}
    assert {"fastembed", "ollama", "openai", "gemini", "cohere", "huggingface"} <= names
    fastembed_info = next(p for p in providers if p["provider"] == "fastembed")
    assert fastembed_info["configured"] is True
    assert len(fastembed_info["suggested_models"]) >= 3

    # Single string query embedding
    single_res = client.post(
        "/api/embeddings",
        json={"input": "vector similarity search", "input_type": "query", "normalize": True},
    )
    assert single_res.status_code == 200
    single = single_res.json()
    assert single["provider"] == "fake"
    assert single["model"] == "fake-bow-32"
    assert single["input_type"] == "query"
    assert single["count"] == 1
    assert single["dimensions"] == 32
    vec = single["embeddings"][0]
    assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-5)

    # Batch document embeddings
    batch_res = client.post(
        "/api/embeddings",
        json={
            "input": ["first document chunk", "second document chunk"],
            "input_type": "document",
        },
    )
    assert batch_res.status_code == 200
    batch = batch_res.json()
    assert batch["count"] == 2
    assert batch["dimensions"] == 32
    assert batch["approx_tokens"] > 0

    # Empty input validation
    assert client.post("/api/embeddings", json={"input": "   "}).status_code == 422
    assert client.post("/api/embeddings", json={"input": []}).status_code == 422


def test_ollama_provider_with_mock_transport_and_error_handling():
    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append({"path": request.url.path, "body": body})
        if body.get("model") == "missing-model":
            return httpx.Response(404, json={"error": "model not found"})
        vectors = [[float(i + 1), 0.0, 1.0] for i, _ in enumerate(body["input"])]
        return httpx.Response(200, json={"embeddings": vectors})

    provider = OllamaEmbeddingProvider(
        base_url="http://localhost:11434/",
        model_name="nomic-embed-text",
        transport=httpx.MockTransport(handler),
    )
    docs = provider.embed_documents(["alpha", "beta"])
    assert len(docs) == 2
    assert docs[0] == [1.0, 0.0, 1.0]
    assert docs[1] == [2.0, 0.0, 1.0]
    assert captured_requests[0]["path"] == "/api/embed"
    assert captured_requests[0]["body"] == {
        "model": "nomic-embed-text",
        "input": ["alpha", "beta"],
    }

    query_vec = provider.embed_query("gamma")
    assert query_vec == [1.0, 0.0, 1.0]

    bad_provider = OllamaEmbeddingProvider(
        base_url="http://localhost:11434",
        model_name="missing-model",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(EmbeddingConfigError):
        bad_provider.embed_query("test")

    with pytest.raises(EmbeddingConfigError):
        OllamaEmbeddingProvider(base_url="")

    with pytest.raises(EmbeddingConfigError):
        resolve_embedding_provider(provider="unknown_provider", model="m")


def test_normalize_vectors_handles_zero_vector():
    normed = normalize_vectors([[3.0, 4.0], [0.0, 0.0]])
    assert math.isclose(normed[0][0], 0.6, rel_tol=1e-6)
    assert math.isclose(normed[0][1], 0.8, rel_tol=1e-6)
    assert normed[1] == [0.0, 0.0]
