from fastapi.testclient import TestClient


def test_health_and_default_collection(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["embedding_model"] == "fake-bow-32"
    assert body["collections_count"] == 1

    cols = client.get("/api/collections").json()
    assert [c["name"] for c in cols] == ["documents"]


def test_parse_preview_does_not_persist(client: TestClient):
    res = client.post(
        "/api/parse-preview",
        data={
            "raw_text": (
                "# Intro\n\nFastAPI handles file uploads cleanly.\n\n"
                "## Storage\n\nChroma persists vectors."
            ),
            "title": "Architecture",
            "strategy": "markdown",
            "chunk_size": "120",
            "chunk_overlap": "20",
        },
    )
    assert res.status_code == 200
    preview = res.json()
    assert preview["document"]["title"] == "Architecture"
    assert len(preview["chunks"]) >= 2

    docs = client.get("/api/collections/documents/documents").json()
    assert docs == []


def test_ingest_search_inspect_and_delete_lifecycle(client: TestClient):
    # Create a custom collection
    create_res = client.post("/api/collections", json={"name": "knowledge_base"})
    assert create_res.status_code == 201

    # Preview uploaded markdown file
    md_sample = (
        b"# Search\n\nSemantic vector search uses cosine similarity.\n\n"
        b"# Cooking\n\nBoil pasta for ten minutes."
    )
    preview_res = client.post(
        "/api/parse-preview",
        files={"file": ("guide.md", md_sample, "text/markdown")},
        data={"strategy": "markdown", "chunk_size": "200", "chunk_overlap": "20"},
    )
    assert preview_res.status_code == 200
    preview = preview_res.json()

    # Ingest previewed chunks
    ingest_res = client.post(
        "/api/ingest",
        json={
            "collection_name": "knowledge_base",
            "title": preview["document"]["title"],
            "source_type": preview["document"]["source_type"],
            "chunks": [
                {"text": c["text"], "metadata": c["metadata"]} for c in preview["chunks"]
            ],
            "extra_metadata": {"team": "platform"},
        },
    )
    assert ingest_res.status_code == 201
    ingest_data = ingest_res.json()
    doc_id = ingest_data["doc_id"]
    assert ingest_data["chunk_count"] == len(preview["chunks"])

    # List documents
    docs_res = client.get("/api/collections/knowledge_base/documents")
    assert docs_res.status_code == 200
    docs = docs_res.json()
    assert len(docs) == 1
    assert docs[0]["doc_id"] == doc_id
    assert docs[0]["metadata"]["team"] == "platform"

    # Inspect stored chunks
    detail_res = client.get(f"/api/collections/knowledge_base/documents/{doc_id}")
    assert detail_res.status_code == 200
    assert len(detail_res.json()["chunks"]) == len(preview["chunks"])

    # Semantic search ranks vector search chunk above pasta chunk
    search_res = client.post(
        "/api/collections/knowledge_base/search",
        json={"query": "cosine similarity vector search", "top_k": 2},
    )
    assert search_res.status_code == 200
    matches = search_res.json()["matches"]
    assert len(matches) == 2
    assert "cosine similarity" in matches[0]["text"].lower()

    # Delete document and verify cleanup
    del_res = client.delete(f"/api/collections/knowledge_base/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted_chunks"] == len(preview["chunks"])
    assert client.get("/api/collections/knowledge_base/documents").json() == []

    # Delete collection
    assert client.delete("/api/collections/knowledge_base").status_code == 200


def test_batch_parse_preview_and_batch_ingest(client: TestClient):
    batch_preview_res = client.post(
        "/api/parse-preview/batch",
        files=[
            ("files", ("alpha.txt", b"Alpha document discusses semantic retrieval.", "text/plain")),
            ("files", ("beta.md", b"# Beta\n\nBeta covers vector embeddings.", "text/markdown")),
            ("files", ("bad.exe", b"binary", "application/octet-stream")),
        ],
        data={"strategy": "recursive", "chunk_size": "200", "chunk_overlap": "20"},
    )
    assert batch_preview_res.status_code == 200
    items = batch_preview_res.json()["results"]
    assert len(items) == 3
    assert items[0]["status"] == "ok"
    assert items[1]["status"] == "ok"
    assert items[2]["status"] == "error"

    ok_docs = [item["preview"] for item in items if item["status"] == "ok"]
    batch_ingest_res = client.post(
        "/api/ingest/batch",
        json={
            "collection_name": "documents",
            "documents": [
                {
                    "title": preview["document"]["title"],
                    "source_type": preview["document"]["source_type"],
                    "chunks": [
                        {"text": c["text"], "metadata": c["metadata"]}
                        for c in preview["chunks"]
                    ],
                }
                for preview in ok_docs
            ],
            "extra_metadata": {"batch": "nightly"},
        },
    )
    assert batch_ingest_res.status_code == 201
    body = batch_ingest_res.json()
    assert body["total_documents"] == 2
    assert body["total_chunks"] == sum(len(p["chunks"]) for p in ok_docs)

    stored_docs = client.get("/api/collections/documents/documents").json()
    assert len(stored_docs) == 2
    assert all(d["metadata"].get("batch") == "nightly" for d in stored_docs)
