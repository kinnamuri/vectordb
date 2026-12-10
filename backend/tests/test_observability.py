import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.models.test import TestModel

from app.deps import get_model_resolver
from app.observability import (
    SpanRecord,
    TelemetryStore,
    UsageEventInput,
    estimate_embedding_cost,
    estimate_llm_cost,
)
from app.workflows import WorkflowStore


def test_pricing_estimates():
    openai_est = estimate_llm_cost("openai:gpt-4o-mini", 1000, 500)
    assert openai_est.priced is True
    assert openai_est.provider == "openai"
    assert openai_est.total_cost_usd > 0
    assert openai_est.total_cost_usd == pytest.approx(
        openai_est.input_cost_usd + openai_est.output_cost_usd
    )

    anthropic_est = estimate_llm_cost("anthropic:claude-3-5-haiku-latest", 1000, 500)
    assert anthropic_est.priced is True
    assert anthropic_est.total_cost_usd > 0

    google_est = estimate_llm_cost("google-gla:gemini-2.5-flash", 1000, 500)
    assert google_est.priced is True
    assert google_est.provider == "google"
    assert google_est.total_cost_usd > 0

    test_est = estimate_llm_cost("test:test", 200, 100)
    assert test_est.priced is False
    assert test_est.total_cost_usd == 0.0

    local_emb = estimate_embedding_cost("fastembed", "BAAI/bge-small-en-v1.5", 1000)
    assert local_emb.priced is True
    assert local_emb.total_cost_usd == 0.0

    openai_emb = estimate_embedding_cost("openai", "text-embedding-3-small", 1_000_000)
    assert openai_emb.priced is True
    assert openai_emb.total_cost_usd == pytest.approx(0.02)


def test_telemetry_store_summary_percentiles_and_clear(tmp_path: Path):
    store = TelemetryStore(db_path=tmp_path / "obs.sqlite3")
    try:
        store.record_spans(
            [
                SpanRecord(
                    span_id="s1",
                    trace_id="t1",
                    parent_span_id=None,
                    name="workflow.run:Demo",
                    category="workflow",
                    kind="INTERNAL",
                    status="ok",
                    started_at="2026-12-09T12:00:00+00:00",
                    ended_at="2026-12-09T12:00:01+00:00",
                    duration_ms=100.0,
                    attributes={"workflow.id": "wf1"},
                ),
                SpanRecord(
                    span_id="s2",
                    trace_id="t1",
                    parent_span_id="s1",
                    name="chat gpt-4o-mini",
                    category="llm",
                    kind="CLIENT",
                    status="ok",
                    started_at="2026-12-09T12:00:00.100000+00:00",
                    ended_at="2026-12-09T12:00:00.900000+00:00",
                    duration_ms=80.0,
                    attributes={"gen_ai.operation.name": "chat"},
                ),
            ]
        )
        store.record_log(
            level="INFO",
            logger_name="app.workflows",
            message="Step finished",
            trace_id="t1",
            span_id="s2",
            request_id="req1",
            attributes={"step_id": "a1"},
        )

        # Record 4 HTTP requests with distinct latencies + 1 billed LLM + 1 non-billed workflow_run
        for idx, lat in enumerate([10.0, 20.0, 30.0, 100.0]):
            store.record_usage(
                UsageEventInput(
                    trace_id="t1",
                    operation="http",
                    category="http",
                    latency_ms=lat,
                    status="error" if idx == 3 else "ok",
                ),
                is_billed=False,
            )
        store.record_usage(
            UsageEventInput(
                trace_id="t1",
                span_id="s2",
                operation="llm_agent",
                category="llm",
                provider="openai",
                model="gpt-4o-mini",
                input_tokens=1000,
                output_tokens=500,
                cost_usd=0.00045,
                latency_ms=80.0,
                status="ok",
            ),
            is_billed=True,
        )
        store.record_usage(
            UsageEventInput(
                trace_id="t1",
                operation="workflow_run",
                category="workflow",
                workflow_id="wf1",
                workflow_name="Demo",
                cost_usd=0.00045,
                latency_ms=100.0,
                status="ok",
            ),
            is_billed=False,
        )

        summary = store.get_summary(window="all")
        assert summary.total_requests == 4
        assert summary.total_traces == 1
        assert summary.error_count == 1
        assert summary.error_rate == 25.0
        # Cost must NOT double-count workflow_run on top of llm_agent
        assert summary.total_cost_usd == pytest.approx(0.00045)
        assert summary.total_input_tokens == 1000
        assert summary.total_output_tokens == 500
        assert summary.p50_latency_ms == 25.0
        assert summary.p95_latency_ms > 80.0
        assert len(summary.by_model) == 1
        assert summary.by_model[0].model == "gpt-4o-mini"
        assert len(summary.by_workflow) == 1
        assert summary.by_workflow[0].workflow_name == "Demo"

        detail = store.get_trace_detail("t1")
        assert detail is not None
        assert len(detail.spans) == 2
        assert len(detail.logs) == 1
        assert detail.summary.total_cost_usd == pytest.approx(0.00045)

        logs = store.list_logs(level="INFO", query="finished")
        assert len(logs) == 1
        assert logs[0].trace_id == "t1"

        cleared = store.clear_telemetry()
        assert cleared.deleted_spans == 2
        assert cleared.deleted_logs == 1
        assert cleared.deleted_usage_events == 6
        assert store.list_traces() == []
    finally:
        store.close()


def test_end_to_end_ingest_search_workflow_tracing_and_logs(client: TestClient):
    ingest_res = client.post(
        "/api/ingest",
        json={
            "collection_name": "documents",
            "title": "Observability Guide",
            "source_type": "text",
            "chunks": [{"text": "VectorVault uses Logfire and OpenTelemetry.", "metadata": {}}],
            "extra_metadata": {},
        },
    )
    assert ingest_res.status_code == 201
    assert ingest_res.headers.get("X-Trace-ID")
    assert ingest_res.headers.get("X-Request-ID")

    search_res = client.post(
        "/api/collections/documents/search",
        json={"query": "Logfire OpenTelemetry", "top_k": 3},
    )
    assert search_res.status_code == 200

    test_model = TestModel(custom_output_text="Synthesized observability summary.")
    client.app.dependency_overrides[get_model_resolver] = lambda: (lambda _m: test_model)

    wf_res = client.post(
        "/api/workflows",
        json={
            "name": "Traced RAG Workflow",
            "steps": [
                {
                    "id": "agent_1",
                    "name": "Answer with Tool",
                    "type": "agent",
                    "model": "openai:gpt-4o-mini",
                    "system_prompt": "Use search_collection.",
                    "prompt_template": "{input}",
                    "enable_rag_tool": True,
                }
            ],
        },
    )
    assert wf_res.status_code == 201
    wf_id = wf_res.json()["id"]

    run_res = client.post(
        f"/api/workflows/{wf_id}/run",
        json={"input_text": "What does VectorVault use?", "collection_name": "documents"},
    )
    assert run_res.status_code == 200
    run = run_res.json()
    trace_id = run["trace_id"]
    assert trace_id
    assert run["step_traces"][0]["model"] == "openai:gpt-4o-mini"
    assert run["step_traces"][0]["usage"]["input_tokens"] > 0
    assert run["total_input_tokens"] > 0
    assert run["total_cost_usd"] >= 0.0

    # Check trace waterfall contains workflow, step, PydanticAI agent/chat, and tool spans
    trace_detail_res = client.get(f"/api/observability/traces/{trace_id}")
    assert trace_detail_res.status_code == 200
    detail = trace_detail_res.json()
    span_names = [s["name"] for s in detail["spans"]]
    assert any("workflow.run:" in n for n in span_names)
    assert any("workflow.step.agent" in n for n in span_names)
    assert any("invoke_agent" in n for n in span_names)
    assert any(n.startswith("chat ") for n in span_names)
    assert len(detail["logs"]) >= 1

    # Verify /api/observability requests do not pollute traces with self-referential HTTP traces
    traces_res = client.get("/api/observability/traces?limit=50")
    assert traces_res.status_code == 200
    all_traces = traces_res.json()
    assert not any("/api/observability" in t["root_name"] for t in all_traces)

    summary_res = client.get("/api/observability/summary?window=24h")
    assert summary_res.status_code == 200
    summary = summary_res.json()
    assert summary["total_requests"] >= 4
    assert summary["total_traces"] >= 3
    assert any(w["workflow_id"] == wf_id for w in summary["by_workflow"])

    logs_res = client.get(f"/api/observability/logs?trace_id={trace_id}")
    assert logs_res.status_code == 200
    assert len(logs_res.json()) >= 1

    clear_res = client.delete("/api/observability/data")
    assert clear_res.status_code == 200
    assert clear_res.json()["deleted_spans"] > 0
    assert client.get("/api/observability/traces").json() == []


def test_legacy_workflow_db_migration(tmp_path: Path):
    db_path = tmp_path / "legacy_workflows.sqlite3"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE workflows (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL,
            definition_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE workflow_runs (
            id TEXT PRIMARY KEY,
            workflow_id TEXT NOT NULL,
            workflow_name TEXT NOT NULL,
            status TEXT NOT NULL,
            input_text TEXT NOT NULL,
            collection_name TEXT NOT NULL,
            final_output_json TEXT,
            step_traces_json TEXT NOT NULL,
            error TEXT,
            started_at TEXT NOT NULL,
            completed_at TEXT,
            duration_ms INTEGER
        )
        """
    )
    conn.execute(
        """
        INSERT INTO workflow_runs VALUES (
            'r1', 'w1', 'Legacy WF', 'completed', 'hi', 'documents',
            '"ok"', '[]', NULL, '2026-01-01T00:00:00Z', '2026-01-01T00:00:01Z', 100
        )
        """
    )
    conn.commit()
    conn.close()

    store = WorkflowStore(db_path=db_path)
    try:
        run = store.get_run("r1")
        assert run.id == "r1"
        assert run.trace_id is None
        assert run.total_cost_usd == 0.0
    finally:
        store.close()
