import json

from fastapi.testclient import TestClient
from pydantic_ai import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from app.deps import get_model_resolver


def _seed_sample_doc(client: TestClient, title: str, text: str) -> str:
    res = client.post(
        "/api/ingest",
        json={
            "collection_name": "documents",
            "title": title,
            "source_type": "text",
            "chunks": [{"text": text, "metadata": {"section": "Overview"}}],
            "extra_metadata": {"source": "test"},
        },
    )
    assert res.status_code == 201
    return res.json()["doc_id"]


def test_workflow_providers_and_templates(client: TestClient):
    providers_res = client.get("/api/workflows/providers")
    assert providers_res.status_code == 200
    provider_ids = [p["provider"] for p in providers_res.json()]
    assert provider_ids == ["openai", "anthropic", "google"]

    templates_res = client.get("/api/workflows/templates")
    assert templates_res.status_code == 200
    templates = templates_res.json()
    assert len(templates) == 3
    assert {t["template_id"] for t in templates} == {
        "rag-qa-citations",
        "adaptive-rag-router",
        "structured-extract-ingest",
    }


def test_workflow_validation_rejects_invalid_graph(client: TestClient):
    # Unknown next_step_id
    bad_next = client.post(
        "/api/workflows",
        json={
            "name": "Invalid Workflow",
            "entry_step_id": "s1",
            "steps": [
                {
                    "id": "s1",
                    "name": "Step 1",
                    "type": "transform",
                    "operation": "template",
                    "template": "{input}",
                    "next_step_id": "missing_step",
                }
            ],
        },
    )
    assert bad_next.status_code == 422

    # Duplicate step IDs
    dup_ids = client.post(
        "/api/workflows",
        json={
            "name": "Duplicate IDs",
            "steps": [
                {"id": "dup", "name": "A", "type": "transform", "template": "{input}"},
                {"id": "dup", "name": "B", "type": "transform", "template": "{input}"},
            ],
        },
    )
    assert dup_ids.status_code == 422


def test_workflow_crud_lifecycle(client: TestClient):
    create_res = client.post(
        "/api/workflows",
        json={
            "name": "Echo Workflow",
            "description": "Simple template workflow",
            "steps": [
                {
                    "id": "fmt",
                    "name": "Format",
                    "type": "transform",
                    "operation": "template",
                    "template": "Query: {input}",
                }
            ],
        },
    )
    assert create_res.status_code == 201
    wf = create_res.json()
    wf_id = wf["id"]
    assert wf["entry_step_id"] == "fmt"

    list_res = client.get("/api/workflows")
    assert list_res.status_code == 200
    assert [w["id"] for w in list_res.json()] == [wf_id]

    update_res = client.put(
        f"/api/workflows/{wf_id}",
        json={
            "name": "Echo Workflow v2",
            "description": "Updated",
            "entry_step_id": "fmt",
            "steps": [
                {
                    "id": "fmt",
                    "name": "Format v2",
                    "type": "transform",
                    "operation": "template",
                    "template": "Updated: {input}",
                }
            ],
        },
    )
    assert update_res.status_code == 200
    assert update_res.json()["name"] == "Echo Workflow v2"

    del_res = client.delete(f"/api/workflows/{wf_id}")
    assert del_res.status_code == 200
    assert client.get(f"/api/workflows/{wf_id}").status_code == 404


def test_rag_agent_structured_transform_ingest_pipeline(client: TestClient):
    _seed_sample_doc(
        client,
        title="VectorVault Architecture",
        text="VectorVault embeds chunks locally using FastEmbed and persists them in ChromaDB.",
    )

    test_model = TestModel()
    client.app.dependency_overrides[get_model_resolver] = lambda: (lambda _m: test_model)

    create_res = client.post(
        "/api/workflows",
        json={
            "name": "RAG + Structured Extract + Store",
            "entry_step_id": "retrieve",
            "steps": [
                {
                    "id": "retrieve",
                    "name": "Search Docs",
                    "type": "rag_search",
                    "query_template": "{input}",
                    "top_k": 3,
                    "next_step_id": "extract",
                },
                {
                    "id": "extract",
                    "name": "Structured Summary",
                    "type": "agent",
                    "model": "openai:gpt-4o-mini",
                    "system_prompt": "Extract title and summary.",
                    "prompt_template": "Context:\n{steps.retrieve.output.context_text}",
                    "output_schema": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "summary": {"type": "string"},
                        },
                        "required": ["title", "summary"],
                    },
                    "next_step_id": "format",
                },
                {
                    "id": "format",
                    "name": "Format Markdown",
                    "type": "transform",
                    "operation": "template",
                    "template": "# {steps.extract.output.title}\n\n{steps.extract.output.summary}",
                    "next_step_id": "store",
                },
                {
                    "id": "store",
                    "name": "Save Back to Chroma",
                    "type": "rag_ingest",
                    "title_template": "Note: {steps.extract.output.title}",
                    "content_template": "{steps.format.output}",
                    "chunk_strategy": "markdown",
                    "chunk_size": 400,
                    "chunk_overlap": 50,
                    "next_step_id": None,
                },
            ],
        },
    )
    assert create_res.status_code == 201
    wf_id = create_res.json()["id"]

    run_res = client.post(
        f"/api/workflows/{wf_id}/run",
        json={"input_text": "FastEmbed ChromaDB architecture", "collection_name": "documents"},
    )
    assert run_res.status_code == 200
    run = run_res.json()
    assert run["status"] == "completed"
    assert [t["step_id"] for t in run["step_traces"]] == [
        "retrieve",
        "extract",
        "format",
        "store",
    ]
    assert run["step_traces"][0]["output"]["match_count"] == 1
    assert isinstance(run["step_traces"][1]["output"], dict)
    assert "title" in run["step_traces"][1]["output"]
    assert run["final_output"]["chunk_count"] >= 1

    # Verify newly ingested document exists in ChromaDB and run history persisted
    docs = client.get("/api/collections/documents/documents").json()
    assert len(docs) == 2

    runs = client.get(f"/api/workflows/{wf_id}/runs").json()
    assert len(runs) == 1
    assert runs[0]["id"] == run["id"]


def test_agent_rag_tool_calling_and_streaming_sse(client: TestClient):
    _seed_sample_doc(
        client,
        title="Release Notes",
        text="PydanticAI workflows support streaming SSE step traces.",
    )

    test_model = TestModel(custom_output_text="Grounded answer with streaming.")
    client.app.dependency_overrides[get_model_resolver] = lambda: (lambda _m: test_model)

    create_res = client.post(
        "/api/workflows",
        json={
            "name": "Streaming Agent with RAG Tool",
            "steps": [
                {
                    "id": "assistant",
                    "name": "RAG Tool Agent",
                    "type": "agent",
                    "model": "anthropic:claude-3-5-haiku-latest",
                    "system_prompt": "Use search_collection tool before answering.",
                    "prompt_template": "{input}",
                    "enable_rag_tool": True,
                    "rag_collection": "documents",
                }
            ],
        },
    )
    wf_id = create_res.json()["id"]

    with client.stream(
        "POST",
        f"/api/workflows/{wf_id}/run/stream",
        json={"input_text": "What do PydanticAI workflows support?"},
    ) as stream_res:
        assert stream_res.status_code == 200
        raw_lines = [line for line in stream_res.iter_lines() if line]

    events = [
        json.loads(line[len("data: ") :]) for line in raw_lines if line.startswith("data: ")
    ]
    event_names = [e["event"] for e in events]
    assert "run_started" in event_names
    assert "step_started" in event_names
    assert "token_delta" in event_names
    assert "step_completed" in event_names
    assert event_names[-1] == "run_completed"
    completed_event = events[-1]["run"]
    assert completed_event["final_output"] == "Grounded answer with streaming."


def test_expression_and_llm_classifier_routing_and_cycle_guard(client: TestClient):
    # 1. Expression router branching
    expr_wf = client.post(
        "/api/workflows",
        json={
            "name": "Expression Router",
            "entry_step_id": "check",
            "steps": [
                {
                    "id": "check",
                    "name": "Check Keyword",
                    "type": "router",
                    "mode": "expression",
                    "expression_routes": [
                        {
                            "label": "urgent",
                            "source_expr": "input",
                            "operator": "contains",
                            "value": "urgent",
                            "target_step_id": "fast_track",
                        }
                    ],
                    "default_target_step_id": "standard",
                },
                {
                    "id": "fast_track",
                    "name": "Fast Track",
                    "type": "transform",
                    "operation": "template",
                    "template": "PRIORITY: {input}",
                },
                {
                    "id": "standard",
                    "name": "Standard",
                    "type": "transform",
                    "operation": "template",
                    "template": "NORMAL: {input}",
                },
            ],
        },
    ).json()

    urgent_run = client.post(
        f"/api/workflows/{expr_wf['id']}/run",
        json={"input_text": "URGENT server issue"},
    ).json()
    assert urgent_run["status"] == "completed"
    assert urgent_run["final_output"] == "PRIORITY: URGENT server issue"
    assert urgent_run["step_traces"][0]["route_label"] == "urgent"

    normal_run = client.post(
        f"/api/workflows/{expr_wf['id']}/run",
        json={"input_text": "Weekly status update"},
    ).json()
    assert normal_run["final_output"] == "NORMAL: Weekly status update"
    assert normal_run["step_traces"][0]["route_label"] == "default"

    # 2. LLM Classifier router via FunctionModel
    async def route_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Classifier agent uses structured output tool call for BaseModel output_type
        if info.output_tools:
            from pydantic_ai.messages import ToolCallPart

            tool_name = info.output_tools[0].name
            return ModelResponse(
                parts=[ToolCallPart(tool_name=tool_name, args={"route_label": "billing"})]
            )
        return ModelResponse(parts=[TextPart(content="ok")])

    client.app.dependency_overrides[get_model_resolver] = lambda: (
        lambda _m: FunctionModel(route_fn)
    )

    clf_wf = client.post(
        "/api/workflows",
        json={
            "name": "Classifier Router",
            "entry_step_id": "classify",
            "steps": [
                {
                    "id": "classify",
                    "name": "Classify Ticket",
                    "type": "router",
                    "mode": "llm_classifier",
                    "model": "google:gemini-2.5-flash",
                    "prompt_template": "{input}",
                    "classifier_routes": [
                        {
                            "label": "billing",
                            "description": "Invoices or refunds",
                            "target_step_id": "billing_fmt",
                        },
                        {
                            "label": "tech",
                            "description": "Technical issues",
                            "target_step_id": "tech_fmt",
                        },
                    ],
                    "default_target_step_id": "tech_fmt",
                },
                {
                    "id": "billing_fmt",
                    "name": "Billing Path",
                    "type": "transform",
                    "operation": "template",
                    "template": "ROUTED_TO_BILLING: {input}",
                },
                {
                    "id": "tech_fmt",
                    "name": "Tech Path",
                    "type": "transform",
                    "operation": "template",
                    "template": "ROUTED_TO_TECH: {input}",
                },
            ],
        },
    ).json()

    clf_run = client.post(
        f"/api/workflows/{clf_wf['id']}/run",
        json={"input_text": "Need invoice PDF"},
    ).json()
    assert clf_run["status"] == "completed"
    assert clf_run["final_output"] == "ROUTED_TO_BILLING: Need invoice PDF"
    assert clf_run["step_traces"][0]["route_label"] == "billing"

    # 3. Cycle guard (max_steps)
    loop_wf = client.post(
        "/api/workflows",
        json={
            "name": "Infinite Loop",
            "max_steps": 3,
            "steps": [
                {
                    "id": "loop",
                    "name": "Self Loop",
                    "type": "transform",
                    "operation": "template",
                    "template": "{input}",
                    "next_step_id": "loop",
                }
            ],
        },
    ).json()

    loop_run = client.post(
        f"/api/workflows/{loop_wf['id']}/run",
        json={"input_text": "spin"},
    ).json()
    assert loop_run["status"] == "failed"
    assert "maximum step limit" in (loop_run["error"] or "").lower()
