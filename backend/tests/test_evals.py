from fastapi.testclient import TestClient
from pydantic_ai import ModelMessage, ModelResponse, TextPart
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.deps import get_model_resolver


def _seed_doc(client: TestClient, title: str, text: str) -> None:
    res = client.post(
        "/api/ingest",
        json={
            "collection_name": "documents",
            "title": title,
            "source_type": "text",
            "chunks": [{"text": text, "metadata": {"topic": "evals"}}],
            "extra_metadata": {},
        },
    )
    assert res.status_code == 201


def test_eval_templates_and_crud(client: TestClient):
    tpl_res = client.get("/api/evals/templates")
    assert tpl_res.status_code == 200
    templates = tpl_res.json()
    assert len(templates) == 2

    create_res = client.post("/api/evals/datasets", json=templates[0]["dataset"])
    assert create_res.status_code == 201
    ds = create_res.json()
    ds_id = ds["id"]

    list_res = client.get("/api/evals/datasets")
    assert list_res.status_code == 200
    assert [d["id"] for d in list_res.json()] == [ds_id]

    updated_payload = {**templates[0]["dataset"], "name": "Renamed Eval Dataset"}
    upd_res = client.put(f"/api/evals/datasets/{ds_id}", json=updated_payload)
    assert upd_res.status_code == 200
    assert upd_res.json()["name"] == "Renamed Eval Dataset"

    del_res = client.delete(f"/api/evals/datasets/{ds_id}")
    assert del_res.status_code == 200
    assert client.get(f"/api/evals/datasets/{ds_id}").status_code == 404


def test_rag_search_eval_run_with_span_and_cost_evaluators(client: TestClient):
    _seed_doc(
        client,
        title="FastEmbed Overview",
        text="VectorVault uses FastEmbed local ONNX embeddings and ChromaDB storage.",
    )

    ds_res = client.post(
        "/api/evals/datasets",
        json={
            "name": "RAG Search Eval",
            "description": "Checks latency, cost budget, chroma.query span, and retrieved context",
            "target_type": "rag_search",
            "collection_name": "documents",
            "top_k": 3,
            "evaluators": [
                {"kind": "max_duration", "name": "FastSearch", "max_seconds": 5.0},
                {"kind": "max_cost_usd", "name": "ZeroLocalCost", "max_cost_usd": 0.001},
                {"kind": "has_matching_span", "name": "RanChroma", "value": "chroma.query"},
                {
                    "kind": "rag_context_contains",
                    "name": "HasFastEmbed",
                    "value": "FastEmbed",
                    "case_sensitive": False,
                },
            ],
            "cases": [
                {
                    "name": "fastembed_query",
                    "inputs": "FastEmbed ChromaDB local embeddings",
                }
            ],
        },
    )
    assert ds_res.status_code == 201
    ds_id = ds_res.json()["id"]

    run_res = client.post(f"/api/evals/datasets/{ds_id}/run", json={})
    assert run_res.status_code == 200
    report = run_res.json()
    assert report["status"] == "completed"
    assert report["total_cases"] == 1
    assert report["passed_cases"] == 1
    assert report["pass_rate"] == 100.0
    assert report["trace_id"]

    case_res = report["case_results"][0]
    assert case_res["passed"] is True
    assertion_map = {a["name"]: a["passed"] for a in case_res["assertions"]}
    assert assertion_map["ZeroLocalCost"] is True
    assert assertion_map["RanChroma"] is True
    assert assertion_map["HasFastEmbed"] is True

    # Eval trace is persisted and inspectable in Observability API
    trace_res = client.get(f"/api/observability/traces/{report['trace_id']}")
    assert trace_res.status_code == 200


def test_workflow_eval_run_with_llm_judge(client: TestClient):
    _seed_doc(
        client,
        title="Pydantic Evals",
        text="Pydantic Evals runs Datasets with LLMJudge and HasMatchingSpan evaluators.",
    )

    async def multi_role_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # LLMJudge calls structured output tool; workflow agent returns plain text
        if info.output_tools:
            tool_name = info.output_tools[0].name
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=tool_name,
                        args={"pass": True, "score": 1.0, "reason": "Grounded and accurate."},
                    )
                ]
            )
        return ModelResponse(
            parts=[TextPart(content="Pydantic Evals supports LLMJudge and HasMatchingSpan.")]
        )

    client.app.dependency_overrides[get_model_resolver] = lambda: (
        lambda _m: FunctionModel(multi_role_fn)
    )

    wf_res = client.post(
        "/api/workflows",
        json={
            "name": "Eval Target Workflow",
            "steps": [
                {
                    "id": "answer",
                    "name": "Answer Agent",
                    "type": "agent",
                    "model": "openai:gpt-4o-mini",
                    "system_prompt": "Answer concisely.",
                    "prompt_template": "{input}",
                }
            ],
        },
    )
    assert wf_res.status_code == 201
    wf_id = wf_res.json()["id"]

    ds_res = client.post(
        "/api/evals/datasets",
        json={
            "name": "Workflow Judge Suite",
            "target_type": "workflow",
            "workflow_id": wf_id,
            "collection_name": "documents",
            "evaluators": [
                {"kind": "contains", "name": "MentionsJudge", "value": "LLMJudge"},
                {
                    "kind": "has_matching_span",
                    "name": "RanAgentStep",
                    "value": "workflow.step.agent",
                },
                {"kind": "max_cost_usd", "name": "Budget", "max_cost_usd": 0.05},
                {
                    "kind": "llm_judge",
                    "name": "QualityJudge",
                    "rubric": "Response accurately describes Pydantic Evals.",
                    "include_input": True,
                },
            ],
            "cases": [
                {
                    "name": "pydantic_evals_question",
                    "inputs": "What does Pydantic Evals support?",
                }
            ],
        },
    )
    assert ds_res.status_code == 201
    ds_id = ds_res.json()["id"]

    run_res = client.post(
        f"/api/evals/datasets/{ds_id}/run",
        json={"judge_model": "openai:gpt-4o-mini"},
    )
    assert run_res.status_code == 200
    report = run_res.json()
    assert report["status"] == "completed"
    assert report["passed_cases"] == 1
    assert report["pass_rate"] == 100.0

    case_res = report["case_results"][0]
    assert case_res["passed"] is True
    assert any(
        a["name"] == "LLMJudge" and a["passed"] and "Grounded" in (a["reason"] or "")
        for a in case_res["assertions"]
    )

    runs_list = client.get(f"/api/evals/datasets/{ds_id}/runs")
    assert runs_list.status_code == 200
    assert len(runs_list.json()) == 1
    assert client.get(f"/api/evals/runs/{report['id']}").status_code == 200
