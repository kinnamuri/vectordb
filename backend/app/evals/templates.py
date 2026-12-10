from app.evals.schemas import (
    EvalCaseSpec,
    EvalDatasetPayload,
    EvalEvaluatorSpec,
    EvalTemplate,
)


def get_eval_templates() -> list[EvalTemplate]:
    """Return built-in starter Pydantic Evals datasets for RAG search and Workflows."""
    return [
        EvalTemplate(
            template_id="rag-retrieval-quality",
            name="RAG Retrieval Latency & Span Check",
            description=(
                "Evaluates semantic search latency, ChromaDB query span execution, "
                "and retrieval non-empty output without requiring an external LLM key."
            ),
            category="RAG Search",
            dataset=EvalDatasetPayload(
                name="RAG Retrieval Baseline",
                description="Offline retrieval latency, span trace, and cost budget checks.",
                target_type="rag_search",
                top_k=5,
                evaluators=[
                    EvalEvaluatorSpec(kind="max_duration", name="Under2s", max_seconds=2.0),
                    EvalEvaluatorSpec(kind="max_cost_usd", name="CostBudget", max_cost_usd=0.01),
                    EvalEvaluatorSpec(
                        kind="has_matching_span",
                        name="RanChromaQuery",
                        value="chroma.query",
                    ),
                ],
                cases=[
                    EvalCaseSpec(
                        name="architecture_lookup",
                        inputs="FastEmbed ChromaDB vector store architecture",
                        metadata={"topic": "architecture"},
                    ),
                    EvalCaseSpec(
                        name="chunking_strategy_lookup",
                        inputs="chunking strategy recursive markdown overlap",
                        metadata={"topic": "chunking"},
                    ),
                ],
            ),
        ),
        EvalTemplate(
            template_id="workflow-qa-groundedness",
            name="Workflow Groundedness + LLMJudge",
            description=(
                "Evaluates a custom workflow end-to-end with span verification, latency SLA, "
                "cost budget, and LLMJudge semantic grading."
            ),
            category="Workflow + LLMJudge",
            dataset=EvalDatasetPayload(
                name="Workflow Quality Benchmark",
                description="End-to-end workflow assertions combining spans, cost, and LLMJudge.",
                target_type="workflow",
                evaluators=[
                    EvalEvaluatorSpec(kind="max_duration", name="Under15s", max_seconds=15.0),
                    EvalEvaluatorSpec(kind="max_cost_usd", name="CostBudget", max_cost_usd=0.05),
                    EvalEvaluatorSpec(
                        kind="has_matching_span",
                        name="RanWorkflowSpan",
                        value="workflow.step.",
                    ),
                    EvalEvaluatorSpec(
                        kind="llm_judge",
                        name="GroundedAnswer",
                        rubric=(
                            "The response directly addresses the user input clearly, "
                            "stays factual, and avoids hallucinated claims."
                        ),
                        include_input=True,
                        include_expected_output=False,
                    ),
                ],
                cases=[
                    EvalCaseSpec(
                        name="summarize_system",
                        inputs="Explain how VectorVault stores and searches document embeddings.",
                        metadata={"category": "qa"},
                    ),
                    EvalCaseSpec(
                        name="workflow_capabilities",
                        inputs="What step types are supported in VectorVault workflows?",
                        metadata={"category": "workflows"},
                    ),
                ],
            ),
        ),
    ]
