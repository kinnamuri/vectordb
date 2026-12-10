from app.workflows.schemas import (
    AgentStep,
    ClassifierRoute,
    ExpressionRoute,
    RagIngestStep,
    RagSearchStep,
    RouterStep,
    TransformStep,
    WorkflowDefinitionPayload,
    WorkflowTemplate,
)


def get_workflow_templates() -> list[WorkflowTemplate]:
    """Return built-in starter templates covering RAG, routing, and structured extraction."""
    return [
        WorkflowTemplate(
            template_id="rag-qa-citations",
            name="RAG Q&A with Citations",
            description=(
                "Retrieves top matching chunks from ChromaDB and synthesizes a grounded "
                "answer with explicit source citations."
            ),
            category="RAG",
            definition=WorkflowDefinitionPayload(
                name="RAG Q&A with Citations",
                description=(
                    "Semantic retrieval from ChromaDB followed by grounded PydanticAI synthesis."
                ),
                entry_step_id="retrieve",
                steps=[
                    RagSearchStep(
                        id="retrieve",
                        name="Retrieve Context",
                        query_template="{input}",
                        top_k=5,
                        next_step_id="answer",
                    ),
                    AgentStep(
                        id="answer",
                        name="Grounded Answer",
                        model="openai:gpt-4o-mini",
                        system_prompt=(
                            "Answer the user question strictly from the provided context. "
                            "Cite the document title and chunk index for every claim. "
                            "If the context does not contain the answer, state that clearly."
                        ),
                        prompt_template=(
                            "Question:\n{input}\n\n"
                            "Retrieved Context:\n{steps.retrieve.output.context_text}"
                        ),
                        next_step_id=None,
                    ),
                ],
            ),
        ),
        WorkflowTemplate(
            template_id="adaptive-rag-router",
            name="Adaptive KB Router",
            description=(
                "Classifies whether a query requires knowledge-base lookup or general reasoning, "
                "then routes via pydantic-graph branching."
            ),
            category="Routing",
            definition=WorkflowDefinitionPayload(
                name="Adaptive KB Router",
                description=(
                    "LLM classifier routes between ChromaDB RAG retrieval and direct response."
                ),
                entry_step_id="route_intent",
                steps=[
                    RouterStep(
                        id="route_intent",
                        name="Classify Intent",
                        mode="llm_classifier",
                        model="openai:gpt-4o-mini",
                        prompt_template=(
                            "Decide whether this user request should search internal documents "
                            "or be answered directly.\n\nUser request:\n{input}"
                        ),
                        classifier_routes=[
                            ClassifierRoute(
                                label="knowledge_base",
                                description=(
                                    "Questions about ingested documents, specs, policies, "
                                    "notes, or domain facts."
                                ),
                                target_step_id="kb_search",
                            ),
                            ClassifierRoute(
                                label="general_chat",
                                description=(
                                    "General coding, brainstorming, math, or conversational "
                                    "requests not tied to stored docs."
                                ),
                                target_step_id="direct_agent",
                            ),
                        ],
                        default_target_step_id="kb_search",
                    ),
                    RagSearchStep(
                        id="kb_search",
                        name="Search Knowledge Base",
                        query_template="{input}",
                        top_k=5,
                        next_step_id="check_hits",
                    ),
                    RouterStep(
                        id="check_hits",
                        name="Check Search Hits",
                        mode="expression",
                        expression_routes=[
                            ExpressionRoute(
                                label="has_matches",
                                source_expr="steps.kb_search.output.match_count",
                                operator="gt",
                                value=0,
                                target_step_id="kb_answer",
                            ),
                        ],
                        default_target_step_id="direct_agent",
                    ),
                    AgentStep(
                        id="kb_answer",
                        name="KB Grounded Response",
                        model="openai:gpt-4o-mini",
                        system_prompt=(
                            "Answer using the retrieved knowledge-base context and cite sources."
                        ),
                        prompt_template=(
                            "Question: {input}\n\n"
                            "Context:\n{steps.kb_search.output.context_text}"
                        ),
                        next_step_id=None,
                    ),
                    AgentStep(
                        id="direct_agent",
                        name="Direct Assistant",
                        model="openai:gpt-4o-mini",
                        system_prompt="Provide a clear, concise response.",
                        prompt_template="{input}",
                        next_step_id=None,
                    ),
                ],
            ),
        ),
        WorkflowTemplate(
            template_id="structured-extract-ingest",
            name="Extract & Store Insights",
            description=(
                "Extracts structured JSON insights using PydanticAI StructuredDict, formats a "
                "markdown brief, and ingests it back into ChromaDB."
            ),
            category="Automation",
            definition=WorkflowDefinitionPayload(
                name="Extract & Store Insights",
                description=(
                    "Structured JSON extraction -> Markdown transform -> ChromaDB ingestion."
                ),
                entry_step_id="extract",
                steps=[
                    AgentStep(
                        id="extract",
                        name="Structured Extractor",
                        model="openai:gpt-4o-mini",
                        system_prompt="Extract concise structured insights from the input text.",
                        prompt_template="{input}",
                        output_schema={
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "summary": {"type": "string"},
                                "key_points": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "topic": {"type": "string"},
                            },
                            "required": ["title", "summary", "key_points", "topic"],
                        },
                        next_step_id="format_note",
                    ),
                    TransformStep(
                        id="format_note",
                        name="Format Markdown Note",
                        operation="template",
                        template=(
                            "# {steps.extract.output.title}\n\n"
                            "Topic: {steps.extract.output.topic}\n\n"
                            "## Summary\n{steps.extract.output.summary}\n\n"
                            "## Key Points\n{steps.extract.output.key_points}"
                        ),
                        next_step_id="save_to_chroma",
                    ),
                    RagIngestStep(
                        id="save_to_chroma",
                        name="Store Insight in ChromaDB",
                        title_template="{steps.extract.output.title}",
                        content_template="{steps.format_note.output}",
                        chunk_strategy="markdown",
                        chunk_size=800,
                        chunk_overlap=100,
                        extra_metadata={"origin": "workflow_insight"},
                        next_step_id=None,
                    ),
                ],
            ),
        ),
    ]
