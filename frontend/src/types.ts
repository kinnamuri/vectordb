export type ChunkStrategy = "recursive" | "markdown" | "fixed";
export type SourceType = "text" | "txt" | "md" | "pdf" | "docx";
export type IndexSpace = "cosine" | "l2" | "ip";
export type EmbeddingInputType = "document" | "query";
export type MetadataValue = string | number | boolean;

export interface HnswIndexConfig {
  space: IndexSpace;
  ef_construction: number;
  max_neighbors: number;
  ef_search: number;
}

export interface CreateCollectionPayload {
  name: string;
  embedding_provider?: string;
  embedding_model?: string;
  index_config?: Partial<HnswIndexConfig>;
}

export interface EmbeddingModelOption {
  model: string;
  dimensions: number | null;
  description: string;
}

export interface EmbeddingProviderInfo {
  provider: string;
  label: string;
  configured: boolean;
  default_model: string;
  notes: string;
  suggested_models: EmbeddingModelOption[];
}

export interface EmbeddingRequest {
  input: string | string[];
  input_type?: EmbeddingInputType;
  provider?: string;
  model?: string;
  normalize?: boolean;
}

export interface EmbeddingResponse {
  provider: string;
  model: string;
  input_type: EmbeddingInputType;
  dimensions: number;
  count: number;
  embeddings: number[][];
  approx_tokens: number;
  latency_ms: number;
}

export interface HealthInfo {
  status: string;
  chroma_path: string;
  embedding_provider: string;
  embedding_model: string;
  collections_count: number;
}

export interface CollectionInfo {
  name: string;
  chunk_count: number;
  document_count: number;
  embedding_provider: string | null;
  embedding_model: string | null;
  index_config: HnswIndexConfig;
}

export interface ParsedDocument {
  title: string;
  text: string;
  source_type: SourceType;
  page_count: number | null;
  char_count: number;
  approx_tokens: number;
  metadata: Record<string, MetadataValue>;
}

export interface ChunkPreview {
  index: number;
  text: string;
  char_count: number;
  approx_tokens: number;
  metadata: Record<string, MetadataValue>;
}

export interface ParsePreviewResponse {
  document: ParsedDocument;
  strategy: ChunkStrategy;
  chunk_size: number;
  chunk_overlap: number;
  chunks: ChunkPreview[];
}

export interface IngestResponse {
  doc_id: string;
  collection_name: string;
  title: string;
  chunk_count: number;
  embedding_model: string;
  duration_ms: number;
}

export interface BatchFilePreviewItem {
  filename: string;
  status: "ok" | "error";
  preview: ParsePreviewResponse | null;
  error: string | null;
}

export interface BatchParsePreviewResponse {
  strategy: ChunkStrategy;
  chunk_size: number;
  chunk_overlap: number;
  results: BatchFilePreviewItem[];
}

export interface BatchIngestResponse {
  collection_name: string;
  results: IngestResponse[];
  total_documents: number;
  total_chunks: number;
  embedding_model: string;
  duration_ms: number;
}

export interface DocumentSummary {
  doc_id: string;
  title: string;
  source_type: string;
  chunk_count: number;
  created_at: string;
  metadata: Record<string, unknown>;
}

export interface StoredChunk {
  id: string;
  chunk_index: number;
  text: string;
  metadata: Record<string, unknown>;
}

export interface DocumentDetail {
  doc_id: string;
  collection_name: string;
  title: string;
  source_type: string;
  chunks: StoredChunk[];
}

export interface SearchMatch {
  id: string;
  score: number;
  distance: number;
  text: string;
  metadata: Record<string, unknown>;
}

export interface SearchResponse {
  collection_name: string;
  query: string;
  matches: SearchMatch[];
}

export type TransformOperation =
  | "template"
  | "extract_json_field"
  | "join_matches"
  | "regex_extract";

export type RouteOperator =
  | "equals"
  | "not_equals"
  | "contains"
  | "gt"
  | "gte"
  | "lt"
  | "lte"
  | "is_empty"
  | "not_empty";

export interface AgentStep {
  id: string;
  name: string;
  type: "agent";
  model: string;
  system_prompt: string;
  prompt_template: string;
  output_schema: Record<string, unknown> | null;
  enable_rag_tool: boolean;
  rag_collection: string | null;
  temperature: number | null;
  next_step_id: string | null;
}

export interface RagSearchStep {
  id: string;
  name: string;
  type: "rag_search";
  collection_name: string | null;
  query_template: string;
  top_k: number;
  doc_id_filter: string | null;
  next_step_id: string | null;
}

export interface RagIngestStep {
  id: string;
  name: string;
  type: "rag_ingest";
  collection_name: string | null;
  title_template: string;
  content_template: string;
  chunk_strategy: ChunkStrategy;
  chunk_size: number;
  chunk_overlap: number;
  extra_metadata: Record<string, MetadataValue>;
  next_step_id: string | null;
}

export interface TransformStep {
  id: string;
  name: string;
  type: "transform";
  operation: TransformOperation;
  template: string;
  source_expr: string;
  param: string;
  next_step_id: string | null;
}

export interface ExpressionRoute {
  label: string;
  source_expr: string;
  operator: RouteOperator;
  value: string | number | boolean | null;
  target_step_id: string | null;
}

export interface ClassifierRoute {
  label: string;
  description: string;
  target_step_id: string | null;
}

export interface RouterStep {
  id: string;
  name: string;
  type: "router";
  mode: "expression" | "llm_classifier";
  expression_routes: ExpressionRoute[];
  classifier_routes: ClassifierRoute[];
  model: string;
  prompt_template: string;
  default_target_step_id: string | null;
}

export type WorkflowStep =
  | AgentStep
  | RagSearchStep
  | RagIngestStep
  | TransformStep
  | RouterStep;

export interface WorkflowDefinitionPayload {
  name: string;
  description: string;
  entry_step_id: string;
  max_steps: number;
  steps: WorkflowStep[];
}

export interface WorkflowDefinition extends WorkflowDefinitionPayload {
  id: string;
  created_at: string;
  updated_at: string;
}

export interface WorkflowSummary {
  id: string;
  name: string;
  description: string;
  step_count: number;
  entry_step_id: string;
  created_at: string;
  updated_at: string;
}

export interface WorkflowTemplate {
  template_id: string;
  name: string;
  description: string;
  category: string;
  definition: WorkflowDefinitionPayload;
}

export interface ProviderStatus {
  provider: "openai" | "anthropic" | "google";
  label: string;
  configured: boolean;
  env_var: string;
  suggested_models: string[];
}

export interface StepTrace {
  step_id: string;
  step_name: string;
  step_type: string;
  status: "completed" | "failed";
  started_at: string;
  duration_ms: number;
  input_preview: string;
  output: unknown;
  next_step_id: string | null;
  route_label: string | null;
  model?: string | null;
  usage: Record<string, number> | null;
  cost_usd?: number | null;
  span_id?: string | null;
  error: string | null;
}

export interface WorkflowRunRecord {
  id: string;
  workflow_id: string;
  workflow_name: string;
  status: "running" | "completed" | "failed";
  input_text: string;
  collection_name: string;
  final_output: unknown;
  step_traces: StepTrace[];
  trace_id?: string | null;
  total_cost_usd?: number;
  total_input_tokens?: number;
  total_output_tokens?: number;
  error: string | null;
  started_at: string;
  completed_at: string | null;
  duration_ms: number | null;
}

export type WorkflowStreamEvent =
  | {
      event: "run_started";
      run_id: string;
      workflow_id: string;
      started_at: string;
      trace_id?: string | null;
    }
  | {
      event: "step_started";
      step_id: string;
      step_name: string;
      step_type: string;
      step_index: number;
    }
  | { event: "token_delta"; step_id: string; delta: string }
  | { event: "step_completed"; trace: StepTrace }
  | { event: "run_completed"; run: WorkflowRunRecord }
  | { event: "run_failed"; run_id: string; error: string; run: WorkflowRunRecord };

/* Observability: Tracing, Logging, Cost & Latency Monitor */
export type SpanCategory =
  | "http"
  | "workflow"
  | "agent"
  | "llm"
  | "tool"
  | "rag"
  | "embedding"
  | "ingest"
  | "eval"
  | "other";

export type TimeWindow = "1h" | "24h" | "7d" | "30d" | "all";

export interface SpanRecord {
  span_id: string;
  trace_id: string;
  parent_span_id: string | null;
  name: string;
  category: SpanCategory;
  kind: string;
  status: "ok" | "error";
  started_at: string;
  ended_at: string;
  duration_ms: number;
  attributes: Record<string, unknown>;
  error_message: string | null;
}

export interface LogEntry {
  id: string;
  timestamp: string;
  level: string;
  logger_name: string;
  message: string;
  trace_id: string | null;
  span_id: string | null;
  request_id: string | null;
  attributes: Record<string, unknown>;
}

export interface UsageEventRecord {
  id: string;
  timestamp: string;
  trace_id: string | null;
  span_id: string | null;
  operation: string;
  category: SpanCategory;
  provider: string;
  model: string;
  collection_name: string | null;
  workflow_id: string | null;
  workflow_name: string | null;
  run_id: string | null;
  step_id: string | null;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cost_usd: number;
  latency_ms: number;
  status: "ok" | "error";
  error: string | null;
}

export interface TraceSummary {
  trace_id: string;
  root_name: string;
  category: SpanCategory;
  status: "ok" | "error";
  started_at: string;
  duration_ms: number;
  span_count: number;
  total_cost_usd: number;
  total_input_tokens: number;
  total_output_tokens: number;
}

export interface TraceDetail {
  trace_id: string;
  summary: TraceSummary;
  spans: SpanRecord[];
  logs: LogEntry[];
  usage_events: UsageEventRecord[];
}

export interface ModelCostBreakdown {
  provider: string;
  model: string;
  calls: number;
  input_tokens: number;
  output_tokens: number;
  total_cost_usd: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  error_count: number;
}

export interface OperationLatencyBreakdown {
  operation: string;
  category: SpanCategory;
  calls: number;
  total_cost_usd: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  error_count: number;
}

export interface WorkflowMonitorBreakdown {
  workflow_id: string;
  workflow_name: string;
  runs: number;
  failed_runs: number;
  total_cost_usd: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
}

export interface TimeseriesPoint {
  bucket: string;
  requests: number;
  errors: number;
  cost_usd: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
}

export interface ObservabilitySummary {
  window: TimeWindow;
  total_requests: number;
  total_traces: number;
  error_count: number;
  error_rate: number;
  total_cost_usd: number;
  total_input_tokens: number;
  total_output_tokens: number;
  avg_latency_ms: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  p99_latency_ms: number;
  by_model: ModelCostBreakdown[];
  by_operation: OperationLatencyBreakdown[];
  by_workflow: WorkflowMonitorBreakdown[];
  timeseries: TimeseriesPoint[];
}

/* Pydantic Evals */
export type EvalTargetType = "rag_search" | "workflow";

export type EvalEvaluatorKind =
  | "equals_expected"
  | "contains"
  | "is_instance"
  | "max_duration"
  | "max_cost_usd"
  | "has_matching_span"
  | "rag_context_contains"
  | "llm_judge";

export interface EvalEvaluatorSpec {
  kind: EvalEvaluatorKind;
  name?: string | null;
  value?: string | null;
  case_sensitive?: boolean;
  max_seconds?: number | null;
  max_cost_usd?: number | null;
  rubric?: string | null;
  model?: string | null;
  include_input?: boolean;
  include_expected_output?: boolean;
}

export interface EvalCaseSpec {
  name: string;
  inputs: string;
  expected_output?: unknown;
  metadata?: Record<string, unknown>;
  evaluators?: EvalEvaluatorSpec[];
}

export interface EvalDatasetPayload {
  name: string;
  description: string;
  target_type: EvalTargetType;
  workflow_id?: string | null;
  collection_name?: string | null;
  top_k: number;
  evaluators: EvalEvaluatorSpec[];
  cases: EvalCaseSpec[];
}

export interface EvalDatasetRecord extends EvalDatasetPayload {
  id: string;
  created_at: string;
  updated_at: string;
}

export interface EvalDatasetSummary {
  id: string;
  name: string;
  description: string;
  target_type: EvalTargetType;
  workflow_id: string | null;
  collection_name: string | null;
  case_count: number;
  evaluator_count: number;
  created_at: string;
  updated_at: string;
}

export interface EvalTemplate {
  template_id: string;
  name: string;
  description: string;
  category: string;
  dataset: EvalDatasetPayload;
}

export interface EvalAssertionResult {
  name: string;
  passed: boolean;
  reason: string | null;
}

export interface EvalCaseResult {
  case_name: string;
  inputs: string;
  expected_output: unknown;
  output: unknown;
  assertions: EvalAssertionResult[];
  scores: Record<string, number>;
  passed: boolean;
  duration_ms: number;
  cost_usd: number;
  trace_id: string | null;
  error: string | null;
}

export interface EvalRunRecord {
  id: string;
  dataset_id: string;
  dataset_name: string;
  target_type: EvalTargetType;
  workflow_id: string | null;
  collection_name: string | null;
  status: "completed" | "failed";
  total_cases: number;
  passed_cases: number;
  pass_rate: number;
  avg_duration_ms: number;
  total_cost_usd: number;
  case_results: EvalCaseResult[];
  trace_id: string | null;
  started_at: string;
  completed_at: string;
  duration_ms: number;
  error: string | null;
}
