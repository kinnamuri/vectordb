export type ChunkStrategy = "recursive" | "markdown" | "fixed";
export type SourceType = "text" | "txt" | "md" | "pdf" | "docx";
export type MetadataValue = string | number | boolean;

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
  embedding_model: string | null;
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
  usage: Record<string, number> | null;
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
  error: string | null;
  started_at: string;
  completed_at: string | null;
  duration_ms: number | null;
}

export type WorkflowStreamEvent =
  | { event: "run_started"; run_id: string; workflow_id: string; started_at: string }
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
