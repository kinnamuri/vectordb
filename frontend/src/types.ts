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
