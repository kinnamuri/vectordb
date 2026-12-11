import type {
  BatchIngestResponse,
  BatchParsePreviewResponse,
  ChunkStrategy,
  CollectionInfo,
  CreateCollectionPayload,
  DocumentDetail,
  DocumentSummary,
  EmbeddingProviderInfo,
  EmbeddingRequest,
  EmbeddingResponse,
  EvalDatasetPayload,
  EvalDatasetRecord,
  EvalDatasetSummary,
  EvalRunRecord,
  EvalTemplate,
  HealthInfo,
  IngestResponse,
  LogEntry,
  MetadataValue,
  ObservabilitySummary,
  ParsePreviewResponse,
  ProviderStatus,
  SearchResponse,
  SourceType,
  TimeWindow,
  TraceDetail,
  TraceSummary,
  WorkflowDefinition,
  WorkflowDefinitionPayload,
  WorkflowRunRecord,
  WorkflowStreamEvent,
  WorkflowSummary,
  WorkflowTemplate,
} from "../types";

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const data = await response.json();
      if (typeof data?.detail === "string") {
        detail = data.detail;
      } else if (Array.isArray(data?.detail) && data.detail[0]?.msg) {
        detail = String(data.detail[0].msg);
      }
    } catch {
      // keep fallback message
    }
    throw new ApiError(detail, response.status);
  }
  return response.json() as Promise<T>;
}

export const api = {
  getHealth(): Promise<HealthInfo> {
    return requestJson<HealthInfo>("/api/health");
  },

  listCollections(): Promise<CollectionInfo[]> {
    return requestJson<CollectionInfo[]>("/api/collections");
  },

  getCollection(name: string): Promise<CollectionInfo> {
    return requestJson<CollectionInfo>(`/api/collections/${encodeURIComponent(name)}`);
  },

  createCollection(payload: CreateCollectionPayload): Promise<CollectionInfo> {
    return requestJson<CollectionInfo>("/api/collections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  updateCollectionIndex(name: string, efSearch: number): Promise<CollectionInfo> {
    return requestJson<CollectionInfo>(
      `/api/collections/${encodeURIComponent(name)}/index`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ef_search: efSearch }),
      }
    );
  },

  deleteCollection(name: string): Promise<{ deleted: string }> {
    return requestJson<{ deleted: string }>(`/api/collections/${encodeURIComponent(name)}`, {
      method: "DELETE",
    });
  },

  getEmbeddingProviders(): Promise<EmbeddingProviderInfo[]> {
    return requestJson<EmbeddingProviderInfo[]>("/api/embeddings/providers");
  },

  generateEmbeddings(payload: EmbeddingRequest): Promise<EmbeddingResponse> {
    return requestJson<EmbeddingResponse>("/api/embeddings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  parsePreview(params: {
    file?: File | null;
    rawText?: string;
    title?: string;
    strategy: ChunkStrategy;
    chunkSize: number;
    chunkOverlap: number;
  }): Promise<ParsePreviewResponse> {
    const form = new FormData();
    if (params.file) {
      form.append("file", params.file);
    } else if (params.rawText) {
      form.append("raw_text", params.rawText);
    }
    if (params.title?.trim()) {
      form.append("title", params.title.trim());
    }
    form.append("strategy", params.strategy);
    form.append("chunk_size", String(params.chunkSize));
    form.append("chunk_overlap", String(params.chunkOverlap));

    return requestJson<ParsePreviewResponse>("/api/parse-preview", {
      method: "POST",
      body: form,
    });
  },

  ingestChunks(payload: {
    collection_name: string;
    title: string;
    source_type: SourceType;
    chunks: { text: string; metadata: Record<string, MetadataValue> }[];
    extra_metadata: Record<string, MetadataValue>;
  }): Promise<IngestResponse> {
    return requestJson<IngestResponse>("/api/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  parsePreviewBatch(params: {
    files: File[];
    strategy: ChunkStrategy;
    chunkSize: number;
    chunkOverlap: number;
  }): Promise<BatchParsePreviewResponse> {
    const form = new FormData();
    for (const file of params.files) {
      form.append("files", file);
    }
    form.append("strategy", params.strategy);
    form.append("chunk_size", String(params.chunkSize));
    form.append("chunk_overlap", String(params.chunkOverlap));

    return requestJson<BatchParsePreviewResponse>("/api/parse-preview/batch", {
      method: "POST",
      body: form,
    });
  },

  ingestBatch(payload: {
    collection_name: string;
    documents: {
      title: string;
      source_type: SourceType;
      chunks: { text: string; metadata: Record<string, MetadataValue> }[];
      extra_metadata?: Record<string, MetadataValue>;
    }[];
    extra_metadata: Record<string, MetadataValue>;
  }): Promise<BatchIngestResponse> {
    return requestJson<BatchIngestResponse>("/api/ingest/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  listDocuments(collectionName: string): Promise<DocumentSummary[]> {
    return requestJson<DocumentSummary[]>(
      `/api/collections/${encodeURIComponent(collectionName)}/documents`
    );
  },

  getDocument(collectionName: string, docId: string): Promise<DocumentDetail> {
    return requestJson<DocumentDetail>(
      `/api/collections/${encodeURIComponent(collectionName)}/documents/${encodeURIComponent(docId)}`
    );
  },

  deleteDocument(
    collectionName: string,
    docId: string
  ): Promise<{ doc_id: string; deleted_chunks: number }> {
    return requestJson<{ doc_id: string; deleted_chunks: number }>(
      `/api/collections/${encodeURIComponent(collectionName)}/documents/${encodeURIComponent(docId)}`,
      { method: "DELETE" }
    );
  },

  search(
    collectionName: string,
    payload: { query: string; top_k: number; doc_id_filter?: string | null }
  ): Promise<SearchResponse> {
    return requestJson<SearchResponse>(
      `/api/collections/${encodeURIComponent(collectionName)}/search`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    );
  },

  getWorkflowProviders(): Promise<ProviderStatus[]> {
    return requestJson<ProviderStatus[]>("/api/workflows/providers");
  },

  getWorkflowTemplates(): Promise<WorkflowTemplate[]> {
    return requestJson<WorkflowTemplate[]>("/api/workflows/templates");
  },

  listWorkflows(): Promise<WorkflowSummary[]> {
    return requestJson<WorkflowSummary[]>("/api/workflows");
  },

  getWorkflow(workflowId: string): Promise<WorkflowDefinition> {
    return requestJson<WorkflowDefinition>(`/api/workflows/${encodeURIComponent(workflowId)}`);
  },

  createWorkflow(payload: WorkflowDefinitionPayload): Promise<WorkflowDefinition> {
    return requestJson<WorkflowDefinition>("/api/workflows", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  updateWorkflow(
    workflowId: string,
    payload: WorkflowDefinitionPayload
  ): Promise<WorkflowDefinition> {
    return requestJson<WorkflowDefinition>(`/api/workflows/${encodeURIComponent(workflowId)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  deleteWorkflow(workflowId: string): Promise<{ deleted: string }> {
    return requestJson<{ deleted: string }>(`/api/workflows/${encodeURIComponent(workflowId)}`, {
      method: "DELETE",
    });
  },

  listWorkflowRuns(workflowId: string): Promise<WorkflowRunRecord[]> {
    return requestJson<WorkflowRunRecord[]>(
      `/api/workflows/${encodeURIComponent(workflowId)}/runs`
    );
  },

  async streamWorkflowRun(
    workflowId: string,
    payload: { input_text: string; collection_name?: string | null },
    onEvent: (event: WorkflowStreamEvent) => void,
    signal?: AbortSignal
  ): Promise<void> {
    const response = await fetch(`/api/workflows/${encodeURIComponent(workflowId)}/run/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
    if (!response.ok) {
      let detail = `Workflow stream failed (${response.status})`;
      try {
        const data = await response.json();
        if (typeof data?.detail === "string") {
          detail = data.detail;
        }
      } catch {
        // keep fallback message
      }
      throw new ApiError(detail, response.status);
    }
    if (!response.body) {
      throw new Error("Streaming response body is unavailable.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const dispatchBlock = (block: string) => {
      const lines = block.split(/\r?\n/);
      const dataLines: string[] = [];
      for (const line of lines) {
        if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
      if (dataLines.length === 0) return;
      const parsed = JSON.parse(dataLines.join("\n")) as WorkflowStreamEvent;
      onEvent(parsed);
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary = buffer.search(/\r?\n\r?\n/);
      while (boundary !== -1) {
        const block = buffer.slice(0, boundary);
        const sepMatch = buffer.slice(boundary).match(/^\r?\n\r?\n/);
        const sepLen = sepMatch ? sepMatch[0].length : 2;
        buffer = buffer.slice(boundary + sepLen);
        if (block.trim()) {
          dispatchBlock(block);
        }
        boundary = buffer.search(/\r?\n\r?\n/);
      }
    }
    if (buffer.trim()) {
      dispatchBlock(buffer);
    }
  },

  getObservabilitySummary(window: TimeWindow = "24h"): Promise<ObservabilitySummary> {
    return requestJson<ObservabilitySummary>(
      `/api/observability/summary?window=${encodeURIComponent(window)}`
    );
  },

  listTraces(params?: {
    limit?: number;
    category?: string;
    status?: string;
    q?: string;
  }): Promise<TraceSummary[]> {
    const qs = new URLSearchParams();
    if (params?.limit) qs.set("limit", String(params.limit));
    if (params?.category && params.category !== "all") qs.set("category", params.category);
    if (params?.status && params.status !== "all") qs.set("status", params.status);
    if (params?.q?.trim()) qs.set("q", params.q.trim());
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return requestJson<TraceSummary[]>(`/api/observability/traces${suffix}`);
  },

  getTraceDetail(traceId: string): Promise<TraceDetail> {
    return requestJson<TraceDetail>(
      `/api/observability/traces/${encodeURIComponent(traceId)}`
    );
  },

  listLogs(params?: {
    limit?: number;
    level?: string;
    trace_id?: string;
    q?: string;
  }): Promise<LogEntry[]> {
    const qs = new URLSearchParams();
    if (params?.limit) qs.set("limit", String(params.limit));
    if (params?.level && params.level !== "ALL") qs.set("level", params.level);
    if (params?.trace_id?.trim()) qs.set("trace_id", params.trace_id.trim());
    if (params?.q?.trim()) qs.set("q", params.q.trim());
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return requestJson<LogEntry[]>(`/api/observability/logs${suffix}`);
  },

  clearObservability(): Promise<{
    deleted_spans: number;
    deleted_logs: number;
    deleted_usage_events: number;
  }> {
    return requestJson("/api/observability/data", { method: "DELETE" });
  },

  getEvalTemplates(): Promise<EvalTemplate[]> {
    return requestJson<EvalTemplate[]>("/api/evals/templates");
  },

  listEvalDatasets(): Promise<EvalDatasetSummary[]> {
    return requestJson<EvalDatasetSummary[]>("/api/evals/datasets");
  },

  getEvalDataset(datasetId: string): Promise<EvalDatasetRecord> {
    return requestJson<EvalDatasetRecord>(
      `/api/evals/datasets/${encodeURIComponent(datasetId)}`
    );
  },

  createEvalDataset(payload: EvalDatasetPayload): Promise<EvalDatasetRecord> {
    return requestJson<EvalDatasetRecord>("/api/evals/datasets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  updateEvalDataset(datasetId: string, payload: EvalDatasetPayload): Promise<EvalDatasetRecord> {
    return requestJson<EvalDatasetRecord>(
      `/api/evals/datasets/${encodeURIComponent(datasetId)}`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    );
  },

  deleteEvalDataset(datasetId: string): Promise<{ deleted: string }> {
    return requestJson<{ deleted: string }>(
      `/api/evals/datasets/${encodeURIComponent(datasetId)}`,
      { method: "DELETE" }
    );
  },

  listEvalRuns(datasetId: string): Promise<EvalRunRecord[]> {
    return requestJson<EvalRunRecord[]>(
      `/api/evals/datasets/${encodeURIComponent(datasetId)}/runs`
    );
  },

  runEvalDataset(
    datasetId: string,
    payload?: {
      workflow_id?: string | null;
      collection_name?: string | null;
      judge_model?: string | null;
    }
  ): Promise<EvalRunRecord> {
    return requestJson<EvalRunRecord>(
      `/api/evals/datasets/${encodeURIComponent(datasetId)}/run`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload ?? {}),
      }
    );
  },
};
