import type {
  BatchIngestResponse,
  BatchParsePreviewResponse,
  ChunkStrategy,
  CollectionInfo,
  DocumentDetail,
  DocumentSummary,
  HealthInfo,
  IngestResponse,
  MetadataValue,
  ParsePreviewResponse,
  ProviderStatus,
  SearchResponse,
  SourceType,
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

  createCollection(name: string): Promise<CollectionInfo> {
    return requestJson<CollectionInfo>("/api/collections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
  },

  deleteCollection(name: string): Promise<{ deleted: string }> {
    return requestJson<{ deleted: string }>(`/api/collections/${encodeURIComponent(name)}`, {
      method: "DELETE",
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
};
