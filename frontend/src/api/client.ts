import type {
  ChunkStrategy,
  CollectionInfo,
  DocumentDetail,
  DocumentSummary,
  HealthInfo,
  IngestResponse,
  MetadataValue,
  ParsePreviewResponse,
  SearchResponse,
  SourceType,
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
};
