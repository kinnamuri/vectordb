import {
  AlertCircle,
  CheckCircle2,
  Database,
  FileText,
  Loader2,
  Plus,
  Scissors,
  Trash2,
  UploadCloud,
  X,
} from "lucide-react";
import { useRef, useState } from "react";
import { api } from "../api/client";
import type {
  BatchIngestResponse,
  ChunkPreview,
  ChunkStrategy,
  IngestResponse,
  MetadataValue,
  ParsePreviewResponse,
} from "../types";

interface MetaPair {
  id: number;
  key: string;
  value: string;
}

interface PreviewDocumentItem {
  id: string;
  filename: string;
  status: "ok" | "error";
  preview: ParsePreviewResponse | null;
  editableChunks: ChunkPreview[];
  error: string | null;
}

interface IngestViewProps {
  activeCollection: string;
  onIngestComplete: () => Promise<void>;
  onNavigateTab: (tab: "search" | "documents") => void;
}

const ACCEPTED_EXTENSIONS = ".txt,.md,.markdown,.pdf,.docx";

function fileKey(file: File): string {
  return `${file.name}:${file.size}:${file.lastModified}`;
}

export function IngestView({
  activeCollection,
  onIngestComplete,
  onNavigateTab,
}: IngestViewProps) {
  const [inputMode, setInputMode] = useState<"text" | "file">("text");
  const [rawText, setRawText] = useState("");
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const [title, setTitle] = useState("");

  const [strategy, setStrategy] = useState<ChunkStrategy>("recursive");
  const [chunkSize, setChunkSize] = useState(800);
  const [chunkOverlap, setChunkOverlap] = useState(120);
  const [metaPairs, setMetaPairs] = useState<MetaPair[]>([]);

  const [previewDocs, setPreviewDocs] = useState<PreviewDocumentItem[]>([]);
  const [activePreviewId, setActivePreviewId] = useState<string>("");
  const [previewLoading, setPreviewLoading] = useState(false);
  const [ingestLoading, setIngestLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastIngest, setLastIngest] = useState<IngestResponse | null>(null);
  const [lastBatchIngest, setLastBatchIngest] = useState<BatchIngestResponse | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const metaIdRef = useRef(1);

  function addFiles(incoming: FileList | File[] | null) {
    if (!incoming || incoming.length === 0) return;
    const nextList = Array.from(incoming);
    setSelectedFiles((prev) => {
      const seen = new Set(prev.map(fileKey));
      const merged = [...prev];
      for (const f of nextList) {
        if (!seen.has(fileKey(f))) {
          seen.add(fileKey(f));
          merged.push(f);
        }
      }
      return merged;
    });
    setError(null);
    setLastIngest(null);
    setLastBatchIngest(null);
  }

  function removeFile(target: File) {
    const key = fileKey(target);
    setSelectedFiles((prev) => prev.filter((f) => fileKey(f) !== key));
  }

  function handleDrop(event: React.DragEvent) {
    event.preventDefault();
    setDragging(false);
    if (event.dataTransfer.files?.length > 0) {
      setInputMode("file");
      addFiles(event.dataTransfer.files);
    }
  }

  function addMetaPair() {
    setMetaPairs((prev) => [...prev, { id: metaIdRef.current++, key: "", value: "" }]);
  }

  function updateMetaPair(id: number, field: "key" | "value", next: string) {
    setMetaPairs((prev) => prev.map((p) => (p.id === id ? { ...p, [field]: next } : p)));
  }

  function removeMetaPair(id: number) {
    setMetaPairs((prev) => prev.filter((p) => p.id !== id));
  }

  async function handlePreview(event: React.FormEvent) {
    event.preventDefault();
    setError(null);
    setLastIngest(null);
    setLastBatchIngest(null);

    if (inputMode === "text" && !rawText.trim()) {
      setError("Paste some text before previewing chunks.");
      return;
    }
    if (inputMode === "file" && selectedFiles.length === 0) {
      setError("Select one or more .txt, .md, .pdf, or .docx files first.");
      return;
    }
    if (chunkOverlap >= chunkSize) {
      setError("Chunk overlap must be strictly smaller than chunk size.");
      return;
    }

    setPreviewLoading(true);
    try {
      if (inputMode === "text" || selectedFiles.length === 1) {
        const response = await api.parsePreview({
          file: inputMode === "file" ? selectedFiles[0] : null,
          rawText: inputMode === "text" ? rawText : undefined,
          title,
          strategy,
          chunkSize,
          chunkOverlap,
        });
        const item: PreviewDocumentItem = {
          id: "doc-0",
          filename: inputMode === "file" ? selectedFiles[0].name : response.document.title,
          status: "ok",
          preview: response,
          editableChunks: response.chunks,
          error: null,
        };
        setPreviewDocs([item]);
        setActivePreviewId(item.id);
      } else {
        const batchRes = await api.parsePreviewBatch({
          files: selectedFiles,
          strategy,
          chunkSize,
          chunkOverlap,
        });
        const items: PreviewDocumentItem[] = batchRes.results.map((res, idx) => ({
          id: `doc-${idx}`,
          filename: res.filename,
          status: res.status,
          preview: res.preview,
          editableChunks: res.preview?.chunks ?? [],
          error: res.error,
        }));
        setPreviewDocs(items);
        setActivePreviewId(items[0]?.id ?? "");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to parse document(s).");
    } finally {
      setPreviewLoading(false);
    }
  }

  function updateChunkText(docId: string, chunkIndex: number, nextText: string) {
    setPreviewDocs((prev) =>
      prev.map((doc) =>
        doc.id === docId
          ? {
              ...doc,
              editableChunks: doc.editableChunks.map((chunk) =>
                chunk.index === chunkIndex
                  ? {
                      ...chunk,
                      text: nextText,
                      char_count: nextText.length,
                      approx_tokens: Math.max(1, Math.ceil(nextText.length / 4)),
                    }
                  : chunk
              ),
            }
          : doc
      )
    );
  }

  function removeChunk(docId: string, chunkIndex: number) {
    setPreviewDocs((prev) =>
      prev.map((doc) =>
        doc.id === docId
          ? {
              ...doc,
              editableChunks: doc.editableChunks.filter((chunk) => chunk.index !== chunkIndex),
            }
          : doc
      )
    );
  }

  function removePreviewDoc(docId: string) {
    setPreviewDocs((prev) => {
      const next = prev.filter((doc) => doc.id !== docId);
      if (activePreviewId === docId) {
        setActivePreviewId(next[0]?.id ?? "");
      }
      return next;
    });
  }

  const readyDocs = previewDocs.filter(
    (d) =>
      d.status === "ok" &&
      d.preview !== null &&
      d.editableChunks.some((c) => c.text.trim().length > 0)
  );
  const totalChunksToIngest = readyDocs.reduce(
    (sum, doc) => sum + doc.editableChunks.filter((c) => c.text.trim().length > 0).length,
    0
  );

  async function handleIngest() {
    if (!activeCollection || readyDocs.length === 0) {
      setError("At least one document with a non-empty chunk is required.");
      return;
    }

    const extraMetadata: Record<string, MetadataValue> = {};
    for (const pair of metaPairs) {
      const k = pair.key.trim();
      const v = pair.value.trim();
      if (k && v) {
        extraMetadata[k] = v;
      }
    }

    setIngestLoading(true);
    setError(null);
    setLastIngest(null);
    setLastBatchIngest(null);

    try {
      if (readyDocs.length === 1 && previewDocs.length === 1) {
        const doc = readyDocs[0];
        const validChunks = doc.editableChunks.filter((c) => c.text.trim().length > 0);
        const result = await api.ingestChunks({
          collection_name: activeCollection,
          title: doc.preview!.document.title,
          source_type: doc.preview!.document.source_type,
          chunks: validChunks.map((c) => ({ text: c.text, metadata: c.metadata })),
          extra_metadata: extraMetadata,
        });
        setLastIngest(result);
      } else {
        const result = await api.ingestBatch({
          collection_name: activeCollection,
          documents: readyDocs.map((doc) => ({
            title: doc.preview!.document.title,
            source_type: doc.preview!.document.source_type,
            chunks: doc.editableChunks
              .filter((c) => c.text.trim().length > 0)
              .map((c) => ({ text: c.text, metadata: c.metadata })),
          })),
          extra_metadata: extraMetadata,
        });
        setLastBatchIngest(result);
      }
      await onIngestComplete();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to store chunks in ChromaDB.");
    } finally {
      setIngestLoading(false);
    }
  }

  const activeDoc =
    previewDocs.find((doc) => doc.id === activePreviewId) ?? previewDocs[0] ?? null;

  return (
    <div>
      <div className="section-header">
        <div>
          <h2 className="section-title">Parse, Chunk &amp; Store Documents</h2>
          <p className="section-subtitle">
            Upload one or multiple documents or paste text, inspect how they split across
            boundaries, then embed and persist chunks into{" "}
            <span className="mono">{activeCollection || "documents"}</span>.
          </p>
        </div>
      </div>

      {error && (
        <div className="banner banner-error" style={{ marginBottom: 16 }}>
          <span>{error}</span>
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => setError(null)}>
            <X size={14} />
          </button>
        </div>
      )}

      {lastIngest && (
        <div className="banner banner-success" style={{ marginBottom: 16 }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <CheckCircle2 size={16} />
            Stored <strong>{lastIngest.chunk_count}</strong> chunks from{" "}
            <strong>{lastIngest.title}</strong> into{" "}
            <span className="mono">{lastIngest.collection_name}</span> ({lastIngest.duration_ms} ms)
          </span>
          <div style={{ display: "flex", gap: 8 }}>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onNavigateTab("search")}
            >
              Query Collection
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onNavigateTab("documents")}
            >
              View Documents
            </button>
          </div>
        </div>
      )}

      {lastBatchIngest && (
        <div className="banner banner-success" style={{ marginBottom: 16 }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <CheckCircle2 size={16} />
            Stored <strong>{lastBatchIngest.total_chunks}</strong> chunks across{" "}
            <strong>{lastBatchIngest.total_documents}</strong> documents into{" "}
            <span className="mono">{lastBatchIngest.collection_name}</span> (
            {lastBatchIngest.duration_ms} ms)
          </span>
          <div style={{ display: "flex", gap: 8 }}>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onNavigateTab("search")}
            >
              Query Collection
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onNavigateTab("documents")}
            >
              View Documents
            </button>
          </div>
        </div>
      )}

      <div className="workbench-grid">
        {/* Left: Input & Chunking Controls */}
        <form className="panel" onSubmit={handlePreview}>
          <div className="panel-header">
            <h3 className="panel-title">Document Input</h3>
            <div className="segmented" style={{ width: 214 }}>
              <button
                type="button"
                className={`segmented-btn ${inputMode === "text" ? "active" : ""}`}
                onClick={() => setInputMode("text")}
              >
                <FileText size={14} />
                Paste Text
              </button>
              <button
                type="button"
                className={`segmented-btn ${inputMode === "file" ? "active" : ""}`}
                onClick={() => setInputMode("file")}
              >
                <UploadCloud size={14} />
                Upload Files
              </button>
            </div>
          </div>

          <div className="panel-body">
            {(inputMode === "text" || selectedFiles.length <= 1) && (
              <div className="field">
                <label htmlFor="doc-title" className="field-label">
                  Document Title
                  <span style={{ fontWeight: 400, color: "var(--ink-muted)" }}>Optional</span>
                </label>
                <input
                  id="doc-title"
                  className="text-input"
                  placeholder={
                    inputMode === "file" ? "Defaults to filename" : "e.g. Q4 Architecture Notes"
                  }
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                />
              </div>
            )}

            {inputMode === "text" ? (
              <div className="field">
                <label htmlFor="raw-text-area" className="field-label">
                  Document Content
                  <span className="tabular" style={{ fontWeight: 400, color: "var(--ink-muted)" }}>
                    {rawText.length.toLocaleString()} chars
                  </span>
                </label>
                <textarea
                  id="raw-text-area"
                  className="textarea-input"
                  placeholder="Paste plain text or Markdown here..."
                  value={rawText}
                  onChange={(e) => setRawText(e.target.value)}
                />
              </div>
            ) : (
              <div className="field">
                <div className="field-label">
                  <span>Source Files (.txt, .md, .pdf, .docx)</span>
                  {selectedFiles.length > 0 && (
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => setSelectedFiles([])}
                    >
                      Clear all ({selectedFiles.length})
                    </button>
                  )}
                </div>
                <div
                  className={`dropzone ${dragging ? "dragging" : ""}`}
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={handleDrop}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      fileInputRef.current?.click();
                    }
                  }}
                >
                  <UploadCloud size={22} color="var(--accent)" />
                  <div style={{ fontWeight: 550 }}>
                    Drop one or multiple documents here, or click to browse
                  </div>
                  <div className="dropzone-hint">
                    Supports TXT, Markdown, PDF, and DOCX (up to 20 MB per file)
                  </div>
                  <input
                    ref={fileInputRef}
                    type="file"
                    multiple
                    accept={ACCEPTED_EXTENSIONS}
                    style={{ display: "none" }}
                    onChange={(e) => {
                      addFiles(e.target.files);
                      e.target.value = "";
                    }}
                  />
                </div>

                {selectedFiles.length > 0 && (
                  <div className="file-queue-list">
                    {selectedFiles.map((file) => (
                      <div className="file-selected-bar" key={fileKey(file)}>
                        <span
                          className="mono"
                          style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                        >
                          {file.name} ({Math.max(1, Math.round(file.size / 1024))} KB)
                        </span>
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={() => removeFile(file)}
                          aria-label={`Remove ${file.name}`}
                        >
                          <X size={14} />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            <div className="field">
              <span className="field-label">Chunking Strategy</span>
              <div className="segmented three">
                {(["recursive", "markdown", "fixed"] as ChunkStrategy[]).map((option) => (
                  <button
                    key={option}
                    type="button"
                    className={`segmented-btn ${strategy === option ? "active" : ""}`}
                    onClick={() => setStrategy(option)}
                  >
                    {option === "recursive"
                      ? "Recursive"
                      : option === "markdown"
                        ? "Markdown"
                        : "Fixed"}
                  </button>
                ))}
              </div>
            </div>

            <div className="field">
              <label htmlFor="chunk-size-range" className="field-label">
                Chunk Size (characters)
                <span className="mono">{chunkSize}</span>
              </label>
              <div className="range-row">
                <input
                  id="chunk-size-range"
                  type="range"
                  className="range-input"
                  min={150}
                  max={3000}
                  step={50}
                  value={chunkSize}
                  onChange={(e) => {
                    const next = Number(e.target.value);
                    setChunkSize(next);
                    if (chunkOverlap >= next) {
                      setChunkOverlap(Math.max(0, next - 50));
                    }
                  }}
                />
                <input
                  type="number"
                  className="text-input mono"
                  min={100}
                  max={8000}
                  value={chunkSize}
                  onChange={(e) => setChunkSize(Number(e.target.value) || 100)}
                  aria-label="Chunk size in characters"
                />
              </div>
            </div>

            <div className="field">
              <label htmlFor="chunk-overlap-range" className="field-label">
                Chunk Overlap (characters)
                <span className="mono">{chunkOverlap}</span>
              </label>
              <div className="range-row">
                <input
                  id="chunk-overlap-range"
                  type="range"
                  className="range-input"
                  min={0}
                  max={Math.min(600, Math.max(0, chunkSize - 50))}
                  step={20}
                  value={chunkOverlap}
                  onChange={(e) => setChunkOverlap(Number(e.target.value))}
                />
                <input
                  type="number"
                  className="text-input mono"
                  min={0}
                  max={Math.max(0, chunkSize - 1)}
                  value={chunkOverlap}
                  onChange={(e) => setChunkOverlap(Number(e.target.value) || 0)}
                  aria-label="Chunk overlap in characters"
                />
              </div>
            </div>

            <div className="field">
              <div className="field-label">
                <span>Custom Metadata</span>
                <button type="button" className="btn btn-ghost btn-sm" onClick={addMetaPair}>
                  <Plus size={13} />
                  Add Tag
                </button>
              </div>
              {metaPairs.map((pair) => (
                <div className="meta-row" key={pair.id}>
                  <input
                    className="text-input"
                    placeholder="key (e.g. team)"
                    value={pair.key}
                    onChange={(e) => updateMetaPair(pair.id, "key", e.target.value)}
                  />
                  <input
                    className="text-input"
                    placeholder="value (e.g. infra)"
                    value={pair.value}
                    onChange={(e) => updateMetaPair(pair.id, "value", e.target.value)}
                  />
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => removeMetaPair(pair.id)}
                    aria-label="Remove metadata tag"
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              ))}
            </div>

            <button type="submit" className="btn btn-secondary" disabled={previewLoading}>
              {previewLoading ? (
                <>
                  <Loader2 size={15} className="spin" />
                  Parsing &amp; Chunking...
                </>
              ) : (
                <>
                  <Scissors size={15} />
                  {inputMode === "file" && selectedFiles.length > 1
                    ? `Preview Chunks (${selectedFiles.length} files)`
                    : "Preview Chunks"}
                </>
              )}
            </button>
          </div>
        </form>

        {/* Right: Chunk Preview & Persist */}
        <section className="panel" aria-label="Chunk preview inspector">
          <div className="panel-header">
            <h3 className="panel-title">Chunk Preview</h3>
            <button
              type="button"
              className="btn btn-primary"
              disabled={readyDocs.length === 0 || ingestLoading}
              onClick={handleIngest}
            >
              {ingestLoading ? (
                <>
                  <Loader2 size={15} className="spin" />
                  Embedding &amp; Storing...
                </>
              ) : (
                <>
                  <Database size={15} />
                  {readyDocs.length > 1
                    ? `Embed & Store All (${totalChunksToIngest} chunks · ${readyDocs.length} docs)`
                    : `Embed & Store (${totalChunksToIngest})`}
                </>
              )}
            </button>
          </div>

          {previewDocs.length === 0 ? (
            <div className="empty-state">
              <Scissors size={28} color="var(--ink-muted)" />
              <strong style={{ color: "var(--ink-primary)" }}>No chunks previewed yet</strong>
              <p>
                Paste text or drop one or more documents on the left, tune your chunk size and
                strategy, then click <strong>Preview Chunks</strong> to inspect before storing in
                ChromaDB.
              </p>
            </div>
          ) : (
            <>
              {previewDocs.length > 1 && (
                <div className="batch-tabs-strip">
                  {previewDocs.map((doc) => {
                    const isSelected = activeDoc?.id === doc.id;
                    return (
                      <div
                        key={doc.id}
                        className={`batch-doc-pill ${isSelected ? "active" : ""} ${
                          doc.status === "error" ? "error" : ""
                        }`}
                      >
                        <button
                          type="button"
                          className="batch-doc-pill-btn"
                          onClick={() => setActivePreviewId(doc.id)}
                        >
                          <span className="batch-doc-name">{doc.filename}</span>
                          <span className="badge mono">
                            {doc.status === "error" ? "error" : `${doc.editableChunks.length}`}
                          </span>
                        </button>
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          style={{ padding: "2px 4px" }}
                          onClick={() => removePreviewDoc(doc.id)}
                          title="Exclude file from batch"
                        >
                          <X size={12} />
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}

              {activeDoc?.status === "error" ? (
                <div className="empty-state">
                  <AlertCircle size={26} color="var(--danger)" />
                  <strong style={{ color: "var(--danger)" }}>
                    Failed to parse {activeDoc.filename}
                  </strong>
                  <p>{activeDoc.error}</p>
                </div>
              ) : (
                activeDoc?.preview && (
                  <>
                    <div className="stats-strip">
                      <span className="stat-item">
                        Title: <strong>{activeDoc.preview.document.title}</strong>
                      </span>
                      <span className="stat-item">
                        Type:{" "}
                        <strong className="mono">{activeDoc.preview.document.source_type}</strong>
                      </span>
                      {activeDoc.preview.document.page_count !== null && (
                        <span className="stat-item">
                          Pages: <strong>{activeDoc.preview.document.page_count}</strong>
                        </span>
                      )}
                      <span className="stat-item">
                        Total Chars:{" "}
                        <strong>{activeDoc.preview.document.char_count.toLocaleString()}</strong>
                      </span>
                      <span className="stat-item">
                        Chunks: <strong>{activeDoc.editableChunks.length}</strong>
                      </span>
                    </div>

                    {activeDoc.editableChunks.length === 0 ? (
                      <div className="empty-state">
                        <p>All chunks were removed. Click Preview Chunks to regenerate.</p>
                      </div>
                    ) : (
                      <div className="chunk-list">
                        {activeDoc.editableChunks.map((chunk, position) => (
                          <div className="chunk-row" key={`${activeDoc.id}-${chunk.index}`}>
                            <div className="chunk-row-header">
                              <div className="chunk-meta-group">
                                <span className="badge badge-accent mono">
                                  Chunk #{position + 1}
                                </span>
                                <span className="badge tabular">
                                  {chunk.char_count} chars · ~{chunk.approx_tokens} tok
                                </span>
                                {typeof chunk.metadata.section === "string" && (
                                  <span className="badge">{chunk.metadata.section}</span>
                                )}
                              </div>
                              <button
                                type="button"
                                className="btn btn-ghost btn-sm"
                                onClick={() => removeChunk(activeDoc.id, chunk.index)}
                                title="Exclude this chunk"
                              >
                                <Trash2 size={14} />
                                Remove
                              </button>
                            </div>
                            <textarea
                              className="chunk-editor"
                              value={chunk.text}
                              onChange={(e) =>
                                updateChunkText(activeDoc.id, chunk.index, e.target.value)
                              }
                              aria-label={`Chunk ${position + 1} text`}
                            />
                          </div>
                        ))}
                      </div>
                    )}
                  </>
                )
              )}
            </>
          )}
        </section>
      </div>
    </div>
  );
}
