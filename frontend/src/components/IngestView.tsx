import {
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

interface IngestViewProps {
  activeCollection: string;
  onIngestComplete: () => Promise<void>;
  onNavigateTab: (tab: "search" | "documents") => void;
}

const ACCEPTED_EXTENSIONS = ".txt,.md,.markdown,.pdf,.docx";

export function IngestView({
  activeCollection,
  onIngestComplete,
  onNavigateTab,
}: IngestViewProps) {
  const [inputMode, setInputMode] = useState<"text" | "file">("text");
  const [rawText, setRawText] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  const [title, setTitle] = useState("");

  const [strategy, setStrategy] = useState<ChunkStrategy>("recursive");
  const [chunkSize, setChunkSize] = useState(800);
  const [chunkOverlap, setChunkOverlap] = useState(120);
  const [metaPairs, setMetaPairs] = useState<MetaPair[]>([]);

  const [preview, setPreview] = useState<ParsePreviewResponse | null>(null);
  const [editableChunks, setEditableChunks] = useState<ChunkPreview[]>([]);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [ingestLoading, setIngestLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastIngest, setLastIngest] = useState<IngestResponse | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const metaIdRef = useRef(1);

  function handleFilePick(file: File | null) {
    if (!file) return;
    setSelectedFile(file);
    setError(null);
    setLastIngest(null);
  }

  function handleDrop(event: React.DragEvent) {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      setInputMode("file");
      handleFilePick(file);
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

    if (inputMode === "text" && !rawText.trim()) {
      setError("Paste some text before previewing chunks.");
      return;
    }
    if (inputMode === "file" && !selectedFile) {
      setError("Select a .txt, .md, .pdf, or .docx file first.");
      return;
    }
    if (chunkOverlap >= chunkSize) {
      setError("Chunk overlap must be strictly smaller than chunk size.");
      return;
    }

    setPreviewLoading(true);
    try {
      const response = await api.parsePreview({
        file: inputMode === "file" ? selectedFile : null,
        rawText: inputMode === "text" ? rawText : undefined,
        title,
        strategy,
        chunkSize,
        chunkOverlap,
      });
      setPreview(response);
      setEditableChunks(response.chunks);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to parse document.");
    } finally {
      setPreviewLoading(false);
    }
  }

  function updateChunkText(index: number, nextText: string) {
    setEditableChunks((prev) =>
      prev.map((chunk) =>
        chunk.index === index
          ? {
              ...chunk,
              text: nextText,
              char_count: nextText.length,
              approx_tokens: Math.max(1, Math.ceil(nextText.length / 4)),
            }
          : chunk
      )
    );
  }

  function removeChunk(index: number) {
    setEditableChunks((prev) => prev.filter((chunk) => chunk.index !== index));
  }

  async function handleIngest() {
    if (!preview || !activeCollection) return;
    const validChunks = editableChunks.filter((c) => c.text.trim().length > 0);
    if (validChunks.length === 0) {
      setError("At least one non-empty chunk is required to store in the database.");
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
    try {
      const result = await api.ingestChunks({
        collection_name: activeCollection,
        title: preview.document.title,
        source_type: preview.document.source_type,
        chunks: validChunks.map((c) => ({ text: c.text, metadata: c.metadata })),
        extra_metadata: extraMetadata,
      });
      setLastIngest(result);
      await onIngestComplete();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to store chunks in ChromaDB.");
    } finally {
      setIngestLoading(false);
    }
  }

  return (
    <div>
      <div className="section-header">
        <div>
          <h2 className="section-title">Parse, Chunk &amp; Store Documents</h2>
          <p className="section-subtitle">
            Upload a document or paste text, inspect how it splits across boundaries, then embed and
            persist the chunks into <span className="mono">{activeCollection || "documents"}</span>.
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

      <div className="workbench-grid">
        {/* Left: Input & Chunking Controls */}
        <form className="panel" onSubmit={handlePreview}>
          <div className="panel-header">
            <h3 className="panel-title">Document Input</h3>
            <div className="segmented" style={{ width: 200 }}>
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
                Upload File
              </button>
            </div>
          </div>

          <div className="panel-body">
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
                <span className="field-label">Source File (.txt, .md, .pdf, .docx)</span>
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
                    Drop a document here or click to browse
                  </div>
                  <div className="dropzone-hint">Supports TXT, Markdown, PDF, and DOCX (up to 20 MB)</div>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept={ACCEPTED_EXTENSIONS}
                    style={{ display: "none" }}
                    onChange={(e) => handleFilePick(e.target.files?.[0] ?? null)}
                  />
                </div>

                {selectedFile && (
                  <div className="file-selected-bar">
                    <span className="mono" style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
                      {selectedFile.name} ({Math.max(1, Math.round(selectedFile.size / 1024))} KB)
                    </span>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => setSelectedFile(null)}
                      aria-label="Remove selected file"
                    >
                      <X size={14} />
                    </button>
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
                  Preview Chunks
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
              disabled={!preview || editableChunks.length === 0 || ingestLoading}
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
                  Embed &amp; Store ({editableChunks.length})
                </>
              )}
            </button>
          </div>

          {!preview ? (
            <div className="empty-state">
              <Scissors size={28} color="var(--ink-muted)" />
              <strong style={{ color: "var(--ink-primary)" }}>No chunks previewed yet</strong>
              <p>
                Paste text or drop a document on the left, tune your chunk size and strategy, then
                click <strong>Preview Chunks</strong> to inspect before storing in ChromaDB.
              </p>
            </div>
          ) : (
            <>
              <div className="stats-strip">
                <span className="stat-item">
                  Title: <strong>{preview.document.title}</strong>
                </span>
                <span className="stat-item">
                  Type: <strong className="mono">{preview.document.source_type}</strong>
                </span>
                {preview.document.page_count !== null && (
                  <span className="stat-item">
                    Pages: <strong>{preview.document.page_count}</strong>
                  </span>
                )}
                <span className="stat-item">
                  Total Chars: <strong>{preview.document.char_count.toLocaleString()}</strong>
                </span>
                <span className="stat-item">
                  Chunks: <strong>{editableChunks.length}</strong>
                </span>
              </div>

              {editableChunks.length === 0 ? (
                <div className="empty-state">
                  <p>All chunks were removed. Click Preview Chunks to regenerate.</p>
                </div>
              ) : (
                <div className="chunk-list">
                  {editableChunks.map((chunk, position) => (
                    <div className="chunk-row" key={chunk.index}>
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
                          onClick={() => removeChunk(chunk.index)}
                          title="Exclude this chunk"
                        >
                          <Trash2 size={14} />
                          Remove
                        </button>
                      </div>
                      <textarea
                        className="chunk-editor"
                        value={chunk.text}
                        onChange={(e) => updateChunkText(chunk.index, e.target.value)}
                        aria-label={`Chunk ${position + 1} text`}
                      />
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  );
}
