import { Eye, Layers, Loader2, Trash2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { CollectionInfo, DocumentDetail, DocumentSummary } from "../types";

interface DocumentsViewProps {
  activeCollection: string;
  collections: CollectionInfo[];
  documents: DocumentSummary[];
  loading: boolean;
  onRefresh: () => Promise<void>;
  onDeleteCollection: (name: string) => Promise<void>;
}

function formatDate(iso: string): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function DocumentsView({
  activeCollection,
  collections,
  documents,
  loading,
  onRefresh,
  onDeleteCollection,
}: DocumentsViewProps) {
  const [inspecting, setInspecting] = useState<DocumentDetail | null>(null);
  const [inspectLoading, setInspectLoading] = useState(false);
  const [deletingDocId, setDeletingDocId] = useState<string | null>(null);
  const [deletingCol, setDeletingCol] = useState(false);
  const [savingIndex, setSavingIndex] = useState(false);
  const [efSearchInput, setEfSearchInput] = useState<number>(100);
  const [error, setError] = useState<string | null>(null);

  const currentCol = collections.find((c) => c.name === activeCollection);

  useEffect(() => {
    if (currentCol?.index_config) {
      setEfSearchInput(currentCol.index_config.ef_search);
    }
  }, [currentCol?.name, currentCol?.index_config?.ef_search]);

  async function handleSaveEfSearch() {
    if (!currentCol) return;
    setSavingIndex(true);
    setError(null);
    try {
      await api.updateCollectionIndex(activeCollection, efSearchInput);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update index configuration.");
    } finally {
      setSavingIndex(false);
    }
  }

  async function handleInspect(docId: string) {
    setInspectLoading(true);
    setError(null);
    try {
      const detail = await api.getDocument(activeCollection, docId);
      setInspecting(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load document chunks.");
    } finally {
      setInspectLoading(false);
    }
  }

  async function handleDeleteDoc(doc: DocumentSummary) {
    if (!window.confirm(`Delete "${doc.title}" (${doc.chunk_count} chunks) from ${activeCollection}?`)) {
      return;
    }
    setDeletingDocId(doc.doc_id);
    setError(null);
    try {
      await api.deleteDocument(activeCollection, doc.doc_id);
      if (inspecting?.doc_id === doc.doc_id) {
        setInspecting(null);
      }
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete document.");
    } finally {
      setDeletingDocId(null);
    }
  }

  async function handleDeleteCol() {
    if (collections.length <= 1) return;
    if (
      !window.confirm(
        `Delete collection "${activeCollection}" and all ${currentCol?.chunk_count ?? 0} stored chunks?`
      )
    ) {
      return;
    }
    setDeletingCol(true);
    setError(null);
    try {
      await onDeleteCollection(activeCollection);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete collection.");
    } finally {
      setDeletingCol(false);
    }
  }

  return (
    <div>
      <div className="section-header">
        <div>
          <h2 className="section-title">Collection &amp; Documents</h2>
          <p className="section-subtitle">
            Manage documents persisted in <span className="mono">{activeCollection}</span> — inspect
            stored chunks, metadata tags, or remove obsolete records.
          </p>
        </div>

        <div style={{ display: "flex", gap: 8 }}>
          <button type="button" className="btn btn-secondary" onClick={onRefresh} disabled={loading}>
            Refresh
          </button>
          {collections.length > 1 && (
            <button
              type="button"
              className="btn btn-danger"
              onClick={handleDeleteCol}
              disabled={deletingCol}
            >
              <Trash2 size={14} />
              Delete Collection
            </button>
          )}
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

      <div className="panel">
        <div className="stats-strip">
          <span className="stat-item">
            Collection: <strong className="mono">{activeCollection}</strong>
          </span>
          <span className="stat-item">
            Documents: <strong>{documents.length}</strong>
          </span>
          <span className="stat-item">
            Total Chunks: <strong>{currentCol?.chunk_count ?? 0}</strong>
          </span>
          <span className="stat-item">
            Embedder:{" "}
            <strong className="mono">
              {currentCol?.embedding_provider ? `${currentCol.embedding_provider}:` : ""}
              {currentCol?.embedding_model ?? "default"}
            </strong>
          </span>
          {currentCol?.index_config && (
            <>
              <span className="stat-item">
                Index Space: <strong className="mono">{currentCol.index_config.space}</strong>
              </span>
              <span className="stat-item">
                HNSW:{" "}
                <strong className="mono">
                  M={currentCol.index_config.max_neighbors}, ef_c=
                  {currentCol.index_config.ef_construction}
                </strong>
              </span>
              <span className="stat-item" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <label htmlFor="doc-ef-search">ef_search:</label>
                <input
                  id="doc-ef-search"
                  type="number"
                  min={10}
                  max={2048}
                  className="text-input tabular"
                  style={{ width: 76, padding: "2px 6px", fontSize: 12 }}
                  value={efSearchInput}
                  onChange={(e) => setEfSearchInput(Number(e.target.value) || 100)}
                />
                {efSearchInput !== currentCol.index_config.ef_search && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={handleSaveEfSearch}
                    disabled={savingIndex}
                  >
                    {savingIndex ? "Saving..." : "Apply"}
                  </button>
                )}
              </span>
            </>
          )}
        </div>

        {loading ? (
          <div className="empty-state">
            <Loader2 size={24} className="spin" color="var(--accent)" />
            <p>Loading stored documents...</p>
          </div>
        ) : documents.length === 0 ? (
          <div className="empty-state">
            <Layers size={26} color="var(--ink-muted)" />
            <strong style={{ color: "var(--ink-primary)" }}>No documents stored yet</strong>
            <p>
              Use the <strong>Ingest &amp; Chunk</strong> tab to parse a document and persist its
              vectors into this collection.
            </p>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Title</th>
                  <th>Source</th>
                  <th>Chunks</th>
                  <th>Metadata</th>
                  <th>Stored</th>
                  <th style={{ textAlign: "right" }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((doc) => {
                  const extraEntries = Object.entries(doc.metadata);
                  return (
                    <tr key={doc.doc_id}>
                      <td>
                        <div style={{ fontWeight: 600 }}>{doc.title}</div>
                        <div className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                          {doc.doc_id}
                        </div>
                      </td>
                      <td>
                        <span className="badge mono">{doc.source_type}</span>
                      </td>
                      <td className="tabular">{doc.chunk_count}</td>
                      <td>
                        {extraEntries.length === 0 ? (
                          <span style={{ color: "var(--ink-muted)" }}>—</span>
                        ) : (
                          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                            {extraEntries.slice(0, 4).map(([k, v]) => (
                              <span key={k} className="badge mono">
                                {k}: {String(v)}
                              </span>
                            ))}
                          </div>
                        )}
                      </td>
                      <td className="tabular" style={{ color: "var(--ink-secondary)" }}>
                        {formatDate(doc.created_at)}
                      </td>
                      <td style={{ textAlign: "right" }}>
                        <div style={{ display: "inline-flex", gap: 6 }}>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => handleInspect(doc.doc_id)}
                            disabled={inspectLoading}
                          >
                            <Eye size={14} />
                            Inspect
                          </button>
                          <button
                            type="button"
                            className="btn btn-danger btn-sm"
                            onClick={() => handleDeleteDoc(doc)}
                            disabled={deletingDocId === doc.doc_id}
                          >
                            <Trash2 size={14} />
                            Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {inspecting && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-labelledby="inspect-doc-title"
        >
          <div className="modal-card">
            <div className="panel-header">
              <div>
                <h3 id="inspect-doc-title" className="panel-title">
                  {inspecting.title}
                </h3>
                <span className="mono" style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                  {inspecting.doc_id} · {inspecting.chunks.length} stored chunks
                </span>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setInspecting(null)}
                aria-label="Close chunk inspector"
              >
                <X size={16} />
              </button>
            </div>

            <div className="modal-body">
              {inspecting.chunks.map((chunk) => (
                <div className="chunk-row" key={chunk.id} style={{ padding: "12px 4px" }}>
                  <div className="chunk-row-header">
                    <div className="chunk-meta-group">
                      <span className="badge badge-accent mono">
                        Chunk #{chunk.chunk_index + 1}
                      </span>
                      <span className="badge mono">{chunk.id}</span>
                      {typeof chunk.metadata.section === "string" && (
                        <span className="badge">{chunk.metadata.section}</span>
                      )}
                    </div>
                    <span className="badge tabular">{chunk.text.length} chars</span>
                  </div>
                  <p className="result-text">{chunk.text}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
