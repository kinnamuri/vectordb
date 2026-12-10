import { Activity, Database, FolderPlus, Layers, Search, Upload, Workflow } from "lucide-react";
import { useState } from "react";
import type { CollectionInfo, HealthInfo } from "../types";

export type ActiveTab = "ingest" | "search" | "documents" | "workflows" | "monitor";

interface HeaderBarProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  collections: CollectionInfo[];
  activeCollection: string;
  onSelectCollection: (name: string) => void;
  onCreateCollection: (name: string) => Promise<void>;
  health: HealthInfo | null;
  healthError: string | null;
}

export function HeaderBar({
  activeTab,
  onSelectTab,
  collections,
  activeCollection,
  onSelectCollection,
  onCreateCollection,
  health,
  healthError,
}: HeaderBarProps) {
  const [showNewModal, setShowNewModal] = useState(false);
  const [newName, setNewName] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  async function handleCreateSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!newName.trim()) return;
    setCreating(true);
    setCreateError(null);
    try {
      await onCreateCollection(newName.trim());
      setNewName("");
      setShowNewModal(false);
    } catch (err) {
      setCreateError(err instanceof Error ? err.message : "Failed to create collection.");
    } finally {
      setCreating(false);
    }
  }

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              <Database size={17} />
            </div>
            <h1 className="brand-name">VectorVault</h1>
          </div>

          <nav className="nav-tabs" aria-label="Workspace views">
            <button
              type="button"
              className={`nav-tab ${activeTab === "ingest" ? "active" : ""}`}
              onClick={() => onSelectTab("ingest")}
            >
              <Upload size={15} />
              Ingest &amp; Chunk
            </button>
            <button
              type="button"
              className={`nav-tab ${activeTab === "search" ? "active" : ""}`}
              onClick={() => onSelectTab("search")}
            >
              <Search size={15} />
              Search
            </button>
            <button
              type="button"
              className={`nav-tab ${activeTab === "documents" ? "active" : ""}`}
              onClick={() => onSelectTab("documents")}
            >
              <Layers size={15} />
              Documents
            </button>
            <button
              type="button"
              className={`nav-tab ${activeTab === "workflows" ? "active" : ""}`}
              onClick={() => onSelectTab("workflows")}
            >
              <Workflow size={15} />
              Workflows
            </button>
            <button
              type="button"
              className={`nav-tab ${activeTab === "monitor" ? "active" : ""}`}
              onClick={() => onSelectTab("monitor")}
            >
              <Activity size={15} />
              Monitor
            </button>
          </nav>

          <div className="topbar-controls">
            <div className="collection-picker">
              <label htmlFor="collection-select" className="field-label" style={{ marginRight: 4 }}>
                Collection
              </label>
              <select
                id="collection-select"
                className="select-input"
                value={activeCollection}
                onChange={(e) => onSelectCollection(e.target.value)}
                disabled={collections.length === 0}
              >
                {collections.map((col) => (
                  <option key={col.name} value={col.name}>
                    {col.name} ({col.document_count} docs)
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => {
                  setCreateError(null);
                  setShowNewModal(true);
                }}
                title="Create new collection"
              >
                <FolderPlus size={14} />
                New
              </button>
            </div>

            <div
              className="status-pill"
              title={
                health
                  ? `ChromaDB at ${health.chroma_path} (${health.embedding_provider})`
                  : healthError || "Checking backend..."
              }
            >
              <span className={`status-dot ${health ? "" : "offline"}`} />
              <span className="mono">{health ? health.embedding_model : "Offline"}</span>
            </div>
          </div>
        </div>
      </header>

      {showNewModal && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="new-col-title">
          <div className="modal-card compact">
            <div className="panel-header">
              <h2 id="new-col-title" className="panel-title">
                Create Collection
              </h2>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setShowNewModal(false)}
              >
                Cancel
              </button>
            </div>
            <form onSubmit={handleCreateSubmit} className="panel-body">
              <div className="field">
                <label htmlFor="new-collection-name" className="field-label">
                  Collection Name
                </label>
                <input
                  id="new-collection-name"
                  className="text-input"
                  placeholder="e.g. engineering_docs"
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  autoFocus
                  required
                />
                <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                  Letters, numbers, hyphens, and underscores (3–63 characters).
                </span>
              </div>

              {createError && <div className="banner banner-error">{createError}</div>}

              <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setShowNewModal(false)}
                >
                  Cancel
                </button>
                <button type="submit" className="btn btn-primary" disabled={creating || !newName.trim()}>
                  {creating ? "Creating..." : "Create Collection"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </>
  );
}
