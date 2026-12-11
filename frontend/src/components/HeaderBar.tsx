import {
  Activity,
  ChevronDown,
  ChevronRight,
  Database,
  FolderPlus,
  Layers,
  Search,
  Upload,
  Workflow,
} from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import type {
  CollectionInfo,
  CreateCollectionPayload,
  EmbeddingProviderInfo,
  HealthInfo,
  IndexSpace,
} from "../types";

export type ActiveTab = "ingest" | "search" | "documents" | "workflows" | "monitor";

interface HeaderBarProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  collections: CollectionInfo[];
  activeCollection: string;
  onSelectCollection: (name: string) => void;
  onCreateCollection: (payload: CreateCollectionPayload) => Promise<void>;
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
  const [providers, setProviders] = useState<EmbeddingProviderInfo[]>([]);
  const [provider, setProvider] = useState("");
  const [model, setModel] = useState("");
  const [space, setSpace] = useState<IndexSpace>("cosine");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [efConstruction, setEfConstruction] = useState(100);
  const [maxNeighbors, setMaxNeighbors] = useState(16);
  const [efSearch, setEfSearch] = useState(100);
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  const selectedCol = collections.find((c) => c.name === activeCollection);

  useEffect(() => {
    if (!showNewModal || providers.length > 0) return;
    let active = true;
    api
      .getEmbeddingProviders()
      .then((list) => {
        if (!active) return;
        setProviders(list);
        const defaultProv =
          health?.embedding_provider || list[0]?.provider || "fastembed";
        const defaultMod =
          health?.embedding_model ||
          list.find((p) => p.provider === defaultProv)?.default_model ||
          "";
        setProvider((prev) => prev || defaultProv);
        setModel((prev) => prev || defaultMod);
      })
      .catch(() => {
        // Fallback to server default when provider discovery is unavailable
      });
    return () => {
      active = false;
    };
  }, [showNewModal, providers.length, health]);

  function handleProviderChange(nextProvider: string) {
    setProvider(nextProvider);
    const info = providers.find((p) => p.provider === nextProvider);
    if (info) {
      setModel(info.default_model);
    }
  }

  function openNewModal() {
    setCreateError(null);
    setProvider(health?.embedding_provider || "fastembed");
    setModel(health?.embedding_model || "BAAI/bge-small-en-v1.5");
    setSpace("cosine");
    setEfConstruction(100);
    setMaxNeighbors(16);
    setEfSearch(100);
    setShowAdvanced(false);
    setShowNewModal(true);
  }

  async function handleCreateSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!newName.trim()) return;
    setCreating(true);
    setCreateError(null);
    try {
      await onCreateCollection({
        name: newName.trim(),
        embedding_provider: provider.trim() || undefined,
        embedding_model: model.trim() || undefined,
        index_config: {
          space,
          ef_construction: efConstruction,
          max_neighbors: maxNeighbors,
          ef_search: efSearch,
        },
      });
      setNewName("");
      setShowNewModal(false);
    } catch (err) {
      setCreateError(err instanceof Error ? err.message : "Failed to create collection.");
    } finally {
      setCreating(false);
    }
  }

  const activeProviderInfo = providers.find((p) => p.provider === provider);
  const suggestedModels = activeProviderInfo?.suggested_models ?? [];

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
                onClick={openNewModal}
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
                  ? `ChromaDB at ${health.chroma_path} (${selectedCol?.embedding_provider ?? health.embedding_provider})`
                  : healthError || "Checking backend..."
              }
            >
              <span className={`status-dot ${health ? "" : "offline"}`} />
              <span className="mono">
                {selectedCol?.embedding_model ?? (health ? health.embedding_model : "Offline")}
              </span>
            </div>
          </div>
        </div>
      </header>

      {showNewModal && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="new-col-title">
          <div className="modal-card compact">
            <div className="panel-header">
              <h2 id="new-col-title" className="panel-title">
                Create Collection &amp; Index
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

              <div className="field">
                <label htmlFor="new-collection-provider" className="field-label">
                  Embedding Provider
                </label>
                <select
                  id="new-collection-provider"
                  className="select-input"
                  value={provider}
                  onChange={(e) => handleProviderChange(e.target.value)}
                >
                  {providers.length === 0 ? (
                    <option value={provider || "fastembed"}>{provider || "fastembed"}</option>
                  ) : (
                    providers.map((item) => (
                      <option key={item.provider} value={item.provider}>
                        {item.label} {item.configured ? "" : "(needs API key)"}
                      </option>
                    ))
                  )}
                </select>
                {activeProviderInfo?.notes && (
                  <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                    {activeProviderInfo.notes}
                  </span>
                )}
              </div>

              <div className="field">
                <label htmlFor="new-collection-model" className="field-label">
                  Embedding Model
                </label>
                {suggestedModels.length > 0 && (
                  <select
                    aria-label="Suggested embedding models"
                    className="select-input"
                    value={suggestedModels.some((m) => m.model === model) ? model : "__custom__"}
                    onChange={(e) => {
                      if (e.target.value !== "__custom__") {
                        setModel(e.target.value);
                      }
                    }}
                    style={{ marginBottom: 6 }}
                  >
                    {suggestedModels.map((opt) => (
                      <option key={opt.model} value={opt.model}>
                        {opt.model}
                        {opt.dimensions ? ` (${opt.dimensions}d)` : ""}
                      </option>
                    ))}
                    <option value="__custom__">Custom model ID...</option>
                  </select>
                )}
                <input
                  id="new-collection-model"
                  className="text-input mono"
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  placeholder="Model identifier"
                />
              </div>

              <div className="field">
                <label htmlFor="new-collection-space" className="field-label">
                  Distance Metric (HNSW Space)
                </label>
                <select
                  id="new-collection-space"
                  className="select-input"
                  value={space}
                  onChange={(e) => setSpace(e.target.value as IndexSpace)}
                >
                  <option value="cosine">cosine — Normalized angular similarity (recommended)</option>
                  <option value="l2">l2 — Euclidean squared distance</option>
                  <option value="ip">ip — Inner product</option>
                </select>
              </div>

              <div>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => setShowAdvanced((v) => !v)}
                  style={{ paddingLeft: 0 }}
                >
                  {showAdvanced ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                  Advanced HNSW Index Parameters
                </button>
                {showAdvanced && (
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
                      gap: 10,
                      marginTop: 8,
                    }}
                  >
                    <div className="field">
                      <label htmlFor="hnsw-m" className="field-label">
                        M (Neighbors)
                      </label>
                      <input
                        id="hnsw-m"
                        type="number"
                        min={4}
                        max={256}
                        className="text-input tabular"
                        value={maxNeighbors}
                        onChange={(e) => setMaxNeighbors(Number(e.target.value) || 16)}
                      />
                    </div>
                    <div className="field">
                      <label htmlFor="hnsw-efc" className="field-label">
                        ef_construction
                      </label>
                      <input
                        id="hnsw-efc"
                        type="number"
                        min={10}
                        max={2048}
                        className="text-input tabular"
                        value={efConstruction}
                        onChange={(e) => setEfConstruction(Number(e.target.value) || 100)}
                      />
                    </div>
                    <div className="field">
                      <label htmlFor="hnsw-efs" className="field-label">
                        ef_search
                      </label>
                      <input
                        id="hnsw-efs"
                        type="number"
                        min={10}
                        max={2048}
                        className="text-input tabular"
                        value={efSearch}
                        onChange={(e) => setEfSearch(Number(e.target.value) || 100)}
                      />
                    </div>
                  </div>
                )}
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
