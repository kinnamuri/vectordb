import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api/client";
import { DocumentsView } from "./components/DocumentsView";
import { HeaderBar, type ActiveTab } from "./components/HeaderBar";
import { IngestView } from "./components/IngestView";
import { MonitorView } from "./components/MonitorView";
import { SearchView } from "./components/SearchView";
import { WorkflowsView } from "./components/WorkflowsView";
import type {
  CollectionInfo,
  CreateCollectionPayload,
  DocumentSummary,
  HealthInfo,
} from "./types";

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("ingest");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [collections, setCollections] = useState<CollectionInfo[]>([]);
  const [activeCollection, setActiveCollection] = useState("documents");
  const activeCollectionRef = useRef(activeCollection);
  activeCollectionRef.current = activeCollection;

  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [docsLoading, setDocsLoading] = useState(false);
  const [inspectTraceId, setInspectTraceId] = useState<string | null>(null);

  const refreshWorkspace = useCallback(async (targetCollection?: string) => {
    try {
      const [healthRes, colsRes] = await Promise.all([api.getHealth(), api.listCollections()]);
      setHealth(healthRes);
      setHealthError(null);
      setCollections(colsRes);

      const desired = targetCollection ?? activeCollectionRef.current;
      const resolvedCollection =
        colsRes.find((c) => c.name === desired)?.name ?? colsRes[0]?.name ?? "";
      setActiveCollection(resolvedCollection);

      if (resolvedCollection) {
        setDocsLoading(true);
        try {
          const docsRes = await api.listDocuments(resolvedCollection);
          setDocuments(docsRes);
        } finally {
          setDocsLoading(false);
        }
      } else {
        setDocuments([]);
      }
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : "Backend API unavailable.");
    }
  }, []);

  useEffect(() => {
    void refreshWorkspace();
  }, [refreshWorkspace]);

  async function handleSelectCollection(name: string) {
    setActiveCollection(name);
    setDocsLoading(true);
    try {
      const docsRes = await api.listDocuments(name);
      setDocuments(docsRes);
    } finally {
      setDocsLoading(false);
    }
  }

  async function handleCreateCollection(payload: CreateCollectionPayload) {
    const created = await api.createCollection(payload);
    await refreshWorkspace(created.name);
  }

  async function handleDeleteCollection(name: string) {
    await api.deleteCollection(name);
    const remaining = collections.filter((c) => c.name !== name);
    await refreshWorkspace(remaining[0]?.name ?? "");
  }

  return (
    <div className="app-shell">
      <HeaderBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        collections={collections}
        activeCollection={activeCollection}
        onSelectCollection={(name) => void handleSelectCollection(name)}
        onCreateCollection={handleCreateCollection}
        health={health}
        healthError={healthError}
      />

      <main className="main-content">
        {healthError && (
          <div className="banner banner-error" style={{ marginBottom: 18 }}>
            <span>
              Unable to reach the FastAPI backend ({healthError}). Ensure uvicorn is running on port
              8000.
            </span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => void refreshWorkspace()}
            >
              Retry
            </button>
          </div>
        )}

        {activeTab === "ingest" && (
          <IngestView
            activeCollection={activeCollection}
            onIngestComplete={() => refreshWorkspace(activeCollection)}
            onNavigateTab={(tab) => setActiveTab(tab)}
          />
        )}

        {activeTab === "search" && (
          <SearchView activeCollection={activeCollection} documents={documents} />
        )}

        {activeTab === "documents" && (
          <DocumentsView
            activeCollection={activeCollection}
            collections={collections}
            documents={documents}
            loading={docsLoading}
            onRefresh={() => refreshWorkspace(activeCollection)}
            onDeleteCollection={handleDeleteCollection}
          />
        )}

        {activeTab === "workflows" && (
          <WorkflowsView
            activeCollection={activeCollection}
            collections={collections}
            onWorkspaceChanged={() => refreshWorkspace(activeCollection)}
            onInspectTrace={(traceId) => {
              setInspectTraceId(traceId);
              setActiveTab("monitor");
            }}
          />
        )}

        {activeTab === "monitor" && (
          <MonitorView
            collections={collections}
            activeCollection={activeCollection}
            initialTraceId={inspectTraceId}
            onClearInitialTraceId={() => setInspectTraceId(null)}
          />
        )}
      </main>
    </div>
  );
}

export default App;
