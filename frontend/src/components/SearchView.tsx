import { Loader2, Search } from "lucide-react";
import { useState } from "react";
import { api } from "../api/client";
import type { DocumentSummary, SearchMatch } from "../types";

interface SearchViewProps {
  activeCollection: string;
  documents: DocumentSummary[];
}

export function SearchView({ activeCollection, documents }: SearchViewProps) {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [docFilter, setDocFilter] = useState("");
  const [matches, setMatches] = useState<SearchMatch[]>([]);
  const [searchedQuery, setSearchedQuery] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSearch(event: React.FormEvent) {
    event.preventDefault();
    if (!query.trim() || !activeCollection) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.search(activeCollection, {
        query: query.trim(),
        top_k: topK,
        doc_id_filter: docFilter || null,
      });
      setMatches(res.matches);
      setSearchedQuery(res.query);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Semantic search failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <div className="section-header">
        <div>
          <h2 className="section-title">Semantic Search</h2>
          <p className="section-subtitle">
            Query <span className="mono">{activeCollection}</span> by meaning using vector cosine
            similarity.
          </p>
        </div>
      </div>

      <div className="panel" style={{ marginBottom: 20 }}>
        <form className="panel-body" onSubmit={handleSearch}>
          <div className="search-bar">
            <input
              className="text-input"
              placeholder="Ask a question or describe a concept..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Semantic search query"
            />
            <select
              className="select-input"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              aria-label="Number of results"
            >
              <option value={3}>Top 3</option>
              <option value={5}>Top 5</option>
              <option value={10}>Top 10</option>
              <option value={20}>Top 20</option>
            </select>
            <select
              className="select-input"
              value={docFilter}
              onChange={(e) => setDocFilter(e.target.value)}
              aria-label="Filter by document"
            >
              <option value="">All documents ({documents.length})</option>
              {documents.map((doc) => (
                <option key={doc.doc_id} value={doc.doc_id}>
                  {doc.title}
                </option>
              ))}
            </select>
            <button type="submit" className="btn btn-primary" disabled={loading || !query.trim()}>
              {loading ? (
                <>
                  <Loader2 size={15} className="spin" />
                  Searching...
                </>
              ) : (
                <>
                  <Search size={15} />
                  Search
                </>
              )}
            </button>
          </div>

          {error && <div className="banner banner-error">{error}</div>}
        </form>
      </div>

      <div className="panel">
        <div className="panel-header">
          <h3 className="panel-title">
            {searchedQuery === null
              ? "Results"
              : `${matches.length} ${matches.length === 1 ? "match" : "matches"} for "${searchedQuery}"`}
          </h3>
        </div>

        {searchedQuery === null ? (
          <div className="empty-state">
            <Search size={26} color="var(--ink-muted)" />
            <strong style={{ color: "var(--ink-primary)" }}>Run a vector query</strong>
            <p>
              Enter a natural-language query above to embed it and retrieve the closest matching
              document chunks from ChromaDB.
            </p>
          </div>
        ) : matches.length === 0 ? (
          <div className="empty-state">
            <strong style={{ color: "var(--ink-primary)" }}>No matching chunks found</strong>
            <p>
              This collection has no stored vectors matching your filter yet. Ingest a document
              first, then search again.
            </p>
          </div>
        ) : (
          <div>
            {matches.map((match, idx) => {
              const title = String(match.metadata.title ?? "Untitled");
              const chunkIdx = Number(match.metadata.chunk_index ?? 0) + 1;
              const totalChunks = Number(match.metadata.total_chunks ?? 1);
              const scorePct = Math.round(Math.max(0, Math.min(1, match.score)) * 100);

              return (
                <article className="result-row" key={match.id}>
                  <div className="chunk-row-header">
                    <div className="chunk-meta-group">
                      <span className="badge badge-accent mono">#{idx + 1}</span>
                      <strong style={{ fontSize: 14 }}>{title}</strong>
                      <span className="badge tabular">
                        Chunk {chunkIdx}/{totalChunks}
                      </span>
                      {typeof match.metadata.section === "string" && (
                        <span className="badge">{match.metadata.section}</span>
                      )}
                    </div>

                    <div className="chunk-meta-group">
                      <div className="score-bar-track" aria-hidden="true">
                        <div className="score-bar-fill" style={{ width: `${scorePct}%` }} />
                      </div>
                      <span className="badge mono">{match.score.toFixed(3)} sim</span>
                    </div>
                  </div>

                  <p className="result-text">{match.text}</p>

                  <details className="meta-details">
                    <summary>Inspect metadata &amp; vector distance ({match.distance})</summary>
                    <pre className="meta-pre">{JSON.stringify(match.metadata, null, 2)}</pre>
                  </details>
                </article>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
