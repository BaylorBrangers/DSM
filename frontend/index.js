const API_BASE = window.DSM_API || "http://127.0.0.1:8000";

function App() {
  const [query, setQuery] = React.useState("");
  const [hits, setHits] = React.useState(null);
  const [error, setError] = React.useState(null);
  const [loading, setLoading] = React.useState(false);

  const handleSearch = async () => {
    const text = query.trim();
    if (!text) {
      setError("Enter a description or symptom phrase");
      setHits(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const response = await fetch(`${API_BASE}/search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: text, k: 5 }),
      });
      if (!response.ok) {
        throw new Error(`API ${response.status}`);
      }
      const data = await response.json();
      setHits(data.hits || []);
    } catch (err) {
      setHits(null);
      setError(
        `Could not reach the API at ${API_BASE}. Start it with: uvicorn Backend.main:app --reload --port 8000`
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ padding: "20px", fontFamily: "Arial, sans-serif", maxWidth: "720px" }}>
      <h1>Disorder search</h1>
      <p style={{ color: "#444" }}>
        Semantic search over diagnostic descriptions using PubMedBERT embeddings.
      </p>
      <input
        type="text"
        placeholder="e.g. intrusive memories after trauma"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") handleSearch();
        }}
        style={{ padding: "8px", width: "320px" }}
      />
      <button onClick={handleSearch} style={{ marginLeft: "10px", padding: "8px" }} disabled={loading}>
        {loading ? "Searching…" : "Search"}
      </button>
      {error && <p style={{ marginTop: "20px", color: "#a00" }}>{error}</p>}
      {hits && !hits.length && !error && (
        <p style={{ marginTop: "20px" }}>No matches.</p>
      )}
      {hits && hits.length > 0 && (
        <ul style={{ marginTop: "20px" }}>
          {hits.map((hit) => (
            <li key={hit.id} style={{ marginBottom: "16px" }}>
              <strong>{hit.name}</strong>
              {" "}
              <span style={{ color: "#666" }}>
                ({hit.category}; cluster {hit.cluster_id}; score {hit.score.toFixed(3)})
              </span>
              <div>{hit.criteria}</div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

ReactDOM.render(<App />, document.getElementById("root"));
