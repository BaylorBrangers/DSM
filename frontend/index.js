const API_BASE = window.DSM_API || "http://127.0.0.1:8000";

const SPACES = [
  { id: "symptoms", label: "Symptoms" },
  { id: "criteria", label: "Diagnostic criteria" },
];

const GROUPINGS = [
  { id: "cluster", label: "Clusters" },
  { id: "drug_class", label: "Drug class" },
  { id: "medication", label: "Specific drug" },
];

const METHODS = [
  { id: "hierarchical", label: "Hierarchical" },
  { id: "optics", label: "OPTICS" },
];

const CLUSTER_COLORS = [
  "#3b6ea5",
  "#b15c38",
  "#2f7d4a",
  "#7a4e9a",
  "#a1842a",
  "#3d7a78",
  "#8c3d55",
  "#4e5b73",
];

function colorFor(clusterId) {
  if (String(clusterId) === "-1") return "#888";
  const index = Number(clusterId);
  if (Number.isNaN(index)) return "#666";
  return CLUSTER_COLORS[((index % CLUSTER_COLORS.length) + CLUSTER_COLORS.length) % CLUSTER_COLORS.length];
}

function Scatter({ points }) {
  if (!points || !points.length) return null;
  const width = 640;
  const height = 380;
  const pad = 28;
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  const scaleX = (value) => pad + ((value - minX) / spanX) * (width - pad * 2);
  const scaleY = (value) => height - pad - ((value - minY) / spanY) * (height - pad * 2);

  return (
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="UMAP scatter of disorders" style={{ width: "100%", maxWidth: width, background: "#fafafa", border: "1px solid #ddd" }}>
      {points.map((point) => (
        <circle key={point.id} cx={scaleX(point.x)} cy={scaleY(point.y)} r="7" fill={colorFor(point.cluster_id)}>
          <title>{`${point.name} · cluster ${point.cluster_id}`}</title>
        </circle>
      ))}
    </svg>
  );
}

function Pill({ active, onClick, children }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      style={{
        padding: "6px 10px",
        marginRight: "8px",
        marginBottom: "8px",
        border: "1px solid #888",
        background: active ? "#1f3b57" : "#fff",
        color: active ? "#fff" : "#222",
        cursor: "pointer",
      }}
    >
      {children}
    </button>
  );
}

function MedicineLine({ items, emptyLabel }) {
  if (!items || !items.length) {
    return <span style={{ color: "#666" }}>{emptyLabel}</span>;
  }
  return (
    <span>
      {items.map((item, index) => (
        <span key={item.name}>
          {index > 0 ? ", " : ""}
          {item.name}
          {item.count ? ` (${item.count})` : ""}
          {item.class && !item.count ? ` · ${item.class}` : ""}
        </span>
      ))}
    </span>
  );
}

function App() {
  const [space, setSpace] = React.useState("symptoms");
  const [by, setBy] = React.useState("cluster");
  const [method, setMethod] = React.useState("hierarchical");
  const [view, setView] = React.useState(null);
  const [points, setPoints] = React.useState([]);
  const [error, setError] = React.useState(null);
  const [loading, setLoading] = React.useState(true);
  const [query, setQuery] = React.useState("");
  const [hits, setHits] = React.useState(null);
  const [searchError, setSearchError] = React.useState(null);

  React.useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    Promise.all([
      fetch(`${API_BASE}/clusters?space=${space}&by=${by}&method=${method}`),
      fetch(`${API_BASE}/projection?space=${space}&method=${method}`),
    ])
      .then(async ([viewResponse, projectionResponse]) => {
        if (!viewResponse.ok || !projectionResponse.ok) {
          throw new Error("API error");
        }
        const viewJson = await viewResponse.json();
        const projectionJson = await projectionResponse.json();
        if (!cancelled) {
          setView(viewJson);
          setPoints(projectionJson.points || []);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setView(null);
          setError(`Could not reach the API at ${API_BASE}. Start it with: uvicorn Backend.main:app --port 8000`);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [space, by, method]);

  const handleSearch = async () => {
    const text = query.trim();
    if (!text) {
      setSearchError("Enter a symptom or criteria phrase");
      setHits(null);
      return;
    }
    setSearchError(null);
    try {
      const response = await fetch(`${API_BASE}/search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: text, k: 5, space, method }),
      });
      if (!response.ok) throw new Error("search failed");
      const data = await response.json();
      setHits(data.hits || []);
    } catch (err) {
      setHits(null);
      setSearchError("Search failed. Is the API running?");
    }
  };

  const spaceLabel = space === "symptoms" ? "symptom text" : "diagnostic criteria";
  const methodPlot =
    method === "hierarchical"
      ? `${API_BASE}/plots/${space}/hierarchical/dendrogram`
      : `${API_BASE}/plots/${space}/optics/reachability`;
  const scatterPlot = `${API_BASE}/plots/${space}/${method}/scatter`;

  return (
    <div style={{ padding: "20px", fontFamily: "Arial, sans-serif", maxWidth: "980px" }}>
      <h1>Disorder clusters</h1>
      <p style={{ color: "#333", maxWidth: "720px" }}>
        Disorders are placed by PubMedBERT embeddings of {spaceLabel}, then grouped with {method}.
        Hierarchical uses average-linkage cosine distance (with a dendrogram). OPTICS finds
        density-based clusters and can leave some points unassigned. Switch examination to drug
        class or a specific drug to see which disorders share a treatment.
      </p>
      {view && view.disclaimer && (
        <p style={{ background: "#f6f1e7", border: "1px solid #e0d3b8", padding: "10px 12px" }}>
          {view.disclaimer}
        </p>
      )}

      <div style={{ marginTop: "16px" }}>
        <div style={{ fontSize: "13px", color: "#555", marginBottom: "4px" }}>Cluster by</div>
        {SPACES.map((item) => (
          <Pill key={item.id} active={space === item.id} onClick={() => setSpace(item.id)}>
            {item.label}
          </Pill>
        ))}
      </div>
      <div>
        <div style={{ fontSize: "13px", color: "#555", marginBottom: "4px" }}>Algorithm</div>
        {METHODS.map((item) => (
          <Pill key={item.id} active={method === item.id} onClick={() => setMethod(item.id)}>
            {item.label}
          </Pill>
        ))}
      </div>
      <div>
        <div style={{ fontSize: "13px", color: "#555", marginBottom: "4px" }}>Examine by</div>
        {GROUPINGS.map((item) => (
          <Pill key={item.id} active={by === item.id} onClick={() => setBy(item.id)}>
            {item.label}
          </Pill>
        ))}
      </div>

      {error && <p style={{ color: "#a00" }}>{error}</p>}
      {loading && <p>Loading clusters…</p>}

      {view && by === "cluster" && (
        <div style={{ marginTop: "12px" }}>
          <img
            src={scatterPlot}
            alt={`Seaborn UMAP scatter for ${space} ${method}`}
            style={{ width: "100%", maxWidth: "720px", border: "1px solid #ddd", background: "#fff" }}
            onError={(event) => {
              event.currentTarget.style.display = "none";
            }}
          />
          <Scatter points={points} />
          <div style={{ marginTop: "8px" }}>
            {(view.groups || []).map((group) => (
              <span key={group.id} style={{ display: "inline-block", marginRight: "14px", marginBottom: "6px", fontSize: "13px" }}>
                <span style={{ display: "inline-block", width: "10px", height: "10px", background: colorFor(group.id), marginRight: "6px" }} />
                {group.label}
              </span>
            ))}
          </div>
          <p style={{ color: "#555", fontSize: "13px" }}>
            UMAP of {spaceLabel} via {method}.
            {view.silhouette != null ? ` Silhouette ${view.silhouette.toFixed(3)}.` : ""}
            {view.n_noise ? ` Noise points: ${view.n_noise}.` : ""}
          </p>
          <img
            src={methodPlot}
            alt={method === "hierarchical" ? "Hierarchical dendrogram" : "OPTICS reachability plot"}
            style={{ width: "100%", maxWidth: "900px", marginTop: "12px", border: "1px solid #ddd", background: "#fff" }}
            onError={(event) => {
              event.currentTarget.style.display = "none";
            }}
          />
        </div>
      )}

      {view && view.groups.map((group) => (
        <section key={group.id} style={{ marginTop: "22px", paddingTop: "8px", borderTop: "1px solid #ddd" }}>
          <h2 style={{ marginBottom: "6px" }}>
            {by === "cluster" && (
              <span style={{ display: "inline-block", width: "12px", height: "12px", background: colorFor(group.id), marginRight: "8px" }} />
            )}
            {group.label}
            <span style={{ color: "#666", fontWeight: "normal", fontSize: "16px" }}> · {group.size}</span>
          </h2>
          {by === "cluster" && (
            <p style={{ marginTop: "0" }}>
              <strong>Classes in this cluster: </strong>
              <MedicineLine items={group.drug_classes} emptyLabel="none listed" />
              <br />
              <strong>Medicines in this cluster: </strong>
              <MedicineLine items={group.medications} emptyLabel="none listed" />
            </p>
          )}
          <ul>
            {group.members.map((member) => (
              <li key={member.id} style={{ marginBottom: "12px" }}>
                <strong>{member.name}</strong>
                <span style={{ color: "#666" }}>
                  {" "}· {member.category}
                  {by !== "cluster" ? ` · symptom cluster ${member.symptom_cluster_id}, criteria cluster ${member.criteria_cluster_id}` : ""}
                </span>
                <div style={{ color: "#333" }}>
                  {space === "symptoms" ? member.symptoms : member.criteria}
                </div>
                <div>
                  <strong>Classes: </strong>
                  {member.drug_classes.length ? member.drug_classes.join(", ") : "none listed"}
                </div>
                <div>
                  <strong>Medicines: </strong>
                  <MedicineLine items={member.medications} emptyLabel="none listed" />
                </div>
                {member.note && <div style={{ color: "#555" }}>{member.note}</div>}
              </li>
            ))}
          </ul>
        </section>
      ))}

      <section style={{ marginTop: "28px", paddingTop: "12px", borderTop: "1px solid #ddd" }}>
        <h2>Search this {space === "symptoms" ? "symptom" : "criteria"} space</h2>
        <input
          type="text"
          placeholder="e.g. hearing voices, or low mood for weeks"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") handleSearch();
          }}
          style={{ padding: "8px", width: "320px" }}
        />
        <button type="button" onClick={handleSearch} style={{ marginLeft: "10px", padding: "8px" }}>
          Search
        </button>
        {searchError && <p style={{ color: "#a00" }}>{searchError}</p>}
        {hits && (
          <ul>
            {hits.map((hit) => (
              <li key={hit.id} style={{ marginBottom: "10px" }}>
                <strong>{hit.name}</strong>
                <span style={{ color: "#666" }}>
                  {" "}· score {hit.score.toFixed(3)} · cluster {hit.cluster_id}
                </span>
                <div>{(hit.medications || []).map((item) => item.name).join(", ") || "No medicine listed"}</div>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}

ReactDOM.render(<App />, document.getElementById("root"));
