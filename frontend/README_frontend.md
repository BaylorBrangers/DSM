# Disorder cluster explorer

Serve this folder and the API on the same machine:

```bash
uvicorn Backend.main:app --host 127.0.0.1 --port 8000
python3 -m http.server 8765 --directory frontend
```

Open `http://127.0.0.1:8765`. The page loads clusters from the API.

- **Cluster by** symptoms or diagnostic criteria (two PubMedBERT spaces).
- **Algorithm** hierarchical (dendrogram) or OPTICS (reachability). Seaborn plots come from the API.
- **Examine by** the embedding clusters, a drug class, or one specific medicine.

Medicine names are an illustrative fixture, not prescribing information. The page shows that disclaimer from the API.
