# DSM Clustering

Embed short diagnostic descriptions with a medical Sentence Transformer, cluster them by symptoms or by diagnostic criteria, and examine each cluster by drug class or by specific medicine.

The default encoder is [`NeuML/pubmedbert-base-embeddings`](https://huggingface.co/NeuML/pubmedbert-base-embeddings) (PubMedBERT fine-tuned for medical sentence embeddings). The checked-in CSV is a **paraphrased research fixture**, not copyrighted DSM-5 criteria.

## Setup

```bash
pip install -r Backend/requirements.txt
```

## Build embeddings and a UMAP plot

```bash
python -m Backend.cluster_dsm --space criteria --method hierarchical
python -m Backend.cluster_dsm --space symptoms --method optics
```

This writes cached vectors to `Backend/artifacts/` and seaborn figures under `Backend/artifacts/plots/`:

- UMAP scatter (`*_umap.png`)
- Hierarchical dendrogram (`*_dendrogram.png`)
- OPTICS reachability (`*_reachability.png`)

Pass `--force` to recompute after changing the CSV or model. Hierarchical (average linkage, cosine) is the default; OPTICS is density-based and can leave points unassigned.

```bash
python -m Backend.cluster_dsm path/to/criteria.csv --model NeuML/pubmedbert-base-embeddings --method optics --output plot.png
```

CSV columns: `disorder_id`, `disorder_name`, `category`, `symptoms`, `criteria_text`. `--text-column` and `--label-column` still work if your file uses other names. `--space symptoms` plots the symptom embedding instead of the criteria embedding.

`Backend/data/treatments.json` attaches illustrative drug classes and generic names to each disorder. The cluster API rolls those up. It is not a prescribing guide.

## API

```bash
uvicorn Backend.main:app --reload --host 127.0.0.1 --port 8000
```

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Model name, catalog size, cluster count |
| GET | `/disorders` | Full catalog with UMAP coords and cluster ids |
| GET | `/disorders/{id}` | One disorder plus nearest neighbors |
| POST | `/search` | `{"query": "panic attacks and fear of more attacks", "k": 5}` |
| GET | `/clusters?space=symptoms\|criteria&method=hierarchical\|optics&by=cluster\|drug_class\|medication` | Clusters, or the same disorders grouped by class or medicine |
| GET | `/projection?space=...&method=...` | 2D points for the scatter plot |
| GET | `/plots/{space}/{method}/{scatter\|dendrogram\|reachability}` | Seaborn PNG figures |

`space` chooses the PubMedBERT text: symptom phrases or diagnostic criteria. `method` chooses hierarchical or OPTICS. `by=cluster` uses that embedding cut. `by=drug_class` and `by=medication` do not re-embed; they group the catalog by the treatment fixture and still report each disorder's symptom and criteria cluster.

Open the explorer with the API running:

```bash
python3 -m http.server 8765 --directory frontend
```

Then visit `http://127.0.0.1:8765`.

## Tests

```bash
pytest
```

Unit tests use synthetic vectors and do not download the encoder. The first `cluster_dsm` or API start will download PubMedBERT embeddings from Hugging Face.
