# DSM Clustering

Embed short diagnostic descriptions with a medical Sentence Transformer, cluster them, and search by cosine similarity.

The default encoder is [`NeuML/pubmedbert-base-embeddings`](https://huggingface.co/NeuML/pubmedbert-base-embeddings) (PubMedBERT fine-tuned for medical sentence embeddings). The checked-in CSV is a **paraphrased research fixture**, not copyrighted DSM-5 criteria.

## Setup

```bash
pip install -r Backend/requirements.txt
```

## Build embeddings and a UMAP plot

```bash
python -m Backend.cluster_dsm --output plot.png
```

This writes cached vectors to `Backend/artifacts/` and a scatter plot colored by cluster. Pass `--force` to recompute after changing the CSV or model.

```bash
python -m Backend.cluster_dsm path/to/criteria.csv --model NeuML/pubmedbert-base-embeddings --output plot.png
```

CSV columns: `disorder_id`, `disorder_name`, `category`, `criteria_text`. `--text-column` and `--label-column` still work if your file uses other names.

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
| GET | `/clusters` | Cluster membership |
| GET | `/projection` | 2D points for a scatter plot |

Open `frontend/index.html` after the API is running to search from the browser.

## Tests

```bash
pytest
```

Unit tests use synthetic vectors and do not download the encoder. The first `cluster_dsm` or API start will download PubMedBERT embeddings from Hugging Face.
