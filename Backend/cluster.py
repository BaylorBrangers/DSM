from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


def choose_n_clusters(n_samples: int, requested: int | None = None) -> int:
    if n_samples < 2:
        return 1
    if requested is not None:
        return max(2, min(requested, n_samples))
    return max(2, min(8, n_samples // 3 or 2))


def cluster_embeddings(
    embeddings: np.ndarray,
    n_clusters: int | None = None,
) -> np.ndarray:
    """Agglomerative clustering on cosine distance (L2-normalized vectors)."""
    n = len(embeddings)
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        return np.array([0], dtype=int)

    k = choose_n_clusters(n, n_clusters)
    clustering = AgglomerativeClustering(
        n_clusters=k,
        metric="cosine",
        linkage="average",
    )
    return clustering.fit_predict(embeddings).astype(int)


def silhouette(embeddings: np.ndarray, labels: np.ndarray) -> float | None:
    unique = set(labels.tolist())
    if len(unique) < 2 or len(unique) >= len(labels):
        return None
    return float(silhouette_score(embeddings, labels, metric="cosine"))
