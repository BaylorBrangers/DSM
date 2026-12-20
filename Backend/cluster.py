from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, OPTICS
from sklearn.metrics import silhouette_score
METHODS = ("hierarchical", "optics")
DEFAULT_METHOD = "hierarchical"
NOISE_LABEL = -1


@dataclass
class ClusterResult:
    method: str
    labels: np.ndarray
    silhouette: float | None
    linkage_matrix: np.ndarray | None = None
    reachability: np.ndarray | None = None
    ordering: np.ndarray | None = None
    core_distances: np.ndarray | None = None

    @property
    def n_clusters(self) -> int:
        return int(len({label for label in self.labels.tolist() if label != NOISE_LABEL}))

    @property
    def n_noise(self) -> int:
        return int(np.sum(self.labels == NOISE_LABEL))

    def to_payload(self) -> dict:
        payload = {
            "method": self.method,
            "labels": self.labels.tolist(),
            "silhouette": self.silhouette,
            "n_clusters": self.n_clusters,
            "n_noise": self.n_noise,
        }
        if self.linkage_matrix is not None:
            payload["linkage"] = self.linkage_matrix.tolist()
        if self.reachability is not None:
            payload["reachability"] = [
                None if not np.isfinite(value) else float(value) for value in self.reachability.tolist()
            ]
        if self.ordering is not None:
            payload["ordering"] = self.ordering.tolist()
        return payload


def choose_n_clusters(n_samples: int, requested: int | None = None) -> int:
    if n_samples < 2:
        return 1
    if requested is not None:
        return max(2, min(requested, n_samples))
    return max(2, min(8, n_samples // 3 or 2))


def silhouette(embeddings: np.ndarray, labels: np.ndarray) -> float | None:
    unique = {label for label in labels.tolist() if label != NOISE_LABEL}
    if len(unique) < 2:
        return None
    mask = labels != NOISE_LABEL
    if mask.sum() < 2 or len(unique) >= int(mask.sum()):
        return None
    return float(silhouette_score(embeddings[mask], labels[mask], metric="cosine"))


def cluster_hierarchical(
    embeddings: np.ndarray,
    n_clusters: int | None = None,
) -> ClusterResult:
    """Average-linkage hierarchical clustering on cosine distance."""
    n = len(embeddings)
    if n == 0:
        return ClusterResult("hierarchical", np.array([], dtype=int), None)
    if n == 1:
        return ClusterResult("hierarchical", np.array([0], dtype=int), None)

    k = choose_n_clusters(n, n_clusters)
    linkage_matrix = linkage(embeddings, method="average", metric="cosine")
    clustering = AgglomerativeClustering(
        n_clusters=k,
        metric="cosine",
        linkage="average",
    )
    labels = clustering.fit_predict(embeddings).astype(int)
    return ClusterResult(
        method="hierarchical",
        labels=labels,
        silhouette=silhouette(embeddings, labels),
        linkage_matrix=np.asarray(linkage_matrix, dtype=np.float64),
    )


def cluster_optics(
    embeddings: np.ndarray,
    min_samples: int | None = None,
    min_cluster_size: int | None = None,
    xi: float = 0.03,
) -> ClusterResult:
    """
    OPTICS density clustering on cosine geometry.

    Defaults are soft so a few-dozen disorder catalog still forms groups;
    leftover points stay labeled as noise (-1).
    """
    n = len(embeddings)
    if n == 0:
        return ClusterResult("optics", np.array([], dtype=int), None)
    if n == 1:
        return ClusterResult("optics", np.array([0], dtype=int), None)

    # Small catalogs need low min_samples; larger ones can ask for denser cores.
    samples = min_samples if min_samples is not None else (2 if n < 40 else 3)
    samples = max(2, min(samples, n))
    size = min_cluster_size if min_cluster_size is not None else 2
    size = max(2, min(size, n))

    model = OPTICS(
        min_samples=samples,
        min_cluster_size=size,
        metric="cosine",
        algorithm="brute",
        xi=xi,
    )
    labels = model.fit_predict(embeddings).astype(int)
    # If everything is noise, fall back to a single cluster so the UI still works.
    if np.all(labels == NOISE_LABEL):
        labels = np.zeros(n, dtype=int)
    return ClusterResult(
        method="optics",
        labels=labels,
        silhouette=silhouette(embeddings, labels),
        reachability=np.asarray(model.reachability_, dtype=np.float64),
        ordering=np.asarray(model.ordering_, dtype=int),
        core_distances=np.asarray(model.core_distances_, dtype=np.float64),
    )


def cluster_embeddings(
    embeddings: np.ndarray,
    method: str = DEFAULT_METHOD,
    n_clusters: int | None = None,
) -> ClusterResult:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method == "optics":
        return cluster_optics(embeddings)
    return cluster_hierarchical(embeddings, n_clusters=n_clusters)


def run_all_methods(
    embeddings: np.ndarray,
    n_clusters: int | None = None,
) -> dict[str, ClusterResult]:
    return {
        "hierarchical": cluster_hierarchical(embeddings, n_clusters=n_clusters),
        "optics": cluster_optics(embeddings),
    }
