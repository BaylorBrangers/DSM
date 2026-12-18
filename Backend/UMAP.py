from __future__ import annotations

import numpy as np


def adaptive_n_neighbors(n_samples: int, requested: int = 10) -> int:
    if n_samples < 3:
        raise ValueError("UMAP needs at least 3 samples")
    return max(2, min(requested, n_samples - 1))


def run_umap(
    embeddings: np.ndarray,
    neighbors: int = 10,
    min_dist: float = 0.1,
    random_state: int = 42,
) -> np.ndarray:
    """Project embeddings to 2D. n_neighbors shrinks automatically for small catalogs."""
    import umap

    n_neighbors = adaptive_n_neighbors(len(embeddings), neighbors)
    kwargs = {
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
        "metric": "cosine",
        "random_state": random_state,
    }
    try:
        reducer = umap.UMAP(**kwargs, compatibility_layout=True)
    except TypeError:
        reducer = umap.UMAP(**kwargs)
    coords = reducer.fit_transform(embeddings)
    return np.asarray(coords, dtype=np.float32)
