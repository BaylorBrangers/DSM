from __future__ import annotations

import numpy as np

from Backend.catalog import Catalog


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return matrix / norms


class DisorderIndex:
    """In-memory cosine index over disorder embeddings."""

    def __init__(self, catalog: Catalog, embeddings: np.ndarray):
        if len(catalog) != len(embeddings):
            raise ValueError("Catalog size does not match embedding rows")
        self.catalog = catalog
        self.embeddings = _l2_normalize(np.asarray(embeddings, dtype=np.float32))

    def search_vector(self, query: np.ndarray, k: int = 5) -> list[dict]:
        vector = np.asarray(query, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            return []
        vector = vector / norm
        scores = self.embeddings @ vector
        k = max(1, min(k, len(scores)))
        top = np.argpartition(-scores, kth=k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        hits = []
        for i in top:
            item = self.catalog.get(self.catalog.ids[int(i)])
            if item is None:
                continue
            hits.append({**item, "score": float(scores[int(i)])})
        return hits

    def search_text(self, query: str, embed_fn, k: int = 5) -> list[dict]:
        query = (query or "").strip()
        if not query:
            return []
        vector = embed_fn([query])[0]
        return self.search_vector(vector, k=k)
