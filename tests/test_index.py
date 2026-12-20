import numpy as np

from Backend.catalog import Catalog
from Backend.cluster import cluster_embeddings
from Backend.disease_to_vec import DisorderIndex
from Backend.UMAP import adaptive_n_neighbors


def _catalog():
    return Catalog(
        ids=["a", "b", "c"],
        names=["Alpha", "Beta", "Gamma"],
        categories=["mood", "mood", "psychotic"],
        texts=["t1", "t2", "t3"],
    )


def test_search_ranks_nearest_vector():
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    index = DisorderIndex(_catalog(), embeddings)
    hits = index.search_vector(np.array([1.0, 0.0, 0.0]), k=2)
    assert [h["id"] for h in hits] == ["a", "b"]
    assert hits[0]["score"] > hits[1]["score"]


def test_cluster_separates_two_blobs():
    rng = np.random.default_rng(0)
    mood = rng.normal(0, 0.05, size=(6, 8))
    mood[:, 0] += 1
    psychotic = rng.normal(0, 0.05, size=(6, 8))
    psychotic[:, 1] += 1
    result = cluster_embeddings(np.vstack([mood, psychotic]), n_clusters=2)
    labels = result.labels
    assert set(labels[:6]) != set(labels[6:]) or len(set(labels[:6])) == 1
    assert len(set(labels[:6])) == 1
    assert len(set(labels[6:])) == 1
    assert labels[0] != labels[6]


def test_umap_neighbors_shrink_for_small_n():
    assert adaptive_n_neighbors(5, requested=10) == 4
