import numpy as np

from Backend.cluster import cluster_hierarchical, cluster_optics, run_all_methods
from Backend.plots import plot_dendrogram, plot_optics_reachability, plot_umap_scatter


def _two_blobs(n_per=6, dim=8):
    rng = np.random.default_rng(0)
    mood = rng.normal(0, 0.05, size=(n_per, dim))
    mood[:, 0] += 1
    psychotic = rng.normal(0, 0.05, size=(n_per, dim))
    psychotic[:, 1] += 1
    return np.vstack([mood, psychotic]).astype(np.float32)


def test_hierarchical_separates_two_blobs():
    embeddings = _two_blobs()
    result = cluster_hierarchical(embeddings, n_clusters=2)
    assert result.n_clusters == 2
    assert result.linkage_matrix is not None
    assert len(set(result.labels[:6])) == 1
    assert len(set(result.labels[6:])) == 1
    assert result.labels[0] != result.labels[6]


def test_optics_returns_labels_and_reachability():
    embeddings = _two_blobs()
    result = cluster_optics(embeddings, min_samples=2, min_cluster_size=2)
    assert result.reachability is not None
    assert result.ordering is not None
    assert len(result.labels) == len(embeddings)
    assert result.n_clusters >= 1


def test_run_all_methods():
    methods = run_all_methods(_two_blobs(), n_clusters=2)
    assert set(methods) == {"hierarchical", "optics"}


def test_seaborn_plots_write(tmp_path):
    embeddings = _two_blobs(n_per=4, dim=4)
    coords = np.random.default_rng(1).normal(size=(8, 2))
    names = [f"d{i}" for i in range(8)]
    hierarchical = cluster_hierarchical(embeddings, n_clusters=2)
    optics = cluster_optics(embeddings, min_samples=2, min_cluster_size=2)
    scatter = plot_umap_scatter(
        coords,
        names,
        hierarchical.labels,
        title="test",
        out_path=tmp_path / "scatter.png",
    )
    dendro = plot_dendrogram(hierarchical, names, out_path=tmp_path / "dendro.png")
    reach = plot_optics_reachability(optics, names, out_path=tmp_path / "reach.png")
    assert scatter.exists() and scatter.stat().st_size > 0
    assert dendro.exists() and dendro.stat().st_size > 0
    assert reach.exists() and reach.stat().st_size > 0
