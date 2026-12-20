from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

from Backend.cluster import ClusterResult, NOISE_LABEL

sns.set_theme(style="whitegrid", context="notebook")


def _ensure_parent(path: Path | None) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)


def plot_umap_scatter(
    coords: np.ndarray,
    labels: list[str],
    cluster_ids: np.ndarray,
    *,
    title: str,
    out_path: str | Path | None = None,
    method: str = "hierarchical",
) -> Path | None:
    frame = pd.DataFrame(
        {
            "UMAP-1": coords[:, 0],
            "UMAP-2": coords[:, 1],
            "disorder": labels,
            "cluster": [
                "noise" if int(value) == NOISE_LABEL else f"cluster {int(value)}"
                for value in cluster_ids.tolist()
            ],
        }
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.scatterplot(
        data=frame,
        x="UMAP-1",
        y="UMAP-2",
        hue="cluster",
        style="cluster",
        s=80,
        ax=ax,
    )
    for _, row in frame.iterrows():
        ax.text(row["UMAP-1"] + 0.02, row["UMAP-2"] + 0.02, row["disorder"], fontsize=8, alpha=0.85)
    ax.set_title(title)
    ax.legend(title=method, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    if out_path:
        path = Path(out_path)
        _ensure_parent(path)
        fig.savefig(path, bbox_inches="tight", dpi=140)
        plt.close(fig)
        return path
    plt.show()
    plt.close(fig)
    return None


def plot_dendrogram(
    result: ClusterResult,
    labels: list[str],
    *,
    title: str = "Hierarchical clustering",
    out_path: str | Path | None = None,
) -> Path | None:
    if result.linkage_matrix is None:
        raise ValueError("Hierarchical result has no linkage matrix")
    fig, ax = plt.subplots(figsize=(12, 7))
    dendrogram(
        result.linkage_matrix,
        labels=labels,
        leaf_rotation=90,
        leaf_font_size=9,
        ax=ax,
        color_threshold=0.7 * max(result.linkage_matrix[:, 2]),
    )
    ax.set_title(title)
    ax.set_ylabel("Cosine distance (average linkage)")
    fig.tight_layout()
    if out_path:
        path = Path(out_path)
        _ensure_parent(path)
        fig.savefig(path, bbox_inches="tight", dpi=140)
        plt.close(fig)
        return path
    plt.show()
    plt.close(fig)
    return None


def plot_optics_reachability(
    result: ClusterResult,
    labels: list[str],
    *,
    title: str = "OPTICS reachability",
    out_path: str | Path | None = None,
) -> Path | None:
    if result.reachability is None or result.ordering is None:
        raise ValueError("OPTICS result has no reachability plot data")
    order = result.ordering
    reach = result.reachability[order]
    reach = np.where(np.isfinite(reach), reach, np.nanmax(reach[np.isfinite(reach)]) * 1.1)
    ordered_labels = result.labels[order]
    frame = pd.DataFrame(
        {
            "order": np.arange(len(order)),
            "reachability": reach,
            "cluster": [
                "noise" if int(value) == NOISE_LABEL else f"cluster {int(value)}"
                for value in ordered_labels.tolist()
            ],
            "disorder": [labels[i] for i in order],
        }
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(
        data=frame,
        x="order",
        y="reachability",
        hue="cluster",
        dodge=False,
        ax=ax,
        legend=True,
    )
    ax.set_xticks(frame["order"])
    ax.set_xticklabels(frame["disorder"], rotation=90, fontsize=8)
    ax.set_xlabel("OPTICS order")
    ax.set_ylabel("Reachability distance")
    ax.set_title(title)
    ax.legend(title="cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    if out_path:
        path = Path(out_path)
        _ensure_parent(path)
        fig.savefig(path, bbox_inches="tight", dpi=140)
        plt.close(fig)
        return path
    plt.show()
    plt.close(fig)
    return None


def write_space_plots(
    *,
    space: str,
    coords: np.ndarray,
    names: list[str],
    methods: dict[str, ClusterResult],
    out_dir: str | Path,
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for method, result in methods.items():
        scatter_path = out_dir / f"{space}_{method}_umap.png"
        written[f"{space}:{method}:scatter"] = plot_umap_scatter(
            coords,
            names,
            result.labels,
            title=f"UMAP · {space} · {method}",
            out_path=scatter_path,
            method=method,
        )
        if method == "hierarchical" and result.linkage_matrix is not None:
            dendro_path = out_dir / f"{space}_hierarchical_dendrogram.png"
            written[f"{space}:hierarchical:dendrogram"] = plot_dendrogram(
                result,
                names,
                title=f"Dendrogram · {space}",
                out_path=dendro_path,
            )
        if method == "optics" and result.reachability is not None:
            reach_path = out_dir / f"{space}_optics_reachability.png"
            written[f"{space}:optics:reachability"] = plot_optics_reachability(
                result,
                names,
                title=f"OPTICS reachability · {space}",
                out_path=reach_path,
            )
    return {key: path for key, path in written.items() if path is not None}
