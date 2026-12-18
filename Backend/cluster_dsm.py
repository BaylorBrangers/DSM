from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt

from Backend.config import DEFAULT_CSV, DEFAULT_MODEL
from Backend.lenses import coords_for, cluster_ids_for
from Backend.pipeline import build_artifacts


def plot_embeddings(coords, labels, cluster_ids, out_path=None):
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=cluster_ids, cmap="tab10", s=36)
    for i, label in enumerate(labels):
        plt.annotate(label, (coords[i, 0], coords[i, 1]), fontsize=8)
    plt.title("UMAP projection of diagnostic descriptions")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.colorbar(scatter, label="cluster")
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Embed diagnostic text with PubMedBERT, cluster, and plot UMAP"
    )
    parser.add_argument("csv", nargs="?", default=str(DEFAULT_CSV), help="Path to criteria CSV")
    parser.add_argument("--text-column", default=None, help="Column containing criteria text")
    parser.add_argument("--label-column", default=None, help="Column for disorder labels")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="SentenceTransformer model")
    parser.add_argument("--n-clusters", type=int, default=None, help="Agglomerative cluster count")
    parser.add_argument("--output", help="Path to save plot (optional)")
    parser.add_argument("--force", action="store_true", help="Recompute embeddings even if cached")
    parser.add_argument(
        "--space",
        choices=("criteria", "symptoms"),
        default="criteria",
        help="Which text to project: diagnostic criteria or symptoms",
    )
    args = parser.parse_args()

    artifacts = build_artifacts(
        csv_path=args.csv,
        model_name=args.model,
        text_column=args.text_column,
        label_column=args.label_column,
        n_clusters=args.n_clusters,
        force=args.force,
    )
    cluster_ids = cluster_ids_for(artifacts, args.space)
    score = artifacts.symptom_silhouette if args.space == "symptoms" else artifacts.silhouette
    print(
        f"Embedded {len(artifacts.catalog)} disorders with {artifacts.model_name}; "
        f"{len(set(cluster_ids.tolist()))} {args.space} clusters"
        + (f"; silhouette={score:.3f}" if score is not None else "")
    )
    plot_embeddings(
        coords_for(artifacts, args.space),
        artifacts.catalog.names,
        cluster_ids,
        args.output,
    )


if __name__ == "__main__":
    main()
