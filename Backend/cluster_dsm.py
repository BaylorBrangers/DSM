from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from Backend.cluster import DEFAULT_METHOD, METHODS
from Backend.config import DEFAULT_CSV, DEFAULT_MODEL, PLOTS_DIR
from Backend.lenses import cluster_ids_for, coords_for
from Backend.pipeline import build_artifacts
from Backend.plots import plot_dendrogram, plot_optics_reachability, plot_umap_scatter


def main():
    parser = argparse.ArgumentParser(
        description="Embed diagnostic text with PubMedBERT, cluster (hierarchical/OPTICS), and plot with seaborn"
    )
    parser.add_argument("csv", nargs="?", default=str(DEFAULT_CSV), help="Path to criteria CSV")
    parser.add_argument("--text-column", default=None, help="Column containing criteria text")
    parser.add_argument("--label-column", default=None, help="Column for disorder labels")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="SentenceTransformer model")
    parser.add_argument("--n-clusters", type=int, default=None, help="Hierarchical cluster count")
    parser.add_argument("--output", help="Optional path for the UMAP scatter PNG")
    parser.add_argument("--force", action="store_true", help="Recompute embeddings even if cached")
    parser.add_argument(
        "--space",
        choices=("criteria", "symptoms"),
        default="criteria",
        help="Which text to project: diagnostic criteria or symptoms",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default=DEFAULT_METHOD,
        help="Clustering method (hierarchical dendrogram or OPTICS reachability)",
    )
    parser.add_argument(
        "--plots-dir",
        default=str(PLOTS_DIR),
        help="Directory for seaborn figures",
    )
    args = parser.parse_args()

    artifacts = build_artifacts(
        csv_path=args.csv,
        model_name=args.model,
        text_column=args.text_column,
        label_column=args.label_column,
        n_clusters=args.n_clusters,
        force=args.force,
        write_plots=True,
    )
    result = artifacts.result_for(args.space, args.method)
    print(
        f"Embedded {len(artifacts.catalog)} disorders with {artifacts.model_name}; "
        f"{result.n_clusters} {args.space}/{args.method} clusters"
        + (f"; noise={result.n_noise}" if result.n_noise else "")
        + (f"; silhouette={result.silhouette:.3f}" if result.silhouette is not None else "")
    )

    plots_dir = Path(args.plots_dir)
    scatter_path = Path(args.output) if args.output else plots_dir / f"{args.space}_{args.method}_umap.png"
    plot_umap_scatter(
        coords_for(artifacts, args.space),
        artifacts.catalog.names,
        cluster_ids_for(artifacts, args.space, args.method),
        title=f"UMAP · {args.space} · {args.method}",
        out_path=scatter_path,
        method=args.method,
    )
    print(f"Wrote {scatter_path}")

    if args.method == "hierarchical":
        dendro = plots_dir / f"{args.space}_hierarchical_dendrogram.png"
        plot_dendrogram(
            result,
            artifacts.catalog.names,
            title=f"Dendrogram · {args.space}",
            out_path=dendro,
        )
        print(f"Wrote {dendro}")
    if args.method == "optics":
        reach = plots_dir / f"{args.space}_optics_reachability.png"
        plot_optics_reachability(
            result,
            artifacts.catalog.names,
            title=f"OPTICS reachability · {args.space}",
            out_path=reach,
        )
        print(f"Wrote {reach}")


if __name__ == "__main__":
    main()
