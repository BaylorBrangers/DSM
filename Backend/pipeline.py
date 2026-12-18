from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from Backend.catalog import Catalog, load_catalog
from Backend.cluster import cluster_embeddings, silhouette
from Backend.config import (
    ARTIFACTS_DIR,
    CLUSTERS_FILE,
    DEFAULT_CSV,
    DEFAULT_MODEL,
    EMBEDDINGS_FILE,
    META_FILE,
    PROJECTION_FILE,
)
from Backend.disease_to_vec import DisorderIndex
from Backend.embed import embed_texts, load_embeddings, save_embeddings
from Backend.UMAP import run_umap


@dataclass
class Artifacts:
    catalog: Catalog
    embeddings: np.ndarray
    coords: np.ndarray
    cluster_ids: np.ndarray
    model_name: str
    silhouette: float | None

    @property
    def index(self) -> DisorderIndex:
        return DisorderIndex(self.catalog, self.embeddings)


def _meta_path(artifacts_dir: Path) -> Path:
    return artifacts_dir / META_FILE


def artifacts_match(artifacts_dir: Path, catalog: Catalog, model_name: str) -> bool:
    meta_file = _meta_path(artifacts_dir)
    emb_file = artifacts_dir / EMBEDDINGS_FILE
    proj_file = artifacts_dir / PROJECTION_FILE
    cluster_file = artifacts_dir / CLUSTERS_FILE
    if not all(p.exists() for p in (meta_file, emb_file, proj_file, cluster_file)):
        return False
    meta = json.loads(meta_file.read_text())
    return (
        meta.get("model_name") == model_name
        and meta.get("ids") == catalog.ids
        and meta.get("texts") == catalog.texts
    )


def save_artifacts(artifacts_dir: Path, artifacts: Artifacts) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    save_embeddings(artifacts_dir / EMBEDDINGS_FILE, artifacts.embeddings)
    np.save(artifacts_dir / PROJECTION_FILE, artifacts.coords)
    payload = {
        "model_name": artifacts.model_name,
        "ids": artifacts.catalog.ids,
        "names": artifacts.catalog.names,
        "categories": artifacts.catalog.categories,
        "cluster_ids": artifacts.cluster_ids.tolist(),
        "silhouette": artifacts.silhouette,
    }
    (artifacts_dir / CLUSTERS_FILE).write_text(json.dumps(payload, indent=2))
    (artifacts_dir / META_FILE).write_text(
        json.dumps(
            {
                "model_name": artifacts.model_name,
                "ids": artifacts.catalog.ids,
                "texts": artifacts.catalog.texts,
                "n": len(artifacts.catalog),
            },
            indent=2,
        )
    )


def load_artifacts(artifacts_dir: Path, catalog: Catalog) -> Artifacts:
    embeddings = load_embeddings(artifacts_dir / EMBEDDINGS_FILE)
    coords = np.load(artifacts_dir / PROJECTION_FILE)
    payload = json.loads((artifacts_dir / CLUSTERS_FILE).read_text())
    cluster_ids = np.asarray(payload["cluster_ids"], dtype=int)
    return Artifacts(
        catalog=catalog,
        embeddings=embeddings,
        coords=coords,
        cluster_ids=cluster_ids,
        model_name=payload["model_name"],
        silhouette=payload.get("silhouette"),
    )


def build_artifacts(
    csv_path: str | Path = DEFAULT_CSV,
    model_name: str = DEFAULT_MODEL,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    text_column: str | None = None,
    label_column: str | None = None,
    n_clusters: int | None = None,
    force: bool = False,
) -> Artifacts:
    artifacts_dir = Path(artifacts_dir)
    catalog = load_catalog(csv_path, text_column=text_column, label_column=label_column)
    if not force and artifacts_match(artifacts_dir, catalog, model_name):
        return load_artifacts(artifacts_dir, catalog)

    embeddings = embed_texts(catalog.texts, model_name=model_name)
    coords = run_umap(embeddings)
    cluster_ids = cluster_embeddings(embeddings, n_clusters=n_clusters)
    artifacts = Artifacts(
        catalog=catalog,
        embeddings=embeddings,
        coords=coords,
        cluster_ids=cluster_ids,
        model_name=model_name,
        silhouette=silhouette(embeddings, cluster_ids),
    )
    save_artifacts(artifacts_dir, artifacts)
    return artifacts
