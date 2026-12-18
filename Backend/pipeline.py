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
    SYMPTOM_EMBEDDINGS_FILE,
    SYMPTOM_PROJECTION_FILE,
)
from Backend.disease_to_vec import DisorderIndex
from Backend.embed import embed_texts, load_embeddings, save_embeddings
from Backend.treatments import load_treatments
from Backend.UMAP import run_umap


@dataclass
class Artifacts:
    catalog: Catalog
    embeddings: np.ndarray
    coords: np.ndarray
    cluster_ids: np.ndarray
    model_name: str
    silhouette: float | None
    symptom_embeddings: np.ndarray | None = None
    symptom_coords: np.ndarray | None = None
    symptom_cluster_ids: np.ndarray | None = None
    symptom_silhouette: float | None = None
    treatments: dict | None = None
    symptom_space: str = "shared"

    @property
    def index(self) -> DisorderIndex:
        return DisorderIndex(self.catalog, self.embeddings)

    def index_for(self, space: str) -> DisorderIndex:
        if space == "symptoms" and self.symptom_embeddings is not None:
            return DisorderIndex(self.catalog, self.symptom_embeddings)
        return self.index


def _meta_path(artifacts_dir: Path) -> Path:
    return artifacts_dir / META_FILE


def _symptom_texts(catalog: Catalog) -> list[str]:
    return [catalog.symptom_text(i) for i in range(len(catalog))]


def artifacts_match(artifacts_dir: Path, catalog: Catalog, model_name: str) -> bool:
    meta_file = _meta_path(artifacts_dir)
    required = [
        meta_file,
        artifacts_dir / EMBEDDINGS_FILE,
        artifacts_dir / PROJECTION_FILE,
        artifacts_dir / CLUSTERS_FILE,
    ]
    if not all(path.exists() for path in required):
        return False
    meta = json.loads(meta_file.read_text())
    if meta.get("symptom_space") == "separate":
        required.extend(
            [
                artifacts_dir / SYMPTOM_EMBEDDINGS_FILE,
                artifacts_dir / SYMPTOM_PROJECTION_FILE,
            ]
        )
        if not all(path.exists() for path in required):
            return False
    return (
        meta.get("model_name") == model_name
        and meta.get("ids") == catalog.ids
        and meta.get("texts") == catalog.texts
        and meta.get("symptoms") == _symptom_texts(catalog)
    )


def save_artifacts(artifacts_dir: Path, artifacts: Artifacts) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    save_embeddings(artifacts_dir / EMBEDDINGS_FILE, artifacts.embeddings)
    np.save(artifacts_dir / PROJECTION_FILE, artifacts.coords)
    if artifacts.symptom_space == "separate" and artifacts.symptom_embeddings is not None:
        save_embeddings(artifacts_dir / SYMPTOM_EMBEDDINGS_FILE, artifacts.symptom_embeddings)
        np.save(artifacts_dir / SYMPTOM_PROJECTION_FILE, artifacts.symptom_coords)
    payload = {
        "model_name": artifacts.model_name,
        "ids": artifacts.catalog.ids,
        "names": artifacts.catalog.names,
        "categories": artifacts.catalog.categories,
        "cluster_ids": artifacts.cluster_ids.tolist(),
        "silhouette": artifacts.silhouette,
        "symptom_cluster_ids": None
        if artifacts.symptom_cluster_ids is None
        else artifacts.symptom_cluster_ids.tolist(),
        "symptom_silhouette": artifacts.symptom_silhouette,
        "symptom_space": artifacts.symptom_space,
    }
    (artifacts_dir / CLUSTERS_FILE).write_text(json.dumps(payload, indent=2))
    (artifacts_dir / META_FILE).write_text(
        json.dumps(
            {
                "model_name": artifacts.model_name,
                "ids": artifacts.catalog.ids,
                "texts": artifacts.catalog.texts,
                "symptoms": _symptom_texts(artifacts.catalog),
                "symptom_space": artifacts.symptom_space,
                "n": len(artifacts.catalog),
            },
            indent=2,
        )
    )


def load_artifacts(artifacts_dir: Path, catalog: Catalog) -> Artifacts:
    embeddings = load_embeddings(artifacts_dir / EMBEDDINGS_FILE)
    coords = np.load(artifacts_dir / PROJECTION_FILE)
    payload = json.loads((artifacts_dir / CLUSTERS_FILE).read_text())
    symptom_space = payload.get("symptom_space", "shared")
    if symptom_space == "separate":
        symptom_embeddings = load_embeddings(artifacts_dir / SYMPTOM_EMBEDDINGS_FILE)
        symptom_coords = np.load(artifacts_dir / SYMPTOM_PROJECTION_FILE)
        symptom_cluster_ids = np.asarray(payload["symptom_cluster_ids"], dtype=int)
        symptom_silhouette = payload.get("symptom_silhouette")
    else:
        symptom_embeddings = embeddings
        symptom_coords = coords
        symptom_cluster_ids = np.asarray(payload["cluster_ids"], dtype=int)
        symptom_silhouette = payload.get("silhouette")
    return Artifacts(
        catalog=catalog,
        embeddings=embeddings,
        coords=coords,
        cluster_ids=np.asarray(payload["cluster_ids"], dtype=int),
        model_name=payload["model_name"],
        silhouette=payload.get("silhouette"),
        symptom_embeddings=symptom_embeddings,
        symptom_coords=symptom_coords,
        symptom_cluster_ids=symptom_cluster_ids,
        symptom_silhouette=symptom_silhouette,
        symptom_space=symptom_space,
    )


def _fit_space(texts: list[str], model_name: str, n_clusters: int | None):
    embeddings = embed_texts(texts, model_name=model_name)
    coords = run_umap(embeddings)
    cluster_ids = cluster_embeddings(embeddings, n_clusters=n_clusters)
    return embeddings, coords, cluster_ids, silhouette(embeddings, cluster_ids)


def build_artifacts(
    csv_path: str | Path = DEFAULT_CSV,
    model_name: str = DEFAULT_MODEL,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    text_column: str | None = None,
    label_column: str | None = None,
    n_clusters: int | None = None,
    force: bool = False,
    treatments_path: str | Path | None = None,
) -> Artifacts:
    artifacts_dir = Path(artifacts_dir)
    catalog = load_catalog(csv_path, text_column=text_column, label_column=label_column)
    treatments = load_treatments(treatments_path)
    if not force and artifacts_match(artifacts_dir, catalog, model_name):
        artifacts = load_artifacts(artifacts_dir, catalog)
        artifacts.treatments = treatments
        return artifacts

    embeddings, coords, cluster_ids, score = _fit_space(catalog.texts, model_name, n_clusters)
    symptom_texts = _symptom_texts(catalog)
    if symptom_texts == catalog.texts:
        symptom_embeddings, symptom_coords = embeddings, coords
        symptom_cluster_ids, symptom_score = cluster_ids, score
        symptom_space = "shared"
    else:
        symptom_embeddings, symptom_coords, symptom_cluster_ids, symptom_score = _fit_space(
            symptom_texts, model_name, n_clusters
        )
        symptom_space = "separate"

    artifacts = Artifacts(
        catalog=catalog,
        embeddings=embeddings,
        coords=coords,
        cluster_ids=cluster_ids,
        model_name=model_name,
        silhouette=score,
        symptom_embeddings=symptom_embeddings,
        symptom_coords=symptom_coords,
        symptom_cluster_ids=symptom_cluster_ids,
        symptom_silhouette=symptom_score,
        treatments=treatments,
        symptom_space=symptom_space,
    )
    save_artifacts(artifacts_dir, artifacts)
    return artifacts
