from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from Backend.catalog import Catalog, load_catalog
from Backend.cluster import (
    DEFAULT_METHOD,
    METHODS,
    ClusterResult,
    run_all_methods,
)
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
from Backend.plots import write_space_plots
from Backend.treatments import load_treatments
from Backend.UMAP import run_umap


def _result_from_payload(payload: dict) -> ClusterResult:
    linkage = payload.get("linkage")
    reachability = payload.get("reachability")
    ordering = payload.get("ordering")
    return ClusterResult(
        method=payload["method"],
        labels=np.asarray(payload["labels"], dtype=int),
        silhouette=payload.get("silhouette"),
        linkage_matrix=None if linkage is None else np.asarray(linkage, dtype=np.float64),
        reachability=None
        if reachability is None
        else np.asarray([np.inf if value is None else value for value in reachability], dtype=np.float64),
        ordering=None if ordering is None else np.asarray(ordering, dtype=int),
    )


@dataclass
class Artifacts:
    catalog: Catalog
    embeddings: np.ndarray
    coords: np.ndarray
    model_name: str
    criteria_methods: dict[str, ClusterResult]
    symptom_methods: dict[str, ClusterResult]
    symptom_embeddings: np.ndarray | None = None
    symptom_coords: np.ndarray | None = None
    treatments: dict | None = None
    symptom_space: str = "shared"
    default_method: str = DEFAULT_METHOD
    plot_paths: dict[str, str] = field(default_factory=dict)

    @property
    def cluster_ids(self) -> np.ndarray:
        return self.criteria_methods[self.default_method].labels

    @property
    def silhouette(self) -> float | None:
        return self.criteria_methods[self.default_method].silhouette

    @property
    def symptom_cluster_ids(self) -> np.ndarray | None:
        if not self.symptom_methods:
            return None
        return self.symptom_methods[self.default_method].labels

    @property
    def symptom_silhouette(self) -> float | None:
        if not self.symptom_methods:
            return None
        return self.symptom_methods[self.default_method].silhouette

    @property
    def index(self) -> DisorderIndex:
        return DisorderIndex(self.catalog, self.embeddings)

    def index_for(self, space: str) -> DisorderIndex:
        if space == "symptoms" and self.symptom_embeddings is not None:
            return DisorderIndex(self.catalog, self.symptom_embeddings)
        return self.index

    def methods_for(self, space: str) -> dict[str, ClusterResult]:
        if space == "symptoms":
            return self.symptom_methods
        return self.criteria_methods

    def result_for(self, space: str, method: str | None = None) -> ClusterResult:
        method = method or self.default_method
        methods = self.methods_for(space)
        if method not in methods:
            raise KeyError(method)
        return methods[method]


def _meta_path(artifacts_dir: Path) -> Path:
    return artifacts_dir / META_FILE


def _symptom_texts(catalog: Catalog) -> list[str]:
    return [catalog.symptom_text(i) for i in range(len(catalog))]


def artifacts_match(
    artifacts_dir: Path,
    catalog: Catalog,
    model_name: str,
) -> bool:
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
    if set(meta.get("methods") or []) != set(METHODS):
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
        "default_method": artifacts.default_method,
        "symptom_space": artifacts.symptom_space,
        "methods": {
            "criteria": {name: result.to_payload() for name, result in artifacts.criteria_methods.items()},
            "symptoms": {name: result.to_payload() for name, result in artifacts.symptom_methods.items()},
        },
        # Backward-compatible aliases for the default hierarchical cut.
        "cluster_ids": artifacts.cluster_ids.tolist(),
        "silhouette": artifacts.silhouette,
        "symptom_cluster_ids": None
        if artifacts.symptom_cluster_ids is None
        else artifacts.symptom_cluster_ids.tolist(),
        "symptom_silhouette": artifacts.symptom_silhouette,
        "plots": artifacts.plot_paths,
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
                "methods": list(METHODS),
                "default_method": artifacts.default_method,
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
    else:
        symptom_embeddings = embeddings
        symptom_coords = coords

    methods_payload = payload.get("methods") or {}
    if "criteria" in methods_payload:
        criteria_methods = {
            name: _result_from_payload(data) for name, data in methods_payload["criteria"].items()
        }
        symptom_methods = {
            name: _result_from_payload(data) for name, data in methods_payload.get("symptoms", {}).items()
        }
    else:
        # Older artifacts: only a flat hierarchical cut.
        flat = ClusterResult(
            method="hierarchical",
            labels=np.asarray(payload["cluster_ids"], dtype=int),
            silhouette=payload.get("silhouette"),
        )
        criteria_methods = {"hierarchical": flat}
        if payload.get("symptom_cluster_ids") is not None:
            symptom_methods = {
                "hierarchical": ClusterResult(
                    method="hierarchical",
                    labels=np.asarray(payload["symptom_cluster_ids"], dtype=int),
                    silhouette=payload.get("symptom_silhouette"),
                )
            }
        else:
            symptom_methods = {"hierarchical": flat}

    return Artifacts(
        catalog=catalog,
        embeddings=embeddings,
        coords=coords,
        model_name=payload["model_name"],
        criteria_methods=criteria_methods,
        symptom_methods=symptom_methods,
        symptom_embeddings=symptom_embeddings,
        symptom_coords=symptom_coords,
        symptom_space=symptom_space,
        default_method=payload.get("default_method", DEFAULT_METHOD),
        plot_paths=payload.get("plots") or {},
    )


def _fit_space(texts: list[str], model_name: str, n_clusters: int | None):
    embeddings = embed_texts(texts, model_name=model_name)
    coords = run_umap(embeddings)
    methods = run_all_methods(embeddings, n_clusters=n_clusters)
    return embeddings, coords, methods


def build_artifacts(
    csv_path: str | Path = DEFAULT_CSV,
    model_name: str = DEFAULT_MODEL,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    text_column: str | None = None,
    label_column: str | None = None,
    n_clusters: int | None = None,
    force: bool = False,
    treatments_path: str | Path | None = None,
    write_plots: bool = True,
) -> Artifacts:
    artifacts_dir = Path(artifacts_dir)
    catalog = load_catalog(csv_path, text_column=text_column, label_column=label_column)
    treatments = load_treatments(treatments_path)
    if not force and artifacts_match(artifacts_dir, catalog, model_name):
        artifacts = load_artifacts(artifacts_dir, catalog)
        artifacts.treatments = treatments
        return artifacts

    embeddings, coords, criteria_methods = _fit_space(catalog.texts, model_name, n_clusters)
    symptom_texts = _symptom_texts(catalog)
    if symptom_texts == catalog.texts:
        symptom_embeddings, symptom_coords, symptom_methods = embeddings, coords, criteria_methods
        symptom_space = "shared"
    else:
        symptom_embeddings, symptom_coords, symptom_methods = _fit_space(
            symptom_texts, model_name, n_clusters
        )
        symptom_space = "separate"

    plot_paths: dict[str, str] = {}
    if write_plots:
        plots_dir = artifacts_dir / "plots"
        written = {}
        written.update(
            write_space_plots(
                space="criteria",
                coords=coords,
                names=catalog.names,
                methods=criteria_methods,
                out_dir=plots_dir,
            )
        )
        written.update(
            write_space_plots(
                space="symptoms",
                coords=symptom_coords,
                names=catalog.names,
                methods=symptom_methods,
                out_dir=plots_dir,
            )
        )
        plot_paths = {key: str(path) for key, path in written.items()}

    artifacts = Artifacts(
        catalog=catalog,
        embeddings=embeddings,
        coords=coords,
        model_name=model_name,
        criteria_methods=criteria_methods,
        symptom_methods=symptom_methods,
        symptom_embeddings=symptom_embeddings,
        symptom_coords=symptom_coords,
        treatments=treatments,
        symptom_space=symptom_space,
        plot_paths=plot_paths,
    )
    save_artifacts(artifacts_dir, artifacts)
    return artifacts
