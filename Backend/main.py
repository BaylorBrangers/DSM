from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from Backend.cluster import DEFAULT_METHOD
from Backend.config import PLOTS_DIR
from Backend.embed import embed_texts
from Backend.lenses import GROUPINGS, SPACES, build_view, coords_for, member_record, parse_method
from Backend.pipeline import Artifacts, build_artifacts

_state: Artifacts | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=20)
    space: str = "criteria"
    method: str = DEFAULT_METHOD


def get_state() -> Artifacts:
    if _state is None:
        raise HTTPException(status_code=503, detail="Index is not loaded")
    return _state


def _parse_space(space: str) -> str:
    if space not in SPACES:
        raise HTTPException(status_code=400, detail=f"space must be one of {SPACES}")
    return space


def _parse_method(method: str | None) -> str:
    try:
        return parse_method(method)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _disorder_payload(
    artifacts: Artifacts,
    index: int,
    space: str = "criteria",
    method: str = DEFAULT_METHOD,
) -> dict[str, Any]:
    member = member_record(artifacts, index, space, method)
    x, y = coords_for(artifacts, space)[index]
    member["umap"] = {"x": float(x), "y": float(y)}
    return member


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _state
    _state = build_artifacts()
    yield
    _state = None


def create_app(state: Artifacts | None = None) -> FastAPI:
    global _state
    if state is not None:
        _state = state

    app = FastAPI(
        title="DSM disorder search",
        description="Embed diagnostic criteria with PubMedBERT; cluster with hierarchical or OPTICS.",
        **({} if state is not None else {"lifespan": lifespan}),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        artifacts = get_state()
        hierarchical = artifacts.result_for("criteria", "hierarchical")
        optics = artifacts.result_for("criteria", "optics") if "optics" in artifacts.criteria_methods else None
        return {
            "ok": True,
            "model": artifacts.model_name,
            "n_disorders": len(artifacts.catalog),
            "methods": list(artifacts.criteria_methods.keys()),
            "default_method": artifacts.default_method,
            "n_clusters": hierarchical.n_clusters,
            "n_optics_clusters": None if optics is None else optics.n_clusters,
            "n_optics_noise": None if optics is None else optics.n_noise,
            "silhouette": hierarchical.silhouette,
            "optics_silhouette": None if optics is None else optics.silhouette,
            "symptom_space": artifacts.symptom_space,
        }

    @app.get("/disorders")
    def list_disorders(
        space: str = Query("criteria"),
        method: str = Query(DEFAULT_METHOD),
    ):
        artifacts = get_state()
        space = _parse_space(space)
        method = _parse_method(method)
        return [
            _disorder_payload(artifacts, i, space=space, method=method)
            for i in range(len(artifacts.catalog))
        ]

    @app.get("/disorders/{disorder_id}")
    def get_disorder(
        disorder_id: str,
        neighbors: int = Query(5, ge=1, le=20),
        space: str = Query("criteria"),
        method: str = Query(DEFAULT_METHOD),
    ):
        artifacts = get_state()
        space = _parse_space(space)
        method = _parse_method(method)
        try:
            index = artifacts.catalog.ids.index(disorder_id)
        except ValueError:
            raise HTTPException(status_code=404, detail="Disorder not found")
        payload = _disorder_payload(artifacts, index, space=space, method=method)
        similar = artifacts.index_for(space).search_vector(
            (artifacts.symptom_embeddings if space == "symptoms" and artifacts.symptom_embeddings is not None else artifacts.embeddings)[index],
            k=neighbors + 1,
        )
        payload["similar"] = [hit for hit in similar if hit["id"] != disorder_id][:neighbors]
        return payload

    @app.get("/clusters")
    def list_clusters(
        space: str = Query("criteria"),
        by: str = Query("cluster"),
        method: str = Query(DEFAULT_METHOD),
    ):
        artifacts = get_state()
        space = _parse_space(space)
        method = _parse_method(method)
        if by not in GROUPINGS:
            raise HTTPException(status_code=400, detail=f"by must be one of {GROUPINGS}")
        return build_view(artifacts, space=space, by=by, method=method)

    @app.get("/projection")
    def projection(
        space: str = Query("criteria"),
        method: str = Query(DEFAULT_METHOD),
    ):
        artifacts = get_state()
        space = _parse_space(space)
        method = _parse_method(method)
        coords = coords_for(artifacts, space)
        points = []
        for i in range(len(artifacts.catalog)):
            member = member_record(artifacts, i, space, method)
            x, y = coords[i]
            points.append(
                {
                    "id": member["id"],
                    "name": member["name"],
                    "category": member["category"],
                    "method": method,
                    "cluster_id": member["cluster_id"],
                    "criteria_cluster_id": member["criteria_cluster_id"],
                    "symptom_cluster_id": member["symptom_cluster_id"],
                    "is_noise": member["is_noise"],
                    "drug_classes": member["drug_classes"],
                    "x": float(x),
                    "y": float(y),
                }
            )
        return {"space": space, "method": method, "points": points}

    @app.get("/plots/{space}/{method}/{kind}")
    def get_plot(space: str, method: str, kind: str):
        artifacts = get_state()
        space = _parse_space(space)
        method = _parse_method(method)
        if kind not in {"scatter", "dendrogram", "reachability"}:
            raise HTTPException(status_code=400, detail="kind must be scatter, dendrogram, or reachability")
        key = f"{space}:{method}:{kind}"
        path = artifacts.plot_paths.get(key)
        if not path:
            # Fall back to conventional filename under plots dir.
            filename = {
                "scatter": f"{space}_{method}_umap.png",
                "dendrogram": f"{space}_hierarchical_dendrogram.png",
                "reachability": f"{space}_optics_reachability.png",
            }[kind]
            candidate = Path(PLOTS_DIR) / filename
            path = str(candidate) if candidate.exists() else None
        if not path or not Path(path).exists():
            raise HTTPException(status_code=404, detail="Plot not found; rebuild artifacts with write_plots")
        return FileResponse(path, media_type="image/png")

    @app.post("/search")
    def search(body: SearchRequest):
        artifacts = get_state()
        space = _parse_space(body.space)
        method = _parse_method(body.method)
        index = artifacts.index_for(space)
        hits = index.search_text(
            body.query,
            embed_fn=lambda texts: embed_texts(texts, model_name=artifacts.model_name),
            k=body.k,
        )
        for hit in hits:
            row = artifacts.catalog.ids.index(hit["id"])
            member = member_record(artifacts, row, space, method)
            hit["cluster_id"] = member["cluster_id"]
            hit["is_noise"] = member["is_noise"]
            hit["drug_classes"] = member["drug_classes"]
            hit["medications"] = member["medications"]
            hit["note"] = member["note"]
        return {"query": body.query, "space": space, "method": method, "hits": hits}

    return app


app = create_app()
