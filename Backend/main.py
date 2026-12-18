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
from pydantic import BaseModel, Field

from Backend.embed import embed_texts
from Backend.lenses import GROUPINGS, SPACES, build_view, coords_for, member_record
from Backend.pipeline import Artifacts, build_artifacts

_state: Artifacts | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=20)
    space: str = "criteria"


def get_state() -> Artifacts:
    if _state is None:
        raise HTTPException(status_code=503, detail="Index is not loaded")
    return _state


def _parse_space(space: str) -> str:
    if space not in SPACES:
        raise HTTPException(status_code=400, detail=f"space must be one of {SPACES}")
    return space


def _disorder_payload(artifacts: Artifacts, index: int, space: str = "criteria") -> dict[str, Any]:
    member = member_record(artifacts, index, space)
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
        description="Embed diagnostic criteria with PubMedBERT and search by cosine similarity.",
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
        return {
            "ok": True,
            "model": artifacts.model_name,
            "n_disorders": len(artifacts.catalog),
            "n_clusters": int(len(set(artifacts.cluster_ids.tolist()))),
            "n_symptom_clusters": int(
                len(set((artifacts.symptom_cluster_ids if artifacts.symptom_cluster_ids is not None else artifacts.cluster_ids).tolist()))
            ),
            "silhouette": artifacts.silhouette,
            "symptom_silhouette": artifacts.symptom_silhouette,
            "symptom_space": artifacts.symptom_space,
        }

    @app.get("/disorders")
    def list_disorders():
        artifacts = get_state()
        return [_disorder_payload(artifacts, i) for i in range(len(artifacts.catalog))]

    @app.get("/disorders/{disorder_id}")
    def get_disorder(disorder_id: str, neighbors: int = Query(5, ge=1, le=20)):
        artifacts = get_state()
        try:
            index = artifacts.catalog.ids.index(disorder_id)
        except ValueError:
            raise HTTPException(status_code=404, detail="Disorder not found")
        payload = _disorder_payload(artifacts, index)
        similar = artifacts.index.search_vector(artifacts.embeddings[index], k=neighbors + 1)
        payload["similar"] = [hit for hit in similar if hit["id"] != disorder_id][:neighbors]
        return payload

    @app.get("/clusters")
    def list_clusters(
        space: str = Query("criteria"),
        by: str = Query("cluster"),
    ):
        artifacts = get_state()
        space = _parse_space(space)
        if by not in GROUPINGS:
            raise HTTPException(status_code=400, detail=f"by must be one of {GROUPINGS}")
        return build_view(artifacts, space=space, by=by)

    @app.get("/projection")
    def projection(space: str = Query("criteria")):
        artifacts = get_state()
        space = _parse_space(space)
        coords = coords_for(artifacts, space)
        points = []
        for i in range(len(artifacts.catalog)):
            member = member_record(artifacts, i, space)
            x, y = coords[i]
            points.append(
                {
                    "id": member["id"],
                    "name": member["name"],
                    "category": member["category"],
                    "cluster_id": member["cluster_id"],
                    "criteria_cluster_id": member["criteria_cluster_id"],
                    "symptom_cluster_id": member["symptom_cluster_id"],
                    "drug_classes": member["drug_classes"],
                    "x": float(x),
                    "y": float(y),
                }
            )
        return {"space": space, "points": points}

    @app.post("/search")
    def search(body: SearchRequest):
        artifacts = get_state()
        space = _parse_space(body.space)
        index = artifacts.index_for(space)
        hits = index.search_text(
            body.query,
            embed_fn=lambda texts: embed_texts(texts, model_name=artifacts.model_name),
            k=body.k,
        )
        for hit in hits:
            row = artifacts.catalog.ids.index(hit["id"])
            member = member_record(artifacts, row, space)
            hit["cluster_id"] = member["cluster_id"]
            hit["drug_classes"] = member["drug_classes"]
            hit["medications"] = member["medications"]
            hit["note"] = member["note"]
        return {"query": body.query, "space": space, "hits": hits}

    return app


app = create_app()
