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
from Backend.pipeline import Artifacts, build_artifacts

_state: Artifacts | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=20)


def get_state() -> Artifacts:
    if _state is None:
        raise HTTPException(status_code=503, detail="Index is not loaded")
    return _state


def _disorder_payload(artifacts: Artifacts, index: int) -> dict[str, Any]:
    catalog = artifacts.catalog
    x, y = artifacts.coords[index]
    return {
        "id": catalog.ids[index],
        "name": catalog.names[index],
        "category": catalog.categories[index],
        "criteria": catalog.texts[index],
        "cluster_id": int(artifacts.cluster_ids[index]),
        "umap": {"x": float(x), "y": float(y)},
    }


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
            "silhouette": artifacts.silhouette,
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
    def list_clusters():
        artifacts = get_state()
        groups: dict[int, list[dict[str, str]]] = {}
        for i, label in enumerate(artifacts.cluster_ids.tolist()):
            groups.setdefault(int(label), []).append(
                {"id": artifacts.catalog.ids[i], "name": artifacts.catalog.names[i]}
            )
        return [
            {"cluster_id": cluster_id, "size": len(members), "members": members}
            for cluster_id, members in sorted(groups.items())
        ]

    @app.get("/projection")
    def projection():
        artifacts = get_state()
        points = []
        for i in range(len(artifacts.catalog)):
            x, y = artifacts.coords[i]
            points.append(
                {
                    "id": artifacts.catalog.ids[i],
                    "name": artifacts.catalog.names[i],
                    "category": artifacts.catalog.categories[i],
                    "cluster_id": int(artifacts.cluster_ids[i]),
                    "x": float(x),
                    "y": float(y),
                }
            )
        return points

    @app.post("/search")
    def search(body: SearchRequest):
        artifacts = get_state()
        hits = artifacts.index.search_text(
            body.query,
            embed_fn=lambda texts: embed_texts(texts, model_name=artifacts.model_name),
            k=body.k,
        )
        for hit in hits:
            index = artifacts.catalog.ids.index(hit["id"])
            hit["cluster_id"] = int(artifacts.cluster_ids[index])
        return {"query": body.query, "hits": hits}

    return app


app = create_app()
