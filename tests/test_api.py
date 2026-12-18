import numpy as np
from fastapi.testclient import TestClient

from Backend.catalog import Catalog
from Backend.main import create_app
from Backend.pipeline import Artifacts


def _artifacts() -> Artifacts:
    catalog = Catalog(
        ids=["mdd", "gad", "scz"],
        names=["Major Depressive Disorder", "Generalized Anxiety Disorder", "Schizophrenia"],
        categories=["Depressive", "Anxiety", "Psychotic"],
        texts=["low mood", "excessive worry", "delusions and hallucinations"],
    )
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.2, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    coords = np.array([[0.0, 0.0], [0.1, 0.2], [2.0, 2.0]], dtype=np.float32)
    return Artifacts(
        catalog=catalog,
        embeddings=embeddings,
        coords=coords,
        cluster_ids=np.array([0, 0, 1], dtype=int),
        model_name="test-model",
        silhouette=0.5,
    )


def test_health_and_list():
    client = TestClient(create_app(_artifacts()))
    health = client.get("/health").json()
    assert health["ok"] is True
    assert health["n_disorders"] == 3
    names = [d["name"] for d in client.get("/disorders").json()]
    assert "Schizophrenia" in names


def test_get_disorder_and_projection():
    client = TestClient(create_app(_artifacts()))
    detail = client.get("/disorders/mdd").json()
    assert detail["id"] == "mdd"
    assert "similar" in detail
    points = client.get("/projection").json()["points"]
    assert {p["id"] for p in points} == {"mdd", "gad", "scz"}


def test_missing_disorder():
    client = TestClient(create_app(_artifacts()))
    assert client.get("/disorders/nope").status_code == 404
