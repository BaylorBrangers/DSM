from fastapi.testclient import TestClient

from Backend.main import create_app
from tests.conftest import make_artifacts


def _artifacts():
    return make_artifacts(
        ids=["mdd", "gad", "scz"],
        names=["Major Depressive Disorder", "Generalized Anxiety Disorder", "Schizophrenia"],
        categories=["Depressive", "Anxiety", "Psychotic"],
        texts=["low mood", "excessive worry", "delusions and hallucinations"],
        criteria_labels=[0, 0, 1],
        symptom_labels=[0, 0, 1],
    )


def test_health_and_list():
    client = TestClient(create_app(_artifacts()))
    health = client.get("/health").json()
    assert health["ok"] is True
    assert health["n_disorders"] == 3
    assert "hierarchical" in health["methods"]
    assert "optics" in health["methods"]
    names = [d["name"] for d in client.get("/disorders").json()]
    assert "Schizophrenia" in names


def test_get_disorder_and_projection():
    client = TestClient(create_app(_artifacts()))
    detail = client.get("/disorders/mdd").json()
    assert detail["id"] == "mdd"
    assert "similar" in detail
    points = client.get("/projection?method=optics").json()["points"]
    assert {p["id"] for p in points} == {"mdd", "gad", "scz"}
    assert client.get("/projection?method=optics").json()["method"] == "optics"


def test_clusters_accept_method():
    client = TestClient(create_app(_artifacts()))
    view = client.get("/clusters?space=criteria&by=cluster&method=hierarchical").json()
    assert view["method"] == "hierarchical"
    assert view["n_groups"] >= 1


def test_missing_disorder():
    client = TestClient(create_app(_artifacts()))
    assert client.get("/disorders/nope").status_code == 404
