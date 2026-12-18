import numpy as np

from Backend.catalog import Catalog
from Backend.lenses import build_view
from Backend.pipeline import Artifacts


def _artifacts() -> Artifacts:
    catalog = Catalog(
        ids=["mdd", "gad", "phobia"],
        names=["Major Depressive Disorder", "Generalized Anxiety Disorder", "Specific Phobia"],
        categories=["Depressive", "Anxiety", "Anxiety"],
        texts=["low mood for weeks", "constant worry and tension", "fear of flying"],
        symptoms=("low mood", "worry and muscle tension", "fear of one trigger"),
    )
    treatments = {
        "disclaimer": "Not a prescription.",
        "disorders": {
            "mdd": {
                "note": "Antidepressants are commonly used.",
                "medications": [
                    {"name": "sertraline", "class": "SSRI"},
                    {"name": "venlafaxine", "class": "SNRI"},
                ],
            },
            "gad": {
                "note": "SSRIs are a usual option.",
                "medications": [{"name": "sertraline", "class": "SSRI"}],
            },
            "phobia": {
                "note": "Exposure is the established treatment.",
                "medications": [],
            },
        },
    }
    return Artifacts(
        catalog=catalog,
        embeddings=np.eye(3, dtype=np.float32),
        coords=np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
        cluster_ids=np.array([0, 0, 1], dtype=int),
        model_name="test",
        silhouette=0.4,
        symptom_embeddings=np.eye(3, dtype=np.float32),
        symptom_coords=np.array([[0, 1], [1, 1], [2, 2]], dtype=np.float32),
        symptom_cluster_ids=np.array([2, 2, 3], dtype=int),
        symptom_silhouette=0.3,
        treatments=treatments,
        symptom_space="separate",
    )


def test_cluster_view_rolls_up_medicines():
    view = build_view(_artifacts(), space="criteria", by="cluster")
    anxiety = next(group for group in view["groups"] if group["id"] == "0")
    assert [item["name"] for item in anxiety["drug_classes"]] == ["SSRI", "SNRI"]
    assert anxiety["drug_classes"][0]["count"] == 2
    assert anxiety["medications"][0]["name"] == "sertraline"


def test_cluster_view_includes_disorder_without_medication():
    view = build_view(_artifacts(), space="criteria", by="cluster")
    cluster_one = next(group for group in view["groups"] if group["id"] == "1")
    assert cluster_one["members"][0]["id"] == "phobia"
    assert cluster_one["drug_classes"] == []
    assert "Exposure" in cluster_one["members"][0]["note"]


def test_drug_class_view_shares_sertraline_class():
    view = build_view(_artifacts(), space="symptoms", by="drug_class")
    ssri = next(group for group in view["groups"] if group["id"] == "SSRI")
    assert {member["id"] for member in ssri["members"]} == {"mdd", "gad"}
    assert {member["symptom_cluster_id"] for member in ssri["members"]} == {2}
    none = next(group for group in view["groups"] if group["id"].startswith("No established"))
    assert none["members"][0]["id"] == "phobia"


def test_medication_view_lists_disorders_for_one_drug():
    view = build_view(_artifacts(), space="criteria", by="medication")
    sertraline = next(group for group in view["groups"] if group["id"] == "sertraline")
    assert sertraline["size"] == 2
    venlafaxine = next(group for group in view["groups"] if group["id"] == "venlafaxine")
    assert [member["id"] for member in venlafaxine["members"]] == ["mdd"]
