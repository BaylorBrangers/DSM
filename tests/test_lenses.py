from Backend.lenses import build_view
from tests.conftest import make_artifacts


def _artifacts():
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
    return make_artifacts(
        symptoms=("low mood", "worry and muscle tension", "fear of one trigger"),
        treatments=treatments,
    )


def test_cluster_view_rolls_up_medicines():
    view = build_view(_artifacts(), space="criteria", by="cluster", method="hierarchical")
    anxiety = next(group for group in view["groups"] if group["id"] == "0")
    assert [item["name"] for item in anxiety["drug_classes"]] == ["SSRI", "SNRI"]
    assert anxiety["drug_classes"][0]["count"] == 2
    assert anxiety["medications"][0]["name"] == "sertraline"
    assert view["method"] == "hierarchical"


def test_cluster_view_includes_disorder_without_medication():
    view = build_view(_artifacts(), space="criteria", by="cluster")
    cluster_one = next(group for group in view["groups"] if group["id"] == "1")
    assert cluster_one["members"][0]["id"] == "phobia"
    assert cluster_one["drug_classes"] == []
    assert "Exposure" in cluster_one["members"][0]["note"]


def test_drug_class_view_shares_sertraline_class():
    view = build_view(_artifacts(), space="symptoms", by="drug_class", method="optics")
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
