from pathlib import Path

import pytest

from Backend.catalog import load_catalog
from Backend.treatments import load_treatments

CSV = Path(__file__).resolve().parents[1] / "Backend" / "data" / "dsm5_criteria.csv"


def test_fixture_csv_loads():
    catalog = load_catalog(CSV)
    assert len(catalog) >= 20
    assert catalog.get("mdd")["name"] == "Major Depressive Disorder"
    assert "low mood" in catalog.get("mdd")["criteria"].lower()


def test_treatments_cover_every_fixture_disorder():
    catalog = load_catalog(CSV)
    treatments = load_treatments()
    missing = [disorder_id for disorder_id in catalog.ids if disorder_id not in treatments["disorders"]]
    assert missing == []
    assert catalog.symptom_text(0)


def test_empty_csv_rejected(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("disorder_name,criteria_text\n")
    with pytest.raises(ValueError, match="No rows"):
        load_catalog(empty)
