from pathlib import Path

import pytest

from Backend.catalog import load_catalog

CSV = Path(__file__).resolve().parents[1] / "Backend" / "data" / "dsm5_criteria.csv"


def test_fixture_csv_loads():
    catalog = load_catalog(CSV)
    assert len(catalog) >= 20
    assert catalog.get("mdd")["name"] == "Major Depressive Disorder"
    assert "low mood" in catalog.get("mdd")["criteria"].lower()


def test_empty_csv_rejected(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("disorder_name,criteria_text\n")
    with pytest.raises(ValueError, match="No rows"):
        load_catalog(empty)
