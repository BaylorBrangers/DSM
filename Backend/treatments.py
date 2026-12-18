from __future__ import annotations

import json
from pathlib import Path

from Backend.config import TREATMENTS_FILE

DEFAULT_DISCLAIMER = (
    "Illustrative medication names for clustering. Not dosing and not a treatment recommendation."
)


def load_treatments(path: str | Path | None = None) -> dict:
    file_path = Path(path) if path else TREATMENTS_FILE
    if not file_path.exists():
        return {"disclaimer": DEFAULT_DISCLAIMER, "disorders": {}}
    payload = json.loads(file_path.read_text())
    payload.setdefault("disclaimer", DEFAULT_DISCLAIMER)
    payload.setdefault("disorders", {})
    return payload


def treatment_for(treatments: dict | None, disorder_id: str) -> dict:
    raw = {}
    if treatments:
        raw = (treatments.get("disorders") or {}).get(disorder_id) or {}
    medications = []
    for item in raw.get("medications") or []:
        name = str(item.get("name", "")).strip()
        drug_class = str(item.get("class", "")).strip()
        if name and drug_class:
            medications.append({"name": name, "class": drug_class})
    classes: list[str] = []
    for medication in medications:
        if medication["class"] not in classes:
            classes.append(medication["class"])
    return {
        "medications": medications,
        "drug_classes": classes,
        "note": str(raw.get("note") or ""),
    }
