from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ID_COLUMNS = ("disorder_id", "id")
NAME_COLUMNS = ("disorder_name", "name", "label")
TEXT_COLUMNS = ("criteria_text", "criteria", "text")
SYMPTOM_COLUMNS = ("symptoms", "symptom_text")
CATEGORY_COLUMNS = ("category", "class")


def _first_present(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    for name in names:
        if name in df.columns:
            return name
    return None


@dataclass(frozen=True)
class Catalog:
    ids: list[str]
    names: list[str]
    categories: list[str]
    texts: list[str]
    symptoms: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.ids)

    def symptom_text(self, index: int) -> str:
        if index < len(self.symptoms) and self.symptoms[index].strip():
            return self.symptoms[index]
        return self.texts[index]

    def get(self, disorder_id: str) -> dict[str, str] | None:
        try:
            i = self.ids.index(disorder_id)
        except ValueError:
            return None
        return {
            "id": self.ids[i],
            "name": self.names[i],
            "category": self.categories[i],
            "criteria": self.texts[i],
            "symptoms": self.symptom_text(i),
        }


def load_catalog(
    csv_path: str | Path,
    text_column: str | None = None,
    label_column: str | None = None,
) -> Catalog:
    path = Path(csv_path)
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"No rows in {path}")

    text_col = text_column or _first_present(df, TEXT_COLUMNS)
    name_col = label_column or _first_present(df, NAME_COLUMNS)
    if text_col is None:
        raise ValueError(f"No criteria text column in {path}; expected one of {TEXT_COLUMNS}")
    if name_col is None:
        raise ValueError(f"No disorder name column in {path}; expected one of {NAME_COLUMNS}")

    id_col = _first_present(df, ID_COLUMNS)
    category_col = _first_present(df, CATEGORY_COLUMNS)

    names = df[name_col].astype(str).str.strip().tolist()
    texts = df[text_col].astype(str).str.strip().tolist()
    if any(not t or t.lower() == "nan" for t in texts):
        raise ValueError(f"Blank criteria text in {path}")

    if id_col:
        ids = df[id_col].astype(str).str.strip().tolist()
    else:
        ids = [f"d{i+1:03d}" for i in range(len(names))]

    if category_col:
        categories = df[category_col].astype(str).str.strip().tolist()
    else:
        categories = [""] * len(names)

    symptom_col = _first_present(df, SYMPTOM_COLUMNS)
    if symptom_col:
        symptoms = tuple(
            "" if str(value).strip().lower() == "nan" else str(value).strip()
            for value in df[symptom_col].tolist()
        )
    else:
        symptoms = ()

    return Catalog(ids=ids, names=names, categories=categories, texts=texts, symptoms=symptoms)
