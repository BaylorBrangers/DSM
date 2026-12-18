from __future__ import annotations

from pathlib import Path

import numpy as np

from Backend.config import DEFAULT_MODEL

_model = None
_model_name: str | None = None


def get_model(model_name: str | None = None):
    """Load and cache a SentenceTransformer. Default is PubMedBERT embeddings."""
    global _model, _model_name
    from sentence_transformers import SentenceTransformer

    name = model_name or DEFAULT_MODEL
    if _model is None or _model_name != name:
        _model = SentenceTransformer(name)
        _model_name = name
    return _model


def embed_texts(
    texts: list[str],
    model_name: str | None = None,
    model=None,
    batch_size: int = 16,
) -> np.ndarray:
    encoder = model or get_model(model_name)
    vectors = encoder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 8,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def save_embeddings(path: str | Path, embeddings: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, embeddings)


def load_embeddings(path: str | Path) -> np.ndarray:
    return np.load(Path(path))
