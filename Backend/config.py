from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent

DEFAULT_MODEL = "NeuML/pubmedbert-base-embeddings"
DEFAULT_CSV = BACKEND_DIR / "data" / "dsm5_criteria.csv"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"

EMBEDDINGS_FILE = "embeddings.npy"
PROJECTION_FILE = "projection.npy"
CLUSTERS_FILE = "clusters.json"
META_FILE = "meta.json"
