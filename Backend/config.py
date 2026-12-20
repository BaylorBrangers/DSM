from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent

DEFAULT_MODEL = "NeuML/pubmedbert-base-embeddings"
DEFAULT_CSV = BACKEND_DIR / "data" / "dsm5_criteria.csv"
TREATMENTS_FILE = BACKEND_DIR / "data" / "treatments.json"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

EMBEDDINGS_FILE = "embeddings.npy"
PROJECTION_FILE = "projection.npy"
SYMPTOM_EMBEDDINGS_FILE = "symptom_embeddings.npy"
SYMPTOM_PROJECTION_FILE = "symptom_projection.npy"
CLUSTERS_FILE = "clusters.json"
META_FILE = "meta.json"
