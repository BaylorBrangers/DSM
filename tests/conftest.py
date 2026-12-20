import numpy as np

from Backend.catalog import Catalog
from Backend.cluster import ClusterResult
from Backend.pipeline import Artifacts


def make_result(labels, method="hierarchical", silhouette=0.4, **kwargs) -> ClusterResult:
    return ClusterResult(
        method=method,
        labels=np.asarray(labels, dtype=int),
        silhouette=silhouette,
        **kwargs,
    )


def make_artifacts(
    *,
    ids=None,
    names=None,
    categories=None,
    texts=None,
    symptoms=(),
    criteria_labels=None,
    symptom_labels=None,
    treatments=None,
    embeddings=None,
    coords=None,
    symptom_coords=None,
) -> Artifacts:
    ids = ids or ["mdd", "gad", "phobia"]
    names = names or [
        "Major Depressive Disorder",
        "Generalized Anxiety Disorder",
        "Specific Phobia",
    ]
    categories = categories or ["Depressive", "Anxiety", "Anxiety"]
    texts = texts or ["low mood for weeks", "constant worry and tension", "fear of flying"]
    criteria_labels = criteria_labels if criteria_labels is not None else [0, 0, 1]
    symptom_labels = symptom_labels if symptom_labels is not None else [2, 2, 3]
    n = len(ids)
    embeddings = embeddings if embeddings is not None else np.eye(n, dtype=np.float32)
    coords = coords if coords is not None else np.arange(n * 2, dtype=np.float32).reshape(n, 2)
    symptom_coords = (
        symptom_coords if symptom_coords is not None else coords + 0.5
    )
    hierarchical = make_result(criteria_labels, method="hierarchical")
    optics = make_result(criteria_labels, method="optics", silhouette=0.2)
    symptom_hierarchical = make_result(symptom_labels, method="hierarchical", silhouette=0.3)
    symptom_optics = make_result(symptom_labels, method="optics", silhouette=0.15)
    catalog = Catalog(
        ids=ids,
        names=names,
        categories=categories,
        texts=texts,
        symptoms=symptoms,
    )
    return Artifacts(
        catalog=catalog,
        embeddings=embeddings,
        coords=coords,
        model_name="test-model",
        criteria_methods={"hierarchical": hierarchical, "optics": optics},
        symptom_methods={"hierarchical": symptom_hierarchical, "optics": symptom_optics},
        symptom_embeddings=embeddings.copy(),
        symptom_coords=symptom_coords,
        treatments=treatments,
        symptom_space="separate",
    )
