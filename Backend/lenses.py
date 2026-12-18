from __future__ import annotations

from collections import Counter, defaultdict

from Backend.pipeline import Artifacts
from Backend.treatments import treatment_for

SPACES = ("criteria", "symptoms")
GROUPINGS = ("cluster", "drug_class", "medication")
NO_MEDICATION = "No established medication in this set"


def cluster_ids_for(artifacts: Artifacts, space: str):
    if space == "symptoms" and artifacts.symptom_cluster_ids is not None:
        return artifacts.symptom_cluster_ids
    return artifacts.cluster_ids


def coords_for(artifacts: Artifacts, space: str):
    if space == "symptoms" and artifacts.symptom_coords is not None:
        return artifacts.symptom_coords
    return artifacts.coords


def embeddings_for(artifacts: Artifacts, space: str):
    if space == "symptoms" and artifacts.symptom_embeddings is not None:
        return artifacts.symptom_embeddings
    return artifacts.embeddings


def silhouette_for(artifacts: Artifacts, space: str) -> float | None:
    if space == "symptoms":
        if artifacts.symptom_silhouette is not None:
            return artifacts.symptom_silhouette
    return artifacts.silhouette


def member_record(artifacts: Artifacts, index: int, space: str) -> dict:
    catalog = artifacts.catalog
    treatment = treatment_for(artifacts.treatments, catalog.ids[index])
    criteria_cluster = int(artifacts.cluster_ids[index])
    if artifacts.symptom_cluster_ids is not None:
        symptom_cluster = int(artifacts.symptom_cluster_ids[index])
    else:
        symptom_cluster = criteria_cluster
    active = symptom_cluster if space == "symptoms" else criteria_cluster
    return {
        "id": catalog.ids[index],
        "name": catalog.names[index],
        "category": catalog.categories[index],
        "cluster_id": active,
        "criteria_cluster_id": criteria_cluster,
        "symptom_cluster_id": symptom_cluster,
        "symptoms": catalog.symptom_text(index),
        "criteria": catalog.texts[index],
        "drug_classes": treatment["drug_classes"],
        "medications": treatment["medications"],
        "note": treatment["note"],
    }


def _rollup(members: list[dict]) -> dict:
    class_counts: Counter[str] = Counter()
    med_counts: Counter[tuple[str, str]] = Counter()
    for member in members:
        for drug_class in member["drug_classes"]:
            class_counts[drug_class] += 1
        for medication in member["medications"]:
            med_counts[(medication["name"], medication["class"])] += 1
    return {
        "drug_classes": [
            {"name": name, "count": count} for name, count in class_counts.most_common()
        ],
        "medications": [
            {"name": name, "class": drug_class, "count": count}
            for (name, drug_class), count in med_counts.most_common()
        ],
    }


def _group(group_id: str, label: str, kind: str, members: list[dict]) -> dict:
    return {
        "id": group_id,
        "label": label,
        "kind": kind,
        "size": len(members),
        **_rollup(members),
        "members": members,
    }


def build_view(artifacts: Artifacts, space: str = "criteria", by: str = "cluster") -> dict:
    if space not in SPACES:
        raise ValueError(f"space must be one of {SPACES}")
    if by not in GROUPINGS:
        raise ValueError(f"by must be one of {GROUPINGS}")

    members = [member_record(artifacts, i, space) for i in range(len(artifacts.catalog))]
    if by == "cluster":
        buckets: dict[int, list[dict]] = defaultdict(list)
        for member in members:
            buckets[member["cluster_id"]].append(member)
        groups = [
            _group(str(cluster_id), f"Cluster {cluster_id}", "cluster", buckets[cluster_id])
            for cluster_id in sorted(buckets)
        ]
    elif by == "drug_class":
        buckets_by_name: dict[str, list[dict]] = defaultdict(list)
        for member in members:
            if not member["drug_classes"]:
                buckets_by_name[NO_MEDICATION].append(member)
                continue
            for drug_class in member["drug_classes"]:
                buckets_by_name[drug_class].append(member)
        names = sorted(
            buckets_by_name,
            key=lambda name: (-len(buckets_by_name[name]), name == NO_MEDICATION, name),
        )
        groups = [
            _group(name, name, "drug_class", buckets_by_name[name]) for name in names
        ]
    else:
        buckets_by_drug: dict[tuple[str, str], list[dict]] = defaultdict(list)
        uncovered: list[dict] = []
        for member in members:
            if not member["medications"]:
                uncovered.append(member)
                continue
            for medication in member["medications"]:
                buckets_by_drug[(medication["name"], medication["class"])].append(member)
        drugs = sorted(buckets_by_drug, key=lambda item: (-len(buckets_by_drug[item]), item[0]))
        groups = [
            _group(name, f"{name} ({drug_class})", "medication", buckets_by_drug[(name, drug_class)])
            for name, drug_class in drugs
        ]
        if uncovered:
            groups.append(_group(NO_MEDICATION, NO_MEDICATION, "medication", uncovered))

    disclaimer = ""
    if artifacts.treatments:
        disclaimer = str(artifacts.treatments.get("disclaimer") or "")
    return {
        "space": space,
        "by": by,
        "disclaimer": disclaimer,
        "silhouette": silhouette_for(artifacts, space),
        "n_groups": len(groups),
        "groups": groups,
    }
