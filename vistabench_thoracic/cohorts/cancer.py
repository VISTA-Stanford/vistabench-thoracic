"""Code-based cancer cohorts from OMOP diagnosis records.

A CT study is in a cohort if the patient has a qualifying diagnosis recorded on or before
the scan date. Qualifying diagnoses are the standard SNOMED concepts named below and all
their descendants in the OMOP concept hierarchy.

  thoracic  13 thoracic-cancer concepts, mirroring the VISTA-Bench Thoracic cohort
            (thoracic primary tumors). Checked against cancer-registry cases, these codes
            find about 96% of registry-confirmed thoracic cancer patients.
  lung      lung, main bronchus and respiratory tract. Lung alone ("Malignant neoplasm of
            lung") misses tumors coded under the other two.

Metastases to these sites (cancers that started elsewhere) are excluded. These are diagnosis
codes, not a registry: they find most cases but also include some patients coded during workup.
"""
from __future__ import annotations

import pandas as pd

# Standard SNOMED concept IDs (OMOP). IDs are used, not names, because names change between
# vocabulary versions (e.g. 443388 "Malignant tumor of lung" became "Malignant neoplasm of lung").
ANCHORS = {
    "lung": {
        443388: "Malignant neoplasm of lung",
        257503: "Primary malignant neoplasm of main bronchus",
        4311499: "Primary malignant neoplasm of respiratory tract",
    },
    "thoracic": {
        443388: "Malignant neoplasm of lung",
        4311499: "Primary malignant neoplasm of respiratory tract",
        26638: "Primary malignant neoplasm of esophagus",
        438368: "Primary malignant neoplasm of thymus",
        438693: "Primary malignant neoplasm of mediastinum",
        4033891: "Mesothelioma (malignant, clinical disorder)",
        4180795: "Malignant neoplasm of pleura",
        257503: "Primary malignant neoplasm of main bronchus",
        432838: "Primary malignant neoplasm of cardia of stomach",
        4181330: "Malignant tumor of soft tissue of thorax",
        435753: "Malignant lymphoma of intrathoracic lymph nodes",
        4177112: "Malignant neoplasm of trachea",
        4180796: "Malignant neoplasm of heart",
    },
}


# Matched as the exact code only, without descendants: everything below "respiratory tract"
# includes larynx, nasopharynx and sinus (head and neck) cancers, which are not thoracic.
EXACT_ONLY = {4311499}


# Metastases TO these sites sit under the same SNOMED parents (e.g. "Secondary malignant
# neoplasm of lung" is a child of "Malignant neoplasm of lung"). They are cancers that started
# elsewhere, so they and everything below them are removed.
EXCLUDE = {
    254591: "Secondary malignant neoplasm of lung",
    72266: "Secondary malignant neoplasm of pleura",
    4313217: "Secondary malignant neoplasm of trachea",
    4247967: "Secondary malignant neoplasm of heart",
    4315801: "Secondary malignant neoplasm of soft tissues of thorax",
}


def anchor_ids(cohort: str) -> set[int]:
    """Anchors whose descendants are included (EXACT_ONLY concepts are added separately)."""
    return set(ANCHORS[cohort]) - EXACT_ONLY


def cohort_concepts(cohort: str, concept_ancestor=None, concept_relationship=None) -> set[int]:
    """Every qualifying diagnosis concept for a cohort."""
    keep = descendants(anchor_ids(cohort), concept_ancestor, concept_relationship) | (set(ANCHORS[cohort]) & EXACT_ONLY)
    return keep - descendants(set(EXCLUDE), concept_ancestor, concept_relationship)


def descendants(anchors: set[int], concept_ancestor: pd.DataFrame | None = None,
                concept_relationship: pd.DataFrame | None = None) -> set[int]:
    """All descendants of the anchors (anchors included).

    Uses concept_ancestor when available; otherwise walks 'Subsumes' links in
    concept_relationship (slower, same answer for standard concepts).
    """
    if concept_ancestor is not None:
        ca = concept_ancestor
        return set(ca.loc[ca.ancestor_concept_id.isin(anchors), "descendant_concept_id"].astype(int)) | anchors
    if concept_relationship is None:
        raise ValueError("need concept_ancestor or concept_relationship")
    cr = concept_relationship[concept_relationship.relationship_id == "Subsumes"]
    children = cr.groupby("concept_id_1").concept_id_2.apply(list).to_dict()
    seen, frontier = set(anchors), list(anchors)
    while frontier:
        nxt = [k for c in frontier for k in children.get(c, []) if k not in seen]
        seen.update(nxt)
        frontier = nxt
    return seen


def in_cohort(labels: pd.DataFrame, condition_occurrence: pd.DataFrame, concept_ids: set[int]) -> pd.Series:
    """Boolean per task row: a qualifying diagnosis on or before the row's landmark_time."""
    co = condition_occurrence[condition_occurrence.condition_concept_id.isin(concept_ids)]
    date_col = next(c for c in co.columns if c.lower() == "condition_start_date")
    first = pd.to_datetime(co[date_col]).groupby(co.person_id).min()
    dx = labels.person_id.map(first)
    return dx.notna() & (dx <= pd.to_datetime(labels.landmark_time))
