"""Example task: all-cause mortality within 12 months of a CT, from INSPECT's published labels.

This is a stand-in so the evaluation code can be run end to end on public data. It is NOT
the VISTA-Bench mortality task: VISTA-Bench labels come from the Stanford cancer registry
and hospital records for a thoracic oncology cohort, and its decision points are treatment
start and each staging, restaging or surveillance CT. INSPECT is a pulmonary embolism CT
cohort, so its patients, landmarks and death sources all differ.

Label per CT study (INSPECT column 12_month_mortality):
    1  TRUE      death within 12 months of the scan
    0  FALSE     followed 12 months with no death
    excluded     Censored (follow-up ends earlier, outcome unknown)
Splits are INSPECT's official patient-level train/valid/test splits.

Optional --cohort thoracic|lung keeps only CTs of patients with a matching cancer diagnosis
on or before the scan (see vistabench_thoracic/cohorts/cancer.py). Run
scripts/download_cohort_diagnoses.py first, which fetches only the diagnosis rows needed.

Usage (after scripts/download_inspect.py --tables):
    python -m vistabench_thoracic.tasks.inspect_mortality [--cohort lung]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

LABEL = "12_month_mortality"
SPLIT_NAMES = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def _one(d: Path, stem: str) -> Path:
    hits = sorted(d.glob(f"{stem}*.tsv"))
    if not hits:
        raise SystemExit(f"No {stem}*.tsv in {d}")
    return hits[-1]


def build_labels(labels: pd.DataFrame, mapping: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    # the full release has tte_mortality (days to death or censoring); the public sample does not
    lab = labels[["impression_id", LABEL] + (["tte_mortality"] if "tte_mortality" in labels else [])].copy()
    v = lab[LABEL].astype(str).str.upper()
    lab = lab[v.isin(["TRUE", "FALSE"])].assign(label=(v == "TRUE").astype(int))
    out = (lab.merge(mapping[["impression_id", "person_id", "image_id", "procedure_DATETIME"]], on="impression_id")
              .merge(splits[["impression_id", "split"]], on="impression_id"))
    out["split"] = out["split"].map(SPLIT_NAMES)
    out = out.rename(columns={"procedure_DATETIME": "landmark_time"}).assign(task="inspect_mortality_12mo")
    cols = ["person_id", "image_id", "impression_id", "landmark_time", "task", "label", "tte_mortality", "split"]
    return out[[c for c in cols if c in out]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inspect-dir", default="data/inspect",
                    help="folder holding INSPECT labels_*.tsv, study_mapping_*.tsv and splits_*.tsv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cohort", choices=["thoracic", "lung"], default=None)
    ap.add_argument("--ehr-dir", default="data/inspect/ehr", help="INSPECT EHR parquet tables")
    a = ap.parse_args()
    a.out = a.out or f"data/labels/inspect_mortality_12mo{'_' + a.cohort if a.cohort else ''}.parquet"
    d = Path(a.inspect_dir)
    rd = lambda s: pd.read_csv(_one(d, s), sep="\t")
    labels = build_labels(rd("labels"), rd("study_mapping"), rd("splits"))
    if a.cohort:
        import json
        from vistabench_thoracic.cohorts.cancer import cohort_concepts, in_cohort
        e = Path(a.ehr_dir)
        tab = lambda t: pd.read_parquet(e / f"{t}.parquet") if (e / f"{t}.parquet").exists() else None
        cj = Path("data/inspect/cohort_concepts.json")
        if cj.exists() and (e / "condition_occurrence_cancer.parquet").exists():
            # from scripts/download_cohort_diagnoses.py (codes expanded on Redivis)
            ids, co = set(json.loads(cj.read_text())[a.cohort]), tab("condition_occurrence_cancer")
        else:  # full EHR tables downloaded locally
            ids = cohort_concepts(a.cohort, tab("concept_ancestor"), tab("concept_relationship"))
            co = tab("condition_occurrence")
        keep = in_cohort(labels, co, ids)
        print(f"Cohort '{a.cohort}': {int(keep.sum())} of {len(labels)} CT studies "
              f"({labels.loc[keep, 'person_id'].nunique()} patients) have a qualifying diagnosis on or before the scan")
        labels = labels[keep].assign(task=f"inspect_mortality_12mo_{a.cohort}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(a.out, index=False)
    print(f"Wrote {a.out}: {len(labels)} CT studies, {int(labels.label.sum())} deaths within 12 months")
    print(labels.groupby("split").label.agg(["size", "sum"]).rename(columns={"size": "studies", "sum": "deaths"}))


if __name__ == "__main__":
    main()
