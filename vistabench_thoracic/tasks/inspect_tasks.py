"""The eight INSPECT lung-cancer tasks scored by scripts/run_benchmark.py.

Cohort: every INSPECT CT study of a patient with a lung cancer diagnosis on or before the scan
(vistabench_thoracic/cohorts/cancer.py). Landmark = the scan date. INSPECT's official patient splits.

    mortality_1mo / _6mo / _12mo   INSPECT's published labels (TRUE/FALSE; censored excluded)
    mortality_time_to_event        INSPECT's time to death or last follow-up (minutes, converted to days)
    lung_pleural_metastasis        diagnostic: secondary malignancy of lung or pleura coded in the 90 days
                                   before the CT (sites a chest CT shows)
    egfr_inhibitor                 EGFR-mutant proxy: an EGFR inhibitor recorded at any time
    lung_resection                 diagnostic: lung resection recorded before the CT
    radiation_therapy              prognostic: radiation therapy recorded within 12 months after the CT (most
                                   radiation codes do not record the body site, so this is any site, mostly chest)
                                   (CTs followed for under 12 months with none recorded are excluded)

These are examples for evaluating models on public data, not VISTA-Bench tasks (see the README).

    python -m vistabench_thoracic.tasks.inspect_tasks cohort   # writes data/labels/lung_cohort.parquet
    python -m vistabench_thoracic.tasks.inspect_tasks build    # writes data/labels/tasks/<task>.parquet

`build` needs: data/inspect/{labels,study_mapping,splits}_*.tsv, data/inspect/cohort_concepts.json and
ehr/condition_occurrence_cancer.parquet (download_cohort_diagnoses.py), data/inspect/task_concepts.json
(download_task_codes.py), and the cohort's EHR tables (download_cohort_ehr.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from vistabench_thoracic.cohorts.cancer import in_cohort

INSPECT = Path("data/inspect")
OUT = Path("data/labels")
MIN_PER_DAY = 1440
SPLIT_NAMES = {"train": "train", "valid": "val", "val": "val", "test": "test"}
BINARY = ["mortality_1mo", "mortality_6mo", "mortality_12mo", "lung_pleural_metastasis", "egfr_inhibitor",
          "lung_resection", "radiation_therapy"]
SURVIVAL = ["mortality_time_to_event"]
# Diagnostic tasks: their share of positives is fixed by how the cohort was built, so calibration is not reported.
DIAGNOSTIC = ["lung_pleural_metastasis", "egfr_inhibitor", "lung_resection"]
TASKS = BINARY + SURVIVAL
# Inputs left out per task. The EHR records the treatment that defines these labels (EGFR-inhibitor rash cream and
# adverse-event codes; perioperative drugs and codes), so a clinical model would read the label's own traces rather
# than the condition. These tasks are scored on report text and CT only.
EXCLUDE_INPUTS = {"egfr_inhibitor": {"clinical"}, "lung_resection": {"clinical"}}


def _tsv(stem: str) -> pd.DataFrame:
    return pd.read_csv(sorted(INSPECT.glob(f"{stem}_*.tsv"))[-1], sep="\t")


def cohort_studies() -> pd.DataFrame:
    m = _tsv("study_mapping").rename(columns={"procedure_DATETIME": "landmark_time"})
    s = _tsv("splits")[["impression_id", "split"]]
    ids = set(json.loads((INSPECT / "cohort_concepts.json").read_text())["lung"])
    co = pd.read_parquet(INSPECT / "ehr" / "condition_occurrence_cancer.parquet")
    keep = in_cohort(m, co, ids)
    out = m[keep][["person_id", "image_id", "impression_id", "landmark_time"]].merge(s, on="impression_id")
    out["split"] = out["split"].map(SPLIT_NAMES)
    out["landmark_time"] = pd.to_datetime(out["landmark_time"])
    return out.reset_index(drop=True)


def _dates(df: pd.DataFrame, date_name: str) -> pd.Series:
    return pd.to_datetime(df[next(c for c in df.columns if c.lower() == date_name.lower())])


def coded_in_window(base: pd.DataFrame, events: pd.DataFrame, concept_col: str, date_name: str,
                    concepts: set[int], lo_days: float, hi_days: float) -> pd.Series:
    """True per study if any qualifying code is dated in (landmark + lo, landmark + hi]."""
    e = events[events[concept_col].isin(concepts)][["person_id"]].assign(d=_dates(events[events[concept_col].isin(concepts)], date_name))
    m = base[["image_id", "person_id", "landmark_time"]].merge(e, on="person_id")
    m = m[(m.d > m.landmark_time + pd.Timedelta(days=lo_days)) & (m.d <= m.landmark_time + pd.Timedelta(days=hi_days))]
    return base.image_id.isin(set(m.image_id))


def label_guards(task_concepts: dict) -> dict[str, dict[str, set[int]]]:
    """Per task: concept IDs, by table, to leave out of the clinical EHR variables. Each code-defined task's own
    defining codes are always included, plus any extra guard codes (so a label can never be an input)."""
    guards = {}
    for k, v in task_concepts.items():
        g = {t: set(ids) for t, ids in v.get("guard", {}).items()}
        g.setdefault(v["table"], set()).update(v["concepts"])
        guards[k] = g
    return guards


def build_tasks(base: pd.DataFrame, labels: pd.DataFrame, ehr: dict[str, pd.DataFrame],
                task_concepts: dict) -> dict[str, pd.DataFrame]:
    lab = base.merge(labels, on="impression_id", how="left")
    out = {}
    for months, col in ((1, "1_month_mortality"), (6, "6_month_mortality"), (12, "12_month_mortality")):
        v = lab[col].astype(str).str.upper()
        t = lab[v.isin(["TRUE", "FALSE"])].assign(label=(v == "TRUE").astype(int))
        out[f"mortality_{months}mo"] = t
    cens = lab["is_censored_mortality"].astype(str).str.upper().isin(["TRUE", "1", "1.0"])
    tte = lab.assign(time_days=lab["tte_mortality"] / MIN_PER_DAY, event=(~cens).astype(int))
    out["mortality_time_to_event"] = tte[tte.time_days > 0]

    def binary(name, lo, hi):
        c = task_concepts[name]
        tbl = ehr[c["table"]]
        col = {"condition_occurrence": "condition_concept_id", "drug_exposure": "drug_concept_id",
               "procedure_occurrence": "procedure_concept_id"}[c["table"]]
        date = {"condition_occurrence": "condition_start_date", "drug_exposure": "drug_exposure_start_date",
                "procedure_occurrence": "procedure_date"}[c["table"]]
        return coded_in_window(lab, tbl, col, date, set(c["concepts"]), lo, hi)

    out["lung_pleural_metastasis"] = lab.assign(label=binary("lung_pleural_metastasis", -90, 0).astype(int))
    out["egfr_inhibitor"] = lab.assign(label=binary("egfr_inhibitor", -10**6, 10**6).astype(int))
    out["lung_resection"] = lab.assign(label=binary("lung_resection", -10**6, 0).astype(int))
    rad = binary("radiation_therapy", 0, 365)
    followed = (lab["tte_mortality"] / MIN_PER_DAY >= 365) | ~cens  # followed 12 months, or died
    out["radiation_therapy"] = lab[rad | followed].assign(label=rad[rad | followed].astype(int))

    cols_b = ["person_id", "image_id", "impression_id", "landmark_time", "split", "label"]
    cols_s = ["person_id", "image_id", "impression_id", "landmark_time", "split", "time_days", "event"]
    return {k: v[cols_s if k in SURVIVAL else cols_b].assign(task=k, kind="survival" if k in SURVIVAL else "binary")
            .reset_index(drop=True) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["cohort", "build"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    base = cohort_studies()
    if a.step == "cohort":
        base.to_parquet(OUT / "lung_cohort.parquet", index=False)
        print(f"Wrote {OUT / 'lung_cohort.parquet'}: {len(base)} CT studies, {base.person_id.nunique()} patients")
        return
    ehr_dir = INSPECT / "ehr"
    ehr = {t: pd.read_parquet(ehr_dir / f"{t}.parquet")
           for t in ("condition_occurrence", "drug_exposure", "procedure_occurrence")}
    tasks = build_tasks(base, _tsv("labels"), ehr, json.loads((INSPECT / "task_concepts.json").read_text()))
    (OUT / "tasks").mkdir(exist_ok=True)
    print(f"{'task':26s} {'kind':9s} {'studies':>8s} {'train':>12s} {'val':>9s} {'test':>10s}   (positives or events)")
    for k in TASKS:
        t = tasks[k]
        t.to_parquet(OUT / "tasks" / f"{k}.parquet", index=False)
        pos = t["event"] if k in SURVIVAL else t["label"]
        cell = lambda s: f"{int(pos[t.split == s].sum())}/{int((t.split == s).sum())}"
        print(f"{k:26s} {t.kind.iloc[0]:9s} {len(t):8d} {cell('train'):>12s} {cell('val'):>9s} {cell('test'):>10s}")


if __name__ == "__main__":
    main()
