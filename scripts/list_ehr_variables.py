"""List the clinical EHR variables each task uses, with their OMOP concept names.

The clinical input is built per task by vistabench_thoracic/evals/tabular_ehr.py: age at the CT, sex, the number of
visit days in the year before the CT, and for each diagnosis and drug concept the number of days it was recorded in
that year. Concepts recorded for fewer than 20 training patients are dropped, and each task's label guards remove the
codes that define its label, so the list differs slightly between tasks. The EGFR and resection tasks use no clinical
input.

    uv run python scripts/list_ehr_variables.py     # writes docs/results/ehr_variables.csv

Needs the task files and the cohort's EHR tables (README steps 2-3), and Redivis access for the concept names.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from vistabench_thoracic.evals.tabular_ehr import build_features
from vistabench_thoracic.tasks.inspect_tasks import EXCLUDE_INPUTS, TASKS, label_guards

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs/results/ehr_variables.csv"
FIXED = {"age": "Age at the CT (years)", "female": "Sex: female (1) or not (0)",
         "visit_days": "Number of days with a visit in the year before the CT"}


def concept_names(ids: list[int]) -> pd.DataFrame:
    env = ROOT / ".env"
    for line in (env.read_text().splitlines() if env.exists() else []):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    tok = os.environ.get("REDIVIS_ACCESS_TOKEN") or os.environ.get("REDIVIS_API_TOKEN")
    if tok:
        os.environ["REDIVIS_ACCESS_TOKEN"] = os.environ["REDIVIS_API_TOKEN"] = tok
    os.environ["REDIVIS_API_ENDPOINT"] = "https://stanford.redivis.com/api/v1"
    import redivis
    ds = redivis.organization("ShahLab").dataset("inspect_ehr:dzc6")
    C = {x.name: x.scoped_reference for x in ds.list_tables()}["concept"]
    q = f"SELECT concept_id, concept_name, vocabulary_id FROM `{C}` WHERE concept_id IN ({','.join(map(str, ids))})"
    return ds.query(q).to_pandas_dataframe(progress=False).astype({"concept_id": int})


def main() -> None:
    guards = label_guards(json.loads((ROOT / "data/inspect/task_concepts.json").read_text()))
    ehr = {t: pd.read_parquet(ROOT / f"data/inspect/ehr/{t}.parquet")
           for t in ("person", "condition_occurrence", "drug_exposure", "visit_occurrence")}
    used: dict[str, list[str]] = {}
    for task in TASKS:
        if "clinical" in EXCLUDE_INPUTS.get(task, set()):
            continue
        lab = pd.read_parquet(ROOT / f"data/labels/tasks/{task}.parquet")
        cols = [c for c in build_features(lab, ehr, min_patients=20, drop=guards.get(task, {})).columns
                if c not in ("person_id", "image_id", "split", "landmark_time")]
        for c in cols:
            used.setdefault(c, []).append(task)
        print(f"{task}: {len(cols)} variables", flush=True)
    rows = []
    for var, tasks in used.items():
        kind = {"dx": "diagnosis", "rx": "drug"}.get(var.split("_")[0], "demographic or visit")
        cid = int(var.split("_")[1]) if kind != "demographic or visit" else None
        rows.append({"variable": var, "kind": kind, "concept_id": cid, "n_tasks": len(tasks), "tasks": ";".join(tasks)})
    df = pd.DataFrame(rows)
    names = concept_names(sorted(df.concept_id.dropna().astype(int).unique().tolist()))
    df = df.merge(names, on="concept_id", how="left")
    df["concept_name"] = df.concept_name.fillna(df.variable.map(FIXED))
    df["concept_id"] = df.concept_id.astype("Int64")
    order = {"demographic or visit": 0, "diagnosis": 1, "drug": 2}
    df = df.sort_values(["kind", "concept_name"], key=lambda s: s.map(order) if s.name == "kind" else s.str.lower())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df[["variable", "kind", "concept_id", "vocabulary_id", "concept_name", "n_tasks", "tasks"]].to_csv(OUT, index=False)
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(df)} variables "
          f"({(df.kind == 'diagnosis').sum()} diagnoses, {(df.kind == 'drug').sum()} drugs)")


if __name__ == "__main__":
    main()
