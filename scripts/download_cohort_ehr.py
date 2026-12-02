"""Download INSPECT EHR records (person, diagnoses, drugs, visits, procedures) for the patients in a task or cohort file.

    uv run python scripts/download_cohort_ehr.py --labels data/labels/lung_cohort.parquet

Writes data/inspect/ehr/<table>.parquet, filtered on Redivis to the task's patients.
Needs INSPECT EHR data access on Redivis (see docs/inspect_access.md) and a token in .env.
"""
import argparse
import os
from pathlib import Path

import pandas as pd
import redivis

ROOT = Path(__file__).resolve().parent.parent
TABLES = ["person", "condition_occurrence", "drug_exposure", "visit_occurrence", "procedure_occurrence"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "inspect" / "ehr"))
    a = ap.parse_args()
    env = ROOT / ".env"
    for line in (env.read_text().splitlines() if env.exists() else []):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    tok = os.environ.get("REDIVIS_ACCESS_TOKEN") or os.environ.get("REDIVIS_API_TOKEN")
    if tok:
        os.environ["REDIVIS_ACCESS_TOKEN"] = os.environ["REDIVIS_API_TOKEN"] = tok
    os.environ["REDIVIS_API_ENDPOINT"] = "https://stanford.redivis.com/api/v1"

    pids = sorted(pd.read_parquet(a.labels).person_id.astype(int).unique())
    ids = ", ".join(map(str, pids))
    ds = redivis.organization("ShahLab").dataset("inspect_ehr:dzc6")
    t = {x.name: x.scoped_reference for x in ds.list_tables()}
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        df = ds.query(f"SELECT * FROM `{t[name]}` WHERE person_id IN ({ids})").to_pandas_dataframe(progress=False)
        df.to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name}: {len(df):,} rows for {df.person_id.nunique():,} of {len(pids):,} patients")


if __name__ == "__main__":
    main()
