"""Download INSPECT study tables and CTs from Redivis.

INSPECT's labels, study mapping and splits are small tables; the CTs are large (~23,000 scans).
So this downloads the three tables, then only the CTs a task file needs.

    # 1. the full-release labels, study mapping, splits and report impressions (a few MB)
    python scripts/download_inspect.py --tables
    # 2. after building a task (e.g. --cohort lung), only that task's CTs
    python scripts/download_inspect.py --cts --labels data/labels/inspect_mortality_12mo_lung.parquet

Writes data/inspect/{labels,study_mapping,splits,impressions}_20250611.tsv and data/inspect/ctpa/<image_id>.nii.gz.
Needs INSPECT (AIMI) data access on Redivis (see docs/inspect_access.md) and a token in .env.
EHR records come from scripts/download_cohort_diagnoses.py and scripts/download_cohort_ehr.py.
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import redivis

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "inspect"
ENDPOINT = "https://redivis.com/api/v1"
ORG = "AIMI"
DATASET = "inspect_a_multimodal_dataset_for_pulmonary_embolism_diagnosis_and_prognosis:2n96"
TABLES = ["study_mapping_20250611.tsv", "labels_20250611.tsv", "splits_20250611.tsv", "impressions_20250611.tsv"]


def _auth() -> None:
    env = ROOT / ".env"
    for line in (env.read_text().splitlines() if env.exists() else []):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    tok = os.environ.get("REDIVIS_ACCESS_TOKEN") or os.environ.get("REDIVIS_API_TOKEN")
    if tok:
        os.environ["REDIVIS_ACCESS_TOKEN"] = os.environ["REDIVIS_API_TOKEN"] = tok
    os.environ["REDIVIS_API_ENDPOINT"] = ENDPOINT


def _full_table():
    ds = redivis.organization(ORG).dataset(DATASET)
    tables = {t.name: t for t in ds.list_tables()}
    if "full" not in tables:
        sys.exit(f"No 'full' table in {ORG}/{DATASET}; found {list(tables)}")
    return ds, tables["full"]


def download_tables(force: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _, full = _full_table()
    for name in TABLES:
        dest = OUT / name
        if dest.exists() and not force:
            print(f"  have {dest.name}")
            continue
        full.file(name).download(path=str(dest), overwrite=True)
        print(f"  downloaded {dest.name} ({sum(1 for _ in open(dest)) - 1:,} rows)")


def download_cts(labels: Path, force: bool = False) -> None:
    ct_dir = OUT / "ctpa"
    ct_dir.mkdir(parents=True, exist_ok=True)
    ids = pd.read_parquet(labels).image_id.astype(str).drop_duplicates().tolist()
    missing = [i for i in ids if force or not (ct_dir / f"{i}.nii.gz").exists()]
    print(f"{len(ids)} CTs in {labels.name}: {len(ids) - len(missing)} already here, {len(missing)} to download")
    if not missing:
        return
    ds, full = _full_table()
    names = ", ".join(f"'full/ctpa/{i}.nii.gz'" for i in missing)
    files = ds.query(f"SELECT * FROM `{full.scoped_reference}` WHERE file_name IN ({names})").list_files()
    # one at a time, so an interrupted run resumes without re-downloading finished files
    for k, f in enumerate(files, 1):
        dest = ct_dir / Path(f.name).name
        if dest.exists() and not force:
            continue
        print(f"  [{k}/{len(files)}] {dest.name}")
        try:
            f.download(path=str(dest), overwrite=True)
        except Exception as e:  # keep going; the summary below reports what is missing
            print(f"  ERROR {dest.name}: {e}", file=sys.stderr)
    still = [i for i in ids if not (ct_dir / f"{i}.nii.gz").exists()]
    print(f"Done: {len(ids) - len(still)} of {len(ids)} CTs in {ct_dir}" + (f"; missing {len(still)}" if still else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", action="store_true", help="download labels, study mapping and splits")
    ap.add_argument("--cts", action="store_true", help="download the CTs listed in --labels")
    ap.add_argument("--labels", type=Path, help="task file (from vistabench_thoracic.tasks)")
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    a = ap.parse_args()
    if not (a.tables or a.cts):
        ap.error("choose --tables and/or --cts")
    if a.cts and not a.labels:
        ap.error("--cts needs --labels")
    _auth()
    if a.tables:
        download_tables(a.force)
    if a.cts:
        download_cts(a.labels, a.force)


if __name__ == "__main__":
    main()
