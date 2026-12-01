"""Download only the INSPECT diagnosis records needed for the cancer cohorts.

The cohort codes are expanded on Redivis with INSPECT's own concept_ancestor table, so only
matching diagnosis rows are downloaded (a few hundred thousand rows, not the full EHR).

    uv run python scripts/download_cohort_diagnoses.py

Writes
    data/inspect/cohort_concepts.json                      qualifying concept IDs per cohort
    data/inspect/ehr/condition_occurrence_cancer.parquet   matching diagnosis rows
Then: python -m vistabench_thoracic.tasks.inspect_mortality --cohort lung   (or thoracic)
Needs INSPECT EHR data access on Redivis (see docs/inspect_access.md) and a token in .env.
"""
import json
import os
from pathlib import Path

import redivis

from vistabench_thoracic.cohorts.cancer import ANCHORS, EXACT_ONLY, EXCLUDE

ROOT = Path(__file__).resolve().parent.parent
EHR_ENDPOINT = "https://stanford.redivis.com/api/v1"
EHR_ORG, EHR_DATASET = "ShahLab", "inspect_ehr:dzc6"


def _ids(xs) -> str:
    return ", ".join(str(int(x)) for x in xs)


def main() -> None:
    env = ROOT / ".env"
    for line in (env.read_text().splitlines() if env.exists() else []):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    tok = os.environ.get("REDIVIS_ACCESS_TOKEN") or os.environ.get("REDIVIS_API_TOKEN")
    if tok:
        os.environ["REDIVIS_ACCESS_TOKEN"] = os.environ["REDIVIS_API_TOKEN"] = tok
    os.environ["REDIVIS_API_ENDPOINT"] = EHR_ENDPOINT

    ds = redivis.organization(EHR_ORG).dataset(EHR_DATASET)
    t = {x.name: x.scoped_reference for x in ds.list_tables()}
    q = lambda sql: ds.query(sql).to_pandas_dataframe(progress=False)

    concepts = {}
    for cohort, anchors in ANCHORS.items():
        expand = set(anchors) - EXACT_ONLY
        rows = q(f"""
            SELECT DISTINCT descendant_concept_id AS concept_id FROM `{t['concept_ancestor']}`
            WHERE ancestor_concept_id IN ({_ids(expand)})
              AND descendant_concept_id NOT IN (
                SELECT descendant_concept_id FROM `{t['concept_ancestor']}`
                WHERE ancestor_concept_id IN ({_ids(EXCLUDE)}))""")
        ids = set(rows.concept_id.astype(int)) | (set(anchors) & EXACT_ONLY)
        concepts[cohort] = sorted(ids)
        print(f"{cohort}: {len(ids)} qualifying concepts")

    out = ROOT / "data" / "inspect" / "cohort_concepts.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(concepts))

    allids = set().union(*concepts.values())
    co = q(f"""SELECT person_id, condition_concept_id, condition_start_DATE
               FROM `{t['condition_occurrence']}` WHERE condition_concept_id IN ({_ids(allids)})""")
    dest = ROOT / "data" / "inspect" / "ehr" / "condition_occurrence_cancer.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    co.to_parquet(dest, index=False)
    print(f"Wrote {out} and {dest} ({len(co):,} diagnosis rows, {co.person_id.nunique():,} patients)")


if __name__ == "__main__":
    main()
