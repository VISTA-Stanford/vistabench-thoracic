"""Check that your Redivis account can see both INSPECT datasets. Downloads nothing.

    uv run python scripts/check_inspect_access.py

Pass: both datasets print their tables (and file counts for file tables), then "ACCESS OK".
"""
import os
import sys

import redivis

DATASETS = [
    ("https://redivis.com/api/v1", "AIMI",
     "inspect_a_multimodal_dataset_for_pulmonary_embolism_diagnosis_and_prognosis:2n96"),
    ("https://stanford.redivis.com/api/v1", "ShahLab", "inspect_ehr:dzc6"),
]


def main() -> int:
    for line in open(".env").read().splitlines() if os.path.exists(".env") else []:
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    tok = os.environ.get("REDIVIS_ACCESS_TOKEN") or os.environ.get("REDIVIS_API_TOKEN")
    if tok:
        os.environ["REDIVIS_ACCESS_TOKEN"] = os.environ["REDIVIS_API_TOKEN"] = tok
    ok = True
    for endpoint, org, name in DATASETS:
        os.environ["REDIVIS_API_ENDPOINT"] = endpoint
        print(f"== {org}/{name}")
        try:
            for t in redivis.organization(org).dataset(name).list_tables():
                try:
                    n = len(t.list_files())
                    extra = f"{n} files"
                except Exception:
                    extra = "table"
                print(f"   {t.name}: {extra}")
        except Exception as e:  # no access, bad token, or renamed dataset
            ok = False
            print(f"   FAILED: {type(e).__name__}: {e}")
    print("ACCESS OK" if ok else "ACCESS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
