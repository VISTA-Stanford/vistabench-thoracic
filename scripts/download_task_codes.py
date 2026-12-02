"""Expand each task's code definition with INSPECT's own OMOP vocabulary on Redivis.

Writes data/inspect/task_concepts.json: for each code-defined task, the qualifying concept IDs, and for
tasks whose label could leak through the clinical EHR variables, the 'guard' concept IDs to drop from them.

    uv run python scripts/download_task_codes.py

Definitions (standard OMOP vocabularies; SNOMED, RxNorm, CPT4, HCPCS, ICD-10-PCS, ICD-9):
  lung_pleural_metastasis  SNOMED "Secondary malignant neoplasm of lung" and "... of pleura", with descendants;
                           guard: also site-unspecified metastasis and malignant pleural effusion codes
  egfr_inhibitor           RxNorm ingredients osimertinib, erlotinib, gefitinib, afatinib, dacomitinib, with
                           descendants (any product); guard: the same drugs
  lung_resection           lobectomy, bilobectomy, segmentectomy, wedge resection, pneumonectomy (SNOMED
                           "Lung excision" descendants without biopsy/diagnostic, CPT, ICD-10-PCS, ICD-9);
                           guard: the same procedures plus "absence of lung" / lobectomy-history diagnoses
  radiation_therapy        radiation delivery and treatment-management codes (CPT, HCPCS, ICD-10-PCS, ICD-9,
                           SNOMED radiotherapy) without cranial and spinal radiosurgery; ICD-10-PCS codes are
                           limited to the respiratory system (DB). CPT and HCPCS radiation codes do not record
                           the body site, so this is radiation therapy in lung cancer patients, mostly but not
                           only to the chest.
Needs INSPECT EHR data access on Redivis and a token in .env.
"""
import json
import os
from pathlib import Path

import redivis

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    env = ROOT / ".env"
    for line in (env.read_text().splitlines() if env.exists() else []):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    tok = os.environ.get("REDIVIS_ACCESS_TOKEN") or os.environ.get("REDIVIS_API_TOKEN")
    if tok:
        os.environ["REDIVIS_ACCESS_TOKEN"] = os.environ["REDIVIS_API_TOKEN"] = tok
    os.environ["REDIVIS_API_ENDPOINT"] = "https://stanford.redivis.com/api/v1"
    ds = redivis.organization("ShahLab").dataset("inspect_ehr:dzc6")
    t = {x.name: x.scoped_reference for x in ds.list_tables()}
    C, CA = t["concept"], t["concept_ancestor"]

    def ids(sql: str) -> list[int]:
        df = ds.query(sql).to_pandas_dataframe(progress=False)
        return sorted(int(x) for x in df.iloc[:, 0].dropna().unique())

    desc = lambda anchors: f"SELECT descendant_concept_id FROM `{CA}` WHERE ancestor_concept_id IN ({anchors})"
    egfr = ids(f"""SELECT DISTINCT ca.descendant_concept_id FROM `{CA}` ca JOIN `{C}` c ON c.concept_id = ca.ancestor_concept_id
        WHERE c.vocabulary_id = 'RxNorm' AND c.concept_class_id = 'Ingredient' AND c.standard_concept = 'S'
          AND LOWER(c.concept_name) IN ('osimertinib', 'erlotinib', 'gefitinib', 'afatinib', 'dacomitinib')""")
    resection = ids(f"""SELECT concept_id FROM `{C}`
        WHERE ((concept_id IN ({desc('4000882')}) AND NOT REGEXP_CONTAINS(LOWER(concept_name), r'biops|diagnostic'))
               OR (vocabulary_id = 'CPT4' AND concept_code IN ('32440','32442','32445','32480','32482','32484','32486',
                     '32488','32491','32503','32504','32505','32506','32663','32666','32667','32669','32670','32671'))
               OR (vocabulary_id = 'ICD10PCS' AND (REGEXP_CONTAINS(concept_code, r'^0BT[C-M]')
                     OR REGEXP_CONTAINS(concept_code, r'^0BB[C-M].ZZ$')))
               OR (vocabulary_id = 'ICD9Proc' AND REGEXP_CONTAINS(concept_code, r'^32\\.(3|4|5|6)')))
          AND NOT REGEXP_CONTAINS(LOWER(concept_name), r'esophag|oesophag')""")
    absent_lung = ids(f"""SELECT concept_id FROM `{C}` WHERE domain_id = 'Condition'
        AND REGEXP_CONTAINS(LOWER(concept_name), r'absence of (lung|part of lung|lobe of lung)|history of (lobectomy|pneumonectomy)|status post (lobectomy|pneumonectomy)')""")
    radiation = ids(f"""SELECT concept_id FROM `{C}`
        WHERE (vocabulary_id = 'CPT4' AND (concept_code BETWEEN '77371' AND '77373' OR concept_code BETWEEN '77401' AND '77435'
                 OR concept_code BETWEEN '77469' AND '77470' OR concept_code BETWEEN '77520' AND '77525'
                 OR concept_code BETWEEN '77750' AND '77799'))
           OR (vocabulary_id = 'HCPCS' AND (concept_code IN ('G0339', 'G0340', 'G0251', 'G0173', 'G0174')
                 OR concept_code BETWEEN 'G6003' AND 'G6016'))
           OR (vocabulary_id = 'ICD10PCS' AND STARTS_WITH(concept_code, 'DB') AND LENGTH(concept_code) = 7)
           OR (vocabulary_id = 'ICD9Proc' AND REGEXP_CONTAINS(concept_code, r'^92\\.(2|3)'))
           OR (vocabulary_id = 'SNOMED' AND domain_id = 'Procedure'
                 AND REGEXP_CONTAINS(LOWER(concept_name), r'radiotherapy|brachytherapy|teleradiotherapy|radiation therapy')
                 AND NOT REGEXP_CONTAINS(LOWER(concept_name), r'brain|cranial|intracranial|spinal cord|gamma knife'))""")
    mets = ids(f"SELECT DISTINCT descendant_concept_id FROM `{CA}` WHERE ancestor_concept_id IN (254591, 72266)")
    # the same condition under other codes: site-unspecified metastasis (432851, this code only) and malignant pleural
    # effusion (3655266 and descendants), which clinically is pleural metastasis
    mets_guard = sorted(set(ids(f"SELECT DISTINCT descendant_concept_id FROM `{CA}` WHERE ancestor_concept_id = 3655266")) | {432851})

    out = {
        "lung_pleural_metastasis": {"table": "condition_occurrence", "concepts": mets,
                                    "guard": {"condition_occurrence": mets_guard}},
        "egfr_inhibitor": {"table": "drug_exposure", "concepts": egfr, "guard": {"drug_exposure": egfr}},
        "lung_resection": {"table": "procedure_occurrence", "concepts": resection,
                           "guard": {"procedure_occurrence": resection, "condition_occurrence": absent_lung}},
        "radiation_therapy": {"table": "procedure_occurrence", "concepts": radiation},
    }
    dest = ROOT / "data" / "inspect" / "task_concepts.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out))
    for k, v in out.items():
        print(f"{k}: {len(v['concepts'])} concepts" + (f", guard {sum(len(x) for x in v['guard'].values())}" if "guard" in v else ""))


if __name__ == "__main__":
    main()
