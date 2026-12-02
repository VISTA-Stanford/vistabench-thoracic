# VISTA-Bench Thoracic

**A longitudinal multimodal benchmark for AI in thoracic oncology. Full release coming soon.**

Precision oncology tailors treatment to each patient as their disease, treatment and health
change. The evidence behind each decision changes over the course of care and is spread across
radiology, pathology, molecular testing, structured EHR data and clinical notes. Yet most
evaluations of AI models in oncology are cross-sectional: each patient is assessed on a single
modality or at a single point in time, often on curated or simulated data rather than data from
real-world care.

VISTA-Bench Thoracic evaluates models the way they would be used in care. It is built from the
routine care of 9,350 patients with thoracic cancer at Stanford, with each patient's CT scans,
pathology slides, radiology and pathology reports, clinical notes, structured EHR, molecular
results and cancer registry data linked.

- **Decision points.** Models are evaluated on the same patients at successive decision points,
  from treatment start through each staging, restaging and surveillance CT, using only the data
  available at that point; each patient's history up to then is provided for models that can use it.
- **Tasks.** More than 200 diagnostic and prognostic tasks defined from the EHR and the cancer
  registry, including mortality, progression and recurrence at 1 to 5 years.
- **What it measures.** How models' discrimination and calibration change from one decision point
  to the next, whether models agree on how each patient's predicted risk changes, and what a
  patient's history and other modalities add.
- **Models.** Domain-specific foundation models for structured EHR, CT and pathology slides,
  alongside general-purpose LLMs and agentic systems.
- **Release.** About 1,000 patients will be released with an evaluation harness under a data use
  agreement. A paper describing the benchmark is in preparation.

## What is in this repository today

The benchmark data are not public yet. Until they are, this repository shows the evaluation
workflow on [INSPECT](https://arxiv.org/abs/2311.10798), a public, access-controlled Stanford
dataset of CT scans with linked EHR.

The worked example evaluates **eight lung-cancer tasks on INSPECT's lung cancer cohort** (every CT of a
patient with a lung cancer diagnosis on or before the scan; 1,789 CTs from 1,302 patients):

- **Prognostic:** mortality within 1, 6 and 12 months of the CT; mortality as time to event; radiation therapy within 12 months.
- **Diagnostic:** lung or pleural metastasis at the CT; EGFR-mutant proxy (EGFR inhibitor ever recorded);
  lung resection before the CT.

Each task is scored with **linear probes, KNN, time-to-event models (elastic-net Cox), cooperative learning and
late fusion**, on up to three inputs (clinical EHR variables, a radiology report impression embedding, CT embeddings), reporting
**discrimination, calibration and runtime**. [docs/results.md](docs/results.md) has the results you should get.

| Step | What | Where |
| --- | --- | --- |
| 1 | Get INSPECT access; download its labels, study mapping, splits and report impressions | [docs/inspect_access.md](docs/inspect_access.md), `scripts/download_inspect.py` |
| 2 | Find lung cancer patients from their diagnosis codes | `scripts/download_cohort_diagnoses.py`, `vistabench_thoracic/tasks/inspect_tasks.py` |
| 3 | Download the cohort's EHR records and the tasks' codes; build the eight tasks | `scripts/download_cohort_ehr.py`, `scripts/download_task_codes.py` |
| 4 | Embed each CT's radiology report impression with GatorTron (CPU) | `scripts/embed_reports_hf.py` |
| 5 | Download the cohort's CTs and embed them with the public [Merlin](https://huggingface.co/stanfordmimi/Merlin) weights (GPU) | `scripts/download_inspect.py --cts`, `scripts/embed_ct_merlin.py` |
| 6 | Run every method on every input and task; write the results page | `scripts/run_benchmark.py` |

```bash
uv sync --extra dev
cp -n .env.example .env                                       # add your Redivis token (-n: never overwrites)
C=data/labels/lung_cohort.parquet

uv run python scripts/download_inspect.py --tables            # 1. about 18 MB
uv run python scripts/download_cohort_diagnoses.py            # 2. lung cancer diagnoses only
uv run python -m vistabench_thoracic.tasks.inspect_tasks cohort
uv run python scripts/download_cohort_ehr.py --labels $C      # 3. the cohort's EHR records
uv run python scripts/download_task_codes.py
uv run python -m vistabench_thoracic.tasks.inspect_tasks build
uv sync --extra dev --extra merlin --extra text               #    model packages (~12 min, ~5.5 GB; uv installs exactly the extras named)
uv run python scripts/embed_reports_hf.py --labels $C \
    --out embeddings/gatortron_report_cohort.parquet          # 4. CPU: ~40-60 minutes (minutes on a GPU)
uv run python scripts/download_inspect.py --cts --labels $C   # 5. ~1,800 CTs
uv run python scripts/embed_ct_merlin.py --ct-dir data/inspect/ctpa --labels $C \
    --out embeddings/merlin_ct_cohort.parquet                 #    GPU: ~25 min on one A100; add --max-cts 5 for a CPU check
uv run python scripts/run_benchmark.py                        # 6. CPU: ~15 minutes; rewrites docs/results.md and docs/results/
```

Step 5 needs a GPU; skip it for a complete CPU-only run (the benchmark leaves out inputs whose embeddings are
missing). Merlin caches each preprocessed CT under `--cache-dir`, about 63 GB for the whole cohort, so point it at a
disk with room, or embed the cohort in parts (split the `--labels` file) and clear the cache between parts. The single-method scripts (`vistabench_thoracic/evals/linear_probe.py`, `tabular_ehr.py`, `fusion.py`)
also run on their own for one task file.

If step 1 fails with an authorization error, check your access with `uv run python scripts/check_inspect_access.py`
and see [docs/inspect_access.md](docs/inspect_access.md).

Expected along the way: the model-package install is large (it includes the GPU build of torch even
on a CPU machine); Merlin downloads its checkpoint and a 230 MB ResNet-152 file on first use; Merlin
prints a load report listing "MISSING / newly initialized" weights (unused text-generation layers); both embedding
steps may warn about unauthenticated Hugging Face requests; the benchmark and tests print repeated scikit-learn
deprecation warnings about `penalty`. None of these affect the results. Step 6 overwrites the committed results
files, so in a git checkout they show as modified; only run times should differ.

**The INSPECT tasks are examples, not VISTA-Bench tasks.** INSPECT is a pulmonary embolism CT cohort; its
mortality labels are the ones published with INSPECT, and the other tasks come from its EHR codes
(`vistabench_thoracic/tasks/inspect_tasks.py`, `scripts/download_task_codes.py`). VISTA-Bench labels come from the
Stanford cancer registry and hospital records for a thoracic oncology cohort, at different decision points, so
numbers from the two will not match.

**The lung cancer cohort.** A CT is included if the patient has a lung cancer diagnosis code on
or before the scan: standard SNOMED concepts and their descendants
(`vistabench_thoracic/cohorts/cancer.py`), excluding metastases to the lung and upper-airway
(head and neck) cancers. The thoracic set mirrors the VISTA-Bench Thoracic tumor sites. In
INSPECT, the lung cohort has 1,789 CT studies from 1,302 patients.

**The radiology report impression** is the impression section of the radiologist's report for each CT, available at
the time of the scan. **The clinical EHR variables** are age, sex, the number of visit days in the year before the CT,
and for each diagnosis and drug concept the number of days it was recorded in that year (concepts recorded for fewer
than 20 training patients are dropped); XGBoost uses them directly and the other methods use them standardized. The
full list, about 900 variables per task with their OMOP concept names, is in
[docs/results/ehr_variables.csv](docs/results/ehr_variables.csv) (`scripts/list_ehr_variables.py`). For the metastasis and
radiation tasks, the codes that define the label (and, for metastasis, codes for the same condition such as malignant
pleural effusion) are never used as features. The EGFR and resection tasks use no clinical input at all: the EHR
records the treatment itself, so a clinical model would read the label. INSPECT has no
cancer registry, so unlike the VISTA-Bench clinical baseline it has no stage or histology.

Run `uv run pytest` to check the evaluation on synthetic data (no download needed).

## Acknowledgments

Merlin weights: [stanfordmimi/Merlin](https://huggingface.co/stanfordmimi/Merlin) (MIT license).
INSPECT: [Huang et al., 2023](https://arxiv.org/abs/2311.10798).

## License

MIT (see [LICENSE](LICENSE)). INSPECT data are governed by their own data use agreement on Redivis.
