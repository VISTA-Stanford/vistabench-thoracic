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

The worked example is **12-month mortality from a CT, in INSPECT patients with lung cancer**:

| Step | What | Where |
| --- | --- | --- |
| 1 | Get INSPECT access; download its labels, study mapping, splits and report impressions | [docs/inspect_access.md](docs/inspect_access.md), `scripts/download_inspect.py` |
| 2 | Find lung cancer patients from their diagnosis codes and build the task | `scripts/download_cohort_diagnoses.py`, `vistabench_thoracic/tasks/inspect_mortality.py` |
| 3 | Clinical baseline: XGBoost on EHR features (no GPU) | `scripts/download_cohort_ehr.py`, `vistabench_thoracic/evals/tabular_ehr.py` |
| 4 | Download the task's CTs and embed them with the public [Merlin](https://huggingface.co/stanfordmimi/Merlin) weights | `scripts/download_inspect.py --cts`, `scripts/embed_ct_merlin.py` |
| 5 | Linear probe on the CT embeddings, AUROC with a 95% bootstrap interval | `vistabench_thoracic/evals/linear_probe.py` |
| 6 | Report text: embed each CT's radiology impression with Merlin's public text encoder and with GatorTron, and probe each | `scripts/embed_reports_merlin.py`, `scripts/embed_reports_hf.py`, `vistabench_thoracic/evals/linear_probe.py` |
| 7 | Fusion: average the models' standardized scores on the same CTs, with paired bootstrap differences | `vistabench_thoracic/evals/fusion.py` |

```bash
uv sync --extra dev
cp .env.example .env                                         # add your Redivis token
L=data/labels/inspect_mortality_12mo_lung.parquet

uv run python scripts/download_inspect.py --tables           # 1. a few MB
uv run python scripts/download_cohort_diagnoses.py           # 2. lung cancer diagnoses only
uv run python -m vistabench_thoracic.tasks.inspect_mortality --cohort lung
uv run python scripts/download_cohort_ehr.py --labels $L     # 3. clinical baseline
uv run python -m vistabench_thoracic.evals.tabular_ehr --labels $L --save-preds data/preds/clinical.parquet
uv run python scripts/download_inspect.py --cts --labels $L  # 4. ~1,600 CTs
uv sync --extra dev --extra merlin --extra text            #    model packages (uv installs exactly the extras named)
uv run python scripts/embed_ct_merlin.py --ct-dir data/inspect/ctpa --labels $L \
    --out embeddings/merlin_lung.parquet                     #    GPU: ~1 hour; add --max-cts 5 for a CPU check
uv run python -m vistabench_thoracic.evals.linear_probe \
    --embeddings embeddings/merlin_lung.parquet --labels $L --save-preds data/preds/ct.parquet  # 5.
uv run python scripts/embed_reports_merlin.py --labels $L \
    --out embeddings/merlin_report_lung.parquet              # 6. CPU: ~20 minutes for ~1,600 reports
uv run python -m vistabench_thoracic.evals.linear_probe \
    --embeddings embeddings/merlin_report_lung.parquet --labels $L --save-preds data/preds/report.parquet
uv run python scripts/embed_reports_hf.py --labels $L \
    --out embeddings/gatortron_report_lung.parquet           #    GatorTron-base: ~30-50 minutes on CPU, minutes on a GPU
uv run python -m vistabench_thoracic.evals.linear_probe \
    --embeddings embeddings/gatortron_report_lung.parquet --labels $L --save-preds data/preds/gatortron.parquet
uv run python -m vistabench_thoracic.evals.fusion --preds clinical=data/preds/clinical.parquet \
    report=data/preds/report.parquet gatortron=data/preds/gatortron.parquet ct=data/preds/ct.parquet  # 7.
```

Steps 3, 6 and 7 need no GPU: fusing `clinical`, `report` and `gatortron` gives a complete CPU-only
example. **[docs/results.md](docs/results.md) lists the results you should get.**

Drop `--cohort lung` to use all of INSPECT (about 20,000 labelled CT studies), or use
`--cohort thoracic` for any thoracic cancer.

**The INSPECT task is an example, not a VISTA-Bench task.** INSPECT is a pulmonary embolism
cohort, and its labels are the 12-month mortality labels published with INSPECT. VISTA-Bench
mortality labels come from the Stanford cancer registry and hospital records for a thoracic
oncology cohort, at different decision points, so numbers from the two will not match.

**The lung cancer cohort.** A CT is included if the patient has a lung cancer diagnosis code on
or before the scan: standard SNOMED concepts and their descendants
(`vistabench_thoracic/cohorts/cancer.py`), excluding metastases to the lung and upper-airway
(head and neck) cancers. The thoracic set mirrors the VISTA-Bench Thoracic tumor sites. In
INSPECT, the lung cohort has about 1,600 labelled CT studies from about 1,100 patients.

**The report text** is the radiologist's impression written for each CT, available at the
time of the scan. **The clinical baseline** uses age, sex, visit days, and diagnosis and drug codes in the year
before each CT. INSPECT has no cancer registry, so unlike the VISTA-Bench clinical baseline it
has no stage or histology.

Run `uv run pytest` to check the evaluation on synthetic data (no download needed).

## Acknowledgments

Merlin weights: [stanfordmimi/Merlin](https://huggingface.co/stanfordmimi/Merlin) (MIT license).
INSPECT: [Huang et al., 2023](https://arxiv.org/abs/2311.10798).

## License

MIT (see [LICENSE](LICENSE)). INSPECT data are governed by their own data use agreement on Redivis.
