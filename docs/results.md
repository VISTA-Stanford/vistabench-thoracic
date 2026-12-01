# Expected results

What you should get from the worked example in the README: **12-month mortality from a CT, in
INSPECT patients with lung cancer**, using INSPECT's official splits.

- Task: 1,578 labelled CT studies from 1,132 patients; 651 deaths within 12 months.
- Test set: 231 CT studies, 85 deaths. Every number below is on these test CTs.
- AUROC with a 95% bootstrap interval over patients (1,000 resamples for single models; 2,000
  paired resamples for fusion differences).

Small differences (about ±0.005) are possible with other library versions or hardware.

## Single models

| Input | Model | Test AUROC (95% CI) |
| --- | --- | --- |
| Clinical (structured EHR) | XGBoost on age, sex, visit days, and diagnosis and drug codes in the prior year | 0.817 (0.750 to 0.877) |
| Radiology report | Linear probe on Merlin text-encoder embeddings | 0.802 (0.735 to 0.860) |
| Radiology report | Linear probe on GatorTron-base embeddings (mean pooled) | 0.816 (0.756 to 0.873) |
| CT | Linear probe on Merlin CT embeddings (public weights) | to be added (needs a GPU run) |

## Fusion

Equal-weight average of each model's standardized test score. Differences are paired, on the same
231 test CTs.

| Combination | Test AUROC | Difference vs best single input in the combination (95% CI) |
| --- | --- | --- |
| Clinical + Merlin report | 0.854 | +0.037 vs clinical (+0.003 to +0.075) |
| Clinical + GatorTron report | 0.866 | +0.049 vs clinical (+0.013 to +0.083) |
| Merlin report + GatorTron report | 0.825 | +0.009 vs GatorTron (−0.015 to +0.033) |
| Clinical + Merlin report + GatorTron report | 0.863 | +0.046 vs clinical (+0.000 to +0.092) |

Combining the clinical model with report text adds about 0.04 to 0.05 AUROC; the two report
encoders carry largely the same information, so combining them adds little.

## Run times

| Step | Hardware | Time |
| --- | --- | --- |
| Clinical baseline (step 3) | CPU | under a minute |
| Merlin report embeddings, ~1,600 reports | CPU | about 20 minutes |
| GatorTron-base report embeddings, ~1,600 reports | CPU | about 30 to 50 minutes |
| Merlin CT embeddings, ~1,600 CTs | 1 GPU | about an hour |
