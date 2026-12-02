# Getting INSPECT data

INSPECT is a public, access-controlled dataset of CT pulmonary angiography scans from
Stanford with linked EHR data ([Huang et al., 2023](https://arxiv.org/abs/2311.10798)). It is
the public stand-in for the examples in this repo until VISTA-Bench Thoracic is released.

## 1. Apply for access

INSPECT is hosted on [Stanford Redivis](https://stanford.redivis.com) and requires approval.

1. Create a [Redivis account](https://stanford.redivis.com) with an **institutional email**.
2. Open each dataset below and click **Apply for access**.
3. Join the hosting organization and complete any data-use agreement.

See [Redivis: apply to access restricted data](https://docs.redivis.com/guides/discover-and-access-data/apply-to-access-restricted-data) for the full flow.

| Dataset | What it is | Redivis |
| --- | --- | --- |
| **INSPECT** (AIMI) | CTPA scans, reports and labels | [stanford.redivis.com/datasets/2n96-d71hggrbf](https://stanford.redivis.com/datasets/2n96-d71hggrbf) |
| **INSPECT EHR** (Shah Lab) | Linked OMOP EHR tables | [stanford.redivis.com/datasets/dzc6-9jyt6gapt](https://stanford.redivis.com/datasets/dzc6-9jyt6gapt) |

## 2. Download

Get a Redivis API token at [redivis.com/workspace/settings?tab=api](https://redivis.com/workspace/settings?tab=api),
with data access, then:

```bash
cp -n .env.example .env       # put your token in .env
uv sync --extra dev
uv run python scripts/download_inspect.py --tables
```

This downloads INSPECT's labels, study mapping, splits and report impressions (about 18 MB) to `data/inspect/`. CTs and EHR records
are downloaded later, only for the patients a task needs (see the README). Everything under
`data/` is git-ignored, so no patient data can be committed.

Access to the two datasets is granted separately, and some requirements (for example the
affiliation and encryption attestations) expire and must be renewed on each dataset's page.
`uv run python scripts/check_inspect_access.py` checks that your token can see both datasets (it downloads
nothing and ends with "ACCESS OK").
