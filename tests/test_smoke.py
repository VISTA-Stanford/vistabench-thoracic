"""Smoke tests on synthetic data: no INSPECT download needed."""
import numpy as np
import pandas as pd

from vistabench_thoracic.evals.linear_probe import run
from vistabench_thoracic.tasks.inspect_mortality import build_labels


def _synthetic(n=400, dim=16, signal=1.5, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, dim))
    X[:, 0] += signal * y  # one informative dimension
    keys = pd.DataFrame({"person_id": np.arange(n), "image_id": [f"ct{i}" for i in range(n)]})
    lab = keys.assign(label=y, task="synthetic", split=np.where(keys.person_id % 10 < 7, "train", np.where(keys.person_id % 10 < 8, "val", "test")))
    emb = pd.concat([keys, pd.DataFrame(X, columns=[f"e{i}" for i in range(dim)])], axis=1)
    return emb, lab


def test_probe_finds_signal():
    emb, lab = _synthetic(signal=1.5)
    r = run(emb, lab, n_boot=200)
    assert r["auroc"] > 0.75, r
    assert r["ci95"][0] < r["auroc"] < r["ci95"][1]


def test_probe_random_is_near_chance():
    emb, lab = _synthetic(signal=0.0, seed=1)
    r = run(emb, lab, n_boot=200)
    assert 0.35 < r["auroc"] < 0.65, r


def test_mortality_labels_by_hand():
    # INSPECT label values -> expected: TRUE -> 1, FALSE -> 0, Censored -> excluded; split valid -> val
    labels = pd.DataFrame({"impression_id": [1, 2, 3], "12_month_mortality": ["TRUE", "FALSE", "Censored"],
                           "tte_mortality": [100, 400, 50]})
    mapping = pd.DataFrame({"impression_id": [1, 2, 3], "person_id": [10, 20, 30], "image_id": ["a", "b", "c"],
                            "procedure_DATETIME": ["2020-01-01"] * 3})
    splits = pd.DataFrame({"impression_id": [1, 2, 3], "person_id": [10, 20, 30], "split": ["train", "valid", "test"]})
    out = build_labels(labels, mapping, splits).set_index("person_id")
    assert out.loc[10, "label"] == 1 and out.loc[10, "image_id"] == "a"
    assert out.loc[20, "label"] == 0 and out.loc[20, "split"] == "val"
    assert 30 not in out.index


def test_lung_cohort_by_hand():
    from vistabench_thoracic.cohorts.cancer import cohort_concepts, in_cohort
    # hierarchy: lung 443388 -> child 11 -> grandchild 12; respiratory tract 4311499 -> larynx 50
    # metastasis: lung 443388 -> secondary of lung 254591 -> secondary adenocarcinoma 60
    rel = pd.DataFrame({"concept_id_1": [443388, 11, 4311499, 443388, 254591],
                        "concept_id_2": [11, 12, 50, 254591, 60], "relationship_id": "Subsumes"})
    ids = cohort_concepts("lung", concept_relationship=rel)
    assert ids == {443388, 257503, 4311499, 11, 12}  # larynx (50) and metastases (254591, 60) excluded
    # patients: 10 dx (grandchild code) before CT -> in; 20 dx after CT -> out; 30 asthma only -> out
    labels = pd.DataFrame({"person_id": [10, 20, 30], "landmark_time": ["2020-06-01"] * 3})
    co = pd.DataFrame({"person_id": [10, 20, 30], "condition_concept_id": [12, 1, 99],
                       "condition_start_DATE": ["2020-01-01", "2021-01-01", "2019-01-01"]})
    assert in_cohort(labels, co, ids).tolist() == [True, False, False]


def test_ehr_features_by_hand():
    from vistabench_thoracic.evals.tabular_ehr import build_features
    # one CT on 2020-06-01. Expected, worked out by hand (prior-year window, strictly before the CT):
    #   visit days: 2020-01-10 and 2020-05-01 count (2); 2020-06-01 (same day) and 2018 don't
    #   dx 100: recorded 2020-03-01 and 2020-04-01 -> 2; dx 100 on 2020-07-01 (after CT) ignored
    labels = pd.DataFrame({"person_id": [1], "image_id": ["a"], "landmark_time": ["2020-06-01"], "split": ["train"]})
    ehr = {
        "person": pd.DataFrame({"person_id": [1], "year_of_birth": [1950], "gender_concept_id": [8532]}),
        "visit_occurrence": pd.DataFrame({"person_id": [1] * 4, "visit_concept_id": [9202] * 4,
                                          "visit_start_DATE": ["2020-01-10", "2020-05-01", "2020-06-01", "2018-01-01"]}),
        "condition_occurrence": pd.DataFrame({"person_id": [1] * 3, "condition_concept_id": [100] * 3,
                                              "condition_start_DATE": ["2020-03-01", "2020-04-01", "2020-07-01"]}),
        "drug_exposure": pd.DataFrame({"person_id": [1], "drug_concept_id": [200], "drug_exposure_start_DATE": ["2019-01-01"]}),
    }
    f = build_features(labels, ehr, min_patients=1).iloc[0]
    assert f.age == 70 and f.female == 1.0
    assert f.visit_days == 2
    assert f["dx_100"] == 2
    assert "rx_200" not in f.index  # only outside the prior-year window


def test_fusion_by_hand():
    from vistabench_thoracic.evals.fusion import fuse
    # labels [0, 0, 1, 1], scores [0.1, 0.4, 0.35, 0.8]. By hand: positive pairs vs negatives are
    # (0.35>0.1 yes, 0.35>0.4 no, 0.8>0.1 yes, 0.8>0.4 yes) -> AUROC 3/4 = 0.75.
    # b is a rescaled copy (10a + 3), so after standardizing the fusion equals a: also 0.75.
    keys = pd.DataFrame({"person_id": range(4), "image_id": list("abcd"), "label": [0, 0, 1, 1]})
    a = keys.assign(pred=[0.1, 0.4, 0.35, 0.8])
    b = keys.assign(pred=[4.0, 7.0, 6.5, 11.0])
    r = fuse({"a": a, "b": b}, n_boot=50)
    assert r["n_test"] == 4
    assert r["auroc"] == {"a": 0.75, "b": 0.75, "fused": 0.75}
