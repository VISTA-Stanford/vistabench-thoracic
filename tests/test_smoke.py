"""Smoke tests on synthetic data: no INSPECT download needed."""
import numpy as np
import pandas as pd

from vistabench_thoracic.evals.linear_probe import run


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
    from vistabench_thoracic.tasks.inspect_tasks import build_tasks
    # INSPECT label values -> expected: TRUE -> 1, FALSE -> 0, Censored -> excluded
    base = pd.DataFrame({"person_id": [10, 20, 30], "image_id": list("abc"), "impression_id": [1, 2, 3],
                         "landmark_time": pd.to_datetime(["2020-01-01"] * 3), "split": ["train", "val", "test"]})
    labels = pd.DataFrame({"impression_id": [1, 2, 3], "1_month_mortality": ["FALSE"] * 3, "6_month_mortality": ["FALSE"] * 3,
                           "12_month_mortality": ["TRUE", "FALSE", "Censored"], "tte_mortality": [100, 400, 50],
                           "is_censored_mortality": [False, True, True]})
    empty = lambda c, d: pd.DataFrame({"person_id": [], c: [], d: []})
    ehr = {"condition_occurrence": empty("condition_concept_id", "condition_start_DATE"),
           "drug_exposure": empty("drug_concept_id", "drug_exposure_start_DATE"),
           "procedure_occurrence": empty("procedure_concept_id", "procedure_DATE")}
    tc = {k: {"table": t, "concepts": [1]} for k, t in [("lung_pleural_metastasis", "condition_occurrence"),
          ("egfr_inhibitor", "drug_exposure"), ("lung_resection", "procedure_occurrence"), ("radiation_therapy", "procedure_occurrence")]}
    out = build_tasks(base, labels, ehr, tc)["mortality_12mo"].set_index("person_id")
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
    assert r["best_single"] in ("a", "b") and r["fused_minus_best_single_95ci"][0] == 0.0


def test_task_windows_by_hand():
    from vistabench_thoracic.tasks.inspect_tasks import build_tasks
    # 3 CTs on 2020-06-01, patients 1-3. Expected, worked out by hand:
    #   metastasis code (concept 10) 30 days before CT -> pos (patient 1); 200 days before -> neg (patient 2)
    #   radiation (concept 30) 100 days after CT -> pos (1); none but died at day 50 -> neg (2, died);
    #   none and censored at day 100 -> excluded (3, outcome unknown)
    #   mortality_time_to_event: minutes / 1440 -> days
    base = pd.DataFrame({"person_id": [1, 2, 3], "image_id": list("abc"), "impression_id": [1, 2, 3],
                         "landmark_time": pd.to_datetime(["2020-06-01"] * 3), "split": ["train", "val", "test"]})
    mins = lambda d: d * 1440
    labels = pd.DataFrame({"impression_id": [1, 2, 3], "1_month_mortality": ["FALSE", "FALSE", "FALSE"],
                           "6_month_mortality": ["FALSE", "TRUE", "Censored"], "12_month_mortality": ["FALSE", "TRUE", "Censored"],
                           "tte_mortality": [mins(800), mins(50), mins(100)], "is_censored_mortality": [True, False, True]})
    ehr = {"condition_occurrence": pd.DataFrame({"person_id": [1, 2], "condition_concept_id": [10, 10],
                                                 "condition_start_DATE": ["2020-05-02", "2019-11-14"]}),
           "drug_exposure": pd.DataFrame({"person_id": [], "drug_concept_id": [], "drug_exposure_start_DATE": []}),
           "procedure_occurrence": pd.DataFrame({"person_id": [1], "procedure_concept_id": [30], "procedure_DATE": ["2020-09-09"]})}
    tc = {"lung_pleural_metastasis": {"table": "condition_occurrence", "concepts": [10]},
          "egfr_inhibitor": {"table": "drug_exposure", "concepts": [20]},
          "lung_resection": {"table": "procedure_occurrence", "concepts": [40]},
          "radiation_therapy": {"table": "procedure_occurrence", "concepts": [30]}}
    t = build_tasks(base, labels, ehr, tc)
    assert t["lung_pleural_metastasis"].set_index("person_id").label.to_dict() == {1: 1, 2: 0, 3: 0}
    assert t["radiation_therapy"].set_index("person_id").label.to_dict() == {1: 1, 2: 0}  # 3 excluded
    assert t["mortality_time_to_event"].set_index("person_id").time_days.to_dict() == {1: 800.0, 2: 50.0, 3: 100.0}
    assert t["mortality_time_to_event"].set_index("person_id").event.to_dict() == {1: 0, 2: 1, 3: 0}
    assert set(t["mortality_6mo"].person_id) == {1, 2}  # censored excluded


def test_metrics_by_hand():
    from scipy.special import expit
    from vistabench_thoracic.evals.metrics import binary_metrics, harrell_c, km_event_prob
    # Brier and O/E: y=[1,0,0,0], p=0.25 each -> O/E = 1/1 = 1.0; Brier = (0.75^2 + 3*0.25^2)/4 = 0.1875
    m = binary_metrics(np.array([1, 0, 0, 0]), np.array([0.25] * 4))
    assert abs(m["o_e"] - 1.0) < 1e-9 and abs(m["brier"] - 0.1875) < 1e-9
    # calibration slope: outcomes drawn from expit(z), predictions expit(2z) (too extreme) -> slope ~0.5;
    # predictions expit(z - 1) (risks too low) -> intercept ~ +1
    rng = np.random.default_rng(0); z = rng.normal(size=20000); y = rng.random(20000) < expit(z)
    assert abs(binary_metrics(y, expit(2 * z))["cal_slope"] - 0.5) < 0.05
    assert abs(binary_metrics(y, expit(z - 1))["cal_intercept"] - 1.0) < 0.05
    # Harrell C: times 1,2,3, events 1,1,0; higher risk dies earlier -> all 3 comparable pairs concordant
    assert harrell_c([1, 2, 3], [1, 1, 0], [3, 2, 1]) == 1.0
    assert harrell_c([1, 2, 3], [1, 1, 0], [1, 2, 3]) == 0.0
    # Kaplan-Meier by hand: times 1,2,3,4 all events -> P(event by 2) = 1 - (3/4)(2/3) = 0.5
    assert abs(km_event_prob([1, 2, 3, 4], [1, 1, 1, 1], 2) - 0.5) < 1e-9


def test_knn_probability_by_hand():
    from vistabench_thoracic.evals.knn import fit_knn
    # 1-D, unnormalized: train points 0,1,2 (neg) and 10,11,12 (pos); k=5 uniform at x=1 sees
    # 0,1,2,10,11 -> 2 of 5 positive -> 0.4 (grid pinned to k=5, uniform).
    import vistabench_thoracic.evals.knn as K
    K_old, W_old = K.K_GRID, K.WEIGHTS; K.K_GRID, K.WEIGHTS = (5,), ("uniform",)
    try:
        X = np.array([[0], [1], [2], [10], [11], [12]], float); y = np.array([0, 0, 0, 1, 1, 1])
        f = fit_knn(X, y, X, y, normalize=False)
        p = f.predict_proba(np.array([[1.0]]))
        assert f.k == 5 and f.weights == "uniform" and abs(p[0] - 0.4) < 1e-9
    finally:
        K.K_GRID, K.WEIGHTS = K_old, W_old


def test_cox_recovers_ranking():
    from vistabench_thoracic.evals.metrics import harrell_c
    from vistabench_thoracic.evals.survival import fit_cox
    # survival times exponential with hazard exp(2*x0): the fitted risk should rank test patients well
    rng = np.random.default_rng(0); n = 600; X = rng.normal(size=(n, 5))
    t = rng.exponential(1 / np.exp(2 * X[:, 0])); c = rng.exponential(2, n); time = np.minimum(t, c); event = (t <= c).astype(int)
    tr, va, te = slice(0, 400), slice(400, 500), slice(500, 600)
    f = fit_cox(X[tr], time[tr], event[tr], X[va], time[va], event[va])
    assert f.tuned_on_val and harrell_c(time[te], event[te], f.risk(X[te])) > 0.75
    s = f.survival_functions(X[te][:3]); assert all(0 <= fn(0.5) <= 1 for fn in s)


def test_cooperative_rho0_equals_ridge_logistic():
    from sklearn.linear_model import LogisticRegression
    from vistabench_thoracic.evals.cooperative import fit_cooperative
    # Ding et al.'s identity: at rho = 0, cooperative learning is exactly L2 logistic regression on the joined inputs
    rng = np.random.default_rng(1); A = rng.normal(size=(300, 4)); B = rng.normal(size=(300, 3))
    y = (A[:, 0] + B[:, 0] + rng.normal(size=300) > 0).astype(int)
    coop = fit_cooperative([A, B], y, rho=0.0, C=0.5).predict_proba([A, B])
    ref = LogisticRegression(C=0.5, max_iter=5000, tol=1e-10).fit(np.hstack([A, B]), y).predict_proba(np.hstack([A, B]))[:, 1]
    assert np.max(np.abs(coop - ref)) < 1e-4


def test_clinical_guard_drops_label_codes():
    from vistabench_thoracic.evals.tabular_ehr import build_features
    labels = pd.DataFrame({"person_id": [1], "image_id": ["a"], "landmark_time": ["2020-06-01"], "split": ["train"]})
    ehr = {"person": pd.DataFrame({"person_id": [1], "year_of_birth": [1950], "gender_concept_id": [8507]}),
           "visit_occurrence": pd.DataFrame({"person_id": [1], "visit_concept_id": [9202], "visit_start_DATE": ["2020-01-10"]}),
           "condition_occurrence": pd.DataFrame({"person_id": [1], "condition_concept_id": [100], "condition_start_DATE": ["2020-03-01"]}),
           "drug_exposure": pd.DataFrame({"person_id": [1, 1], "drug_concept_id": [200, 300], "drug_exposure_start_DATE": ["2020-02-01", "2020-02-01"]})}
    f = build_features(labels, ehr, min_patients=1, drop={"drug_exposure": {200}})
    assert "rx_200" not in f.columns and "rx_300" in f.columns


def test_label_guards_include_own_codes():
    from vistabench_thoracic.tasks.inspect_tasks import label_guards
    tc = {"mets": {"table": "condition_occurrence", "concepts": [1, 2]},
          "egfr": {"table": "drug_exposure", "concepts": [5], "guard": {"drug_exposure": [5]}},
          "resection": {"table": "procedure_occurrence", "concepts": [7], "guard": {"condition_occurrence": [9]}}}
    g = label_guards(tc)
    assert g["mets"] == {"condition_occurrence": {1, 2}}          # own codes guarded even with no explicit guard
    assert g["egfr"] == {"drug_exposure": {5}}
    assert g["resection"] == {"procedure_occurrence": {7}, "condition_occurrence": {9}}


def test_harrell_c_censored_by_hand():
    from vistabench_thoracic.evals.metrics import harrell_c
    # times 1,2,3,4; events 1,0,1,0; risks 4,1,2,3. Comparable pairs (the earlier time is an event):
    # (1,2) 4>1 yes, (1,3) 4>2 yes, (1,4) 4>3 yes, (3,4) 2>3 no -> 3/4. Pair (2,3) is not comparable
    # (patient 2 censored first); counting it, as an uncensored C would, gives 3/5 instead.
    assert harrell_c([1, 2, 3, 4], [1, 0, 1, 0], [4, 1, 2, 3]) == 0.75


def test_survival_calibration_by_hand():
    from vistabench_thoracic.evals.metrics import survival_metrics
    # O/E at 6 months: deaths at days 100, 200, 300, 400, no censoring -> KM P(death by 182.5) = 1/4.
    # Every predicted survival curve is 0.875 flat -> expected 0.125 -> O/E = 0.25 / 0.125 = 2.0.
    t, e = np.array([100, 200, 300, 400.]), np.ones(4)
    m = survival_metrics(t, e, np.zeros(4), [lambda d: 0.875] * 4, horizons=(182.5,))
    assert abs(m["o_e_6mo"] - 2.0) < 1e-9
    # Integrated Brier, no censoring (all censoring weights 1): with survival 0.9 flat, the Brier score at time
    # s is 0.81 for each patient already dead (died at or before s) and 0.01 for each alive -> 0.01 + 0.8 * F(s),
    # F(s) = share dead by s. Integrate over the metric's grid (10th to 90th percentile of death times).
    t, e = np.arange(100, 1001, 100.), np.ones(10)
    m = survival_metrics(t, e, np.zeros(10), [lambda d: 0.9] * 10, horizons=(), train_time=np.arange(100, 1101, 100.),
                         train_event=np.ones(11))
    grid = np.linspace(*np.percentile(t, [10, 90]), 50)
    bs = 0.01 + 0.8 * np.array([np.mean(t <= s) for s in grid])
    expected = np.sum((bs[1:] + bs[:-1]) / 2 * np.diff(grid)) / (grid[-1] - grid[0])
    assert abs(m["integrated_brier"] - expected) < 1e-9
