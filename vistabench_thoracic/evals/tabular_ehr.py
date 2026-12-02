"""Tabular clinical baseline: XGBoost on simple EHR variables at each CT.

Features, using only records dated before the CT (the landmark):
    age at the CT, sex, number of visit days in the prior year, and for each diagnosis and drug
    concept the number of days it was recorded in the prior year. Concepts recorded for fewer
    than --min-patients training patients are dropped.

XGBoost settings are chosen on val AUROC; the model is scored on test with a 95% bootstrap
interval over patients (same as the linear probe).

    python -m vistabench_thoracic.evals.tabular_ehr \
        --labels data/labels/tasks/mortality_12mo.parquet
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from vistabench_thoracic.evals.metrics import bootstrap_auroc

LOOKBACK_DAYS = 365
GRID = {"max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1], "n_estimators": [100, 300]}


def _col(df: pd.DataFrame, name: str) -> str:
    return next(c for c in df.columns if c.lower() == name.lower())


def build_features(labels: pd.DataFrame, ehr: dict[str, pd.DataFrame], min_patients: int = 20,
                   drop: dict[str, set] | None = None) -> pd.DataFrame:
    """drop: concept IDs to leave out of the features, by table, so a label-defining code can never be an input."""
    drop = drop or {}
    lm = labels[["person_id", "image_id", "landmark_time", "split"]].copy()
    lm["landmark_time"] = pd.to_datetime(lm["landmark_time"])
    person = ehr["person"]
    yob = person.set_index("person_id")[_col(person, "year_of_birth")]
    sex = person.set_index("person_id")[_col(person, "gender_concept_id")]
    feats = lm.assign(age=lm.landmark_time.dt.year - lm.person_id.map(yob),
                      female=(lm.person_id.map(sex) == 8532).astype(float))  # 8532 = OMOP "female"

    def prior_events(df, concept_name, date_name):
        d = df[["person_id", _col(df, concept_name)]].copy()
        d.columns = ["person_id", "concept_id"]
        d["date"] = pd.to_datetime(df[_col(df, date_name)])
        m = lm.merge(d, on="person_id")
        m = m[(m.date < m.landmark_time) & (m.date >= m.landmark_time - pd.Timedelta(days=LOOKBACK_DAYS))]
        return m.drop_duplicates(["image_id", "concept_id", "date"])

    v = prior_events(ehr["visit_occurrence"], "visit_concept_id", "visit_start_date")
    feats = feats.merge(v.groupby("image_id").date.nunique().rename("visit_days"), on="image_id", how="left")
    train_pids = set(lm.loc[lm.split == "train", "person_id"])
    for prefix, table, concept_name, date_name in (
            ("dx", "condition_occurrence", "condition_concept_id", "condition_start_date"),
            ("rx", "drug_exposure", "drug_concept_id", "drug_exposure_start_date")):
        e = prior_events(ehr[table], concept_name, date_name)
        e = e[~e.concept_id.isin(set(drop.get(table, ())))]
        common = e[e.person_id.isin(train_pids)].groupby("concept_id").person_id.nunique()
        keep = set(common[common >= min_patients].index)
        e = e[e.concept_id.isin(keep)]
        wide = e.groupby(["image_id", "concept_id"]).date.nunique().unstack(fill_value=0)
        wide.columns = [f"{prefix}_{c}" for c in wide.columns]
        feats = feats.merge(wide, left_on="image_id", right_index=True, how="left")
    return feats.fillna({c: 0 for c in feats.columns if c.startswith(("dx_", "rx_", "visit_days"))})


def fit_xgb(train: pd.DataFrame, val: pd.DataFrame, X_cols: list[str]):
    """XGBoost on train with settings chosen on val AUROC. Returns (model, settings)."""
    from xgboost import XGBClassifier
    def fit(params):
        return XGBClassifier(**params, subsample=0.8, colsample_bytree=0.5, eval_metric="logloss",
                             random_state=0, n_jobs=4).fit(train[X_cols], train.label)
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    best = max(combos, key=lambda p: roc_auc_score(val.label, fit(p).predict_proba(val[X_cols])[:, 1]))
    return fit(best), best


def run(labels: pd.DataFrame, feats: pd.DataFrame, n_boot: int = 1000) -> tuple[dict, pd.DataFrame]:
    df = labels.merge(feats.drop(columns=["split", "landmark_time"]), on=["person_id", "image_id"])
    X_cols = [c for c in feats.columns if c not in ("person_id", "image_id", "split", "landmark_time")]
    part = {s: df[df.split == s] for s in ("train", "val", "test")}
    model, best = fit_xgb(part["train"], part["val"], X_cols)
    p = model.predict_proba(part["test"][X_cols])[:, 1]
    y = part["test"].label.to_numpy()
    lo, hi = bootstrap_auroc(y, p, part["test"].person_id.to_numpy(), n=n_boot)
    res = {"task": str(df.task.iloc[0]), "model": "xgboost_ehr_counts", "auroc": round(float(roc_auc_score(y, p)), 4),
           "ci95": [round(lo, 4), round(hi, 4)], "params": best, "n_features": len(X_cols),
           "n_test": int(len(y)), "positives_test": int(y.sum()), "n_train": int(len(part["train"]))}
    return res, part["test"][["person_id", "image_id", "label"]].assign(pred=p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--ehr-dir", default="data/inspect/ehr")
    ap.add_argument("--min-patients", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--save-preds", default=None, help="optional parquet of test predictions")
    a = ap.parse_args()
    labels = pd.read_parquet(a.labels)
    ehr = {t: pd.read_parquet(Path(a.ehr_dir) / f"{t}.parquet")
           for t in ("person", "condition_occurrence", "drug_exposure", "visit_occurrence")}
    res, preds = run(labels, build_features(labels, ehr, a.min_patients), a.n_boot)
    if a.save_preds:
        Path(a.save_preds).parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(a.save_preds, index=False)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
