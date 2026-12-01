"""Linear probe on frozen embeddings: the basic VISTA-Bench evaluation, on any task file.

Inputs
    --embeddings  parquet with person_id, image_id and one column per embedding dimension
                  (any column whose name starts with "e"), one row per CT. See embeddings/README.md.
    --labels      task parquet from vistabench_thoracic.tasks (person_id, image_id, label, split).

A logistic regression is fit on train, its penalty chosen on val by AUROC, and it is scored on
test: AUROC with a 95% bootstrap confidence interval over patients.

    python -m vistabench_thoracic.evals.linear_probe \
        --embeddings embeddings/placeholder_inspect.parquet \
        --labels data/labels/inspect_mortality_12mo.parquet
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

C_GRID = [1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0]


def bootstrap_auroc(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n: int = 1000, seed: int = 0):
    """95% percentile interval, resampling patients (all of a patient's CTs move together)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    stats = []
    for _ in range(n):
        take = np.concatenate([idx_by[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        if len(np.unique(y[take])) == 2:
            stats.append(roc_auc_score(y[take], p[take]))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def run(emb: pd.DataFrame, lab: pd.DataFrame, n_boot: int = 1000, return_preds: bool = False):
    cols = [c for c in emb.columns if c.startswith("e") and c[1:].isdigit()]
    if not cols:
        raise ValueError("embedding file has no e0, e1, ... columns")
    df = lab.merge(emb[["person_id", "image_id", *cols]], on=["person_id", "image_id"], how="inner")
    parts = {s: df[df.split == s] for s in ("train", "val", "test")}
    for s, g in parts.items():
        if g.label.nunique() < 2:
            raise ValueError(f"{s} split needs both classes; has {g.label.value_counts().to_dict()}")
    sc = StandardScaler().fit(parts["train"][cols])
    X = {s: sc.transform(g[cols]) for s, g in parts.items()}
    best = max(C_GRID, key=lambda c: roc_auc_score(
        parts["val"].label, LogisticRegression(C=c, max_iter=2000).fit(X["train"], parts["train"].label)
        .predict_proba(X["val"])[:, 1]))
    model = LogisticRegression(C=best, max_iter=2000).fit(X["train"], parts["train"].label)
    p = model.predict_proba(X["test"])[:, 1]
    y = parts["test"].label.to_numpy()
    lo, hi = bootstrap_auroc(y, p, parts["test"].person_id.to_numpy(), n=n_boot)
    res = {"task": str(df.task.iloc[0]) if "task" in df else None, "auroc": round(float(roc_auc_score(y, p)), 4),
           "ci95": [round(lo, 4), round(hi, 4)], "C": best, "n_test": int(len(y)), "positives_test": int(y.sum()),
           "n_train": int(len(parts["train"])), "matched_rows": int(len(df)), "label_rows": int(len(lab))}
    if return_preds:
        return res, parts["test"][["person_id", "image_id", "label"]].assign(pred=p)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--save-preds", default=None, help="optional parquet of test predictions (for fusion)")
    a = ap.parse_args()
    res, preds = run(pd.read_parquet(a.embeddings), pd.read_parquet(a.labels), a.n_boot, return_preds=True)
    if a.save_preds:
        from pathlib import Path
        Path(a.save_preds).parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(a.save_preds, index=False)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
