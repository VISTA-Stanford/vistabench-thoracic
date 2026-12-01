"""Simple late fusion: average each model's standardized test score, on the CTs all models scored.

Inputs are test-prediction files written by the evaluations' --save-preds option
(person_id, image_id, label, pred). Reports each model alone and the fusion on the same CTs,
with paired 95% bootstrap intervals over patients for every difference.

    python -m vistabench_thoracic.evals.fusion \
        --preds clinical=data/preds/clinical_lung.parquet report=data/preds/report_lung.parquet

Standardizing uses each model's mean and standard deviation over the test CTs being fused;
equal weights, nothing fit on test labels.
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def fuse(preds: dict[str, pd.DataFrame], n_boot: int = 2000, seed: int = 0) -> dict:
    names = list(preds)
    df = None
    for n in names:
        p = preds[n][["person_id", "image_id", "label", "pred"]].rename(columns={"pred": n})
        df = p if df is None else df.merge(p.drop(columns="label"), on=["person_id", "image_id"])
    if len(names) > 1:
        z = (df[names] - df[names].mean()) / df[names].std()
        df["fused"] = z.mean(axis=1)
    cols = names + (["fused"] if len(names) > 1 else [])
    y = df.label.to_numpy()
    g = df.person_id.to_numpy()
    uniq = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in uniq}
    rng = np.random.default_rng(seed)
    pairs = list(itertools.combinations(cols, 2))
    diffs = {f"{b} minus {a}": [] for a, b in pairs}
    for _ in range(n_boot):
        t = np.concatenate([idx[k] for k in rng.choice(uniq, len(uniq))])
        if len(np.unique(y[t])) < 2:
            continue
        auc = {c: roc_auc_score(y[t], df[c].to_numpy()[t]) for c in cols}
        for a, b in pairs:
            diffs[f"{b} minus {a}"].append(auc[b] - auc[a])
    return {
        "n_test": int(len(df)), "positives_test": int(y.sum()),
        "auroc": {c: round(float(roc_auc_score(y, df[c])), 4) for c in cols},
        "paired_difference_95ci": {k: [round(float(np.mean(v)), 4), round(float(np.percentile(v, 2.5)), 4),
                                       round(float(np.percentile(v, 97.5)), 4)] for k, v in diffs.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    preds = dict(kv.split("=", 1) for kv in a.preds)
    print(json.dumps(fuse({k: pd.read_parquet(v) for k, v in preds.items()}, a.n_boot), indent=2))


if __name__ == "__main__":
    main()
