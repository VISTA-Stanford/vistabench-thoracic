"""Late fusion: equal-weight mean of each model's predicted probability, on the CTs all models scored
(the VISTA-Bench rule for yes/no tasks).

Inputs are test-prediction files written by the evaluations' --save-preds option
(person_id, image_id, label, pred). Reports each model alone and the fusion on the same CTs,
with paired 95% bootstrap intervals over patients for every difference.

    python -m vistabench_thoracic.evals.fusion \
        --preds clinical=data/preds/clinical_lung.parquet report=data/preds/report_lung.parquet

Equal weights; nothing is fit on test data.
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def combinations(members: dict[str, pd.DataFrame], col: str, keep: list[str]):
    """Every combination of 2 or more members, each fused by an equal-weight mean of `col`.

    members: name -> DataFrame with person_id, image_id, the `keep` columns and `col`. Rows are matched on
    (person_id, image_id), so each combination is scored on the CTs all its members scored.
    Yields (names, merged DataFrame with a `fused` column).
    """
    names = list(members)
    for r in range(2, len(names) + 1):
        for combo in itertools.combinations(names, r):
            d = None
            for n in combo:
                x = members[n][["person_id", "image_id", *keep, col]].rename(columns={col: n})
                d = x if d is None else d.merge(x[["person_id", "image_id", n]], on=["person_id", "image_id"])
            yield combo, d.assign(fused=d[list(combo)].mean(axis=1))


def fuse(preds: dict[str, pd.DataFrame], n_boot: int = 2000, seed: int = 0) -> dict:
    names = list(preds)
    df = None
    for n in names:
        p = preds[n][["person_id", "image_id", "label", "pred"]].rename(columns={"pred": n})
        df = p if df is None else df.merge(p.drop(columns="label"), on=["person_id", "image_id"])
    if len(names) > 1:
        df["fused"] = df[names].mean(axis=1)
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
    ci = lambda v: [round(float(np.mean(v)), 4), round(float(np.percentile(v, 2.5)), 4),
                    round(float(np.percentile(v, 97.5)), 4)]
    auroc = {c: round(float(roc_auc_score(y, df[c])), 4) for c in cols}
    out = {"n_test": int(len(df)), "positives_test": int(y.sum()), "auroc": auroc}
    if len(names) > 1:
        # the comparison the results page reports: fusion vs the best single input in the combination
        best = max(names, key=auroc.get)
        out["best_single"] = best
        out["fused_minus_best_single_95ci"] = ci(diffs[f"fused minus {best}"])
    out["paired_difference_95ci"] = {k: ci(v) for k, v in diffs.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    preds = dict(kv.split("=", 1) for kv in a.preds)
    print(json.dumps(fuse({k: pd.read_parquet(v) for k, v in preds.items()}, a.n_boot), indent=2))


if __name__ == "__main__":
    main()
