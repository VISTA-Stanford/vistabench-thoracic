"""Run every method on every input and task, and write docs/results.md and docs/results/all_results.csv.

Tasks: the eight INSPECT lung-cancer tasks (vistabench_thoracic/tasks/inspect_tasks.py).
Inputs: clinical EHR variables (standardized vector; XGBoost baseline on the same variables), GatorTron
report-impression embeddings, and Merlin CT embeddings when present. Missing embedding files are skipped.
Methods
  yes/no tasks    XGBoost (clinical), linear probe, KNN (per input); late fusion (equal-weight probability
                  mean) of the clinical XGBoost and each input's probe, every combination of 2+ members;
                  cooperative learning over all vector inputs together
  mortality, time to event   elastic-net Cox (per input); late fusion of Cox risks (each standardized with its own
                  training-set mean and SD, then averaged), every combination of 2+ members
Every fitted model reports fit time (including hyperparameter selection) and predict time; late fusion fits
nothing, and its averaging step takes well under a millisecond, so both are reported as 0.

    uv run python scripts/run_benchmark.py            # writes docs/results.md + docs/results/all_results.csv
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from vistabench_thoracic.evals import cooperative as coop
from vistabench_thoracic.evals.knn import fit_knn
from vistabench_thoracic.evals.linear_probe import C_GRID
from vistabench_thoracic.evals.metrics import binary_metrics, bootstrap_ci, harrell_c, survival_metrics
from vistabench_thoracic.evals.survival import fit_cox
from vistabench_thoracic.evals.fusion import combinations
from vistabench_thoracic.evals.tabular_ehr import build_features, fit_xgb
from vistabench_thoracic.runinfo import hardware
from vistabench_thoracic.tasks.inspect_tasks import BINARY, DIAGNOSTIC, EXCLUDE_INPUTS, TASKS, label_guards

EMBEDDINGS = {"report_gatortron": "embeddings/gatortron_report_cohort.parquet",
              "ct_merlin": "embeddings/merlin_ct_cohort.parquet"}
LABELS = {"clinical": "Clinical (EHR variables)", "report_gatortron": "Report impression (GatorTron)", "ct_merlin": "CT (Merlin)"}
N_BOOT = 1000


def timed(fn):
    t = time.perf_counter(); out = fn(); return out, time.perf_counter() - t


def load_embedding(path: str) -> pd.DataFrame | None:
    if not Path(path).exists():
        return None
    e = pd.read_parquet(path)
    cols = [c for c in e.columns if c.startswith("e") and c[1:].isdigit()]
    return e[["person_id", "image_id"]].assign(X=list(e[cols].to_numpy(dtype="float32")))


def task_inputs(lab: pd.DataFrame, feats: pd.DataFrame, emb: dict) -> dict:
    """name -> DataFrame(person_id, image_id, split, X) restricted to the task's rows."""
    fcols = [c for c in feats.columns if c not in ("person_id", "image_id", "split", "landmark_time")]
    clin = lab[["person_id", "image_id", "split"]].merge(feats[["person_id", "image_id", *fcols]], on=["person_id", "image_id"])
    tr = clin.split == "train"
    M = clin[fcols].astype(float)
    M = M.fillna(M[tr].median())
    sc = StandardScaler().fit(M[tr])
    out = {"clinical": clin[["person_id", "image_id", "split"]].assign(X=list(sc.transform(M)))}
    for k, e in emb.items():
        if e is not None:
            out[k] = lab[["person_id", "image_id", "split"]].merge(e, on=["person_id", "image_id"])
    return out, clin[["person_id", "image_id", "split", *fcols]], fcols


def split_xy(df: pd.DataFrame, lab: pd.DataFrame, target: list[str]):
    d = df.merge(lab[["person_id", "image_id", *target]], on=["person_id", "image_id"])
    return {s: (np.vstack(d[d.split == s].X.to_numpy()), d[d.split == s]) for s in ("train", "val", "test")}


def fit_probe(P):
    def go():
        (Xt, dt), (Xv, dv) = P["train"], P["val"]
        sc = StandardScaler().fit(Xt)
        best = max(C_GRID, key=lambda c: roc_auc_score(dv.label, LogisticRegression(C=c, max_iter=2000)
                   .fit(sc.transform(Xt), dt.label).predict_proba(sc.transform(Xv))[:, 1]))
        return sc, LogisticRegression(C=best, max_iter=2000).fit(sc.transform(Xt), dt.label), best
    (sc, m, c), fit_s = timed(go)
    p, pred_s = timed(lambda: m.predict_proba(sc.transform(P["test"][0]))[:, 1])
    return p, fit_s, pred_s, {"C": c}


def run_xgb(clin: pd.DataFrame, fcols, lab):
    d = clin.merge(lab[["person_id", "image_id", "label"]], on=["person_id", "image_id"])
    tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))
    (m, best), fit_s = timed(lambda: fit_xgb(tr, va, fcols))
    p, pred_s = timed(lambda: m.predict_proba(te[fcols])[:, 1])
    return te[["person_id", "image_id", "label"]].assign(pred=p), fit_s, pred_s, best


def binary_row(task, method, inputs, test_df, p, fit_s, pred_s, params=None):
    y, g = test_df.label.to_numpy(), test_df.person_id.to_numpy()
    m = binary_metrics(y, p)
    if task in DIAGNOSTIC:  # calibration is reported for prognostic tasks only
        m = {k: (v if k in ('auroc', 'auprc') else np.nan) for k, v in m.items()}
    auc = lambda y, p: roc_auc_score(y, p) if len(np.unique(y)) == 2 else (_ for _ in ()).throw(ValueError())
    ap = lambda y, p: average_precision_score(y, p) if len(np.unique(y)) == 2 else (_ for _ in ()).throw(ValueError())
    lo, hi = bootstrap_ci(auc, g, n=N_BOOT, y=y, p=p)
    plo, phi = bootstrap_ci(ap, g, n=N_BOOT, y=y, p=p)
    return {"task": task, "kind": "binary", "method": method, "inputs": inputs, "n_test": len(y), "positives": int(y.sum()),
            **m, "auroc_lo": lo, "auroc_hi": hi, "auprc_lo": plo, "auprc_hi": phi,
            "fit_s": round(fit_s, 3), "predict_s": round(pred_s, 4), "params": json.dumps(params or {})}


def run_binary(task, lab, inputs, clin, fcols, rows):
    probes, members = {}, {}
    if "clinical" in inputs:
        xgb, f, p_, prm = run_xgb(clin, fcols, lab)
        rows.append(binary_row(task, "XGBoost", "clinical", xgb, xgb.pred.to_numpy(), f, p_, prm))
        members["clinical"] = xgb
    for name, df in inputs.items():
        P = split_xy(df, lab, ["label"])
        p, f, pr, prm = fit_probe(P)
        rows.append(binary_row(task, "Linear probe", name, P["test"][1], p, f, pr, prm))
        probes[name] = P["test"][1][["person_id", "image_id", "label"]].assign(pred=p)
        if name != "clinical":
            members[name] = probes[name]
        kf, f = timed(lambda: fit_knn(P["train"][0], P["train"][1].label, P["val"][0], P["val"][1].label,
                                      normalize=name != "clinical"))
        pk, pr = timed(lambda: kf.predict_proba(P["test"][0]))
        rows.append(binary_row(task, "KNN", name, P["test"][1], pk, f, pr, {"k": kf.k, "weights": kf.weights}))
    for combo, d in combinations(members, "pred", ["label"]):
        rows.append(binary_row(task, "Late fusion", "+".join(combo), d, d.fused.to_numpy(), 0.0, 0.0))
    # cooperative learning over all vector inputs, on rows every input has
    vec = list(inputs)
    if len(vec) >= 2:
        d = None
        for n in vec:
            x = inputs[n][["person_id", "image_id", "split", "X"]].rename(columns={"X": n})
            d = x if d is None else d.merge(x.drop(columns="split"), on=["person_id", "image_id"])
        d = d.merge(lab[["person_id", "image_id", "label"]], on=["person_id", "image_id"])
        part = {s: d[d.split == s] for s in ("train", "test")}
        def go():
            blocks = [np.vstack(part["train"][n].to_numpy()) for n in vec]
            scalers = [StandardScaler().fit(b) for b in blocks]
            tr_b = [s.transform(b) for s, b in zip(scalers, blocks)]
            te_b = [s.transform(np.vstack(part["test"][n].to_numpy())) for s, n in zip(scalers, vec)]
            tr_b, other = coop.pca_blocks(tr_b, {"test": te_b})
            sel = coop.select_by_cv(tr_b, part["train"].label.to_numpy(), n_jobs=8)
            return coop.fit_cooperative(tr_b, part["train"].label.to_numpy(), rho=sel.rho, C=sel.C), other["test"], sel
        (fit, te_b, sel), f = timed(go)
        p, pr = timed(lambda: fit.predict_proba(te_b))
        rows.append(binary_row(task, "Cooperative learning", "+".join(vec), part["test"], p, f, pr, {"rho": sel.rho, "C": sel.C}))


def run_survival(task, lab, inputs, rows):
    members = {}
    for name, df in inputs.items():
        P = split_xy(df, lab, ["time_days", "event"])
        (Xt, dt), (Xv, dv), (Xe, de) = P["train"], P["val"], P["test"]
        cf, f = timed(lambda: fit_cox(Xt, dt.time_days, dt.event, Xv, dv.time_days, dv.event))
        (risk, sf), pr = timed(lambda: (cf.risk(Xe), cf.survival_functions(Xe)))
        m = survival_metrics(de.time_days.to_numpy(), de.event.to_numpy(), risk, sf, train_time=dt.time_days, train_event=dt.event)
        lo, hi = bootstrap_ci(harrell_c, de.person_id.to_numpy(), n=N_BOOT, time=de.time_days.to_numpy(), event=de.event.to_numpy(), risk=risk)
        rows.append({"task": task, "kind": "survival", "method": "Cox (elastic net)", "inputs": name, "n_test": len(de),
                     "positives": int(de.event.sum()), **m, "c_index_lo": lo, "c_index_hi": hi, "fit_s": round(f, 3),
                     "predict_s": round(pr, 4), "params": json.dumps({"alpha": cf.alpha, "tuned_on_val": cf.tuned_on_val})})
        rtr = cf.risk(Xt)
        members[name] = de[["person_id", "image_id", "time_days", "event"]].assign(z=(risk - rtr.mean()) / rtr.std())
    for combo, d in combinations(members, "z", ["time_days", "event"]):
        risk = d.fused.to_numpy()
        lo, hi = bootstrap_ci(harrell_c, d.person_id.to_numpy(), n=N_BOOT, time=d.time_days.to_numpy(), event=d.event.to_numpy(), risk=risk)
        rows.append({"task": task, "kind": "survival", "method": "Late fusion", "inputs": "+".join(combo), "n_test": len(d),
                     "positives": int(d.event.sum()), "c_index": harrell_c(d.time_days, d.event, risk),
                     "c_index_lo": lo, "c_index_hi": hi, "fit_s": 0.0, "predict_s": 0.0, "params": "{}"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--out", default="docs/results/all_results.csv")
    ap.add_argument("--page", default="docs/results.md")
    ap.add_argument("--update", action="store_true", help="rerun only --tasks and merge them into the existing CSV")
    ap.add_argument("--emb", nargs="*", default=[], help="override embedding paths: name=path (e.g. report_gatortron=...)")
    a = ap.parse_args()
    guards = label_guards(json.loads(Path("data/inspect/task_concepts.json").read_text()))
    ehr = {t: pd.read_parquet(f"data/inspect/ehr/{t}.parquet") for t in ("person", "condition_occurrence", "drug_exposure", "visit_occurrence")}
    paths = {**EMBEDDINGS, **dict(kv.split("=", 1) for kv in a.emb)}
    emb = {k: load_embedding(v) for k, v in paths.items()}
    rows = []
    for task in a.tasks:
        t0 = time.perf_counter()
        lab = pd.read_parquet(f"data/labels/tasks/{task}.parquet")
        feats = build_features(lab, ehr, min_patients=20, drop=guards.get(task, {}))
        inputs, clin, fcols = task_inputs(lab, feats, emb)
        inputs = {k: v for k, v in inputs.items() if k not in EXCLUDE_INPUTS.get(task, set())}
        if task in BINARY:
            run_binary(task, lab, inputs, clin, fcols, rows)
        else:
            run_survival(task, lab, inputs, rows)
        print(f"{task}: done in {time.perf_counter() - t0:.0f}s", flush=True)
    out = pd.DataFrame(rows)
    if a.update and Path(a.out).exists():
        old = pd.read_csv(a.out)
        out = pd.concat([old[~old.task.isin(a.tasks)], out], ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    meta = {"hardware": hardware(), "embeddings": {k: json.loads(Path(f"{v}.meta.json").read_text())
            for k, v in paths.items() if Path(f"{v}.meta.json").exists()}}
    Path(a.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    from vistabench_thoracic.results_page import write
    write(a.out, a.page)
    print(f"Wrote {a.out} ({len(out)} rows) and {a.page}")


if __name__ == "__main__":
    main()
