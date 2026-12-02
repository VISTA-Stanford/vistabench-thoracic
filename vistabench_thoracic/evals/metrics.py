"""Discrimination, calibration and patient-level bootstrap intervals, shared by every evaluation.

Yes/no tasks
    AUROC, AUPRC; Brier score; observed/expected ratio (observed events / sum of predicted risks);
    calibration slope (logistic regression of the outcome on the logit of the predicted risk; 1 is ideal,
    below 1 means predictions are too extreme) and calibration intercept (calibration-in-the-large: the
    intercept of that regression with the slope fixed at 1; 0 is ideal, below 0 means risks are too high).
Time-to-event tasks
    Harrell's C-index; observed/expected at a horizon (Kaplan-Meier event probability on the test set over
    the mean predicted event probability); integrated Brier score (scikit-survival, censoring-weighted).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

EPS = 1e-6


def binary_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, int)
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    lp = logit(p)
    slope = LogisticRegression(penalty=None, max_iter=1000).fit(lp.reshape(-1, 1), y).coef_[0, 0]
    # calibration-in-the-large: intercept a maximizing the likelihood of y under expit(a + logit(p))
    nll = lambda a: -np.sum(y * np.log(expit(a + lp)) + (1 - y) * np.log(1 - expit(a + lp)))
    intercept = minimize_scalar(nll, bounds=(-10, 10), method="bounded").x
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "o_e": y.sum() / p.sum(), "cal_slope": float(slope), "cal_intercept": float(intercept)}


def harrell_c(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    from sksurv.metrics import concordance_index_censored
    return float(concordance_index_censored(np.asarray(event, bool), np.asarray(time, float), np.asarray(risk, float))[0])


def km_event_prob(time: np.ndarray, event: np.ndarray, horizon: float) -> float:
    """Kaplan-Meier probability of the event by `horizon`."""
    time, event = np.asarray(time, float), np.asarray(event, int)
    s = 1.0
    for t in np.unique(time[(event == 1) & (time <= horizon)]):
        at_risk = np.sum(time >= t)
        s *= 1 - np.sum((time == t) & (event == 1)) / at_risk
    return 1 - s


def survival_metrics(time, event, risk, surv_fns, horizons=(182.5, 365.0), train_time=None, train_event=None) -> dict:
    """surv_fns: one survival function per test row (callable on days), as scikit-survival returns."""
    out = {"c_index": harrell_c(time, event, risk)}
    for h in horizons:
        expected = float(np.mean([1 - f(h) for f in surv_fns]))
        out[f"o_e_{int(round(h / 30.4))}mo"] = km_event_prob(time, event, h) / expected if expected > 0 else np.nan
    if train_time is not None:
        from sksurv.metrics import integrated_brier_score
        from sksurv.util import Surv
        tr = Surv.from_arrays(np.asarray(train_event, bool), np.asarray(train_time, float))
        te = Surv.from_arrays(np.asarray(event, bool), np.asarray(time, float))
        lo, hi = np.percentile(np.asarray(time)[np.asarray(event) == 1], [10, 90])
        grid = np.linspace(lo, min(hi, np.max(train_time) * 0.999), 50)
        out["integrated_brier"] = float(integrated_brier_score(tr, te, np.array([[f(t) for t in grid] for f in surv_fns]), grid))
    return out


def bootstrap_ci(fn, groups: np.ndarray, n: int = 1000, seed: int = 0, **arrays) -> tuple[float, float]:
    """95% percentile interval of fn(**arrays), resampling patients (all of a patient's rows move together)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    stats = []
    for _ in range(n):
        t = np.concatenate([idx[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        try:
            stats.append(fn(**{k: np.asarray(v)[t] for k, v in arrays.items()}))
        except ValueError:  # a resample with one class only, or no comparable pairs
            continue
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def bootstrap_auroc(y, p, groups, n: int = 1000, seed: int = 0):
    """Kept for the existing callers (linear probe, tabular baseline)."""
    def auc(y, p):
        if len(np.unique(y)) < 2:
            raise ValueError("one class")
        return roc_auc_score(y, p)
    return bootstrap_ci(auc, np.asarray(groups), n=n, seed=seed, y=y, p=p)
