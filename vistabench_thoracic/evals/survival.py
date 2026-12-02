"""Time-to-event model on frozen embeddings: elastic-net Cox, as in the VISTA-Bench evaluation.

Pipeline: standardize -> Cox with an elastic-net penalty (scikit-survival CoxnetSurvivalAnalysis,
l1_ratio 0.5, 50 penalties), fit on train. The penalty is chosen on validation by Harrell's C-index:
walking the path from the strongest penalty to the weakest, a weaker one is kept only on a strict
improvement, so ties go to the stronger penalty. If validation cannot rank (no events or no comparable
pairs), the penalty is chosen on train instead and `tuned_on_val` is False.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler

from vistabench_thoracic.evals.metrics import harrell_c

L1_RATIO = 0.5
N_ALPHAS = 50


@dataclass
class CoxFit:
    scaler: StandardScaler
    model: object
    alpha: float
    tuned_on_val: bool

    def risk(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X), alpha=self.alpha)

    def survival_functions(self, X: np.ndarray) -> list:
        return list(self.model.predict_survival_function(self.scaler.transform(X), alpha=self.alpha))


def _pick_alpha(model, Xs, time, event) -> float | None:
    if np.sum(event) == 0:
        return None
    best = None
    for a in model.alphas_:  # strongest penalty first
        try:
            c = harrell_c(time, event, model.predict(Xs, alpha=float(a)))
        except ValueError:  # no comparable pairs
            return None
        if best is None or c > best[1]:
            best = (float(a), c)
    return best[0]


def fit_cox(X_train, time_train, event_train, X_val=None, time_val=None, event_val=None) -> CoxFit:
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv

    scaler = StandardScaler().fit(X_train)
    y = Surv.from_arrays(event=np.asarray(event_train, bool), time=np.clip(np.asarray(time_train, float), 0, None))
    model = CoxnetSurvivalAnalysis(l1_ratio=L1_RATIO, n_alphas=N_ALPHAS, fit_baseline_model=True).fit(scaler.transform(X_train), y)
    alpha, on_val = None, False
    if X_val is not None and len(X_val):
        alpha = _pick_alpha(model, scaler.transform(X_val), time_val, event_val)
        on_val = alpha is not None
    if alpha is None:
        alpha = _pick_alpha(model, scaler.transform(X_train), time_train, event_train)
    return CoxFit(scaler, model, float(alpha), on_val)
