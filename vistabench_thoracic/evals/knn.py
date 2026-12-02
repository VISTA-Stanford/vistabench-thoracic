"""K-nearest-neighbour classifier on frozen embeddings, with probabilities.

The predicted risk is the share of positive neighbours (or their distance-weighted share). Embeddings are
L2-normalized and compared by euclidean distance, as in the VISTA-Bench evaluation; inputs that are not
embeddings (the standardized clinical EHR variables) are not normalized. k and the weighting are chosen on
validation AUROC (first best on ties).

Unlike the VISTA-Bench paper's KNN, which outputs hard yes/no labels for accuracy metrics, this version
outputs probabilities so that it can be scored for discrimination and calibration like the other methods.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

K_GRID = (5, 10, 20, 50, 100)
WEIGHTS = ("uniform", "distance")


def l2_normalize(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n == 0, 1, n)


@dataclass
class KnnFit:
    model: KNeighborsClassifier
    k: int
    weights: str
    normalize: bool

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = l2_normalize(X) if self.normalize else X
        return self.model.predict_proba(X)[:, 1]


def fit_knn(X_train, y_train, X_val, y_val, normalize: bool = True) -> KnnFit:
    Xt, Xv = (l2_normalize(X_train), l2_normalize(X_val)) if normalize else (X_train, X_val)
    best = None
    for k in K_GRID:
        kk = min(k, len(Xt))
        for w in WEIGHTS:
            m = KNeighborsClassifier(n_neighbors=kk, weights=w, metric="euclidean", algorithm="brute").fit(Xt, y_train)
            auc = roc_auc_score(y_val, m.predict_proba(Xv)[:, 1])
            if best is None or auc > best[0]:
                best = (auc, m, kk, w)
    return KnnFit(best[1], best[2], best[3], normalize)
