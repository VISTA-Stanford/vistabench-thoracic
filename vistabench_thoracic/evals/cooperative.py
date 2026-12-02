"""Cooperative learning (Ding, Li, Narasimhan & Tibshirani, PNAS 2022) for yes/no tasks.

Ported from the VISTA-Bench evaluation code (same objective, grids and selection rule).

One logistic model over several inputs ("views") that are joined like early fusion, plus a
penalty that pulls each input's own contribution to the predicted log-odds toward the others':

    minimize   sum_i w_i * logloss(y_i, b + sum_k X_k beta_k)
             + 1/(2C) * sum_k ||beta_k||^2
             + rho/2  * sum_{k<l} ||X_k beta_k - X_l beta_l||^2

``rho = 0`` is exactly early fusion with sklearn's L2 logistic regression at the same ``C``
(sklearn minimizes ``C * sum logloss + ||w||^2 / 2``, the same objective scaled by ``C``), so
the early-fusion comparison is the ``rho = 0`` slice of the same fit. With three or more inputs
the agreement term sums every pair's disagreement (Ding et al.'s standard form).

Ding et al. fit squared error with a stacked-matrix trick; that trick is not valid under a
logistic loss (its extra rows act as extra non-events), so this module adds the penalty to the
logistic loss directly and fits with scipy L-BFGS.

(rho, C) are chosen by 5-fold stratified cross-validation inside train on AUROC; each view can be
reduced to its top 64 principal components (fit on train) first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

# Agreement strengths searched by cross-validation, per patient row (the loss is summed over
# rows, so the scale is unit-free). Close to Ding et al.'s grid (0 to 9); 0 keeps early fusion in
# the search so cooperative learning only moves off it when cross-validation prefers that.
RHO_GRID: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
# Same regularization grid as the VISTA-Bench linear probe.
C_GRID: Tuple[float, ...] = tuple(np.logspace(-4, 4, 9))
CV_FOLDS = 5
PCA_COMPONENTS = 64


def _sample_weights(y: np.ndarray, class_weight: Optional[str]) -> np.ndarray:
    """Per-row weights matching sklearn's ``class_weight`` (None or "balanced")."""
    if class_weight is None:
        return np.ones(len(y))
    if class_weight != "balanced":
        raise ValueError(
            f"class_weight must be None or 'balanced', got {class_weight!r}"
        )
    classes, counts = np.unique(y, return_counts=True)
    per_class = len(y) / (len(classes) * counts)
    return per_class[np.searchsorted(classes, y)]


@dataclass
class CoopFit:
    """A fitted cooperative model. ``coefs[k]`` belongs to input ``k``."""

    coefs: List[np.ndarray]
    intercept: float
    rho: float
    C: float
    converged: bool
    n_iter: int

    def view_log_odds(self, blocks: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Each input's own contribution to the log-odds (no intercept)."""
        return [np.asarray(X, dtype=float) @ b for X, b in zip(blocks, self.coefs)]

    def log_odds(self, blocks: Sequence[np.ndarray]) -> np.ndarray:
        return self.intercept + np.sum(self.view_log_odds(blocks), axis=0)

    def predict_proba(self, blocks: Sequence[np.ndarray]) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.log_odds(blocks)))

    def pack(self) -> np.ndarray:
        return np.concatenate([[self.intercept], *self.coefs])


def _objective(params, blocks, y, w, rho, inv_c, slices):
    b = params[0]
    betas = [params[s] for s in slices]
    etas = [X @ beta for X, beta in zip(blocks, betas)]
    total = np.sum(etas, axis=0)
    eta = b + total
    nll = float(np.sum(w * (np.logaddexp(0.0, eta) - y * eta)))
    r = w * (1.0 / (1.0 + np.exp(-eta)) - y)
    k = len(blocks)
    # sum_{k<l} ||eta_k - eta_l||^2 = K * sum_k ||eta_k||^2 - ||sum_k eta_k||^2
    agree = 0.5 * rho * (k * sum(float(e @ e) for e in etas) - float(total @ total))
    ridge = 0.5 * inv_c * sum(float(beta @ beta) for beta in betas)
    grad = np.empty_like(params)
    grad[0] = r.sum()
    for X, beta, e, s in zip(blocks, betas, etas, slices):
        # d/d eta_k of the agreement term: rho * sum_{l != k} (eta_k - eta_l) = rho*(K eta_k - S)
        grad[s] = X.T @ (r + rho * (k * e - total)) + inv_c * beta
    return nll + agree + ridge, grad


def fit_cooperative(
    blocks: Sequence[np.ndarray],
    y: np.ndarray,
    *,
    rho: float,
    C: float,
    class_weight: Optional[str] = None,
    x0: Optional[np.ndarray] = None,
    max_iter: int = 5000,
    gtol: float = 1e-6,
    ftol: float = 1e-13,
) -> CoopFit:
    """Fit one cooperative model. ``blocks`` are row-aligned per-input feature matrices,
    already standardized by the caller (train-fit). ``x0`` warm-starts from a packed fit.
    ``ftol`` is far below scipy's default: at the default, L-BFGS-B stops on a flat objective
    with gradients ~1e-3 and misses sklearn's solution by ~1e-5 in probability."""
    if len(blocks) < 2:
        raise ValueError(f"cooperative fusion needs >= 2 inputs, got {len(blocks)}")
    blocks = [np.asarray(X, dtype=float) for X in blocks]
    n = blocks[0].shape[0]
    if any(X.shape[0] != n for X in blocks):
        raise ValueError("every input block must have the same rows (patients)")
    y = np.asarray(y, dtype=float)
    if len(np.unique(y)) < 2:
        raise ValueError("training labels have < 2 classes; cannot fit")
    if rho < 0 or C <= 0:
        raise ValueError(f"need rho >= 0 and C > 0, got rho={rho}, C={C}")
    sizes = [X.shape[1] for X in blocks]
    edges = np.cumsum([1, *sizes])
    slices = [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]
    if x0 is None:
        x0 = np.zeros(int(edges[-1]))
    res = minimize(
        _objective,
        x0,
        args=(blocks, y, _sample_weights(y, class_weight), float(rho), 1.0 / C, slices),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "gtol": gtol, "ftol": ftol},
    )
    return CoopFit(
        coefs=[res.x[s].copy() for s in slices],
        intercept=float(res.x[0]),
        rho=float(rho),
        C=float(C),
        converged=bool(res.success),
        n_iter=int(res.nit),
    )


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def _fold_path(blocks, y, tr, te, C, rho_grid, class_weight) -> List[float]:
    """Held-out AUROC along the rho path for one fold and one C (warm-started)."""
    tr_blocks = [X[tr] for X in blocks]
    te_blocks = [X[te] for X in blocks]
    out, x0 = [], None
    for rho in rho_grid:
        fit = fit_cooperative(
            tr_blocks, y[tr], rho=rho, C=C, class_weight=class_weight, x0=x0
        )
        x0 = fit.pack()
        out.append(_auroc(y[te], fit.log_odds(te_blocks)))
    return out


@dataclass
class CVSelection:
    """Cross-validated choice inside train. ``scores[(rho, C)]`` = mean held-out AUROC."""

    rho: float
    C: float
    early_C: float
    scores: Dict[Tuple[float, float], float] = field(default_factory=dict)

    def as_rows(self) -> List[Dict]:
        return [
            {"rho": r, "C": c, "cv_auroc": v}
            for (r, c), v in sorted(self.scores.items())
        ]


def select_by_cv(
    blocks: Sequence[np.ndarray],
    y: np.ndarray,
    *,
    rho_grid: Sequence[float] = RHO_GRID,
    c_grid: Sequence[float] = C_GRID,
    n_folds: int = CV_FOLDS,
    seed: int = 0,
    class_weight: Optional[str] = None,
    n_jobs: int = 1,
) -> CVSelection:
    """Pick (rho, C) by stratified k-fold CV inside train, scored on mean held-out AUROC
    (the probe's selection metric). Ties go to the smaller C, then the smaller rho, so a tie
    with early fusion stays early fusion. ``early_C`` is the best C at rho = 0: early fusion's
    own CV-in-train choice from the same folds."""
    blocks = [np.asarray(X, dtype=float) for X in blocks]
    y = np.asarray(y)
    rho_grid = sorted(float(r) for r in rho_grid)
    if rho_grid[0] != 0.0:
        raise ValueError(
            "rho_grid must include 0 (early fusion) for the early_C choice"
        )
    folds = list(
        StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(blocks[0], y)
    )
    jobs = [(f, C) for f in range(len(folds)) for C in c_grid]
    if n_jobs == 1:
        paths = [
            _fold_path(blocks, y, *folds[f], C, rho_grid, class_weight) for f, C in jobs
        ]
    else:
        from joblib import Parallel, delayed

        paths = Parallel(n_jobs=n_jobs)(
            delayed(_fold_path)(blocks, y, *folds[f], C, rho_grid, class_weight)
            for f, C in jobs
        )
    per_cell: Dict[Tuple[float, float], List[float]] = {}
    for (f, C), path in zip(jobs, paths):
        for rho, auc in zip(rho_grid, path):
            per_cell.setdefault((rho, float(C)), []).append(auc)
    scores = {k: float(np.nanmean(v)) for k, v in per_cell.items()}

    def best(cells):
        top = max(scores[c] for c in cells)
        return min(
            c for c in cells if scores[c] >= top - 1e-12
        )  # smaller rho, then smaller C

    order = sorted(scores, key=lambda rc: (rc[1], rc[0]))  # C ascending, then rho
    top = max(scores.values())
    rho_c = next(rc for rc in order if scores[rc] >= top - 1e-12)
    early = best([rc for rc in scores if rc[0] == 0.0])
    return CVSelection(rho=rho_c[0], C=rho_c[1], early_C=early[1], scores=scores)


def pca_blocks(
    train_blocks: Sequence[np.ndarray],
    other_blocks: Dict[str, Sequence[np.ndarray]],
    n_components: int = PCA_COMPONENTS,
    seed: int = 0,
) -> Tuple[List[np.ndarray], Dict[str, List[np.ndarray]]]:
    """Cut each input to its top ``n_components`` principal components, fit on train only.

    Inputs already narrower than ``n_components`` pass through unchanged. Component scores are
    not rescaled, so the ridge acts as it would on the original features restricted to the
    top-component subspace (rescaling every component to unit variance would give the noise
    components the same weight as the signal ones)."""
    out_train: List[np.ndarray] = []
    out_other: Dict[str, List[np.ndarray]] = {k: [] for k in other_blocks}
    for i, X in enumerate(train_blocks):
        X = np.asarray(X, dtype=float)
        if X.shape[1] <= n_components:
            out_train.append(X)
            for k, blocks in other_blocks.items():
                out_other[k].append(np.asarray(blocks[i], dtype=float))
            continue
        pca = PCA(n_components=n_components, random_state=seed).fit(X)
        out_train.append(pca.transform(X))
        for k, blocks in other_blocks.items():
            out_other[k].append(pca.transform(np.asarray(blocks[i], dtype=float)))
    return out_train, out_other
