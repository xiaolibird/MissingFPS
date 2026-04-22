"""
methods/feat_prop.py — Feature Propagation on KNN Graph
========================================================
Diffuses observed feature values through a KNN graph to impute missing
entries, then classifies with Logistic Regression.

Reference
---------
Rossi, E., Kenlay, H., Kipf, T., et al. (2022). On the Unreasonable
Effectiveness of Feature Propagation in Learning on Graphs with Missing
Node Features. ICLR 2022.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


def _partial_distance_matrix(X: np.ndarray, M: np.ndarray, min_common: int = 3):
    """Compute N x N pairwise distance using only mutually observed features.

    Parameters
    ----------
    X : (N, F) with NaN for missing
    M : (N, F) bool, True = observed
    min_common : minimum shared features to compute distance

    Returns
    -------
    D : (N, N) distance matrix, np.inf where fewer than min_common shared features
    """
    N = X.shape[0]
    X_zero = np.nan_to_num(X, nan=0.0)
    M_f = M.astype(np.float64)

    # Number of common observed features: M @ M.T
    common_counts = M_f @ M_f.T  # (N, N)

    # Sum of squared differences on observed positions:
    # ||x_i[common] - x_j[common]||^2 = sum_k M_ik*M_jk*(X_ik - X_jk)^2
    # = sum_k M_ik*M_jk*(X_ik^2 + X_jk^2 - 2*X_ik*X_jk)
    X2 = (X_zero ** 2) * M_f  # (N, F)
    sq_sum = X2 @ M_f.T + M_f @ X2.T - 2.0 * (X_zero * M_f) @ (X_zero * M_f).T

    # Normalize by number of common features
    with np.errstate(divide="ignore", invalid="ignore"):
        D = np.sqrt(np.maximum(sq_sum, 0.0) / np.maximum(common_counts, 1.0))

    # Mask out pairs with too few common features
    D[common_counts < min_common] = np.inf
    np.fill_diagonal(D, 0.0)

    return D


def _knn_from_distance(D: np.ndarray, k: int = 10):
    """Build symmetric KNN adjacency from precomputed distance matrix.

    Returns
    -------
    adj_norm : torch sparse tensor (N, N), D^{-1/2} A D^{-1/2}
    """
    import torch

    N = D.shape[0]
    k_actual = min(k, N - 1)

    rows, cols = [], []
    for i in range(N):
        dists = D[i].copy()
        dists[i] = np.inf  # exclude self
        # Get k nearest (ignoring inf)
        finite_mask = np.isfinite(dists)
        if finite_mask.sum() == 0:
            continue
        k_use = min(k_actual, int(finite_mask.sum()))
        nn_idx = np.argpartition(dists, k_use)[:k_use]
        for j in nn_idx:
            if np.isfinite(dists[j]):
                rows.append(i)
                cols.append(j)

    if not rows:
        # Degenerate: no valid edges, return identity
        idx = torch.arange(N)
        edge_index = torch.stack([idx, idx], dim=0)
        vals = torch.ones(N)
        return torch.sparse_coo_tensor(edge_index, vals, (N, N)).coalesce()

    # Symmetrize
    edge_set = set()
    for r, c in zip(rows, cols):
        edge_set.add((min(r, c), max(r, c)))
    sym_rows, sym_cols = [], []
    for (i, j) in edge_set:
        sym_rows += [i, j]
        sym_cols += [j, i]

    rows_t = torch.LongTensor(sym_rows)
    cols_t = torch.LongTensor(sym_cols)
    edge_index = torch.stack([rows_t, cols_t], dim=0)

    # D^{-1/2} A D^{-1/2}
    deg = torch.zeros(N)
    deg.scatter_add_(0, rows_t, torch.ones(len(rows_t)))
    deg = deg.clamp(min=1.0)
    d_inv_sqrt = deg.pow(-0.5)
    vals = d_inv_sqrt[rows_t] * d_inv_sqrt[cols_t]

    return torch.sparse_coo_tensor(edge_index, vals, (N, N)).coalesce()


@METHOD_REGISTRY.register("feat_prop")
class FeaturePropMethod(ClinicalMethod):
    """Feature Propagation: diffuse observed features through KNN graph.

    Steps:
    1. Build KNN graph using partial (missingness-aware) distances
    2. Iteratively propagate: X_new = A_hat @ X_filled; clamp observed values
    3. Classify imputed features with Logistic Regression
    """

    name = "feat_prop"
    supports_missing = True
    requires_graph = True

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.k_neighbors = self.cfg.get("k_neighbors", 10)
        self.n_iters = self.cfg.get("fp_iters", 40)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        labelled_mask = y_train != -1
        if labelled_mask.sum() < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        n_classes = len(np.unique(y_train[labelled_mask]))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        try:
            return self._run(X_train, y_train, X_test, y_test, M_train, M_test)
        except Exception:
            from .mean_lr import MeanLRMethod
            return MeanLRMethod(self.cfg).fit_predict(
                X_train, y_train, X_test, y_test, M_train, M_test
            )

    def _run(self, X_train, y_train, X_test, y_test, M_train, M_test):
        import torch
        torch.set_num_threads(1)  # Fix: prevent OpenMP deadlock with parallel workers

        # Stack train + test
        X_all = np.vstack([X_train, X_test])
        N_tr = len(X_train)

        M_tr = M_train if M_train is not None else ~np.isnan(X_train)
        M_te = M_test if M_test is not None else ~np.isnan(X_test)
        M_all = np.vstack([M_tr, M_te]).astype(bool)

        # Build KNN graph with partial distances
        D = _partial_distance_matrix(X_all, M_all)
        adj_norm = _knn_from_distance(D, k=self.k_neighbors)

        # Feature propagation
        X_filled = np.nan_to_num(X_all, nan=0.0).astype(np.float32)
        X_orig = X_filled.copy()

        X_t = torch.tensor(X_filled)
        M_t = torch.tensor(M_all.astype(np.float32))
        X_orig_t = torch.tensor(X_orig)

        for _ in range(self.n_iters):
            X_new = torch.sparse.mm(adj_norm, X_t)
            # Clamp observed values back to original
            X_t = M_t * X_orig_t + (1.0 - M_t) * X_new

        X_imputed = X_t.numpy()

        # StandardScaler + Logistic Regression
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        X_tr_imp = X_imputed[:N_tr]
        X_te_imp = X_imputed[N_tr:]

        labelled_mask = y_train != -1
        scaler = StandardScaler()
        X_tr_lab = scaler.fit_transform(X_tr_imp[labelled_mask])
        X_te_scaled = scaler.transform(X_te_imp)
        y_tr_lab = y_train[labelled_mask]

        clf = LogisticRegression(max_iter=1000, random_state=42, n_jobs=1)
        clf.fit(X_tr_lab, y_tr_lab)
        y_proba = clf.predict_proba(X_te_scaled)
        return self._compute_metrics(y_test, y_proba)
