"""
methods/softimpute_xgb.py — SoftImpute + XGBoost
==================================================
Iterative SVD soft-thresholding for matrix completion, followed by
XGBoost classification.

Reference
---------
Mazumder, R., Hastie, T., & Tibshirani, R. (2010). Spectral Regularization
Algorithms for Learning Large Incomplete Matrices. JMLR 11:2287-2322.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


class _SoftImputer:
    """Iterative SVD soft-thresholding matrix completion.

    Algorithm
    ---------
    1. Initialize missing entries with column means
    2. Repeat until convergence (or max_iter):
       a. Compute truncated SVD
       b. Soft-threshold singular values: S_k = max(S_k - lambda, 0)
       c. Reconstruct: X_approx = U @ diag(S_thresh) @ Vt
       d. Only update missing positions: X_filled[~observed] = X_approx[~observed]
    """

    def __init__(
        self,
        max_rank: int = 20,
        lam: float = 1.0,
        max_iter: int = 50,
        tol: float = 1e-4,
    ) -> None:
        self.max_rank = max_rank
        self.lam = lam
        self.max_iter = max_iter
        self.tol = tol
        self._col_means: Optional[np.ndarray] = None

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit on X and return imputed version."""
        from scipy.linalg import svd

        observed = ~np.isnan(X)
        self._col_means = np.nanmean(X, axis=0)
        self._col_means = np.where(np.isnan(self._col_means), 0.0, self._col_means)

        X_filled = X.copy()
        for j in range(X_filled.shape[1]):
            X_filled[~observed[:, j], j] = self._col_means[j]

        rank = min(self.max_rank, min(X.shape) - 1)
        if rank < 1:
            return X_filled

        for _ in range(self.max_iter):
            X_prev = X_filled.copy()
            U, S, Vt = svd(X_filled, full_matrices=False)
            # Truncate to rank
            U = U[:, :rank]
            S = S[:rank]
            Vt = Vt[:rank, :]
            # Soft-threshold
            S_thresh = np.maximum(S - self.lam, 0.0)
            X_approx = (U * S_thresh[np.newaxis, :]) @ Vt
            # Only fill missing positions
            X_filled = np.where(observed, X, X_approx)
            # Convergence check
            diff = np.linalg.norm(X_filled - X_prev) / (np.linalg.norm(X_filled) + 1e-8)
            if diff < self.tol:
                break

        return X_filled

    def transform(self, X_new: np.ndarray) -> np.ndarray:
        """Impute missing values in new data using stored column means + SVD."""
        if self._col_means is None:
            return self._fallback_mean(X_new)
        # For new data, use column means from training as initialization,
        # then run the same iterative SVD procedure
        from scipy.linalg import svd

        observed = ~np.isnan(X_new)
        X_filled = X_new.copy()
        for j in range(X_filled.shape[1]):
            X_filled[~observed[:, j], j] = self._col_means[j]

        rank = min(self.max_rank, min(X_new.shape) - 1)
        if rank < 1:
            return X_filled

        for _ in range(self.max_iter):
            X_prev = X_filled.copy()
            U, S, Vt = svd(X_filled, full_matrices=False)
            U = U[:, :rank]
            S = S[:rank]
            Vt = Vt[:rank, :]
            S_thresh = np.maximum(S - self.lam, 0.0)
            X_approx = (U * S_thresh[np.newaxis, :]) @ Vt
            X_filled = np.where(observed, X_new, X_approx)
            diff = np.linalg.norm(X_filled - X_prev) / (np.linalg.norm(X_filled) + 1e-8)
            if diff < self.tol:
                break

        return X_filled

    @staticmethod
    def _fallback_mean(X: np.ndarray) -> np.ndarray:
        X_out = X.copy()
        col_means = np.nanmean(X_out, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        for j in range(X_out.shape[1]):
            X_out[np.isnan(X_out[:, j]), j] = col_means[j]
        return X_out


@METHOD_REGISTRY.register("softimpute_xgb")
class SoftImputeXGBMethod(ClinicalMethod):
    """SoftImpute SVD matrix completion + XGBoost classifier."""

    name = "softimpute_xgb"
    supports_missing = True
    requires_graph = False

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.si_max_rank = self.cfg.get("si_max_rank", 20)
        self.si_lam = self.cfg.get("si_lam", 1.0)
        self.si_max_iter = self.cfg.get("si_max_iter", 50)
        self.xgb_n_estimators = self.cfg.get("xgb_n_estimators", 100)
        self.xgb_max_depth = self.cfg.get("xgb_max_depth", 6)
        self.xgb_lr = self.cfg.get("xgb_lr", 0.1)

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

        y_tr_lab = y_train[labelled_mask]
        n_classes = len(np.unique(y_tr_lab))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        try:
            return self._run(X_train, y_train, X_test, y_test, labelled_mask)
        except Exception:
            # Fallback: mean impute + XGBoost
            X_tr_imp = self._mean_impute(X_train[labelled_mask])
            X_te_imp = self._mean_impute(X_test)
            return self._xgb_classify(X_tr_imp, y_tr_lab, X_te_imp, y_test)

    def _run(self, X_train, y_train, X_test, y_test, labelled_mask):
        imputer = _SoftImputer(
            max_rank=self.si_max_rank,
            lam=self.si_lam,
            max_iter=self.si_max_iter,
        )
        # Fit on full training data (including unlabelled) for richer statistics
        X_tr_imp = imputer.fit_transform(X_train)
        X_te_imp = imputer.transform(X_test)

        X_tr_lab = X_tr_imp[labelled_mask]
        y_tr_lab = y_train[labelled_mask]

        return self._xgb_classify(X_tr_lab, y_tr_lab, X_te_imp, y_test)

    def _xgb_classify(self, X_tr, y_tr, X_te, y_test):
        try:
            from xgboost import XGBClassifier
            clf = XGBClassifier(
                n_estimators=self.xgb_n_estimators,
                max_depth=self.xgb_max_depth,
                learning_rate=self.xgb_lr,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=42,
                verbosity=0,
                n_jobs=1,
            )
        except ImportError:
            from sklearn.ensemble import GradientBoostingClassifier
            clf = GradientBoostingClassifier(
                n_estimators=self.xgb_n_estimators,
                max_depth=self.xgb_max_depth,
                learning_rate=self.xgb_lr,
                random_state=42,
            )
        clf.fit(X_tr, y_tr)
        y_proba = clf.predict_proba(X_te)
        return self._compute_metrics(y_test, y_proba)
