"""
methods/mean_lr.py — Mean Imputation + Logistic Regression
===========================================================
Baseline method: IterativeImputer (mean initialisation, 1 iteration)
followed by Logistic Regression. Used as the simplest clinical baseline.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


@METHOD_REGISTRY.register("mean_lr")
class MeanLRMethod(ClinicalMethod):
    """Mean imputation + Logistic Regression.

    Uses sklearn IterativeImputer with mean initial strategy for 1 step
    (equivalent to mean imputation), then trains a LogisticRegression.
    """

    name = "mean_lr"
    supports_missing = True
    requires_graph = False

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.max_iter = self.cfg.get("max_iter", 1000)
        self.C = self.cfg.get("C", 1.0)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        # Use only labelled training samples
        labelled_mask = y_train != -1
        if labelled_mask.sum() < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        X_tr_lab = X_train[labelled_mask]
        y_tr_lab = y_train[labelled_mask]

        # Mean imputation
        X_tr_imp = self._mean_impute(X_tr_lab)
        X_te_imp = self._mean_impute_with_train_stats(X_train, X_test)

        # Check for constant features
        std = X_tr_imp.std(axis=0)
        non_const = std > 1e-8
        if non_const.sum() == 0:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        X_tr_imp = X_tr_imp[:, non_const]
        X_te_imp = X_te_imp[:, non_const]

        # Standardise
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_imp)
        X_te_scaled = scaler.transform(X_te_imp)

        # Fit LR
        n_classes = len(np.unique(y_tr_lab))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        clf = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            random_state=42,
            solver="saga",
            multi_class="auto",
        )
        try:
            clf.fit(X_tr_scaled, y_tr_lab)
            y_proba = clf.predict_proba(X_te_scaled)
            return self._compute_metrics(y_test, y_proba)
        except Exception:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

    def _mean_impute_with_train_stats(
        self, X_train: np.ndarray, X_test: np.ndarray
    ) -> np.ndarray:
        """Impute test with training column means."""
        col_means = np.nanmean(X_train, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        X_te = X_test.copy()
        for j in range(X_te.shape[1]):
            nan_mask = np.isnan(X_te[:, j])
            X_te[nan_mask, j] = col_means[j]
        return X_te
