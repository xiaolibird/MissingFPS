"""
methods/mice_xgb.py — MICE + XGBoost
=====================================
Multiple Imputation by Chained Equations (sklearn IterativeImputer) followed
by XGBoostClassifier. Stronger baseline that handles complex relationships.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


@METHOD_REGISTRY.register("mice_xgb")
class MICEXGBoostMethod(ClinicalMethod):
    """MICE imputation + XGBoost classifier."""

    name = "mice_xgb"
    supports_missing = True
    requires_graph = False

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.mice_max_iter = self.cfg.get("mice_max_iter", 5)
        self.xgb_n_estimators = self.cfg.get("xgb_n_estimators", 100)
        self.xgb_max_depth = self.cfg.get("xgb_max_depth", 4)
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

        X_tr_lab = X_train[labelled_mask]
        y_tr_lab = y_train[labelled_mask]

        # MICE imputation fitted on labelled training data
        X_tr_imp, X_te_imp = self._mice_impute(X_tr_lab, X_test, X_train)

        n_classes = len(np.unique(y_tr_lab))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        # XGBoost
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
            # Fallback to GradientBoostingClassifier
            from sklearn.ensemble import GradientBoostingClassifier

            clf = GradientBoostingClassifier(
                n_estimators=self.xgb_n_estimators,
                max_depth=self.xgb_max_depth,
                learning_rate=self.xgb_lr,
                random_state=42,
            )

        try:
            clf.fit(X_tr_imp, y_tr_lab)
            y_proba = clf.predict_proba(X_te_imp)
            return self._compute_metrics(y_test, y_proba)
        except Exception:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

    def _mice_impute(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        X_train_full: np.ndarray,
    ) -> tuple:
        """Apply MICE imputation using sklearn's IterativeImputer."""
        try:
            from sklearn.experimental import enable_iterative_imputer  # noqa
            from sklearn.impute import IterativeImputer

            imputer = IterativeImputer(
                max_iter=self.mice_max_iter,
                random_state=42,
                verbose=0,
            )
            # Fit on full training data (including unlabelled) for richer stats
            imputer.fit(X_train_full)
            X_tr_imp = imputer.transform(X_train)
            X_te_imp = imputer.transform(X_test)
            return X_tr_imp, X_te_imp
        except Exception:
            # Fallback to mean imputation
            return self._mean_impute(X_train), self._mean_impute_with_train(
                X_train_full, X_test
            )

    def _mean_impute_with_train(
        self, X_ref: np.ndarray, X_target: np.ndarray
    ) -> np.ndarray:
        col_means = np.nanmean(X_ref, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        X_out = X_target.copy()
        for j in range(X_out.shape[1]):
            nan_mask = np.isnan(X_out[:, j])
            X_out[nan_mask, j] = col_means[j]
        return X_out
