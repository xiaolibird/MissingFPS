"""
methods/mean_xgb.py — Mean Imputation + XGBoost
=================================================
Control baseline: column-mean imputation followed by XGBoost.
Isolates the imputation variable when compared with other *_xgb methods.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


@METHOD_REGISTRY.register("mean_xgb")
class MeanXGBMethod(ClinicalMethod):
    """Mean imputation + XGBoost.

    The simplest two-stage baseline with XGBoost as classifier,
    serving as the anchor point for imputation strategy comparisons.
    """

    name = "mean_xgb"
    supports_missing = True
    requires_graph = False

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        # Use only labelled training samples
        labelled_mask = y_train != -1
        if labelled_mask.sum() < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        X_tr_lab = X_train[labelled_mask]
        y_tr_lab = y_train[labelled_mask]

        # Mean imputation (train stats applied to both)
        col_means = np.nanmean(X_train, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)

        X_tr_imp = X_tr_lab.copy()
        X_te_imp = X_test.copy()
        for j in range(X_tr_imp.shape[1]):
            X_tr_imp[np.isnan(X_tr_imp[:, j]), j] = col_means[j]
            X_te_imp[np.isnan(X_te_imp[:, j]), j] = col_means[j]

        n_classes = len(np.unique(y_tr_lab))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        # XGBoost classifier
        try:
            from xgboost import XGBClassifier
            clf = XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric="logloss",
                use_label_encoder=False,
                n_jobs=1,
            )
        except ImportError:
            from sklearn.ensemble import GradientBoostingClassifier
            clf = GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42,
            )

        try:
            clf.fit(X_tr_imp, y_tr_lab)
            y_proba = clf.predict_proba(X_te_imp)
            return self._compute_metrics(y_test, y_proba)
        except Exception:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}
