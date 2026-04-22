"""
methods/knn_imp_xgb.py — KNN Imputation + XGBoost
===================================================
sklearn KNNImputer (k=5) fitted on full training set, then XGBoostClassifier.
Provides a medium-complexity baseline between Mean+LR and MICE+XGB.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


@METHOD_REGISTRY.register("knn_imp_xgb")
class KNNImpXGBMethod(ClinicalMethod):
    """KNN imputation + XGBoost classifier."""

    name = "knn_imp_xgb"
    supports_missing = True
    requires_graph = False

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.knn_neighbors = self.cfg.get("knn_neighbors", 5)
        self.xgb_n_estimators = self.cfg.get("xgb_n_estimators", 100)
        self.xgb_max_depth = self.cfg.get("xgb_max_depth", 6)
        self.xgb_lr = self.cfg.get("xgb_lr", 0.1)
        self.seed = self.cfg.get("seed", 42)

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

        # KNN imputation: fit on full training data, transform labelled + test
        try:
            from sklearn.impute import KNNImputer

            imputer = KNNImputer(n_neighbors=self.knn_neighbors)
            imputer.fit(X_train)
            X_tr_imp = imputer.transform(X_tr_lab)
            X_te_imp = imputer.transform(X_test)
        except Exception:
            X_tr_imp = self._mean_impute(X_tr_lab)
            col_means = np.nanmean(X_train, axis=0)
            col_means = np.where(np.isnan(col_means), 0.0, col_means)
            X_te_imp = X_test.copy()
            for j in range(X_te_imp.shape[1]):
                X_te_imp[np.isnan(X_te_imp[:, j]), j] = col_means[j]

        n_classes = len(np.unique(y_tr_lab))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        # XGBoost classifier
        try:
            from xgboost import XGBClassifier

            clf = XGBClassifier(
                n_estimators=self.xgb_n_estimators,
                max_depth=self.xgb_max_depth,
                learning_rate=self.xgb_lr,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=self.seed,
                verbosity=0,
                n_jobs=1,
            )
        except ImportError:
            from sklearn.ensemble import GradientBoostingClassifier

            clf = GradientBoostingClassifier(
                n_estimators=self.xgb_n_estimators,
                max_depth=self.xgb_max_depth,
                learning_rate=self.xgb_lr,
                random_state=self.seed,
            )

        try:
            clf.fit(X_tr_imp, y_tr_lab)
            y_proba = clf.predict_proba(X_te_imp)
            return self._compute_metrics(y_test, y_proba)
        except Exception:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}
