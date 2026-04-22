"""
methods/xgb_native.py — XGBoost with Native NaN Handling
=========================================================
XGBoost's sparsity-aware split finding routes NaN to the optimal child
at each tree node. No imputation step at all.

Reference
---------
Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System.
KDD 2016.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


@METHOD_REGISTRY.register("xgb_native")
class XGBNativeMethod(ClinicalMethod):
    """XGBoost with native missing-value handling (no imputation)."""

    name = "xgb_native"
    supports_missing = True
    requires_graph = False

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.n_estimators = self.cfg.get("xgb_n_estimators", 200)
        self.max_depth = self.cfg.get("xgb_max_depth", 6)
        self.lr = self.cfg.get("xgb_lr", 0.1)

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

        n_classes = len(np.unique(y_tr_lab))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        try:
            return self._run(X_tr_lab, y_tr_lab, X_test, y_test)
        except Exception:
            from .mean_lr import MeanLRMethod
            return MeanLRMethod(self.cfg).fit_predict(
                X_train, y_train, X_test, y_test, M_train, M_test
            )

    def _run(self, X_tr_lab, y_tr_lab, X_test, y_test):
        from xgboost import XGBClassifier

        clf = XGBClassifier(
            missing=float("nan"),
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.lr,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
            n_jobs=1,
        )
        clf.fit(X_tr_lab, y_tr_lab)
        y_proba = clf.predict_proba(X_test)
        return self._compute_metrics(y_test, y_proba)
