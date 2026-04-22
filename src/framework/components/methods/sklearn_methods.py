"""
components/methods/sklearn_methods.py — Traditional ML Baselines
=================================================================
Implements 9 baseline methods from P1/P2 as registered ``BaseMethod``
subclasses so they can be plugged into any MF experiment.

Registry keys
-------------
- ``lr``               — Logistic Regression (supervised)
- ``rf``               — Random Forest (supervised)
- ``svm``              — Support Vector Machine (supervised)
- ``xgboost``          — Gradient Boosted Trees (supervised)
- ``lgbm``             — LightGBM (supervised)
- ``label_spreading``  — Label Spreading (graph SSL)
- ``label_propagation``— Label Propagation (graph SSL)
- ``selftrain_lr``     — Self-Training LR (pseudo-labelling)
- ``selftrain_mlp``    — Self-Training MLP (pseudo-labelling)

All methods share the same interface::

    probs = method.fit_predict(X_missing, y_partial, M, label_mask, X_full, cfg)

They return per-sample predicted probabilities for class 1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelPropagation, LabelSpreading
from sklearn.svm import SVC

from framework.components.base import BaseMethod
from framework.core.config import ExperimentConfig
from framework.core.registry import REGISTRY
from framework.engine.batch import Batch

# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────


def _impute_scale(
    X_missing: np.ndarray,
) -> tuple[np.ndarray, SimpleImputer, StandardScaler]:
    """Mean-impute + StandardScale and return transformed X plus fitted objects."""
    imputer = SimpleImputer(strategy="mean")
    X_imp = imputer.fit_transform(X_missing)
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_imp)
    return X_sc, imputer, scaler


def _safe_proba(clf: Any, X: np.ndarray, n: int) -> np.ndarray:
    """Return P(class=1), handling classifiers that may not expose predict_proba."""
    if hasattr(clf, "predict_proba"):
        pp = clf.predict_proba(X)
        return pp[:, 1] if pp.shape[1] == 2 else pp.max(axis=1)
    # Fallback for SVM with decision_function
    scores = clf.decision_function(X)
    # Sigmoid squash
    return 1.0 / (1.0 + np.exp(-scores))


# ─────────────────────────────────────────────────────────────────────────────
# 1. Logistic Regression
# ─────────────────────────────────────────────────────────────────────────────


@REGISTRY.method("lr")
class LRMethod(BaseMethod):
    """Mean imputation + Logistic Regression."""

    def name(self) -> str:
        return "LR"

    def fit_predict(
        self,
        batch: "Batch",
        config: ExperimentConfig,
    ) -> np.ndarray:
        X_sc, _, _ = _impute_scale(batch.X_missing)
        X_tr, y_tr = X_sc[batch.mask], batch.y_partial[batch.mask].astype(int)
        clf = LogisticRegression(max_iter=1000, random_state=config.seed, C=1.0)
        clf.fit(X_tr, y_tr)
        return _safe_proba(clf, X_sc, len(batch.y_partial))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Random Forest
# ─────────────────────────────────────────────────────────────────────────────


@REGISTRY.method("rf")
class RFMethod(BaseMethod):
    """Mean imputation + Random Forest."""

    def name(self) -> str:
        return "RF"

    def fit_predict(
        self,
        batch: "Batch",
        config: ExperimentConfig,
    ) -> np.ndarray:
        from sklearn.ensemble import RandomForestClassifier

        X_sc, _, _ = _impute_scale(batch.X_missing)
        X_tr, y_tr = X_sc[batch.mask], batch.y_partial[batch.mask].astype(int)
        clf = RandomForestClassifier(n_estimators=200, random_state=config.seed, n_jobs=-1)
        clf.fit(X_tr, y_tr)
        return _safe_proba(clf, X_sc, len(batch.y_partial))


# ─────────────────────────────────────────────────────────────────────────────
# 3. SVM
# ─────────────────────────────────────────────────────────────────────────────


@REGISTRY.method("svm")
class SVMMethod(BaseMethod):
    """Mean imputation + SVM (RBF kernel, Platt probability)."""

    def name(self) -> str:
        return "SVM"

    def fit_predict(
        self,
        batch: "Batch",
        config: ExperimentConfig,
    ) -> np.ndarray:
        X_sc, _, _ = _impute_scale(batch.X_missing)
        X_tr, y_tr = X_sc[batch.mask], batch.y_partial[batch.mask].astype(int)
        clf = SVC(kernel="rbf", probability=True, random_state=config.seed)
        clf.fit(X_tr, y_tr)
        return _safe_proba(clf, X_sc, len(batch.y_partial))


# ─────────────────────────────────────────────────────────────────────────────
# 4. XGBoost (Gradient Boosted Trees)
# ─────────────────────────────────────────────────────────────────────────────


@REGISTRY.method("xgboost")
class XGBoostMethod(BaseMethod):
    """Mean imputation + Gradient Boosted Trees (sklearn GBM as fallback)."""

    def name(self) -> str:
        return "XGBoost"

    def fit_predict(
        self,
        batch: "Batch",
        config: ExperimentConfig,
    ) -> np.ndarray:
        X_sc, _, _ = _impute_scale(batch.X_missing)
        X_tr, y_tr = X_sc[batch.mask], batch.y_partial[batch.mask].astype(int)
        try:
            from xgboost import XGBClassifier

            clf = XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.1,
                random_state=config.seed,
                eval_metric="logloss",
                use_label_encoder=False,
                verbosity=0,
            )
        except ImportError:
            from sklearn.ensemble import GradientBoostingClassifier

            clf = GradientBoostingClassifier(  # type: ignore[assignment]
                n_estimators=100, max_depth=4, learning_rate=0.1, random_state=config.seed
            )
        clf.fit(X_tr, y_tr)
        return _safe_proba(clf, X_sc, len(batch.y_partial))


# ─────────────────────────────────────────────────────────────────────────────
# 5. LightGBM
# ─────────────────────────────────────────────────────────────────────────────


@REGISTRY.method("lgbm")
class LightGBMMethod(BaseMethod):
    """Mean imputation + LightGBM (sklearn GBM fallback if not installed)."""

    def name(self) -> str:
        return "LightGBM"

    def fit_predict(
        self,
        batch: "Batch",
        config: ExperimentConfig,
    ) -> np.ndarray:
        X_sc, _, _ = _impute_scale(batch.X_missing)
        X_tr, y_tr = X_sc[batch.mask], batch.y_partial[batch.mask].astype(int)
        try:
            from lightgbm import LGBMClassifier

            clf = LGBMClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.1,
                random_state=config.seed,
                verbose=-1,
            )
        except ImportError:
            from sklearn.ensemble import GradientBoostingClassifier

            clf = GradientBoostingClassifier(  # type: ignore[assignment]
                n_estimators=100, max_depth=4, learning_rate=0.1, random_state=config.seed
            )
        clf.fit(X_tr, y_tr)
        return _safe_proba(clf, X_sc, len(batch.y_partial))


# ─────────────────────────────────────────────────────────────────────────────
# 6. Label Spreading  (graph SSL)
# ─────────────────────────────────────────────────────────────────────────────


@REGISTRY.method("label_spreading")
class LabelSpreadingMethod(BaseMethod):
    """Label Spreading on the imputed feature graph (sklearn)."""

    def name(self) -> str:
        return "LabelSpreading"

    def supports_semisupervised(self) -> bool:
        return True

    def fit_predict(
        self,
        batch: "Batch",
        config: ExperimentConfig,
    ) -> np.ndarray:
        X_sc, _, _ = _impute_scale(batch.X_missing)
        # Label Spreading needs -1 for unlabelled nodes
        y_ssl = batch.y_partial.copy().astype(float)
        y_ssl[~batch.mask] = -1
        clf = LabelSpreading(kernel="knn", n_neighbors=7, max_iter=50)
        clf.fit(X_sc, y_ssl.astype(int))
        return clf.label_distributions_[:, 1]


# ─────────────────────────────────────────────────────────────────────────────
# 7. Label Propagation  (graph SSL)
# ─────────────────────────────────────────────────────────────────────────────


@REGISTRY.method("label_propagation")
class LabelPropagationMethod(BaseMethod):
    """Label Propagation (harmonic function) on the feature graph."""

    def name(self) -> str:
        return "LabelPropagation"

    def supports_semisupervised(self) -> bool:
        return True

    def fit_predict(
        self,
        batch: "Batch",
        config: ExperimentConfig,
    ) -> np.ndarray:
        X_sc, _, _ = _impute_scale(batch.X_missing)
        y_ssl = batch.y_partial.copy().astype(float)
        y_ssl[~batch.mask] = -1
        clf = LabelPropagation(kernel="knn", n_neighbors=7, max_iter=50)
        clf.fit(X_sc, y_ssl.astype(int))
        return clf.label_distributions_[:, 1]


# ─────────────────────────────────────────────────────────────────────────────
# 8. Self-Training LR  (pseudo-labelling)
# ─────────────────────────────────────────────────────────────────────────────


@REGISTRY.method("selftrain_lr")
class SelfTrainLRMethod(BaseMethod):
    """Self-training wrapper around Logistic Regression."""

    def name(self) -> str:
        return "SelfTrain-LR"

    def supports_semisupervised(self) -> bool:
        return True

    def fit_predict(
        self,
        batch: "Batch",
        config: ExperimentConfig,
    ) -> np.ndarray:
        from sklearn.semi_supervised import SelfTrainingClassifier

        X_sc, _, _ = _impute_scale(batch.X_missing)
        y_ssl = batch.y_partial.copy().astype(float)
        y_ssl[~batch.mask] = -1
        base = LogisticRegression(max_iter=1000, random_state=config.seed)
        clf = SelfTrainingClassifier(base, threshold=0.75, max_iter=10)
        clf.fit(X_sc, y_ssl.astype(int))
        return _safe_proba(clf, X_sc, len(batch.y_partial))


# ─────────────────────────────────────────────────────────────────────────────
# 9. Self-Training MLP  (pseudo-labelling)
# ─────────────────────────────────────────────────────────────────────────────


@REGISTRY.method("selftrain_mlp")
class SelfTrainMLPMethod(BaseMethod):
    """Self-training wrapper around a small MLP."""

    def name(self) -> str:
        return "SelfTrain-MLP"

    def supports_semisupervised(self) -> bool:
        return True

    def fit_predict(
        self,
        batch: "Batch",
        config: ExperimentConfig,
    ) -> np.ndarray:
        from sklearn.semi_supervised import SelfTrainingClassifier

        X_sc, _, _ = _impute_scale(batch.X_missing)
        y_ssl = batch.y_partial.copy().astype(float)
        y_ssl[~batch.mask] = -1
        base = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=200,
            random_state=config.seed,
        )
        clf = SelfTrainingClassifier(base, threshold=0.75, max_iter=10)
        clf.fit(X_sc, y_ssl.astype(int))
        return _safe_proba(clf, X_sc, len(batch.y_partial))
