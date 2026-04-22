"""
methods/registry.py — Clinical Method Registry
===============================================
Defines the ClinicalMethod base class, MethodResult dataclass, and the
METHOD_REGISTRY for methods (mirrors framework/core/registry.py pattern).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

# ── Data contracts ────────────────────────────────────────────────────────────


@dataclass
class MethodResult:
    """Result of running a single clinical method on a dataset.

    Attributes
    ----------
    method_name : str
    dataset_name : str
    auroc : float
        Area under ROC curve on labelled test set.
    auprc : float
        Area under Precision-Recall curve.
    runtime_sec : float
        Wall-clock time in seconds.
    missing_rate : float
        Actual missing rate of the dataset used.
    label_rate : float
        Actual label rate used.
    mechanism : str
        Missingness mechanism ("MCAR", "MNAR", or "real").
    repeat : int
        Repeat index (0-based).
    metadata : Dict
        Extra info (convergence, n_imputation_iters, etc.).
    """

    method_name: str
    dataset_name: str
    auroc: float
    auprc: float
    runtime_sec: float
    missing_rate: float
    label_rate: float
    mechanism: str
    repeat: int
    metadata: Dict = field(default_factory=dict)


# ── Base class ────────────────────────────────────────────────────────────────


class ClinicalMethod:
    """Abstract base class for all clinical methods.

    Subclasses must implement ``fit_predict``.
    """

    name: str = "base"
    supports_missing: bool = True  # Can handle NaN natively or via imputation
    requires_graph: bool = False   # Needs graph construction

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        self.cfg = cfg or {}

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Fit on train set and return metrics on test set.

        Parameters
        ----------
        X_train : (N_train, F), may contain NaN
        y_train : (N_train,), may contain -1 for unlabelled
        X_test  : (N_test, F), may contain NaN
        y_test  : (N_test,)  — all labelled
        M_train : (N_train, F) bool mask, True = observed
        M_test  : (N_test, F) bool mask, True = observed

        Returns
        -------
        Dict with keys: "auroc", "auprc"
        """
        raise NotImplementedError

    def _compute_metrics(
        self, y_true: np.ndarray, y_proba: np.ndarray
    ) -> Dict[str, float]:
        """Compute AUROC, AUPRC and Brier score from probability scores."""
        from sklearn.metrics import (
            average_precision_score,
            brier_score_loss,
            roc_auc_score,
        )

        y_true = np.array(y_true)
        y_proba = np.array(y_proba)

        # For multi-class, use macro averaging
        n_classes = len(np.unique(y_true))
        try:
            if n_classes == 2:
                y_pos = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
                auroc = roc_auc_score(y_true, y_pos)
                auprc = average_precision_score(y_true, y_pos)
                brier = float(brier_score_loss(y_true, y_pos))
            else:
                if y_proba.ndim == 1:
                    auroc = 0.5
                    auprc = 0.5
                    brier = 1.0
                else:
                    auroc = roc_auc_score(
                        y_true, y_proba, multi_class="ovr", average="macro"
                    )
                    auprc = average_precision_score(
                        y_true, y_proba, average="macro"
                    )
                    # Macro-averaged OvR Brier score
                    classes = sorted(np.unique(y_true))
                    brier_scores = []
                    for k, cls in enumerate(classes):
                        y_bin = (y_true == cls).astype(float)
                        brier_scores.append(float(np.mean((y_proba[:, k] - y_bin) ** 2)))
                    brier = float(np.mean(brier_scores))
        except Exception:
            auroc = 0.5
            auprc = 0.5
            brier = 1.0

        return {"auroc": float(auroc), "auprc": float(auprc), "brier": brier}

    def _mean_impute(self, X: np.ndarray) -> np.ndarray:
        """Simple column-mean imputation for NaN values."""
        X_imp = X.copy()
        col_means = np.nanmean(X_imp, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        for j in range(X_imp.shape[1]):
            nan_mask = np.isnan(X_imp[:, j])
            X_imp[nan_mask, j] = col_means[j]
        return X_imp


# ── Registry ──────────────────────────────────────────────────────────────────


class MethodRegistry:
    """Registry for clinical methods."""

    def __init__(self) -> None:
        self._registry: Dict[str, type] = {}

    def register(self, name: str) -> Callable:
        """Decorator: @METHOD_REGISTRY.register("mean_lr")"""
        def decorator(cls: type) -> type:
            cls.name = name
            self._registry[name] = cls
            return cls
        return decorator

    def build(self, name: str, cfg: Optional[Dict] = None) -> ClinicalMethod:
        if name not in self._registry:
            raise KeyError(
                f"Unknown method: '{name}'. Available: {self.list()}"
            )
        return self._registry[name](cfg=cfg)

    def list(self) -> List[str]:
        return list(self._registry.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._registry


METHOD_REGISTRY = MethodRegistry()
