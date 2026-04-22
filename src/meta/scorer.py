"""
meta/scorer.py — Method Quality Scorer
=======================================
Predicts whether a given method is "good enough" for a dataset,
i.e., within a regret margin of the oracle method.

Two modes:
- kNN: training-free, uses kNN recommender confidence as proxy
- logistic: learned LogisticRegression on static fingerprints

Inspired by FrugalGPT's scoring.py (DistilBERT scorer),
adapted for tabular meta-learning with small N.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class ScorerResult:
    """Result of a scorer prediction."""
    confidence: float   # P(base method is good enough)
    accept: bool        # confidence > threshold
    base_method: str

    def __repr__(self) -> str:
        return (f"ScorerResult(method={self.base_method!r}, "
                f"conf={self.confidence:.3f}, accept={self.accept})")


class MethodScorer:
    """Predicts whether a base method is 'good enough' for a dataset.

    'Good enough' = oracle_auc - base_auc <= margin.

    Parameters
    ----------
    margin : float
        AUC regret threshold for 'good enough'. Default 0.02.
    model_type : str
        'knn' (training-free) or 'logistic' (learned).
    """

    def __init__(
        self,
        margin: float = 0.02,
        model_type: str = "knn",
    ) -> None:
        self.margin = margin
        self.model_type = model_type
        self._model = None  # sklearn LogisticRegression (logistic mode only)
        self._fitted = False

    def fit(
        self,
        static_fps: np.ndarray,
        method_aucs: List[Dict[str, float]],
        base_method: str,
    ) -> "MethodScorer":
        """Train scorer to predict if base_method is within margin of oracle.

        Parameters
        ----------
        static_fps : (N, D) array of static fingerprints.
        method_aucs : list of N dicts mapping method_name → AUC.
        base_method : the method to evaluate.

        Returns self for chaining.
        """
        if self.model_type == "knn":
            self._fitted = True
            return self

        from sklearn.linear_model import LogisticRegression

        # Build labels: 1 if base_method is within margin of oracle
        y = []
        for aucs in method_aucs:
            oracle_auc = max(aucs.values())
            base_auc = aucs.get(base_method, 0.5)
            y.append(1 if (oracle_auc - base_auc) <= self.margin else 0)
        y = np.array(y)

        # Handle degenerate cases
        if len(np.unique(y)) < 2:
            # All same class — store the constant prediction
            self._model = None
            self._constant_pred = float(y[0])
            self._fitted = True
            return self

        self._model = LogisticRegression(
            C=1.0, penalty="l2", solver="lbfgs", max_iter=1000,
        )
        self._model.fit(static_fps, y)
        self._fitted = True
        return self

    def predict_proba(
        self,
        static_fp: np.ndarray,
    ) -> float:
        """Return P(base method is good enough) for logistic mode.

        For kNN mode, returns 0.5 (use predict() with recommender instead).
        """
        if self.model_type == "knn":
            return 0.5

        if not self._fitted:
            raise RuntimeError("Scorer not fitted. Call fit() first.")

        if self._model is None:
            return self._constant_pred

        fp = static_fp.reshape(1, -1)
        return float(self._model.predict_proba(fp)[0, 1])

    def predict(
        self,
        static_fp: np.ndarray,
        base_method: str,
        threshold: float = 0.5,
        recommender: Optional[Any] = None,
        exclude_names: Optional[List[str]] = None,
    ) -> ScorerResult:
        """Predict whether base_method is good enough.

        Parameters
        ----------
        static_fp : (D,) fingerprint.
        base_method : method to evaluate.
        threshold : acceptance threshold on confidence.
        recommender : WeightedKNNRecommender (required for kNN mode).
        exclude_names : datasets to exclude from kNN (for LODO).

        Returns
        -------
        ScorerResult with confidence and accept flag.
        """
        if self.model_type == "knn":
            if recommender is None:
                raise ValueError("kNN mode requires a recommender")
            rec = recommender.recommend(static_fp, exclude_names=exclude_names)
            # Confidence is high if kNN agrees with base_method
            if rec.recommended_method == base_method:
                confidence = rec.confidence
            else:
                # kNN disagrees — confidence in base_method is lower
                # Use the base_method's vote score relative to top method
                base_score = rec.method_scores.get(base_method, 0.0)
                top_score = max(rec.method_scores.values()) if rec.method_scores else 1.0
                confidence = base_score / (top_score + 1e-8) * rec.confidence
        else:
            confidence = self.predict_proba(static_fp)

        return ScorerResult(
            confidence=confidence,
            accept=confidence > threshold,
            base_method=base_method,
        )
