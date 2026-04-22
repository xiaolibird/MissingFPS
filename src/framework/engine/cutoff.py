"""
engine/cutoff.py — Decision Threshold (Cut-off) Sensitivity Sweep
==================================================================
Sweeps the decision threshold from 0.0 to 1.0 and computes a per-threshold
metric table.  Useful for clinical decision analysis where clinicians need
to choose a threshold based on their sensitivity/specificity trade-off.

Outputs
-------
- A ``pd.DataFrame`` with columns:
  threshold, tpr (sensitivity), tnr (specificity), fpr, fnr,
  ppv (precision), npv, f1, youden_j
- Optional: saves the table as CSV and a Youden-J / ROC curve figure.

Usage
-----
>>> from framework.engine.cutoff import CutoffSweep
>>> sweep = CutoffSweep(y_true=..., y_prob=...)
>>> df = sweep.run()
>>> best = sweep.best_threshold()
>>> sweep.save(output_dir="runs/cutoff")
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd


class CutoffSweep:
    """Sweep decision thresholds and compute per-threshold metrics.

    Parameters
    ----------
    y_true : array-like, shape (N,)
        Ground-truth binary labels (0 / 1).
    y_prob : array-like, shape (N,)
        Predicted probabilities for class 1.
    thresholds : array-like | None
        Explicit threshold grid. Defaults to 0.01 … 0.99 (99 steps).
    """

    def __init__(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        thresholds: Optional[np.ndarray] = None,
    ) -> None:
        self.y_true = np.asarray(y_true, dtype=int)
        self.y_prob = np.asarray(y_prob, dtype=float)
        self.thresholds = (
            thresholds if thresholds is not None else np.linspace(0.01, 0.99, 99)
        )
        self._results: Optional[pd.DataFrame] = None

    # ── Compute ───────────────────────────────────────────────────────────────

    def run(self) -> pd.DataFrame:
        """Execute the sweep and return a DataFrame of per-threshold metrics."""
        rows = []
        for t in self.thresholds:
            y_pred = (self.y_prob >= t).astype(int)
            tp = int(((y_pred == 1) & (self.y_true == 1)).sum())
            fp = int(((y_pred == 1) & (self.y_true == 0)).sum())
            tn = int(((y_pred == 0) & (self.y_true == 0)).sum())
            fn = int(((y_pred == 0) & (self.y_true == 1)).sum())

            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # sensitivity
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # specificity
            fpr = 1.0 - tnr
            fnr = 1.0 - tpr
            ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0  # precision
            npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
            f1 = (
                2.0 * ppv * tpr / (ppv + tpr) if (ppv + tpr) > 0 else 0.0
            )
            youden_j = tpr + tnr - 1.0

            rows.append(
                {
                    "threshold": round(float(t), 4),
                    "tpr": round(tpr, 4),
                    "tnr": round(tnr, 4),
                    "fpr": round(fpr, 4),
                    "fnr": round(fnr, 4),
                    "ppv": round(ppv, 4),
                    "npv": round(npv, 4),
                    "f1": round(f1, 4),
                    "youden_j": round(youden_j, 4),
                }
            )

        self._results = pd.DataFrame(rows)
        return self._results

    # ── Analysis helpers ──────────────────────────────────────────────────────

    def best_threshold(self, criterion: str = "youden_j") -> float:
        """Return the threshold that maximises *criterion* (default: Youden-J)."""
        if self._results is None:
            self.run()
        assert self._results is not None
        idx = self._results[criterion].idxmax()
        return float(self._results.loc[idx, "threshold"])

    # ── I/O ───────────────────────────────────────────────────────────────────

    def save(
        self,
        output_dir: str,
        plot: bool = True,
        figure_format: str = "pdf",
    ) -> None:
        """Save the results table and optional Youden-J curve."""
        if self._results is None:
            self.run()
        assert self._results is not None
        os.makedirs(output_dir, exist_ok=True)

        csv_path = os.path.join(output_dir, "cutoff_sweep.csv")
        self._results.to_csv(csv_path, index=False)

        if not plot:
            return
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))

            # Left: Sensitivity + Specificity vs threshold
            ax = axes[0]
            ax.plot(self._results["threshold"], self._results["tpr"],
                    label="Sensitivity (TPR)", color="#2196F3")
            ax.plot(self._results["threshold"], self._results["tnr"],
                    label="Specificity (TNR)", color="#4CAF50")
            ax.plot(self._results["threshold"], self._results["f1"],
                    label="F1", color="#FF9800", linestyle="--")
            best_t = self.best_threshold()
            ax.axvline(best_t, color="red", linestyle=":", label=f"Best t={best_t:.2f}")
            ax.set_xlabel("Decision Threshold")
            ax.set_ylabel("Metric Value")
            ax.set_title("Sensitivity / Specificity / F1 vs Threshold")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)

            # Right: Youden-J
            ax = axes[1]
            ax.plot(self._results["threshold"], self._results["youden_j"],
                    color="#9C27B0", label="Youden-J Index")
            ax.axvline(best_t, color="red", linestyle=":", label=f"Best t={best_t:.2f}")
            ax.set_xlabel("Decision Threshold")
            ax.set_ylabel("Youden-J  (Sens + Spec − 1)")
            ax.set_title("Youden-J Index vs Threshold")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)

            plt.tight_layout()
            fig_path = os.path.join(output_dir, f"cutoff_sweep.{figure_format}")
            fig.savefig(fig_path, bbox_inches="tight")
            plt.close(fig)
        except ImportError:
            pass  # matplotlib not installed — skip plot silently
