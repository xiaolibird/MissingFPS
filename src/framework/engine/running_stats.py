"""
engine/running_stats.py — Running Statistics & Structured Return Types
=======================================================================
Provides:

* ``MovingAverage`` — window-based running mean (à la Tianshou)
* ``EpochStats``    — per-epoch metrics dataclass
* ``TrainStats``    — full training-run result (replaces bare dict)
* ``TestStats``     — structured evaluation result with bootstrap CI

These types replace ad-hoc ``Dict[str, float]`` returns from
``StandardTrainer.fit()`` and make downstream analysis much cleaner.

Tianshou reference
------------------
* tianshou/trainer/utils.py  ``MovingAverage``
* tianshou/trainer/base.py   ``InfoStats``, ``EpochStats``, ``TrainStats``

Usage
-----
>>> from framework.engine.running_stats import MovingAverage, TrainStats
>>> ma = MovingAverage(size=50)
>>> ma.add(0.312);  ma.add(0.287)
>>> float(ma)
0.2995
>>> result: TrainStats = trainer.fit(model, batch, evaluator, logger)
>>> result.best_auroc
0.8314
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# MovingAverage
# ─────────────────────────────────────────────────────────────────────────────


class MovingAverage:
    """Fixed-window running mean.

    Parameters
    ----------
    size : int
        Window length.  The oldest value is dropped once the buffer is full.

    Examples
    --------
    >>> ma = MovingAverage(size=10)
    >>> for v in [0.1, 0.2, 0.3]: ma.add(v)
    >>> float(ma)   # mean of last 10 values
    0.2
    """

    def __init__(self, size: int = 100) -> None:
        if size <= 0:
            raise ValueError(f"size must be positive, got {size}")
        self._buf: deque[float] = deque(maxlen=size)
        self._size = size

    def add(self, value: float) -> None:
        """Push a new value into the window."""
        self._buf.append(float(value))

    def mean(self) -> float:
        """Current window mean (0.0 if empty)."""
        return float(sum(self._buf) / len(self._buf)) if self._buf else 0.0

    def std(self) -> float:
        """Current window standard deviation (0.0 if < 2 values)."""
        if len(self._buf) < 2:
            return 0.0
        arr = np.array(self._buf)
        return float(arr.std(ddof=1))

    def reset(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)

    def __float__(self) -> float:
        return self.mean()

    def __repr__(self) -> str:
        return (
            f"MovingAverage(size={self._size}, n={len(self._buf)}, "
            f"mean={self.mean():.6f})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# EpochStats
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class EpochStats:
    """Metrics recorded at the end of a single training epoch.

    Mirrors Tianshou's ``EpochStats`` with a medical-ML focus.
    """

    epoch: int
    loss: float
    # Optional per-epoch metrics on the labelled training nodes
    train_auroc: float = float("nan")
    train_loss_ma: float = float("nan")  # moving-average loss at epoch end
    # Validation metrics (if a val split exists)
    val_auroc: float = float("nan")
    val_loss: float = float("nan")
    # Wall-clock time for this epoch
    elapsed_s: float = 0.0
    # Any extra model-specific metrics
    extra: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        d = {
            "epoch": self.epoch,
            "loss": self.loss,
            "train_auroc": self.train_auroc,
            "train_loss_ma": self.train_loss_ma,
            "val_auroc": self.val_auroc,
            "val_loss": self.val_loss,
            "elapsed_s": self.elapsed_s,
        }
        d.update(self.extra)
        return d


# ─────────────────────────────────────────────────────────────────────────────
# TestStats
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class TestStats:
    """Structured result of evaluating a model on a held-out test set.

    Includes optional 95 % bootstrap CI for key metrics.
    """

    auroc: float
    auprc: float
    brier: float
    # Bootstrap CI bounds (may be NaN if CI was not computed)
    auroc_ci_lo: float = float("nan")
    auroc_ci_hi: float = float("nan")
    # Number of test samples
    n_test: int = 0
    # Any extra metrics (e.g., sensitivity at fixed specificity)
    extra: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_arrays(
        cls,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        compute_ci: bool = True,
        n_boot: int = 1000,
    ) -> "TestStats":
        """Compute all metrics from raw arrays, optionally with bootstrap CI."""
        from sklearn.metrics import (
            average_precision_score,
            brier_score_loss,
            roc_auc_score,
        )

        try:
            auroc = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            auroc = float("nan")
        try:
            auprc = float(average_precision_score(y_true, y_prob))
        except ValueError:
            auprc = float("nan")
        try:
            brier = float(brier_score_loss(y_true, y_prob))
        except ValueError:
            brier = float("nan")

        ci_lo, ci_hi = float("nan"), float("nan")
        if compute_ci and not np.isnan(auroc) and len(y_true) >= 4:
            scores = []
            rng = np.random.default_rng(42)
            n = len(y_true)
            for _ in range(n_boot):
                idx = rng.integers(0, n, size=n)
                yt, yp = y_true[idx], y_prob[idx]
                try:
                    scores.append(roc_auc_score(yt, yp))
                except ValueError:
                    pass
            if scores:
                ci_lo = float(np.percentile(scores, 2.5))
                ci_hi = float(np.percentile(scores, 97.5))

        return cls(
            auroc=auroc,
            auprc=auprc,
            brier=brier,
            auroc_ci_lo=ci_lo,
            auroc_ci_hi=ci_hi,
            n_test=int(len(y_true)),
        )

    def as_dict(self) -> Dict[str, Any]:
        d = {
            "auroc": self.auroc,
            "auprc": self.auprc,
            "brier": self.brier,
            "auroc_ci_lo": self.auroc_ci_lo,
            "auroc_ci_hi": self.auroc_ci_hi,
            "n_test": self.n_test,
        }
        d.update(self.extra)
        return d

    def __repr__(self) -> str:
        ci_str = (
            f"[{self.auroc_ci_lo:.4f}, {self.auroc_ci_hi:.4f}]"
            if not np.isnan(self.auroc_ci_lo) else "no-CI"
        )
        return f"TestStats(AUROC={self.auroc:.4f} {ci_str}, AUPRC={self.auprc:.4f})"


# ─────────────────────────────────────────────────────────────────────────────
# TrainStats
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class TrainStats:
    """Structured output of a complete training run.

    Replaces bare ``Dict[str, float]`` returns from ``StandardTrainer.fit()``.

    Mirrors Tianshou's ``InfoStats``, extended with medical-ML concepts.
    """

    # ── Core result ───────────────────────────────────────────────────────────
    test: TestStats                             # final held-out evaluation
    best_epoch: int = 0                         # epoch at best val metric
    best_val_auroc: float = float("nan")        # best val AUROC seen

    # ── Training curve ────────────────────────────────────────────────────────
    epoch_history: List[EpochStats] = field(default_factory=list)

    # ── Timing ────────────────────────────────────────────────────────────────
    total_elapsed_s: float = 0.0
    n_epochs_run: int = 0
    early_stopped: bool = False

    # ── Repeat index (for multi-repeat experiments) ───────────────────────────
    rep: int = 0

    # ── Convenience properties ────────────────────────────────────────────────

    @property
    def best_auroc(self) -> float:
        """Best test-set AUROC (shortcut)."""
        return self.test.auroc

    @property
    def loss_curve(self) -> List[float]:
        """Per-epoch training loss."""
        return [e.loss for e in self.epoch_history]

    @property
    def val_auroc_curve(self) -> List[float]:
        """Per-epoch validation AUROC."""
        return [e.val_auroc for e in self.epoch_history]

    # ── Serialisation ─────────────────────────────────────────────────────────

    def as_dict(self) -> Dict[str, Any]:
        """Flat dict suitable for CSV logging / ``pd.DataFrame``."""
        d: Dict[str, Any] = {
            "rep": self.rep,
            "best_epoch": self.best_epoch,
            "best_val_auroc": self.best_val_auroc,
            "n_epochs_run": self.n_epochs_run,
            "early_stopped": self.early_stopped,
            "total_elapsed_s": self.total_elapsed_s,
        }
        d.update(self.test.as_dict())
        return d

    def __repr__(self) -> str:
        return (
            f"TrainStats(rep={self.rep}, epochs={self.n_epochs_run}, "
            f"best_epoch={self.best_epoch}, {self.test!r})"
        )
