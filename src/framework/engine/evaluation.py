"""
engine/evaluation.py — Metric Abstractions & Evaluator
=========================================================
Provides:
  BaseMetric     — abstract interface: update(output, batch) / compute()
  Evaluator      — loops over a set of metrics and collects results

Key design:
  Every metric receives the full ``ModelOutput`` + ``Batch`` so it can
  extract exactly the fields it needs.  Classification metrics use
  ``output.probabilities`` + ``batch.labels[batch.test_mask]``.
  Survival metrics use ``batch.survival_time`` + ``batch.censor_status``.
  No metric is coupled to training loop internals.

Adding a new metric:
    from framework.core.registry import REGISTRY

    @REGISTRY.metric("my_metric")
    class MyMetric(BaseMetric):
        def update(self, output, batch): ...
        def compute(self) -> Dict[str, float]: ...
        def reset(self): ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

import numpy as np
import torch

# ─────────────────────────────────────────────────────────────────────────────
# Abstract base
# ─────────────────────────────────────────────────────────────────────────────


class BaseMetric(ABC):
    """Abstract metric interface."""

    @abstractmethod
    def update(self, output: Any, batch: Any) -> None:
        """Accumulate data from one forward pass.

        Parameters
        ----------
        output : ModelOutput
        batch  : Batch
        """

    @abstractmethod
    def compute(self) -> Dict[str, float]:
        """Return the metric value(s) accumulated since last reset()."""

    @abstractmethod
    def reset(self) -> None:
        """Clear accumulated state."""


# ─────────────────────────────────────────────────────────────────────────────
# Evaluator
# ─────────────────────────────────────────────────────────────────────────────


class Evaluator:
    """Runs a collection of metrics after each repeat and aggregates results.

    Parameters
    ----------
    metric_names : list[str]
        Registry keys of metrics to compute.
    """

    def __init__(self, metric_names: List[str]) -> None:
        from framework.core.registry import REGISTRY

        self._metrics: Dict[str, BaseMetric] = {
            name: REGISTRY.metric.build(name) for name in metric_names
        }

    def reset(self) -> None:
        for m in self._metrics.values():
            m.reset()

    def update(self, output: Any, batch: Any) -> None:
        for m in self._metrics.values():
            m.update(output, batch)

    def compute(self) -> Dict[str, float]:
        results: Dict[str, float] = {}
        for name, m in self._metrics.items():
            try:
                r = m.compute()
                results.update(r)
            except Exception as e:
                results[name] = float("nan")
                print(f"  [Evaluator] WARNING: metric '{name}' failed: {e}")
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Built-in metrics
# ─────────────────────────────────────────────────────────────────────────────


def _to_numpy(v: Any) -> np.ndarray:
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().numpy()
    return np.array(v)


def _extract_test_labels(batch: Any) -> np.ndarray:
    mask = _to_numpy(batch.test_mask).astype(bool)
    return _to_numpy(batch.labels)[mask]


def _extract_test_probs(output: Any, batch: Any) -> np.ndarray:
    mask = _to_numpy(batch.test_mask).astype(bool)
    if output.probabilities is not None:
        probs = _to_numpy(output.probabilities)
        return probs[mask] if probs.ndim == 1 else probs[mask, 1]
    if output.logits is not None:
        import torch.nn.functional as F

        log = (
            output.logits
            if isinstance(output.logits, torch.Tensor)
            else torch.tensor(output.logits)
        )
        probs = F.softmax(log, dim=-1).detach().cpu().numpy()
        return probs[mask, 1] if probs.ndim == 2 else probs[mask]
    raise ValueError("ModelOutput has neither probabilities nor logits.")


from framework.core.registry import REGISTRY  # noqa: E402


@REGISTRY.metric("auroc")
class AUROCMetric(BaseMetric):
    def __init__(self) -> None:
        self._y_true: List[np.ndarray] = []
        self._y_score: List[np.ndarray] = []

    def update(self, output: Any, batch: Any) -> None:
        self._y_true.append(_extract_test_labels(batch))
        self._y_score.append(_extract_test_probs(output, batch))

    def compute(self) -> Dict[str, float]:
        from sklearn.metrics import roc_auc_score

        y, s = np.concatenate(self._y_true), np.concatenate(self._y_score)
        try:
            return {"auroc": float(roc_auc_score(y, s))}
        except ValueError:
            return {"auroc": float("nan")}

    def reset(self) -> None:
        self._y_true, self._y_score = [], []


@REGISTRY.metric("auprc")
class AUPRCMetric(BaseMetric):
    def __init__(self) -> None:
        self._y_true: List[np.ndarray] = []
        self._y_score: List[np.ndarray] = []

    def update(self, output: Any, batch: Any) -> None:
        self._y_true.append(_extract_test_labels(batch))
        self._y_score.append(_extract_test_probs(output, batch))

    def compute(self) -> Dict[str, float]:
        from sklearn.metrics import average_precision_score

        y, s = np.concatenate(self._y_true), np.concatenate(self._y_score)
        try:
            return {"auprc": float(average_precision_score(y, s))}
        except ValueError:
            return {"auprc": float("nan")}

    def reset(self) -> None:
        self._y_true, self._y_score = [], []


@REGISTRY.metric("accuracy")
class AccuracyMetric(BaseMetric):
    def __init__(self) -> None:
        self._y_true: List[np.ndarray] = []
        self._y_pred: List[np.ndarray] = []

    def update(self, output: Any, batch: Any) -> None:
        self._y_true.append(_extract_test_labels(batch))
        probs = _extract_test_probs(output, batch)
        self._y_pred.append((probs >= 0.5).astype(int))

    def compute(self) -> Dict[str, float]:
        from sklearn.metrics import accuracy_score

        y, p = np.concatenate(self._y_true), np.concatenate(self._y_pred)
        return {"accuracy": float(accuracy_score(y, p))}

    def reset(self) -> None:
        self._y_true, self._y_pred = [], []


@REGISTRY.metric("f1")
class F1Metric(BaseMetric):
    def __init__(self) -> None:
        self._y_true: List[np.ndarray] = []
        self._y_pred: List[np.ndarray] = []

    def update(self, output: Any, batch: Any) -> None:
        self._y_true.append(_extract_test_labels(batch))
        probs = _extract_test_probs(output, batch)
        self._y_pred.append((probs >= 0.5).astype(int))

    def compute(self) -> Dict[str, float]:
        from sklearn.metrics import f1_score

        y, p = np.concatenate(self._y_true), np.concatenate(self._y_pred)
        return {"f1": float(f1_score(y, p, zero_division=0))}

    def reset(self) -> None:
        self._y_true, self._y_pred = [], []


@REGISTRY.metric("brier_score")
class BrierScoreMetric(BaseMetric):
    """Brier score — requires survival_time & censor_status in batch.
    Falls back to standard probability MSE when survival info is absent.
    """

    def __init__(self) -> None:
        self._y_true: List[np.ndarray] = []
        self._y_score: List[np.ndarray] = []

    def update(self, output: Any, batch: Any) -> None:
        self._y_true.append(_extract_test_labels(batch))
        self._y_score.append(_extract_test_probs(output, batch))

    def compute(self) -> Dict[str, float]:
        from sklearn.metrics import brier_score_loss

        y, s = np.concatenate(self._y_true), np.concatenate(self._y_score)
        return {"brier_score": float(brier_score_loss(y, s))}

    def reset(self) -> None:
        self._y_true, self._y_score = [], []


@REGISTRY.metric("cindex")
class CIndexMetric(BaseMetric):
    """Harrell's concordance index for survival analysis.

    Requires:
      batch.survival_time   — time-to-event (float array)
      batch.censor_status   — 1 = event occurred, 0 = censored
      output.survival_logits or output.probabilities as risk score
    """

    def __init__(self) -> None:
        self._times: List[np.ndarray] = []
        self._events: List[np.ndarray] = []
        self._risks: List[np.ndarray] = []

    def update(self, output: Any, batch: Any) -> None:
        mask = _to_numpy(batch.test_mask).astype(bool)
        if batch.survival_time is None or batch.censor_status is None:
            return
        self._times.append(_to_numpy(batch.survival_time)[mask])
        self._events.append(_to_numpy(batch.censor_status)[mask])
        # Use survival_logits as risk score; fall back to probabilities
        if output.survival_logits is not None:
            risk = _to_numpy(output.survival_logits)
        else:
            risk = _extract_test_probs(output, batch)
        self._risks.append(risk)

    def compute(self) -> Dict[str, float]:
        if not self._times:
            return {"cindex": float("nan")}
        try:
            from lifelines.utils import concordance_index

            t = np.concatenate(self._times)
            e = np.concatenate(self._events)
            r = np.concatenate(self._risks)
            ci = concordance_index(
                t, -r, e
            )  # negative because high risk = short survival
            return {"cindex": float(ci)}
        except ImportError:
            # Fallback: simple pairwise concordance
            return {"cindex": self._naive_cindex()}

    def _naive_cindex(self) -> float:
        t = np.concatenate(self._times)
        e = np.concatenate(self._events)
        r = np.concatenate(self._risks)
        concordant = discordant = 0
        for i in range(len(t)):
            if not e[i]:
                continue
            for j in range(len(t)):
                if i == j or t[j] <= t[i]:
                    continue
                if r[i] > r[j]:
                    concordant += 1
                elif r[i] < r[j]:
                    discordant += 1
        total = concordant + discordant
        return concordant / total if total > 0 else float("nan")

    def reset(self) -> None:
        self._times, self._events, self._risks = [], [], []
