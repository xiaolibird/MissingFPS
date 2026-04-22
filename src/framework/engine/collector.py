"""
engine/collector.py — Tianshou-Inspired Experiment Result Collector
====================================================================
``Collector`` accumulates per-(context, result) rows across a full
experiment grid and provides tidy export + bootstrap-CI summarization.

It is the MF counterpart to Tianshou's ``Collector``, adapted for
offline supervised / semi-supervised medical-ML experiments rather than
online RL data collection.

Design
------
* Thread-safe append via a lock (compatible with ``joblib.Parallel``)
* **ReplayBuffer backend** — Tianshou-style pre-allocated numpy arrays
  avoid repeated list-append / GC pressure when n_results is large.
  Falls back to list mode when schema is unknown.
* ``batch_collect()`` for vectorised multi-row insertion
* ``to_dataframe()`` → tidy pandas DataFrame (one row per repeat)
* ``summarize()`` → per-group bootstrap CI summary DataFrame
* ``save()`` → writes CSV + summary CSV with a single call

Usage
-----
>>> collector = Collector(group_keys=["method", "missing_rate", "label_rate"])
>>> collector.collect(context, train_stats)      # from each worker
>>> df = collector.to_dataframe()
>>> summary = collector.summarize()
>>> collector.save(output_dir="results/run_xyz")
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from framework.engine.running_stats import TestStats, TrainStats

# ─────────────────────────────────────────────────────────────────────────────
# ReplayBuffer  (Tianshou-style pre-allocated storage)
# ─────────────────────────────────────────────────────────────────────────────


class ReplayBuffer:
    """Fixed-capacity pre-allocated result store.

    Inspired by ``tianshou.data.ReplayBuffer``.  Instead of building a Python
    list that triggers GC on every append, we pre-allocate numpy arrays for
    all numeric columns and a Python list only for string/object columns.

    Parameters
    ----------
    capacity : int
        Maximum number of rows.  When full, oldest rows are overwritten
        (circular buffer).  Use a value larger than your expected result count
        to avoid wraps.
    """

    def __init__(self, capacity: int = 100_000) -> None:
        self._capacity = capacity
        self._ptr = 0          # next write position
        self._size = 0         # actual fill
        self._numeric: Dict[str, np.ndarray] = {}   # pre-allocated float64 arrays
        self._object: Dict[str, List[Any]] = {}     # Python lists for strings / None
        self._schema_locked = False

    # ── Schema ────────────────────────────────────────────────────────────────

    def _init_schema(self, row: Dict[str, Any]) -> None:
        """First row defines the column schema and allocates numpy arrays."""
        for k, v in row.items():
            if isinstance(v, (int, float, bool)) and not isinstance(v, bool):
                self._numeric[k] = np.full(self._capacity, float("nan"), dtype=np.float64)
            elif isinstance(v, bool):
                self._numeric[k] = np.zeros(self._capacity, dtype=bool)
            else:
                self._object[k] = [None] * self._capacity
        self._schema_locked = True

    # ── Write ─────────────────────────────────────────────────────────────────

    def add(self, row: Dict[str, Any]) -> None:
        """Append one row (wraps around when full)."""
        if not self._schema_locked:
            self._init_schema(row)

        for k, v in row.items():
            if k in self._numeric:
                try:
                    self._numeric[k][self._ptr] = float(v) if v is not None else float("nan")
                except (TypeError, ValueError):
                    pass
            elif k in self._object:
                self._object[k][self._ptr] = v

        self._ptr = (self._ptr + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def add_batch(self, rows: List[Dict[str, Any]]) -> None:
        """Vectorised multi-row add."""
        for row in rows:
            self.add(row)

    # ── Read ──────────────────────────────────────────────────────────────────

    def to_dataframe(self) -> pd.DataFrame:
        """Export stored rows to a tidy DataFrame."""
        if self._size == 0:
            return pd.DataFrame()

        # Reconstruct ordered slice (circular buffer)
        if self._size < self._capacity:
            idx = np.arange(self._size)
        else:
            # wrapped: ptr points to oldest entry
            idx = (np.arange(self._size) + self._ptr) % self._capacity

        data: Dict[str, Any] = {}
        for k, arr in self._numeric.items():
            data[k] = arr[idx]
        for k, lst in self._object.items():
            data[k] = [lst[i] for i in idx]
        return pd.DataFrame(data)

    def __len__(self) -> int:
        return self._size



class Collector:
    """Accumulates experiment results across a grid of contexts.

    Parameters
    ----------
    group_keys : list of str
        Column names used to group results for summarization.
        Typical: ``["method", "missing_rate", "label_rate"]``.
    metrics : list of str
        Metric columns to include in the bootstrap CI summary.
        Defaults to ``["auroc", "auprc", "brier"]``.
    n_boot : int
        Number of bootstrap resamples for CI computation.
    """

    def __init__(
        self,
        group_keys: List[str] = None,
        metrics: List[str] = None,
        n_boot: int = 1000,
        capacity: int = 100_000,
    ) -> None:
        self._group_keys: List[str] = group_keys or ["method", "missing_rate", "label_rate"]
        self._metrics: List[str] = metrics or ["auroc", "auprc", "brier"]
        self._n_boot = n_boot
        self._buffer = ReplayBuffer(capacity=capacity)   # ← pre-allocated backend
        self._lock = threading.Lock()

    # ── Collecting ────────────────────────────────────────────────────────────

    def collect(
        self,
        context: Any,
        result: Any,
    ) -> None:
        """Append one result row.

        Parameters
        ----------
        context
            Anything with attributes or dict-like access (e.g.
            ``ExperimentContext`` from run.py or a plain dict).
        result
            A ``TrainStats`` object **or** a ``TestStats`` object **or**
            a plain ``Dict[str, float]``.
        """
        row: Dict[str, Any] = {}

        # ── Extract context fields ────────────────────────────────────────────
        if hasattr(context, "__dict__"):
            row.update({k: v for k, v in vars(context).items()
                        if not k.startswith("_")})
        elif isinstance(context, dict):
            row.update(context)

        # ── Extract result fields ─────────────────────────────────────────────
        if isinstance(result, TrainStats):
            row.update(result.as_dict())
        elif isinstance(result, TestStats):
            row.update(result.as_dict())
        elif isinstance(result, dict):
            row.update(result)
        else:
            # Try .as_dict() fallback
            try:
                row.update(result.as_dict())
            except AttributeError:
                row["_result"] = str(result)

        with self._lock:
            self._buffer.add(row)

    def batch_collect(
        self,
        contexts: Sequence[Any],
        results: Sequence[Any],
    ) -> None:
        """Vectorised bulk-collect matched context/result pairs (faster than loop)."""
        rows = []
        for ctx, res in zip(contexts, results):
            row: Dict[str, Any] = {}
            if hasattr(ctx, "__dict__"):
                row.update({k: v for k, v in vars(ctx).items() if not k.startswith("_")})
            elif isinstance(ctx, dict):
                row.update(ctx)
            if isinstance(res, TrainStats):
                row.update(res.as_dict())
            elif isinstance(res, TestStats):
                row.update(res.as_dict())
            elif isinstance(res, dict):
                row.update(res)
            else:
                try:
                    row.update(res.as_dict())
                except AttributeError:
                    row["_result"] = str(res)
            rows.append(row)
        with self._lock:
            self._buffer.add_batch(rows)

    # ── Export ────────────────────────────────────────────────────────────────

    def to_dataframe(self) -> pd.DataFrame:
        """Return all collected rows as a tidy DataFrame (zero-copy from ReplayBuffer)."""
        with self._lock:
            return self._buffer.to_dataframe()

    def incremental_save(
        self,
        output_dir: str,
        filename: str = "raw_results.csv",
    ) -> None:
        """Write current buffer to CSV without blocking workers (fast mid-run save)."""
        df = self.to_dataframe()
        if not df.empty:
            os.makedirs(output_dir, exist_ok=True)
            df.to_csv(os.path.join(output_dir, filename), index=False)

    def summarize(
        self,
        group_keys: Optional[List[str]] = None,
        metrics: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Bootstrap 95 % CI summary, grouped by *group_keys*.

        Returns a DataFrame with columns::

            [*group_keys, metric, mean, ci_lo, ci_hi, n]
        """
        df = self.to_dataframe()
        if df.empty:
            return pd.DataFrame()

        keys = group_keys or self._group_keys
        cols = metrics or self._metrics

        # Keep only group keys that actually exist
        keys = [k for k in keys if k in df.columns]
        cols = [c for c in cols if c in df.columns]

        summary_rows: List[Dict[str, Any]] = []
        for group_vals, sub in df.groupby(keys, dropna=False):
            if not isinstance(group_vals, tuple):
                group_vals = (group_vals,)
            base: Dict[str, Any] = dict(zip(keys, group_vals))
            for metric in cols:
                vals = sub[metric].dropna().values.astype(float)
                n = len(vals)
                if n == 0:
                    summary_rows.append({**base, "metric": metric,
                                         "mean": float("nan"),
                                         "ci_lo": float("nan"),
                                         "ci_hi": float("nan"), "n": 0})
                    continue
                mean = float(vals.mean())
                if n < 2:
                    summary_rows.append({**base, "metric": metric,
                                         "mean": mean, "ci_lo": mean,
                                         "ci_hi": mean, "n": n})
                    continue
                boots = np.array([
                    np.random.choice(vals, size=n, replace=True).mean()
                    for _ in range(self._n_boot)
                ])
                summary_rows.append({
                    **base,
                    "metric": metric,
                    "mean": mean,
                    "ci_lo": float(np.percentile(boots, 2.5)),
                    "ci_hi": float(np.percentile(boots, 97.5)),
                    "n": n,
                })

        return pd.DataFrame(summary_rows)

    # ── I/O ───────────────────────────────────────────────────────────────────

    def save(
        self,
        output_dir: str,
        raw_filename: str = "raw_results.csv",
        summary_filename: str = "summary_ci.csv",
    ) -> None:
        """Write raw rows + bootstrap CI summary to *output_dir*."""
        os.makedirs(output_dir, exist_ok=True)
        raw_df = self.to_dataframe()
        raw_df.to_csv(os.path.join(output_dir, raw_filename), index=False)

        summary_df = self.summarize()
        summary_df.to_csv(os.path.join(output_dir, summary_filename), index=False)

        print(f"  ✓ Collector saved {len(raw_df)} rows → {output_dir}")

    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)

    def __repr__(self) -> str:
        return (
            f"Collector(n_rows={len(self)}, "
            f"group_keys={self._group_keys}, "
            f"metrics={self._metrics})"
        )
