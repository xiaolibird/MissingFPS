"""
engine/batch.py — Tianshou-Inspired Batch Data Container
=========================================================
``Batch`` is a flexible key-value container for heterogeneous tensor data
(numpy arrays, torch Tensors, Python scalars).  It supports:

* Attribute access: ``b.X``, ``b.y``
* Boolean / integer indexing: ``b[mask]``, ``b[0:64]``
* Device transfer: ``b.to("cuda")``
* Concatenation: ``Batch.cat([b1, b2])``
* Nesting: a field can itself be a ``Batch``

Inspired by `tianshou.data.Batch` but stripped to what a medical-ML
graph experiment pipeline actually uses.

Usage
-----
>>> from framework.engine.batch import Batch
>>> b = Batch(X=X_arr, y=y_arr, mask=label_mask)
>>> sub = b[b.mask]          # boolean slice
>>> sub = b[0:32]            # integer slice
>>> b2 = b.to("cuda")        # move tensors
>>> big = Batch.cat([b, b2]) # concatenate
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, List, Optional, Union

import numpy as np
import torch

_SCALAR_TYPES = (int, float, bool, str, type(None))
_ARRAY_TYPES = (np.ndarray, torch.Tensor)


class Batch:
    """Smart container for heterogeneous experiment data.

    Parameters
    ----------
    **kwargs
        Arbitrary key→value pairs.  Values may be numpy arrays, torch
        Tensors, Python scalars, or nested ``Batch`` objects.

    Examples
    --------
    >>> b = Batch(X=np.zeros((100, 20)), y=np.ones(100), mask=np.ones(100, bool))
    >>> b.X.shape
    (100, 20)
    >>> b[b.mask].X.shape   # boolean index
    (100, 20)
    """

    # ── Construction ──────────────────────────────────────────────────────────

    def __init__(self, **kwargs: Any) -> None:
        self.__dict__["_data"]: Dict[str, Any] = {}
        for k, v in kwargs.items():
            self._data[k] = v

    # ── Attribute access ──────────────────────────────────────────────────────

    def __getattr__(self, name: str) -> Any:
        _data = object.__getattribute__(self, "_data")
        if name in _data:
            return _data[name]
        raise AttributeError(f"Batch has no field '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_data":
            object.__setattr__(self, "_data", value)
        else:
            self._data[name] = value

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __repr__(self) -> str:
        parts = []
        for k, v in self._data.items():
            if isinstance(v, np.ndarray):
                parts.append(f"{k}:ndarray{list(v.shape)}")
            elif isinstance(v, torch.Tensor):
                parts.append(f"{k}:Tensor{list(v.shape)}")
            elif isinstance(v, Batch):
                parts.append(f"{k}:Batch({len(v._data)} fields)")
            else:
                parts.append(f"{k}:{type(v).__name__}")
        return "Batch(" + ", ".join(parts) + ")"

    def keys(self) -> Iterable[str]:
        return self._data.keys()

    def values(self) -> Iterable[Any]:
        return self._data.values()

    def items(self) -> Iterable[tuple]:
        return self._data.items()

    # ── Indexing / slicing ────────────────────────────────────────────────────

    def __getitem__(
        self, index: Union[int, slice, np.ndarray, torch.Tensor, List[int]]
    ) -> "Batch":
        """Return a new Batch with each array-like field sliced by *index*."""
        result: Dict[str, Any] = {}
        for k, v in self._data.items():
            if isinstance(v, Batch):
                result[k] = v[index]
            elif isinstance(v, (np.ndarray, torch.Tensor)):
                result[k] = v[index]
            else:
                # scalars / strings: leave unchanged
                result[k] = v
        return Batch(**result)

    def __len__(self) -> int:
        for v in self._data.values():
            if isinstance(v, (np.ndarray, torch.Tensor)):
                return len(v)
        return 0

    def __iter__(self) -> Iterator["Batch"]:
        for i in range(len(self)):
            yield self[i]

    # ── Device transfer ───────────────────────────────────────────────────────

    def to(self, device: Union[str, torch.device]) -> "Batch":
        """Return a new Batch with all torch.Tensors on *device*.
        numpy arrays are converted to Tensors and moved."""
        device = torch.device(device)
        result: Dict[str, Any] = {}
        for k, v in self._data.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.to(device)
            elif isinstance(v, np.ndarray):
                result[k] = torch.tensor(v).to(device)
            elif isinstance(v, Batch):
                result[k] = v.to(device)
            else:
                result[k] = v
        return Batch(**result)

    def numpy(self) -> "Batch":
        """Return a new Batch with all tensors converted to numpy arrays."""
        result: Dict[str, Any] = {}
        for k, v in self._data.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.detach().cpu().numpy()
            elif isinstance(v, Batch):
                result[k] = v.numpy()
            else:
                result[k] = v
        return Batch(**result)

    # ── Class methods ─────────────────────────────────────────────────────────

    @classmethod
    def cat(cls, batches: List["Batch"]) -> "Batch":
        """Concatenate a list of Batch objects along axis 0."""
        if not batches:
            return cls()
        all_keys = set(batches[0].keys())
        result: Dict[str, Any] = {}
        for k in all_keys:
            vals = [b._data.get(k) for b in batches]
            if all(isinstance(v, np.ndarray) for v in vals):
                result[k] = np.concatenate(vals, axis=0)  # type: ignore[arg-type]
            elif all(isinstance(v, torch.Tensor) for v in vals):
                result[k] = torch.cat(vals, dim=0)  # type: ignore[arg-type]
            elif all(isinstance(v, Batch) for v in vals):
                result[k] = cls.cat(vals)  # type: ignore[arg-type]
            else:
                # scalar or mixed: keep first value
                result[k] = vals[0]
        return cls(**result)

    @classmethod
    def stack(cls, batches: List["Batch"]) -> "Batch":
        """Stack Batch objects along a new axis 0."""
        if not batches:
            return cls()
        all_keys = set(batches[0].keys())
        result: Dict[str, Any] = {}
        for k in all_keys:
            vals = [b._data.get(k) for b in batches]
            if all(isinstance(v, np.ndarray) for v in vals):
                result[k] = np.stack(vals, axis=0)  # type: ignore[arg-type]
            elif all(isinstance(v, torch.Tensor) for v in vals):
                result[k] = torch.stack(vals, dim=0)  # type: ignore[arg-type]
            else:
                result[k] = vals
        return cls(**result)

    @classmethod
    def empty_like(cls, batch: "Batch") -> "Batch":
        """Return a Batch with empty arrays of the same shapes and dtypes."""
        result: Dict[str, Any] = {}
        for k, v in batch._data.items():
            if isinstance(v, np.ndarray):
                result[k] = np.empty_like(v)
            elif isinstance(v, torch.Tensor):
                result[k] = torch.empty_like(v)
            else:
                result[k] = None
        return cls(**result)

    # ── Convenience constructors ──────────────────────────────────────────────

    @classmethod
    def from_graph_data(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        label_mask: np.ndarray,
        X_missing: Optional[np.ndarray] = None,
        missing_mask: Optional[np.ndarray] = None,
        **extra: Any,
    ) -> "Batch":
        """Construct a Batch from the standard MF graph-experiment arguments.

        This directly replaces the five-argument tuple
        ``(X_missing, y_partial, M, label_mask, X_base)``
        that currently propagates through the experiment engine.
        """
        y_partial = np.full(len(y), -1, dtype=int)
        y_partial[label_mask] = y[label_mask]

        return cls(
            X=X,
            X_missing=X_missing if X_missing is not None else X.copy(),
            y=y,
            y_partial=y_partial,
            mask=label_mask,
            missing_mask=missing_mask if missing_mask is not None else np.zeros_like(X, dtype=bool),
            **extra,
        )
