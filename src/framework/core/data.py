"""
core/data.py — Unified Data Structures
========================================
Defines the container classes that flow through the entire pipeline:

  GraphData      — a single graph sample (node features, edge index, labels, masks)
  Batch          — a collection of samples + metadata (survival times, censor, etc.)
  ModelOutput    — the structured return type of every model's forward() pass

These three classes form the lingua franca of the framework.  Every component
speaks this language so that any model can be paired with any evaluator without
custom glue code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch

# ─────────────────────────────────────────────────────────────────────────────
# GraphData — a single heterogeneous graph sample
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class GraphData:
    """Container for one graph.

    Fields that several graph-building strategies need to share:

    Attributes
    ----------
    x : np.ndarray | torch.Tensor, shape (N, F)
        Node feature matrix.  May contain NaNs (for missing-aware models).
    edge_index : np.ndarray | torch.Tensor, shape (2, E)
        COO-format edge list.
    edge_weight : np.ndarray | torch.Tensor | None, shape (E,)
        Optional Jaccard / cosine edge weights.
    adj_sparse : scipy.sparse | None
        CSR adjacency matrix (for GCN / GraphSGAN).
    missing_mask : np.ndarray | torch.Tensor | None, shape (N, F)
        Boolean mask — True where the feature is missing.
    n_nodes : int
        Derived from x if not set explicitly.
    extra : dict
        Arbitrary extra data (e.g. node embeddings, raw features before
        imputation).
    """

    x: Any  # (N, F)  np.ndarray or torch.Tensor
    edge_index: Any  # (2, E)
    edge_weight: Optional[Any] = None  # (E,)
    adj_sparse: Optional[Any] = None  # scipy sparse CSR
    missing_mask: Optional[Any] = None  # (N, F) bool
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return self.x.shape[0]

    @property
    def n_features(self) -> int:
        return self.x.shape[1]

    def to(self, device: str | torch.device) -> "GraphData":
        """Move all torch.Tensor fields to device (no-op for np.ndarray)."""

        def _move(v):
            if isinstance(v, torch.Tensor):
                return v.to(device)
            return v

        return GraphData(
            x=_move(self.x),
            edge_index=_move(self.edge_index),
            edge_weight=_move(self.edge_weight),
            adj_sparse=self.adj_sparse,
            missing_mask=_move(self.missing_mask),
            extra={k: _move(v) for k, v in self.extra.items()},
        )


# ─────────────────────────────────────────────────────────────────────────────
# Batch — a mini-batch or fold of samples with heterogeneous labels
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Batch:
    """Carrier for everything a model and evaluator might need.

    The framework passes a ``Batch`` into the training loop, forwards it to the
    model, and then into each metric.  Metrics only read the fields they need.

    Attributes
    ----------
    graph : GraphData
        The underlying graph.
    labels : np.ndarray | torch.Tensor, shape (N,)
        Primary ground-truth labels (class indices for classification or
        continuous for regression).
    label_mask : np.ndarray | torch.Tensor, shape (N,) bool
        True for nodes that are labelled (semi-supervised setting).
    train_mask / val_mask / test_mask : bool arrays, shape (N,)
        Standard node-level splits.
    survival_time : np.ndarray | None, shape (N,)
        Time-to-event for Cox / survival tasks.
    censor_status : np.ndarray | None, shape (N,)
        0 = censored, 1 = event observed.
    missing_rate : float
        Proportion of features that are missing (for meta-analysis).
    label_rate : float
        Proportion of nodes that are labelled.
    meta : dict
        Anything else (patient IDs, dataset name, fold, repeat index, …).
    """

    graph: GraphData
    labels: Any  # (N,)
    label_mask: Any  # (N,) bool
    train_mask: Any  # (N,) bool
    val_mask: Any  # (N,) bool
    test_mask: Any  # (N,) bool
    survival_time: Optional[Any] = None  # (N,)
    censor_status: Optional[Any] = None  # (N,)
    missing_rate: float = 0.0
    label_rate: float = 1.0
    meta: Dict[str, Any] = field(default_factory=dict)

    def to(self, device: str | torch.device) -> "Batch":
        def _move(v):
            if isinstance(v, torch.Tensor):
                return v.to(device)
            return v

        return Batch(
            graph=self.graph.to(device),
            labels=_move(self.labels),
            label_mask=_move(self.label_mask),
            train_mask=_move(self.train_mask),
            val_mask=_move(self.val_mask),
            test_mask=_move(self.test_mask),
            survival_time=_move(self.survival_time),
            censor_status=_move(self.censor_status),
            missing_rate=self.missing_rate,
            label_rate=self.label_rate,
            meta=self.meta,
        )


# ─────────────────────────────────────────────────────────────────────────────
# ModelOutput — structured return type of every model.forward()
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class ModelOutput:
    """Standardised container returned by every model's forward() call.

    Models should populate the fields they produce; leave others as None.
    Metrics extract only the fields they need — they never crash if a field is
    absent (they check ``is None`` first).

    Attributes
    ----------
    logits : torch.Tensor | None, shape (N, C)
        Raw (pre-softmax) classification scores.
    probabilities : torch.Tensor | None, shape (N,) or (N, C)
        Post-softmax class probabilities.
    embeddings : torch.Tensor | None, shape (N, D)
        Node embeddings (for downstream or visualisation).
    survival_logits : torch.Tensor | None, shape (N,) or (N, n_intervals)
        Raw output for survival / Cox heads.
    loss : torch.Tensor | None
        Total training loss (scalar).
    aux : dict
        Model-specific auxiliary outputs (attention weights, generated
        samples, discriminator scores, …).
    """

    logits: Optional[torch.Tensor] = None  # (N, C)
    probabilities: Optional[torch.Tensor] = None  # (N,) or (N, C)
    embeddings: Optional[torch.Tensor] = None  # (N, D)
    survival_logits: Optional[torch.Tensor] = None  # (N,) or (N, T)
    loss: Optional[torch.Tensor] = None  # scalar
    aux: Dict[str, Any] = field(default_factory=dict)
