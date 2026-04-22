"""
components/base.py — Abstract Base Classes for Registrable Components
=======================================================================
Every pluggable component (Dataset, GraphBuilder, Model) inherits from one
of these bases.  The contract is minimal on purpose: implementors only
override the methods they need; the pipeline orchestrator calls a fixed
interface regardless of the concrete class.

Hierarchy:
  BaseDataset      → load() → Batch
  BaseGraphBuilder → build(X) → GraphData
  BaseModel        → nn.Module + forward(Batch) → ModelOutput
  BaseMethod       → stateless fit_predict() for sweep-style experiments
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch
import torch.nn as nn

from framework.core.config import ExperimentConfig
from framework.core.data import Batch, GraphData, ModelOutput

if TYPE_CHECKING:
    from framework.engine.batch import Batch

# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────


class BaseDataset(ABC):
    """Loads raw data and produces a ``Batch`` ready for the pipeline.

    Implementors must produce:
      - GraphData    (node features X, edge_index, optionally missing_mask)
      - label arrays (labels, label_mask, train/val/test masks)
      - Optional survival metadata (survival_time, censor_status)

    Usage:
        class KidneyDataset(BaseDataset):
            def load(self, cfg) -> Batch: ...
    """

    @abstractmethod
    def load(self, cfg: ExperimentConfig, rep: int = 0) -> Batch:
        """Return a ``Batch`` for one experimental repeat.

        Parameters
        ----------
        cfg : ExperimentConfig
            Full resolved configuration.
        rep : int
            Repeat index (used to derive a deterministic seed for splits).

        Returns
        -------
        Batch
        """

    def preprocess(self, X: np.ndarray) -> np.ndarray:
        """Optional preprocessing hook (imputation, scaling, …).
        Subclasses can override; default is identity.
        """
        return X


# ─────────────────────────────────────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────────────────────────────────────


class BaseGraphBuilder(ABC):
    """Transforms a feature matrix X into a ``GraphData``.

    ``build()`` may optionally accept a pre-built graph (to add missing_mask
    or embeddings) and should be deterministic given the config.
    """

    @abstractmethod
    def build(
        self,
        X: np.ndarray,
        cfg: ExperimentConfig,
        missing_mask: Optional[np.ndarray] = None,
    ) -> GraphData:
        """Construct and return a ``GraphData`` from raw feature matrix X.

        Parameters
        ----------
        X : np.ndarray, shape (N, F)
            Node feature matrix (may contain NaN if ``missing_mask`` is set).
        cfg : ExperimentConfig
        missing_mask : np.ndarray | None, shape (N, F) bool
            True where the feature is missing.

        Returns
        -------
        GraphData
        """


# ─────────────────────────────────────────────────────────────────────────────
# Graph learning model
# ─────────────────────────────────────────────────────────────────────────────


class BaseModel(nn.Module, ABC):
    """PyTorch model that speaks the framework's data language.

    Subclasses implement:
      def forward(self, batch: Batch) -> ModelOutput

    The framework will:
      1. Move ``batch`` to the training device.
      2. Call ``model(batch)`` to get ``ModelOutput``.
      3. Back-propagate ``output.loss`` (if provided) or compute CE loss
         from ``output.logits`` over the labelled train nodes.
      4. After training, extract embeddings / probabilities and save them.

    Optional hooks (all no-ops by default):
      configure_optimizers() — return a custom optimizer instead of default Adam.
    """

    @abstractmethod
    def forward(self, batch: Batch) -> ModelOutput: ...

    def configure_optimizers(
        self, cfg: ExperimentConfig
    ) -> Optional[torch.optim.Optimizer]:
        """Return a custom optimizer, or None to use the default Adam."""
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Stateless method wrapper (for sweep-style mass experiments)
# ─────────────────────────────────────────────────────────────────────────────


class BaseMethod(ABC):
    """Stateless fit-predict interface — mirrors the MF injection contract.

    This is designed for experiments where each condition (MR, LR, repeat) is
    independent and we need a simple, self-contained train+predict call with a
    unified signature (just like in ``ch5_quality_performance_surface.py``).

    The difference from ``BaseModel`` is that ``BaseMethod`` is **stateless**
    — each call is a fresh training run.  No persistent model state is assumed.

    Adaptors in ``components/methods/`` translate concrete ``BaseModel``
    subclasses into ``BaseMethod`` wrappers automatically.
    """

    @abstractmethod
    def name(self) -> str:
        """Human-readable method name used in result tables."""

    @abstractmethod
    def fit_predict(
        self,
        batch: "Batch",
        config: ExperimentConfig,
    ) -> np.ndarray:
        """Train on batch and return predicted proba for ALL N nodes.

        Returns
        -------
        np.ndarray, shape (N,), values in [0, 1]
        """

    def supports_missing(self) -> bool:
        """Whether this method can natively handle NaN features."""
        return False

    def supports_semisupervised(self) -> bool:
        """Whether this method exploits unlabelled nodes during training."""
        return False
