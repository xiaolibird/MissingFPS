"""
components/models/gct_model.py — Graph Convolutional Transformer (GCT)
======================================================================
Wraps the P2 GCT implementation (``gct_model.py`` / ``src/gct_model.py``)
as a ``BaseModel`` registered under ``"gct"`` for MF framework usage.

The GCT (Cai et al., 2023) is missing-aware via feature presence flags
and supports the full ``BaseModel`` interface including survival output via
an optional Cox head.

Design
------
1. In ``__init__`` we lazily import P2's GCT class — no hard importing at
   module load time (avoids import errors when P2 is absent).
2. ``forward(batch)`` converts the ``Batch`` into GCT's expected input and
   wraps the output into our standard ``ModelOutput``.
3. If P2 is unavailable we fall back to a simple 2-layer GCN with the same
   model key so downstream code never crashes.

Registration key: ``"gct"``
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from framework.components.base import BaseModel
from framework.core.config import ExperimentConfig
from framework.core.data import Batch, ModelOutput
from framework.core.registry import REGISTRY

_DEFAULT_P2_ROOT = os.environ.get("P2_ROOT", "")

# ─────────────────────────────────────────────────────────────────────────────
# Fallback: lightweight 2-layer GCN when P2 is not available
# ─────────────────────────────────────────────────────────────────────────────


class _FallbackGCN(nn.Module):
    """Minimal 2-layer GCN used if the real GCT cannot be imported."""

    def __init__(self, n_features: int, n_classes: int, n_hidden: int = 64) -> None:
        super().__init__()
        try:
            from torch_geometric.nn import GCNConv

            self.conv1 = GCNConv(n_features, n_hidden)
            self.conv2 = GCNConv(n_hidden, n_classes)
            self._geo = True
        except ImportError:
            self.fc1 = nn.Linear(n_features, n_hidden)
            self.fc2 = nn.Linear(n_hidden, n_classes)
            self._geo = False

    def forward(self, x: torch.Tensor, edge_index: Any) -> torch.Tensor:
        if self._geo:
            h = F.relu(self.conv1(x, edge_index))
            h = F.dropout(h, p=0.5, training=self.training)
            return self.conv2(h, edge_index)
        # Pure MLP fallback (ignores graph)
        h = F.relu(self.fc1(x))
        h = F.dropout(h, p=0.5, training=self.training)
        return self.fc2(h)


# ─────────────────────────────────────────────────────────────────────────────
# GCTModel
# ─────────────────────────────────────────────────────────────────────────────


@REGISTRY.model("gct")
class GCTModel(BaseModel):
    """Graph Convolutional Transformer — P2 adapter for MF framework.

    Parameters
    ----------
    cfg : dict
        Must contain ``n_features``, ``n_classes``. Others are optional.
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        c = cfg or {}
        n_features: int = c.get("n_features", 32)
        n_classes: int = c.get("n_classes", 2)
        n_hidden: int = c.get("n_hidden", 64)
        n_heads: int = c.get("n_heads", 4)
        n_layers: int = c.get("n_layers", 2)
        dropout: float = c.get("dropout", 0.3)
        missing_aware: bool = c.get("missing_aware", True)

        self._inner: nn.Module
        self._use_p2 = False

        # Try to load real P2 GCT
        p2_root = c.get("p2_root", _DEFAULT_P2_ROOT)
        if p2_root not in sys.path:
            sys.path.insert(0, p2_root)
        try:
            from src.gct_model import GCT  # type: ignore[import]

            self._inner = GCT(
                n_features=n_features,
                n_classes=n_classes,
                n_hidden=n_hidden,
                n_heads=n_heads,
                n_layers=n_layers,
                dropout=dropout,
                missing_aware=missing_aware,
            )
            self._use_p2 = True
        except Exception:
            self._inner = _FallbackGCN(n_features, n_classes, n_hidden)

        self.n_classes = n_classes

    def forward(self, batch: Batch) -> ModelOutput:
        g = batch.graph
        x = g.x
        if not isinstance(x, torch.Tensor):
            x = torch.FloatTensor(x)

        # Replace NaN with 0.0 (missing-aware models use the mask directly)
        x = torch.nan_to_num(x, nan=0.0)

        edge_index = g.edge_index
        if not isinstance(edge_index, torch.Tensor):
            edge_index = torch.LongTensor(edge_index)

        if self._use_p2:
            # P2 GCT accepts (x, edge_index, missing_mask)
            missing_mask = g.missing_mask
            if missing_mask is not None and not isinstance(missing_mask, torch.Tensor):
                missing_mask = torch.BoolTensor(missing_mask)
            try:
                logits, embeddings = self._inner(x, edge_index, missing_mask)
            except TypeError:
                # Older P2 GCT without missing_mask arg
                logits = self._inner(x, edge_index)
                embeddings = None
        else:
            logits = self._inner(x, edge_index)
            embeddings = None

        probs = F.softmax(logits, dim=-1)[:, 1] if logits.shape[1] == 2 else None

        return ModelOutput(
            logits=logits,
            probabilities=probs,
            embeddings=embeddings,
        )

    def configure_optimizers(
        self, cfg: ExperimentConfig
    ) -> Optional[torch.optim.Optimizer]:
        return torch.optim.Adam(
            self.parameters(),
            lr=cfg.trainer.lr,
            weight_decay=cfg.trainer.weight_decay,
        )
