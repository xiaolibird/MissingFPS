"""
components/models/gcn.py — GCN, GAT, GraphSAGE Model Adapters
================================================================
Wraps the GCN / GAT / GraphSAGE implementations from P1 (pipeline/methods.py)
as ``BaseModel`` subclasses that speak the framework's ``Batch → ModelOutput``
contract.

Each model:
  1. Converts the ``Batch`` to sparse torch adjacency + features
  2. Runs the message-passing layers
  3. Returns ``ModelOutput`` with logits, probabilities, and embeddings

Registration keys: "gcn", "gat", "graphsage"
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from framework.components.base import BaseModel
from framework.core.data import Batch, ModelOutput
from framework.core.registry import REGISTRY

# ─────────────────────────────────────────────────────────────────────────────
# Utility: adjacency helpers (same as P1 pipeline/methods.py)
# ─────────────────────────────────────────────────────────────────────────────


def _normalize_adj(adj: sp.spmatrix) -> sp.spmatrix:
    adj = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj.sum(1)).flatten()
    d_inv_sqrt = np.power(rowsum, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
    d_mat = sp.diags(d_inv_sqrt)
    return (d_mat @ adj @ d_mat).tocoo()


def _sparse_to_torch(coo: sp.spmatrix) -> torch.Tensor:
    coo = coo.tocoo()
    indices = torch.LongTensor(np.vstack([coo.row, coo.col]))
    values = torch.FloatTensor(coo.data)
    # NOTE: Always build sparse tensors on CPU — MPS doesn't support sparse ops
    return torch.sparse_coo_tensor(indices, values, coo.shape)


def _batch_to_adj_torch(batch: "Batch") -> torch.Tensor:
    """Build normalised sparse adjacency from batch.graph.adj_sparse.

    Always returns a CPU tensor — sparse torch ops (spmm) are not supported
    on MPS. Models must handle this by computing spmm on CPU then moving
    the dense result to the target device.
    """
    adj = batch.graph.adj_sparse
    if adj is None:
        # Build from edge_index / edge_weight on the fly
        n = batch.graph.n_nodes
        ei = batch.graph.edge_index.cpu().numpy()
        ew = (
            batch.graph.edge_weight.cpu().numpy()
            if batch.graph.edge_weight is not None
            else np.ones(ei.shape[1])
        )
        adj = sp.csr_matrix((ew, (ei[0], ei[1])), shape=(n, n))
    norm = _normalize_adj(adj)
    return _sparse_to_torch(norm)  # stays on CPU intentionally


# ─────────────────────────────────────────────────────────────────────────────
# GCN layers & model (identical logic to P1)
# ─────────────────────────────────────────────────────────────────────────────


class GCNLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        return torch.spmm(adj_norm, torch.mm(x, self.weight))


@REGISTRY.model("gcn")
class GCNModel(BaseModel):
    """2-layer GCN (Kipf & Welling, ICLR 2017)."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        n_hidden: int = 64,
        dropout: float = 0.5,
        **_: Any,
    ) -> None:
        super().__init__()
        self.gc1 = GCNLayer(n_features, n_hidden)
        self.gc2 = GCNLayer(n_hidden, n_classes)
        self.dropout = dropout
        self._adj_cache: Any = None

    def forward(self, batch: Batch) -> ModelOutput:
        # adj stays on CPU for sparse ops; dense x goes to target device
        adj_cpu = _batch_to_adj_torch(batch)  # always CPU
        x = (
            batch.graph.x
            if isinstance(batch.graph.x, torch.Tensor)
            else torch.FloatTensor(batch.graph.x)
        )
        device = x.device

        # GCNLayer: support(adj, x) — keep on CPU, move result to device
        x_cpu = x.cpu()
        h_cpu = F.relu(torch.spmm(adj_cpu, torch.mm(x_cpu, self.gc1.weight.cpu())))
        h = h_cpu.to(device)
        h = F.dropout(h, self.dropout, training=self.training)
        logits_cpu = torch.spmm(adj_cpu, torch.mm(h.cpu(), self.gc2.weight.cpu()))
        logits = logits_cpu.to(device)
        probs = F.softmax(logits, dim=-1)

        return ModelOutput(
            logits=logits,
            probabilities=probs[:, 1] if probs.shape[1] == 2 else probs,
            embeddings=h.detach(),
        )


# ─────────────────────────────────────────────────────────────────────────────
# GAT
# ─────────────────────────────────────────────────────────────────────────────


class GATLayer(nn.Module):
    def __init__(
        self,
        in_f: int,
        out_f: int,
        n_heads: int = 4,
        concat: bool = True,
        dropout: float = 0.6,
    ) -> None:
        super().__init__()
        self.n_heads, self.concat, self.dropout = n_heads, concat, dropout
        self.W = nn.Parameter(torch.empty(n_heads, in_f, out_f))
        self.a_src = nn.Parameter(torch.empty(n_heads, out_f, 1))
        self.a_dst = nn.Parameter(torch.empty(n_heads, out_f, 1))
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        adj_d = adj.to_dense()
        h = torch.einsum("nf,hfo->hno", x, self.W)
        attn = F.leaky_relu(
            torch.einsum("hno,hod->hnd", h, self.a_src).squeeze(-1).unsqueeze(2)
            + torch.einsum("hno,hod->hnd", h, self.a_dst).squeeze(-1).unsqueeze(1),
            0.2,
        )
        attn = attn.masked_fill((adj_d == 0).unsqueeze(0), float("-inf"))
        attn = F.dropout(F.softmax(attn, dim=-1), self.dropout, training=self.training)
        out = torch.bmm(attn, h)
        return (
            out.permute(1, 0, 2).reshape(x.shape[0], -1)
            if self.concat
            else out.mean(dim=0)
        )


@REGISTRY.model("gat")
class GATModel(BaseModel):
    """2-layer GAT (Veličković et al., ICLR 2018)."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        n_hidden: int = 16,
        n_heads: int = 4,
        dropout: float = 0.6,
        **_: Any,
    ) -> None:
        super().__init__()
        self.gat1 = GATLayer(
            n_features, n_hidden, n_heads=n_heads, concat=True, dropout=dropout
        )
        self.gat2 = GATLayer(
            n_hidden * n_heads, n_classes, n_heads=1, concat=False, dropout=dropout
        )
        self.dropout = dropout

    def forward(self, batch: Batch) -> ModelOutput:
        # GAT uses dense adjacency internally; convert sparse → dense on CPU
        adj_cpu = _batch_to_adj_torch(batch)
        adj_dense_cpu = adj_cpu.to_dense()
        x = (
            batch.graph.x
            if isinstance(batch.graph.x, torch.Tensor)
            else torch.FloatTensor(batch.graph.x)
        )
        device = x.device
        # Keep GAT computation on CPU where dense adj is available
        x_cpu, gat1_cpu, gat2_cpu = x.cpu(), self.gat1.cpu(), self.gat2.cpu()
        h_cpu = F.elu(gat1_cpu(x_cpu, adj_dense_cpu))
        h_cpu = F.dropout(h_cpu, self.dropout, training=self.training)
        logits_cpu = gat2_cpu(h_cpu, adj_dense_cpu)
        # Restore modules to device
        self.gat1.to(device)
        self.gat2.to(device)
        logits = logits_cpu.to(device)
        probs = F.softmax(logits, dim=-1)
        return ModelOutput(
            logits=logits,
            probabilities=probs[:, 1] if probs.shape[1] == 2 else probs,
            embeddings=h_cpu.detach().to(device),
        )


# ─────────────────────────────────────────────────────────────────────────────
# GraphSAGE
# ─────────────────────────────────────────────────────────────────────────────


class SAGELayer(nn.Module):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(2 * in_f, out_f))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        return torch.mm(torch.cat([x, torch.spmm(adj_norm, x)], dim=1), self.weight)


@REGISTRY.model("graphsage")
class GraphSAGEModel(BaseModel):
    """2-layer GraphSAGE (Hamilton et al., NeurIPS 2017)."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        n_hidden: int = 64,
        dropout: float = 0.5,
        **_: Any,
    ) -> None:
        super().__init__()
        self.sage1 = SAGELayer(n_features, n_hidden)
        self.sage2 = SAGELayer(n_hidden, n_classes)
        self.dropout = dropout

    def forward(self, batch: Batch) -> ModelOutput:
        adj_cpu = _batch_to_adj_torch(batch)  # stays CPU for spmm
        x = (
            batch.graph.x
            if isinstance(batch.graph.x, torch.Tensor)
            else torch.FloatTensor(batch.graph.x)
        )
        device = x.device
        # SAGELayer uses spmm — run on CPU
        x_cpu = x.cpu()
        w1_cpu = self.sage1.weight.cpu()
        neigh1 = torch.spmm(adj_cpu, x_cpu)
        h_cpu = F.relu(torch.mm(torch.cat([x_cpu, neigh1], dim=1), w1_cpu))
        h = h_cpu.to(device)
        h = F.dropout(h, self.dropout, training=self.training)
        h_cpu2 = h.cpu()
        w2_cpu = self.sage2.weight.cpu()
        neigh2 = torch.spmm(adj_cpu, h_cpu2)
        logits_cpu = torch.mm(torch.cat([h_cpu2, neigh2], dim=1), w2_cpu)
        logits = logits_cpu.to(device)
        probs = F.softmax(logits, dim=-1)
        return ModelOutput(
            logits=logits,
            probabilities=probs[:, 1] if probs.shape[1] == 2 else probs,
            embeddings=h.detach(),
        )
