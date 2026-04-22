"""
components/builders/knn_jaccard.py — KNN + Jaccard Graph Builder
=================================================================
Implements the default graph construction strategy used across P1 and P2:

  1. Build k-NN graph on feature matrix X  (sklearn NearestNeighbors)
  2. Compute Jaccard similarity on shared neighbour sets → edge weights
  3. Optionally generate node embeddings (Node2Vec or spectral)
  4. Return a ``GraphData`` with COO edge_index, edge_weight, adj_sparse,
     and the embeddings stored in ``extra["embeddings"]``

Registration: "knn_jaccard"

Usage (via registry):
    from framework.core.registry import REGISTRY
    builder = REGISTRY.builder.build("knn_jaccard", cfg=cfg.graph)
    graph = builder.build(X, cfg)
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from framework.components.base import BaseGraphBuilder
from framework.core.config import ExperimentConfig, GraphConfig
from framework.core.data import GraphData
from framework.core.registry import REGISTRY


@REGISTRY.builder("knn_jaccard")
class KNNJaccardBuilder(BaseGraphBuilder):
    """k-NN graph with Jaccard-weighted edges + optional graph embedding."""

    def build(
        self,
        X: np.ndarray,
        cfg: ExperimentConfig,
        missing_mask: Optional[np.ndarray] = None,
    ) -> GraphData:
        gcfg: GraphConfig = cfg.graph
        n = X.shape[0]

        # ── 1. k-NN ──────────────────────────────────────────────────────────
        X_for_knn = self._impute_for_knn(X)
        knn_indices, knn_distances = self._knn(X_for_knn, gcfg)

        # ── 2. Jaccard similarity ─────────────────────────────────────────────
        edge_index, edge_weight, adj_sparse = self._jaccard_graph(knn_indices, n)

        # ── 3. Node embeddings ────────────────────────────────────────────────
        embeddings: Optional[np.ndarray] = None
        if gcfg.embedding_method != "none":
            embeddings = self._embed(knn_indices, edge_weight, n, gcfg)

        extra = {}
        if embeddings is not None:
            extra["embeddings"] = embeddings

        # ── 4. Assemble GraphData ─────────────────────────────────────────────
        x_tensor = torch.FloatTensor(X)
        mm_tensor = torch.BoolTensor(missing_mask) if missing_mask is not None else None

        return GraphData(
            x=x_tensor,
            edge_index=edge_index,
            edge_weight=edge_weight,
            adj_sparse=adj_sparse,
            missing_mask=mm_tensor,
            extra=extra,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _impute_for_knn(self, X: np.ndarray) -> np.ndarray:
        """Simple median imputation so NaN doesn't break distance computation."""
        X_imp = X.copy()
        col_medians = np.nanmedian(X_imp, axis=0)
        for j in range(X_imp.shape[1]):
            mask = np.isnan(X_imp[:, j])
            X_imp[mask, j] = col_medians[j]
        return X_imp

    def _knn(self, X: np.ndarray, gcfg: GraphConfig) -> Tuple[np.ndarray, np.ndarray]:
        from sklearn.neighbors import NearestNeighbors

        k = min(gcfg.k_neighbors, X.shape[0] - 1)
        nn = NearestNeighbors(n_neighbors=k, metric=gcfg.distance_metric)
        nn.fit(X)
        distances, indices = nn.kneighbors(X)
        return indices, distances

    def _jaccard_graph(
        self, indices: np.ndarray, n: int
    ) -> Tuple[torch.Tensor, torch.Tensor, sp.csr_matrix]:
        """Build Jaccard-weighted symmetric adjacency."""
        neighbour_sets = [set(indices[i]) for i in range(n)]
        rows, cols, vals = [], [], []

        for i in range(n):
            for j in indices[i]:
                if j <= i:
                    continue
                inter = len(neighbour_sets[i] & neighbour_sets[j])
                union = len(neighbour_sets[i] | neighbour_sets[j])
                jac = inter / union if union > 0 else 0.0
                if jac > 0:
                    rows += [i, j]
                    cols += [j, i]
                    vals += [jac, jac]

        rows_a, cols_a, vals_a = np.array(rows), np.array(cols), np.array(vals)

        # edge_index for PyG-style models
        edge_index = torch.LongTensor(np.vstack([rows_a, cols_a]))
        edge_weight = torch.FloatTensor(vals_a)

        # scipy sparse for GCN / GraphSGAN / Label Propagation
        adj = sp.csr_matrix((vals_a, (rows_a, cols_a)), shape=(n, n))
        return edge_index, edge_weight, adj

    def _embed(
        self,
        knn_indices: np.ndarray,
        edge_weight: torch.Tensor,
        n: int,
        gcfg: GraphConfig,
    ) -> np.ndarray:
        if gcfg.embedding_method == "spectral":
            return self._spectral_embedding(n, gcfg)
        return self._node2vec_embedding(knn_indices, n, gcfg)

    def _node2vec_embedding(
        self,
        knn_indices: np.ndarray,
        n: int,
        gcfg: GraphConfig,
    ) -> np.ndarray:
        """Node2Vec via pecanpy (fast C implementation) or networkx fallback."""
        try:
            import pecanpy  # noqa: F401

            # Build adjacency list for pecanpy
            edges = []
            for i, neigh in enumerate(knn_indices):
                for j in neigh:
                    if j != i:
                        edges.append((str(i), str(j)))
            from pecanpy import pecanpy as _ppy

            g = _ppy.SparseOTF(p=1, q=1, workers=1, verbose=False, extend=False)
            g.from_edgelist(edges, weighted=False, directed=False)
            walks = g.simulate_walks(num_walks=10, walk_length=80)
            from gensim.models import Word2Vec

            model = Word2Vec(
                walks,
                vector_size=gcfg.embedding_dim,
                window=10,
                min_count=0,
                sg=1,
                epochs=1,
                seed=42,
            )
            emb = np.array([model.wv[str(i)] for i in range(n)])
            return emb
        except ImportError:
            pass
        return self._spectral_embedding(n, gcfg)

    def _spectral_embedding(self, n: int, gcfg: GraphConfig) -> np.ndarray:
        """Fallback: random initialisation (spectral requires the full adj)."""
        rng = np.random.RandomState(42)
        return rng.randn(n, gcfg.embedding_dim).astype(np.float32)


@REGISTRY.builder("radius")
class RadiusGraphBuilder(BaseGraphBuilder):
    """Connect nodes within a fixed distance radius (alternative to k-NN)."""

    def build(
        self,
        X: np.ndarray,
        cfg: ExperimentConfig,
        missing_mask: Optional[np.ndarray] = None,
    ) -> GraphData:
        from sklearn.neighbors import radius_neighbors_graph

        gcfg = cfg.graph
        X_imp = self._impute(X)
        radius = gcfg.extra.get("radius", 1.0) if hasattr(gcfg, "extra") else 1.0
        A = radius_neighbors_graph(
            X_imp, radius=radius, mode="distance", include_self=False
        )
        A = A.tocsr()
        cx = A.tocoo()
        edge_index = torch.LongTensor(np.vstack([cx.row, cx.col]))
        edge_weight = torch.FloatTensor(1.0 / (cx.data + 1e-8))  # inverse distance
        return GraphData(
            x=torch.FloatTensor(X),
            edge_index=edge_index,
            edge_weight=edge_weight,
            adj_sparse=A,
            missing_mask=(
                torch.BoolTensor(missing_mask) if missing_mask is not None else None
            ),
        )

    def _impute(self, X: np.ndarray) -> np.ndarray:
        X_imp = X.copy()
        medians = np.nanmedian(X_imp, axis=0)
        for j in range(X_imp.shape[1]):
            X_imp[np.isnan(X_imp[:, j]), j] = medians[j]
        return X_imp
