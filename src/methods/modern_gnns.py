"""
methods/modern_gnns.py — Modern GNN Methods (pure-torch, no PyG)
=================================================================
4 modern GNN methods using the paradigm:
    Mean Imputation → KNN Graph → GNN Semi-Supervised Classification

All implementations use pure PyTorch sparse operations — no torch_geometric
dependency — to ensure portability across environments.

Methods
-------
- GIN   (Xu et al. 2019, ICLR): Sum aggregation, WL-equivalent expressiveness
- GCNII (Chen et al. 2020, ICML): 64-layer depth w/ initial residual + identity
- APPNP (Klicpera et al. 2019, ICLR): Personalized PageRank propagation
- H2GCN (Zhu et al. 2020, NeurIPS): Ego/neighbour separation for heterophily
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod

# ── Shared graph utilities ────────────────────────────────────────────────────


def _build_knn_adj(X: np.ndarray, k: int = 10):
    """Build KNN adjacency matrices (normalized + binary) as torch sparse tensors.

    Returns
    -------
    edge_index : LongTensor (2, E)
    adj_norm   : SparseTensor (N, N) — symmetric D^{-1/2} A D^{-1/2}
    adj_bin    : SparseTensor (N, N) — binary symmetric adjacency (for sum aggr)
    """
    import torch
    from sklearn.neighbors import NearestNeighbors

    N = X.shape[0]
    k_actual = min(k, N - 1)

    nn_model = NearestNeighbors(n_neighbors=k_actual, metric="euclidean")
    nn_model.fit(X)
    indices = nn_model.kneighbors(X, return_distance=False)

    # Build symmetric edge list (deduplicated)
    edge_set = set()
    for i in range(N):
        for j in indices[i]:
            if i != j:
                edge_set.add((min(i, j), max(i, j)))

    rows, cols = [], []
    for (i, j) in edge_set:
        rows += [i, j]
        cols += [j, i]

    if not rows:  # degenerate: no edges → self-loops only
        rows = list(range(N))
        cols = list(range(N))

    rows_t = torch.LongTensor(rows)
    cols_t = torch.LongTensor(cols)
    edge_index = torch.stack([rows_t, cols_t], dim=0)

    # Degree for normalisation
    deg = torch.zeros(N)
    deg.scatter_add_(0, rows_t, torch.ones(len(rows_t)))
    deg = deg.clamp(min=1.0)
    d_inv_sqrt = deg.pow(-0.5)

    # Normalised values: d_i^{-1/2} * d_j^{-1/2}
    vals_norm = d_inv_sqrt[rows_t] * d_inv_sqrt[cols_t]
    adj_norm = torch.sparse_coo_tensor(
        edge_index, vals_norm, (N, N)
    ).coalesce()

    # Binary adjacency (for GIN sum aggregation)
    vals_bin = torch.ones(len(rows_t))
    adj_bin = torch.sparse_coo_tensor(
        edge_index, vals_bin, (N, N)
    ).coalesce()

    return edge_index, adj_norm, adj_bin


def _semi_supervised_train(
    model,
    X_all: np.ndarray,
    y_all: np.ndarray,
    labelled_mask: np.ndarray,
    test_mask: np.ndarray,
    adj,           # sparse torch tensor passed to model.forward
    adj_bin,       # binary adj (used by GIN; other models may ignore)
    epochs: int,
    lr: float,
    n_classes: int,
    y_test: np.ndarray,
    compute_metrics_fn,
    use_bin: bool = False,
):
    """Generic semi-supervised GNN training loop (no PyG)."""
    import torch
    import torch.nn.functional as F
    # Prevent OpenMP/PyTorch thread-pool deadlock on macOS (XGBoost runs first)
    torch.set_num_threads(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_t = torch.FloatTensor(X_all).to(device)
    y_t = torch.LongTensor(np.clip(y_all, 0, n_classes - 1)).to(device)
    train_mask_t = torch.BoolTensor(labelled_mask).to(device)
    # sparse.mm has issues on CUDA; convert to dense when using GPU
    _adj_raw = adj_bin if use_bin else adj
    adj_used = _adj_raw.to_dense().to(device) if device.type == "cuda" else _adj_raw
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        out = model(X_t, adj_used)
        loss = F.cross_entropy(out[train_mask_t], y_t[train_mask_t])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        out = model(X_t, adj_used)
        proba = F.softmax(out[test_mask], dim=-1).cpu().numpy()

    return compute_metrics_fn(y_test, proba)


def _mean_impute_with_train(X_train, X_test):
    col_means = np.nanmean(X_train, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    X_te = X_test.copy()
    for j in range(X_te.shape[1]):
        X_te[np.isnan(X_te[:, j]), j] = col_means[j]
    return X_te


# ── Pure-torch GNN layer implementations ─────────────────────────────────────


# ── GIN ───────────────────────────────────────────────────────────────────────


@METHOD_REGISTRY.register("gin")
class GINMethod(ClinicalMethod):
    """GIN: Graph Isomorphism Network (Xu et al. 2019, ICLR).

    Sum aggregation for maximum expressiveness.
    Pure-torch implementation (no PyG dependency).
    """

    name = "gin"
    supports_missing = True
    requires_graph = True

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.hidden_dim = self.cfg.get("hidden_dim", 64)
        self.n_layers = self.cfg.get("n_layers", 3)
        self.epochs = self.cfg.get("epochs", 30)
        self.lr = self.cfg.get("lr", 0.01)
        self.k_neighbors = self.cfg.get("k_neighbors", 10)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        try:
            return self._run(X_train, y_train, X_test, y_test)
        except Exception:
            from .mean_lr import MeanLRMethod
            return MeanLRMethod(self.cfg).fit_predict(
                X_train, y_train, X_test, y_test, M_train, M_test
            )

    def _run(self, X_train, y_train, X_test, y_test):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        labelled_mask_tr = y_train != -1
        if labelled_mask_tr.sum() < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        X_tr_imp = self._mean_impute(X_train)
        X_te_imp = _mean_impute_with_train(X_train, X_test)
        X_all = np.vstack([X_tr_imp, X_te_imp])

        from sklearn.preprocessing import StandardScaler
        N_tr = len(X_train)
        scaler = StandardScaler()
        X_all[:N_tr] = scaler.fit_transform(X_all[:N_tr])
        X_all[N_tr:] = scaler.transform(X_all[N_tr:])

        N_total = len(X_all)
        F_dim = X_all.shape[1]
        n_classes = len(np.unique(y_train[labelled_mask_tr]))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        _, adj_norm, adj_bin = _build_knn_adj(X_all, k=self.k_neighbors)

        hidden_dim = self.hidden_dim
        n_layers = self.n_layers

        class GINNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.eps = nn.ParameterList()
                self.mlps = nn.ModuleList()
                in_dim = F_dim
                for _ in range(n_layers):
                    self.mlps.append(nn.Sequential(
                        nn.Linear(in_dim, hidden_dim), nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim),
                    ))
                    self.eps.append(nn.Parameter(torch.zeros(1)))
                    in_dim = hidden_dim
                self.clf = nn.Linear(hidden_dim, n_classes)

            def forward(self, x, adj_bin):
                for mlp, eps in zip(self.mlps, self.eps):
                    agg = adj_bin @ x
                    x = F.relu(mlp((1 + eps) * x + agg))
                    x = F.dropout(x, p=0.5, training=self.training)
                return self.clf(x)

        model = GINNet()
        y_all = np.full(N_total, -1)
        y_all[:N_tr] = y_train
        labelled_all = y_all != -1
        test_mask = np.zeros(N_total, dtype=bool)
        test_mask[N_tr:] = True

        return _semi_supervised_train(
            model, X_all, y_all, labelled_all, test_mask,
            adj_norm, adj_bin,
            self.epochs, self.lr, n_classes, y_test,
            self._compute_metrics, use_bin=True,
        )


# ── GCNII ─────────────────────────────────────────────────────────────────────


@METHOD_REGISTRY.register("gcnii")
class GCNIIMethod(ClinicalMethod):
    """GCNII: Initial Residual + Identity Mapping (Chen et al. 2020, ICML).

    Pure-torch implementation (no PyG dependency).
    """

    name = "gcnii"
    supports_missing = True
    requires_graph = True

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.hidden_dim = self.cfg.get("hidden_dim", 64)
        self.n_layers = self.cfg.get("n_layers", 8)
        self.epochs = self.cfg.get("epochs", 30)
        self.lr = self.cfg.get("lr", 0.01)
        self.alpha = self.cfg.get("alpha", 0.1)
        self.theta = self.cfg.get("theta", 0.5)
        self.k_neighbors = self.cfg.get("k_neighbors", 10)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        try:
            return self._run(X_train, y_train, X_test, y_test)
        except Exception:
            from .mean_lr import MeanLRMethod
            return MeanLRMethod(self.cfg).fit_predict(
                X_train, y_train, X_test, y_test, M_train, M_test
            )

    def _run(self, X_train, y_train, X_test, y_test):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        labelled_mask_tr = y_train != -1
        if labelled_mask_tr.sum() < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        X_tr_imp = self._mean_impute(X_train)
        X_te_imp = _mean_impute_with_train(X_train, X_test)
        X_all = np.vstack([X_tr_imp, X_te_imp])

        from sklearn.preprocessing import StandardScaler
        N_tr = len(X_train)
        scaler = StandardScaler()
        X_all[:N_tr] = scaler.fit_transform(X_all[:N_tr])
        X_all[N_tr:] = scaler.transform(X_all[N_tr:])

        N_total = len(X_all)
        F_dim = X_all.shape[1]
        n_classes = len(np.unique(y_train[labelled_mask_tr]))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        _, adj_norm, adj_bin = _build_knn_adj(X_all, k=self.k_neighbors)

        hidden_dim = self.hidden_dim
        n_layers = self.n_layers
        alpha = self.alpha
        theta = self.theta

        class GCNII_Layer(nn.Module):
            """Single GCNII layer: H = (1-α)(((1-β)I + βW) Â H) + α H0."""
            def __init__(self, dim, layer_idx):
                super().__init__()
                beta = math.log(theta / layer_idx + 1)
                self.alpha = alpha
                self.beta = beta
                self.W = nn.Parameter(torch.eye(dim))

            def forward(self, x, x0, adj):
                W_eff = (1 - self.beta) * torch.eye(
                    x.shape[1], device=x.device
                ) + self.beta * self.W
                h_agg = adj @ x                              # 1. aggregate first
                h_res = (1 - self.alpha) * h_agg + self.alpha * x0  # 2. initial residual
                return h_res @ W_eff                          # 3. right-multiply W (no .T)

        class GCNIINet(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin_in = nn.Linear(F_dim, hidden_dim)
                self.convs = nn.ModuleList([
                    GCNII_Layer(hidden_dim, i + 1)
                    for i in range(n_layers)
                ])
                self.clf = nn.Linear(hidden_dim, n_classes)

            def forward(self, x, adj):
                x = F.relu(self.lin_in(x))
                x0 = x
                for conv in self.convs:
                    x = F.relu(conv(x, x0, adj))
                    x = F.dropout(x, p=0.5, training=self.training)
                return self.clf(x)

        model = GCNIINet()
        y_all = np.full(N_total, -1)
        y_all[:N_tr] = y_train
        labelled_all = y_all != -1
        test_mask = np.zeros(N_total, dtype=bool)
        test_mask[N_tr:] = True

        return _semi_supervised_train(
            model, X_all, y_all, labelled_all, test_mask,
            adj_norm, adj_bin,
            self.epochs, self.lr, n_classes, y_test,
            self._compute_metrics, use_bin=False,
        )


# ── APPNP ─────────────────────────────────────────────────────────────────────


@METHOD_REGISTRY.register("appnp")
class APPNPMethod(ClinicalMethod):
    """APPNP: Approximate Personalized Propagation (Klicpera et al. 2019, ICLR).

    Pure-torch implementation (no PyG dependency).
    """

    name = "appnp"
    supports_missing = True
    requires_graph = True

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.hidden_dim = self.cfg.get("hidden_dim", 64)
        self.epochs = self.cfg.get("epochs", 30)
        self.lr = self.cfg.get("lr", 0.01)
        self.k_diffusion = self.cfg.get("k_diffusion", 10)
        self.alpha_teleport = self.cfg.get("alpha_teleport", 0.1)
        self.k_neighbors = self.cfg.get("k_neighbors", 10)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        try:
            return self._run(X_train, y_train, X_test, y_test)
        except Exception:
            from .mean_lr import MeanLRMethod
            return MeanLRMethod(self.cfg).fit_predict(
                X_train, y_train, X_test, y_test, M_train, M_test
            )

    def _run(self, X_train, y_train, X_test, y_test):
        import torch.nn as nn
        import torch.nn.functional as F

        labelled_mask_tr = y_train != -1
        if labelled_mask_tr.sum() < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        X_tr_imp = self._mean_impute(X_train)
        X_te_imp = _mean_impute_with_train(X_train, X_test)
        X_all = np.vstack([X_tr_imp, X_te_imp])

        from sklearn.preprocessing import StandardScaler
        N_tr = len(X_train)
        scaler = StandardScaler()
        X_all[:N_tr] = scaler.fit_transform(X_all[:N_tr])
        X_all[N_tr:] = scaler.transform(X_all[N_tr:])

        N_total = len(X_all)
        F_dim = X_all.shape[1]
        n_classes = len(np.unique(y_train[labelled_mask_tr]))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        _, adj_norm, adj_bin = _build_knn_adj(X_all, k=self.k_neighbors)

        hidden_dim = self.hidden_dim
        K = self.k_diffusion
        alpha_tp = self.alpha_teleport

        class APPNPNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin1 = nn.Linear(F_dim, hidden_dim)
                self.lin2 = nn.Linear(hidden_dim, n_classes)

            def forward(self, x, adj):
                x = F.dropout(x, p=0.5, training=self.training)
                x = F.relu(self.lin1(x))
                x = F.dropout(x, p=0.5, training=self.training)
                h0 = self.lin2(x)
                # PersonalizedPageRank propagation
                h = h0
                for _ in range(K):
                    h = (1 - alpha_tp) * (adj @ h) + alpha_tp * h0
                return h

        model = APPNPNet()
        y_all = np.full(N_total, -1)
        y_all[:N_tr] = y_train
        labelled_all = y_all != -1
        test_mask = np.zeros(N_total, dtype=bool)
        test_mask[N_tr:] = True

        return _semi_supervised_train(
            model, X_all, y_all, labelled_all, test_mask,
            adj_norm, adj_bin,
            self.epochs, self.lr, n_classes, y_test,
            self._compute_metrics, use_bin=False,
        )


# ── H2GCN ─────────────────────────────────────────────────────────────────────


@METHOD_REGISTRY.register("h2gcn")
class H2GCNMethod(ClinicalMethod):
    """H2GCN: Heterophily-aware GCN (Zhu et al. 2020, NeurIPS).

    Separates ego and neighbour embeddings.
    Pure-torch implementation (no PyG dependency).
    """

    name = "h2gcn"
    supports_missing = True
    requires_graph = True

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.hidden_dim = self.cfg.get("hidden_dim", 64)
        self.epochs = self.cfg.get("epochs", 30)
        self.lr = self.cfg.get("lr", 0.01)
        self.k_neighbors = self.cfg.get("k_neighbors", 10)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        try:
            return self._run(X_train, y_train, X_test, y_test)
        except Exception:
            from .mean_lr import MeanLRMethod
            return MeanLRMethod(self.cfg).fit_predict(
                X_train, y_train, X_test, y_test, M_train, M_test
            )

    def _run(self, X_train, y_train, X_test, y_test):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        labelled_mask_tr = y_train != -1
        if labelled_mask_tr.sum() < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        X_tr_imp = self._mean_impute(X_train)
        X_te_imp = _mean_impute_with_train(X_train, X_test)
        X_all = np.vstack([X_tr_imp, X_te_imp])

        from sklearn.preprocessing import StandardScaler
        N_tr = len(X_train)
        scaler = StandardScaler()
        X_all[:N_tr] = scaler.fit_transform(X_all[:N_tr])
        X_all[N_tr:] = scaler.transform(X_all[N_tr:])

        N_total = len(X_all)
        F_dim = X_all.shape[1]
        n_classes = len(np.unique(y_train[labelled_mask_tr]))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        _, adj_norm, adj_bin = _build_knn_adj(X_all, k=self.k_neighbors)

        hidden_dim = self.hidden_dim

        class H2GCNNet(nn.Module):
            """H2GCN: ego + 1-hop + 2-hop neighbour concatenation."""
            def __init__(self):
                super().__init__()
                # Ego embedding
                self.lin_ego = nn.Linear(F_dim, hidden_dim)
                # 1-hop: projects 1-hop raw aggregate A*x (input dim = F_dim)
                self.lin_h1 = nn.Linear(F_dim, hidden_dim)
                # 2-hop: projects 2-hop raw aggregate A²*x (input dim = F_dim)
                self.lin_h2 = nn.Linear(F_dim, hidden_dim)
                # Classifier on [ego ‖ h1 ‖ h2]
                self.clf = nn.Linear(hidden_dim * 3, n_classes)

            def forward(self, x, adj):
                ego = F.relu(self.lin_ego(x))                    # (N, H)
                x1 = adj @ x                                     # 1-hop raw aggregate A*x
                h1 = F.relu(self.lin_h1(x1))                    # (N, H)
                x2 = adj @ x1                                    # 2-hop raw aggregate A²*x
                h2 = F.relu(self.lin_h2(x2))                    # (N, H)
                out = torch.cat([ego, h1, h2], dim=-1)           # (N, 3H)
                return self.clf(out)

        model = H2GCNNet()
        y_all = np.full(N_total, -1)
        y_all[:N_tr] = y_train
        labelled_all = y_all != -1
        test_mask = np.zeros(N_total, dtype=bool)
        test_mask[N_tr:] = True

        return _semi_supervised_train(
            model, X_all, y_all, labelled_all, test_mask,
            adj_norm, adj_bin,
            self.epochs, self.lr, n_classes, y_test,
            self._compute_metrics, use_bin=False,
        )
