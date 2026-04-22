"""
methods/grape.py — GRAPE (Graph Neural Network for Imputation)
=============================================================
True bipartite GNN imputation (You et al. 2020, NeurIPS).
Pure-torch sparse implementation — no PyG dependency.

GRAPE frames imputation as a bipartite graph problem:
  Patient nodes  : 0 … N_total-1
  Feature nodes  : 0 … F-1  (separate embedding table h_f)
  Edges          : (patient_i, feature_j) for each OBSERVED entry

Two rounds of bipartite message passing learn patient and feature
node embeddings; missing values are decoded with a small linear
edge-predictor (concat → Linear → scalar).

Downstream LR classifier runs on the fully imputed feature matrix.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


@METHOD_REGISTRY.register("grape")
class GRAPEMethod(ClinicalMethod):
    """GRAPE: True bipartite GNN imputation + downstream LR classification.

    Reference: You et al. 2020, NeurIPS — "Handling Missing Data with
    Graph Representation Learning"
    """

    name = "grape"
    supports_missing = True
    requires_graph = True

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.hidden_dim = self.cfg.get("hidden_dim", 64)
        self.n_layers   = self.cfg.get("n_layers", 2)
        self.lr         = self.cfg.get("lr", 0.001)
        self.epochs     = self.cfg.get("epochs", 30)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test:  np.ndarray,
        y_test:  np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test:  Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        try:
            return self._run_grape(X_train, y_train, X_test, y_test, M_train, M_test)
        except Exception as e:
            from .mean_lr import MeanLRMethod
            result = MeanLRMethod(self.cfg).fit_predict(
                X_train, y_train, X_test, y_test, M_train, M_test
            )
            result["_grape_fallback"] = str(e)
            return result

    def _run_grape(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test:  np.ndarray,
        y_test:  np.ndarray,
        M_train: Optional[np.ndarray],
        M_test:  Optional[np.ndarray],
    ) -> Dict[str, float]:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        # Prevent OpenMP/PyTorch thread-pool deadlock on macOS
        torch.set_num_threads(1)

        labelled_mask = y_train != -1
        if labelled_mask.sum() < 2:
            return {"auroc": 0.5, "auprc": 0.5}

        N_tr, Fd = X_train.shape
        N_te     = X_test.shape[0]
        N_total  = N_tr + N_te

        # ── Normalise features ─────────────────────────────────────────────
        col_means = np.nanmean(X_train, axis=0)
        col_stds  = np.nanstd(X_train,  axis=0) + 1e-8
        col_means = np.where(np.isnan(col_means), 0.0, col_means)

        X_tr_norm = np.nan_to_num(
            (X_train - col_means) / col_stds, nan=0.0
        ).astype(np.float32)
        X_te_norm = np.nan_to_num(
            (X_test  - col_means) / col_stds, nan=0.0
        ).astype(np.float32)

        M_tr = (M_train if M_train is not None else ~np.isnan(X_train)).astype(bool)
        M_te = (M_test  if M_test  is not None else ~np.isnan(X_test )).astype(bool)

        X_all = np.vstack([X_tr_norm, X_te_norm])   # (N_total, F)
        M_all = np.vstack([M_tr, M_te])              # (N_total, F)

        # ── Build bipartite sparse adjacency ──────────────────────────────
        # adj_fp : (N_total, Fd)  — patient ← feature  (D_p^{-1} A)
        # adj_pf : (Fd, N_total)  — feature ← patient  (D_f^{-1} A^T)
        obs_i, obs_j = np.where(M_all)
        if len(obs_i) == 0:
            return {"auroc": 0.5, "auprc": 0.5}

        deg_p   = np.maximum(np.bincount(obs_i, minlength=N_total).astype(np.float32), 1.0)
        deg_f   = np.maximum(np.bincount(obs_j, minlength=Fd     ).astype(np.float32), 1.0)
        norm_fp = (1.0 / deg_p[obs_i]).astype(np.float32)
        norm_pf = (1.0 / deg_f[obs_j]).astype(np.float32)

        idx_fp = torch.LongTensor(np.vstack([obs_i, obs_j]))
        idx_pf = torch.LongTensor(np.vstack([obs_j, obs_i]))

        adj_fp = torch.sparse_coo_tensor(
            idx_fp, torch.FloatTensor(norm_fp), (N_total, Fd)
        ).coalesce()
        adj_pf = torch.sparse_coo_tensor(
            idx_pf, torch.FloatTensor(norm_pf), (Fd, N_total)
        ).coalesce()

        X_all_t    = torch.FloatTensor(X_all)
        obs_i_t    = torch.LongTensor(obs_i)
        obs_j_t    = torch.LongTensor(obs_j)
        obs_vals_t = X_all_t[obs_i_t, obs_j_t]   # ground-truth edge values

        # ── Bipartite GNN model ────────────────────────────────────────────
        hidden_dim = self.hidden_dim
        n_layers   = self.n_layers

        class _BipartiteGNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.patient_proj = nn.Linear(Fd, hidden_dim)
                self.feature_emb  = nn.Parameter(torch.randn(Fd, hidden_dim) * 0.1)
                # Bipartite message-passing weights, one set per layer
                self.W_fp = nn.ModuleList(
                    [nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)]
                )
                self.W_pf = nn.ModuleList(
                    [nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)]
                )
                # Edge predictor: concat(h_p, h_f) → scalar value
                self.edge_pred = nn.Linear(2 * hidden_dim, 1)

            def forward(self, X_init, adj_fp, adj_pf):
                h_p = F.relu(self.patient_proj(X_init))  # (N, H)
                h_f = self.feature_emb                    # (F, H)

                for w_fp, w_pf in zip(self.W_fp, self.W_pf):
                    # Synchronous updates — both use embeddings from previous layer
                    h_p_new = F.relu(w_fp(torch.sparse.mm(adj_fp, h_f)) + h_p)
                    h_f_new = F.relu(w_pf(torch.sparse.mm(adj_pf, h_p)) + h_f)
                    h_p, h_f = h_p_new, h_f_new

                return h_p, h_f

            def predict_edges(self, h_p, h_f, p_idx, f_idx):
                edge_in = torch.cat([h_p[p_idx], h_f[f_idx]], dim=-1)  # (E, 2H)
                return self.edge_pred(edge_in).squeeze(-1)              # (E,)

        model     = _BipartiteGNN()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-4)

        # ── Train: minimise MSE on observed edge values ────────────────────
        model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            h_p, h_f  = model(X_all_t, adj_fp, adj_pf)
            pred_vals = model.predict_edges(h_p, h_f, obs_i_t, obs_j_t)
            loss      = F.mse_loss(pred_vals, obs_vals_t)
            loss.backward()
            optimizer.step()

        # ── Impute missing entries ─────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            h_p, h_f = model(X_all_t, adj_fp, adj_pf)

        imputed = X_all.copy()
        miss_i, miss_j = np.where(~M_all)
        if len(miss_i) > 0:
            with torch.no_grad():
                pred = model.predict_edges(
                    h_p, h_f,
                    torch.LongTensor(miss_i),
                    torch.LongTensor(miss_j),
                )
            imputed[miss_i, miss_j] = pred.numpy().astype(np.float32)

        # ── Downstream LR classification ───────────────────────────────────
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        X_tr_imp = imputed[:N_tr][labelled_mask]
        y_tr_lab = y_train[labelled_mask]
        X_te_imp = imputed[N_tr:]

        n_classes = len(np.unique(y_tr_lab))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5}

        scaler  = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr_imp)
        X_te_sc = scaler.transform(X_te_imp)

        clf = LogisticRegression(max_iter=500, random_state=42, C=1.0)
        clf.fit(X_tr_sc, y_tr_lab)
        y_proba = clf.predict_proba(X_te_sc)
        return self._compute_metrics(y_test, y_proba)
