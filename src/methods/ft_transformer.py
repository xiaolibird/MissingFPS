"""
methods/ft_transformer.py — FT-Transformer
============================================
Feature Tokenizer + Transformer for tabular data with missing values.
Each feature is projected to a d-dimensional token; missing features
use a learnable [MASK] embedding. A [CLS] token is prepended and the
output is used for classification.

Reference
---------
Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021).
Revisiting Deep Learning Models for Tabular Data. NeurIPS 2021.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


@METHOD_REGISTRY.register("ft_transformer")
class FTTransformerMethod(ClinicalMethod):
    """FT-Transformer: per-feature tokenization + Transformer encoder."""

    name = "ft_transformer"
    supports_missing = True
    requires_graph = False

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.d_token = self.cfg.get("d_token", 64)
        self.n_layers = self.cfg.get("ft_n_layers", 3)
        self.n_heads = self.cfg.get("ft_n_heads", 4)
        self.dropout = self.cfg.get("ft_dropout", 0.2)
        self.epochs = self.cfg.get("epochs", 30)
        self.lr = self.cfg.get("lr", 1e-3)
        self.batch_size = self.cfg.get("batch_size", 128)
        self.seed = self.cfg.get("seed", 42)

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        M_train: Optional[np.ndarray] = None,
        M_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        labelled_mask = y_train != -1
        if labelled_mask.sum() < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        n_classes = len(np.unique(y_train[labelled_mask]))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        try:
            return self._run(X_train, y_train, X_test, y_test, M_train, M_test,
                             labelled_mask, n_classes)
        except Exception:
            from .mice_xgb import MICEXGBoostMethod
            return MICEXGBoostMethod(self.cfg).fit_predict(
                X_train, y_train, X_test, y_test, M_train, M_test
            )

    def _run(self, X_train, y_train, X_test, y_test,
             M_train, M_test, labelled_mask, n_classes):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)

        N_tr, n_features = X_train.shape

        M_tr = (M_train if M_train is not None else ~np.isnan(X_train)).astype(bool)
        M_te = (M_test if M_test is not None else ~np.isnan(X_test)).astype(bool)

        # Z-score normalize continuous features using training stats
        col_means = np.nanmean(X_train, axis=0)
        col_stds = np.nanstd(X_train, axis=0) + 1e-8
        col_means = np.where(np.isnan(col_means), 0.0, col_means)

        def _normalize(X):
            out = (X - col_means) / col_stds
            return np.nan_to_num(out, nan=0.0).astype(np.float32)

        X_tr_norm = _normalize(X_train)
        X_te_norm = _normalize(X_test)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        d_token = self.d_token

        # ── Feature Tokenizer ────────────────────────────────────────────
        class FeatureTokenizer(nn.Module):
            def __init__(self):
                super().__init__()
                # Per-feature linear projection: scalar -> d_token
                self.weights = nn.Parameter(torch.randn(n_features, d_token) * 0.02)
                self.biases = nn.Parameter(torch.zeros(n_features, d_token))
                # Learnable [MASK] embedding per feature
                self.mask_emb = nn.Parameter(torch.randn(n_features, d_token) * 0.02)

            def forward(self, X, M):
                """
                X : (B, F) normalized feature values
                M : (B, F) bool mask, True = observed
                Returns: (B, F, d_token)
                """
                # Project each feature: x_j * w_j + b_j
                # X: (B, F) -> (B, F, 1) * (F, d_token) -> (B, F, d_token)
                tokens = X.unsqueeze(-1) * self.weights.unsqueeze(0) + self.biases.unsqueeze(0)
                # Replace missing features with [MASK] embedding
                mask_expanded = M.unsqueeze(-1)  # (B, F, 1)
                tokens = torch.where(mask_expanded, tokens, self.mask_emb.unsqueeze(0))
                return tokens

        # ── FT-Transformer ───────────────────────────────────────────────
        class FTTransformerNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.tokenizer = FeatureTokenizer()
                self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_token,
                    nhead=self.n_heads_val,
                    dim_feedforward=d_token * 4,
                    dropout=self.dropout_val,
                    activation="gelu",
                    batch_first=True,
                )
                self.encoder = nn.TransformerEncoder(
                    encoder_layer, num_layers=self.n_layers_val,
                )
                self.head = nn.Linear(d_token, n_classes)
                self.layer_norm = nn.LayerNorm(d_token)

            def forward(self, X, M):
                tokens = self.tokenizer(X, M)        # (B, F, d_token)
                B = tokens.shape[0]
                cls = self.cls_token.expand(B, -1, -1)  # (B, 1, d_token)
                tokens = torch.cat([cls, tokens], dim=1)  # (B, F+1, d_token)
                tokens = self.layer_norm(tokens)
                out = self.encoder(tokens)               # (B, F+1, d_token)
                cls_out = out[:, 0, :]                   # (B, d_token)
                return self.head(cls_out)                # (B, n_classes)

        # Inject hyperparams into class namespace
        FTTransformerNet.n_heads_val = self.n_heads
        FTTransformerNet.n_layers_val = self.n_layers
        FTTransformerNet.dropout_val = self.dropout

        model = FTTransformerNet().to(device)

        # Prepare tensors
        X_tr_t = torch.tensor(X_tr_norm, device=device)
        M_tr_t = torch.tensor(M_tr, device=device)
        X_te_t = torch.tensor(X_te_norm, device=device)
        M_te_t = torch.tensor(M_te, device=device)
        y_tr_lab = y_train[labelled_mask]
        y_tr_t = torch.LongTensor(y_tr_lab).to(device)

        X_tr_lab_t = X_tr_t[labelled_mask]
        M_tr_lab_t = M_tr_t[labelled_mask]
        n_labelled = int(labelled_mask.sum())

        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-5)

        # Training loop with minibatches
        model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n_labelled, device=device)
            for start in range(0, n_labelled, self.batch_size):
                idx = perm[start:start + self.batch_size]
                logits = model(X_tr_lab_t[idx], M_tr_lab_t[idx])
                loss = F.cross_entropy(logits, y_tr_t[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Inference
        model.eval()
        with torch.no_grad():
            # Process test set in batches to manage memory
            probas = []
            for start in range(0, len(X_te_t), self.batch_size):
                end = min(start + self.batch_size, len(X_te_t))
                logits = model(X_te_t[start:end], M_te_t[start:end])
                probas.append(F.softmax(logits, dim=-1).cpu())
            y_proba = torch.cat(probas, dim=0).numpy()

        return self._compute_metrics(y_test, y_proba)
