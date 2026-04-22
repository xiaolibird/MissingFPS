"""
methods/saits_xgb.py — SAITS Attention Imputation + XGBoost
============================================================
Trains a self-attention network to reconstruct missing entries using
cross-feature attention, then uses the output to fill missing positions.
Imputed data is classified by XGBoost.

Reference
---------
Du, W. et al. (2023). SAITS: Self-Attention-based Imputation for Time Series.
Expert Systems with Applications, 219, 119619.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


class _SAITSImputer:
    """Self-Attention Imputation for missing value imputation.

    Architecture
    ------------
    Input: (batch, n_features, 1) -> input_proj -> (batch, n_features, d_model)
    + learnable positional embeddings
    2x attention blocks: MultiheadAttention(d_model, n_heads) + LayerNorm + FFN + residual
    Diagonal masking prevents feature from attending to itself.
    Output: output_proj -> (batch, n_features, 1) -> Sigmoid -> squeeze

    Training: ORT loss (observed-and-visible) + MIT loss (masked-in-training).
    """

    def __init__(
        self,
        n_layers: int = 2,
        d_model: int = 64,
        n_heads: int = 4,
        d_ffn: int = 128,
        epochs: int = 100,
        batch_size: int = 64,
        lr: float = 0.001,
        mit_weight: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ffn = d_ffn
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.mit_weight = mit_weight
        self.seed = seed
        self._model = None
        self._col_min: Optional[np.ndarray] = None
        self._col_range: Optional[np.ndarray] = None
        self._col_means: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "_SAITSImputer":
        """Fit SAITS on training data X (may contain NaN)."""
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            return self

        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        n, p = X.shape
        observed = ~np.isnan(X)

        # Column means for initial fill
        self._col_means = np.nanmean(X, axis=0)
        self._col_means = np.where(np.isnan(self._col_means), 0.0, self._col_means)

        # Min-max normalize to [0, 1]
        X_filled = X.copy()
        for j in range(p):
            X_filled[~observed[:, j], j] = self._col_means[j]

        self._col_min = X_filled.min(axis=0)
        self._col_range = X_filled.max(axis=0) - self._col_min
        self._col_range = np.where(self._col_range < 1e-8, 1.0, self._col_range)

        X_norm = ((X_filled - self._col_min) / self._col_range).astype(np.float32)
        obs_mask = observed.astype(np.float32)

        X_t = torch.tensor(X_norm)
        M_t = torch.tensor(obs_mask)

        # Build SAITS model
        model = _SAITSModel(p, self.n_layers, self.d_model, self.n_heads, self.d_ffn)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

        model.train()
        for _ in range(self.epochs):
            # Sample minibatch
            idx = np.random.randint(0, n, min(self.batch_size, n))
            x_mb = X_t[idx]                # (B, p)
            m_mb = M_t[idx]                # (B, p) observed mask

            # MIT: additionally mask ~20% of observed entries
            mit_mask = (torch.rand_like(x_mb) < 0.2) & (m_mb > 0.5)
            x_input = x_mb.clone()
            x_input[mit_mask] = 0.0

            # Forward
            x_recon = model(x_input)       # (B, p)

            # ORT loss: MSE on observed-and-visible positions (observed but not MIT-masked)
            ort_positions = (m_mb > 0.5) & (~mit_mask)
            ort_loss = ((x_recon - x_mb) ** 2 * ort_positions.float()).sum() / (ort_positions.float().sum() + 1e-8)

            # MIT loss: MSE on MIT-masked positions
            mit_loss = ((x_recon - x_mb) ** 2 * mit_mask.float()).sum() / (mit_mask.float().sum() + 1e-8)

            loss = ort_loss + self.mit_weight * mit_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        self._model = model
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Impute missing values using trained SAITS."""
        if self._model is None or self._col_means is None:
            return self._fallback_mean(X)

        try:
            import torch
        except ImportError:
            return self._fallback_mean(X)

        observed = ~np.isnan(X)
        X_filled = X.copy()
        for j in range(X_filled.shape[1]):
            X_filled[~observed[:, j], j] = self._col_means[j]

        X_norm = ((X_filled - self._col_min) / self._col_range).astype(np.float32)

        self._model.eval()
        with torch.no_grad():
            X_recon = self._model(torch.tensor(X_norm)).numpy()

        # Denormalize
        X_recon_denorm = X_recon * self._col_range + self._col_min

        # Replace missing positions with SAITS output, keep observed
        X_out = X.copy()
        X_out[~observed] = X_recon_denorm[~observed]
        return X_out

    @staticmethod
    def _fallback_mean(X: np.ndarray) -> np.ndarray:
        X_out = X.copy()
        col_means = np.nanmean(X_out, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        for j in range(X_out.shape[1]):
            X_out[np.isnan(X_out[:, j]), j] = col_means[j]
        return X_out


class _SAITSModel:
    """Wrapper that builds the SAITS PyTorch model on first call."""

    def __new__(cls, n_features, n_layers, d_model, n_heads, d_ffn):
        import torch
        import torch.nn as nn

        class SAITSNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_proj = nn.Linear(1, d_model)
                self.pos_embed = nn.Parameter(torch.randn(n_features, d_model) * 0.02)

                # Diagonal attention mask: prevent feature attending to itself
                attn_mask = torch.zeros(n_features, n_features)
                attn_mask.fill_diagonal_(float('-inf'))
                self.register_buffer('attn_mask', attn_mask)

                # Attention blocks
                self.attn_layers = nn.ModuleList()
                self.attn_norms = nn.ModuleList()
                self.ffn_layers = nn.ModuleList()
                self.ffn_norms = nn.ModuleList()
                for _ in range(n_layers):
                    self.attn_layers.append(
                        nn.MultiheadAttention(d_model, n_heads, batch_first=True)
                    )
                    self.attn_norms.append(nn.LayerNorm(d_model))
                    self.ffn_layers.append(nn.Sequential(
                        nn.Linear(d_model, d_ffn),
                        nn.ReLU(),
                        nn.Linear(d_ffn, d_model),
                    ))
                    self.ffn_norms.append(nn.LayerNorm(d_model))

                self.output_proj = nn.Sequential(
                    nn.Linear(d_model, 1),
                    nn.Sigmoid(),
                )

            def forward(self, x):
                # x: (B, n_features)
                B = x.shape[0]
                # (B, n_features, 1)
                h = x.unsqueeze(-1)
                # Project each feature scalar to d_model
                h = self.input_proj(h)          # (B, n_features, d_model)
                h = h + self.pos_embed          # add positional embeddings

                # Attention blocks
                for attn, norm1, ffn, norm2 in zip(
                    self.attn_layers, self.attn_norms,
                    self.ffn_layers, self.ffn_norms
                ):
                    # Self-attention with diagonal masking
                    h_attn, _ = attn(h, h, h, attn_mask=self.attn_mask)
                    h = norm1(h + h_attn)
                    # FFN with residual
                    h = norm2(h + ffn(h))

                # Output: (B, n_features, d_model) -> (B, n_features, 1) -> (B, n_features)
                out = self.output_proj(h).squeeze(-1)
                return out

        return SAITSNet()


@METHOD_REGISTRY.register("saits_xgb")
class SAITSXGBMethod(ClinicalMethod):
    """SAITS attention imputation + XGBoost classifier."""

    name = "saits_xgb"
    supports_missing = True
    requires_graph = False

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.saits_epochs = self.cfg.get("saits_epochs", 100)
        self.saits_d_model = self.cfg.get("saits_d_model", 64)
        self.saits_n_heads = self.cfg.get("saits_n_heads", 4)
        self.saits_d_ffn = self.cfg.get("saits_d_ffn", 128)
        self.saits_n_layers = self.cfg.get("saits_n_layers", 2)
        self.xgb_n_estimators = self.cfg.get("xgb_n_estimators", 100)
        self.xgb_max_depth = self.cfg.get("xgb_max_depth", 6)
        self.xgb_lr = self.cfg.get("xgb_lr", 0.1)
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

        y_tr_lab = y_train[labelled_mask]
        n_classes = len(np.unique(y_tr_lab))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        try:
            return self._run(X_train, y_train, X_test, y_test, labelled_mask)
        except Exception:
            # Fallback: mean impute + XGBoost
            X_tr_imp = self._mean_impute(X_train[labelled_mask])
            X_te_imp = self._mean_impute(X_test)
            return self._xgb_classify(X_tr_imp, y_tr_lab, X_te_imp, y_test)

    def _run(self, X_train, y_train, X_test, y_test, labelled_mask):
        imputer = _SAITSImputer(
            n_layers=self.saits_n_layers,
            d_model=self.saits_d_model,
            n_heads=self.saits_n_heads,
            d_ffn=self.saits_d_ffn,
            epochs=self.saits_epochs,
            batch_size=64,
            lr=0.001,
            seed=self.seed,
        )
        # Fit on full training data
        imputer.fit(X_train)
        X_tr_imp = imputer.transform(X_train)
        X_te_imp = imputer.transform(X_test)

        X_tr_lab = X_tr_imp[labelled_mask]
        y_tr_lab = y_train[labelled_mask]

        return self._xgb_classify(X_tr_lab, y_tr_lab, X_te_imp, y_test)

    def _xgb_classify(self, X_tr, y_tr, X_te, y_test):
        try:
            from xgboost import XGBClassifier
            clf = XGBClassifier(
                n_estimators=self.xgb_n_estimators,
                max_depth=self.xgb_max_depth,
                learning_rate=self.xgb_lr,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=self.seed,
                verbosity=0,
                n_jobs=1,
            )
        except ImportError:
            from sklearn.ensemble import GradientBoostingClassifier
            clf = GradientBoostingClassifier(
                n_estimators=self.xgb_n_estimators,
                max_depth=self.xgb_max_depth,
                learning_rate=self.xgb_lr,
                random_state=self.seed,
            )
        clf.fit(X_tr, y_tr)
        y_proba = clf.predict_proba(X_te)
        return self._compute_metrics(y_test, y_proba)
