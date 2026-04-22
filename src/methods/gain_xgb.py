"""
methods/gain_xgb.py — GAIN + XGBoost
=====================================
Generative Adversarial Imputation Networks (Yoon et al., ICML 2018)
followed by XGBoostClassifier.

Reference
---------
Yoon, J., Jordon, J., & van der Schaar, M. (2018). GAIN: Missing Data
Imputation using Generative Adversarial Nets. ICML 2018.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .registry import METHOD_REGISTRY, ClinicalMethod


class _GAINImputer:
    """Self-contained PyTorch GAIN implementation.

    Architecture
    ------------
    Generator G : [n_features*2 → 256 → 256 → n_features], ReLU + Sigmoid output
    Discriminator D : [n_features*2 → 256 → 256 → n_features], ReLU + Sigmoid output

    Training uses hint_rate=0.9 and reconstruction weight alpha=100.
    """

    def __init__(
        self,
        hint_rate: float = 0.9,
        alpha: float = 100.0,
        iters: int = 5000,
        batch_size: int = 128,
        lr: float = 0.001,
        seed: int = 42,
    ) -> None:
        self.hint_rate = hint_rate
        self.alpha = alpha
        self.iters = iters
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

        self._G = None
        self._D = None
        self._col_means: Optional[np.ndarray] = None
        self._col_stds: Optional[np.ndarray] = None
        self._n_features: int = 0

    def _build_net(self, in_dim: int, out_dim: int, torch):
        return torch.nn.Sequential(
            torch.nn.Linear(in_dim, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, out_dim),
            torch.nn.Sigmoid(),
        )

    def fit(self, X: np.ndarray) -> "_GAINImputer":
        """Fit GAIN on training data X (may contain NaN)."""
        try:
            import torch
        except ImportError:
            # No torch — will fall back to mean imputation in transform
            return self

        torch.set_num_threads(1)  # Fix: prevent OpenMP deadlock with parallel workers
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        n, p = X.shape
        self._n_features = p

        # Normalise: column-mean/std from observed values
        self._col_means = np.nanmean(X, axis=0)
        self._col_means = np.where(np.isnan(self._col_means), 0.0, self._col_means)
        self._col_stds = np.nanstd(X, axis=0)
        self._col_stds = np.where(self._col_stds < 1e-8, 1.0, self._col_stds)

        X_norm = (X - self._col_means) / self._col_stds
        # Observed mask (1 = observed, 0 = missing)
        M = (~np.isnan(X_norm)).astype(np.float32)
        # Replace NaN with 0 for tensor operations
        X_norm = np.nan_to_num(X_norm, nan=0.0).astype(np.float32)

        X_t = torch.tensor(X_norm)
        M_t = torch.tensor(M)

        G = self._build_net(p * 2, p, torch)
        D = self._build_net(p * 2, p, torch)

        opt_G = torch.optim.Adam(G.parameters(), lr=self.lr)
        opt_D = torch.optim.Adam(D.parameters(), lr=self.lr)

        bce = torch.nn.BCELoss(reduction="mean")

        for _ in range(self.iters):
            # Sample minibatch
            idx = np.random.randint(0, n, self.batch_size)
            x_mb = X_t[idx]
            m_mb = M_t[idx]

            # Random noise for missing positions
            z_mb = torch.rand_like(x_mb) * 0.01

            # Generator input: observed + noise at missing positions
            x_tilde = m_mb * x_mb + (1.0 - m_mb) * z_mb
            g_input = torch.cat([x_tilde, m_mb], dim=1)
            g_out = G(g_input)  # imputed values

            # Completed data
            x_hat = m_mb * x_mb + (1.0 - m_mb) * g_out

            # Hint vector: reveal hint_rate of mask
            b = (torch.rand_like(m_mb) < self.hint_rate).float()
            h_mb = b * m_mb + 0.5 * (1.0 - b)

            # Train Discriminator
            d_input = torch.cat([x_hat.detach(), h_mb], dim=1)
            d_prob = D(d_input)
            d_loss = bce(d_prob * m_mb + 1e-8, m_mb)

            opt_D.zero_grad()
            d_loss.backward()
            opt_D.step()

            # Train Generator
            d_input2 = torch.cat([x_hat, h_mb], dim=1)
            d_prob2 = D(d_input2)
            # Fool D on missing positions + reconstruction on observed
            g_loss_fool = bce(d_prob2 * (1.0 - m_mb) + 1e-8,
                              torch.ones_like(d_prob2) * (1.0 - m_mb))
            g_loss_rec = (((m_mb * x_mb - m_mb * g_out) ** 2).sum()
                          / (m_mb.sum() + 1e-8))
            g_loss = g_loss_fool + self.alpha * g_loss_rec

            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

        self._G = G
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Impute missing values in X using the trained generator."""
        if self._G is None or self._col_means is None:
            # Fallback: mean imputation
            X_out = X.copy()
            col_means = np.nanmean(X_out, axis=0)
            col_means = np.where(np.isnan(col_means), 0.0, col_means)
            for j in range(X_out.shape[1]):
                nan_mask = np.isnan(X_out[:, j])
                X_out[nan_mask, j] = col_means[j]
            return X_out

        try:
            import torch
        except ImportError:
            return X

        X_norm = (X - self._col_means) / self._col_stds
        M = (~np.isnan(X_norm)).astype(np.float32)
        X_norm = np.nan_to_num(X_norm, nan=0.0).astype(np.float32)

        with torch.no_grad():
            x_t = torch.tensor(X_norm)
            m_t = torch.tensor(M)
            z_t = torch.zeros_like(x_t)
            g_input = torch.cat([m_t * x_t + (1.0 - m_t) * z_t, m_t], dim=1)
            g_out = self._G(g_input).numpy()

        # Combine: observed original + generated for missing
        X_imp_norm = M * X_norm + (1.0 - M) * g_out
        # Denormalize
        return X_imp_norm * self._col_stds + self._col_means


@METHOD_REGISTRY.register("gain_xgb")
class GAINXGBMethod(ClinicalMethod):
    """GAIN imputation + XGBoost classifier."""

    name = "gain_xgb"
    supports_missing = True
    requires_graph = False

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.gain_iters = self.cfg.get("gain_iters", 5000)
        self.gain_hint_rate = self.cfg.get("gain_hint_rate", 0.9)
        self.gain_alpha = self.cfg.get("gain_alpha", 100.0)
        self.gain_batch_size = self.cfg.get("gain_batch_size", 128)
        self.gain_lr = self.cfg.get("gain_lr", 0.001)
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

        X_tr_lab = X_train[labelled_mask]
        y_tr_lab = y_train[labelled_mask]

        # GAIN imputation: fit on full training set, transform labelled + test
        imputer = _GAINImputer(
            hint_rate=self.gain_hint_rate,
            alpha=self.gain_alpha,
            iters=self.gain_iters,
            batch_size=self.gain_batch_size,
            lr=self.gain_lr,
            seed=self.seed,
        )
        imputer.fit(X_train)
        X_tr_imp = imputer.transform(X_tr_lab)
        X_te_imp = imputer.transform(X_test)

        n_classes = len(np.unique(y_tr_lab))
        if n_classes < 2:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}

        # XGBoost classifier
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

        try:
            clf.fit(X_tr_imp, y_tr_lab)
            y_proba = clf.predict_proba(X_te_imp)
            return self._compute_metrics(y_test, y_proba)
        except Exception:
            return {"auroc": 0.5, "auprc": 0.5, "brier": 1.0}
